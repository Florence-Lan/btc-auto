"""Replay tighter price bands and absolute signal expiry on the breakout candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from download_stock_swing_snapshot import millis
import research_stock_surge_entries as study
import research_stock_surge_minutes as minute
import research_surge_book_audit as audit
import research_surge_both_directions as dual
import research_surge_capacity as book
import research_surge_early_trigger as early
import research_surge_short_execution as execution

WINDOWS = {
    'older': ('2026-10-08T00:00:00+08:00', '2026-10-28T22:45:00+08:00'),
    'prior_30d': ('2026-10-28T22:45:00+08:00', '2026-11-27T22:45:00+08:00'),
    'newest': ('2026-11-27T22:45:00+08:00', '2026-11-28T20:00:00+08:00'),
}
CASES = {'normal': (1, 0), **{f'double_lag{seconds}s': (2, seconds*1000)
                           for seconds in (0, 15, 30, 45, 60, 90)}}
# (Sides with absolute expiry, max long and short price distance in ATR.)
VARIANTS = {
    'baseline': ((), None, None),
    'absolute_retry': ((1, -1), None, None),
    'narrow_long': ((), .25, None),
    'narrow_short': ((), None, .30),
    'narrow_both': ((), .25, .30),
    'narrow_both_retry': ((1, -1), .25, .30),
    'absolute_long': ((1,), None, None),
    'absolute_short': ((-1,), None, None),
}


def narrow(intent, long_distance, short_distance):
    """Keep the original breakout level and tighten only the chase price."""
    if intent['direction'] == 1 and long_distance is not None:
        return {**intent, 'max_quote': min(intent['max_quote'], intent['level']+long_distance*intent['atr'])}
    if intent['direction'] == -1 and short_distance is not None:
        return {**intent, 'level': max(intent['level'], intent['max_quote']-short_distance*intent['atr'])}
    return intent


def expiry(intents, invalidated, wait):
    return {at: min(at+wait, invalidated.get(at, at+wait)) for at in intents}


def replay(market, bars, path, left, right, variants):
    control = dual.generate(market, bars, left, right)['fast_velocity_break']
    intents = early.generate(market, bars, left, right, control)['volume_breakout_20m']
    causal_end = min(right+study.MAX_HOLD+30*minute.MINUTE, max(market.five_values)+study.FIVE)
    observed = [(at, book.compact(row)) for at, row in audit.observations(path, left, causal_end)]
    invalidated = execution.invalidation_times(intents, observed, [at for at, _ in observed])
    moves = dual.label(market, left, right, 1)+dual.label(market, left, right, -1)
    capture = {'left': left, 'right': right, 'observed': observed, 'surges': moves, 'signals': {}}
    signal_coverage = {}
    scores = {}
    for arm, (absolute_sides, long_distance, short_distance) in variants.items():
        arm_intents = {at: narrow(intent, long_distance, short_distance) for at, intent in intents.items()}
        capture['signals'][arm] = arm_intents
        overrides = {-1: ('capacity_fallback', 300_000, invalidated)}
        for side in absolute_sides:
            model, wait = ('fixed100', 180_000) if side == 1 else ('capacity_fallback', 300_000)
            overrides[side] = (model, wait, expiry(arm_intents, invalidated, wait))
        signal_coverage[arm] = dual.directional_coverage(moves, arm_intents.values(), signals=True)
        scores[arm] = {}
        for case, (cost, lag) in CASES.items():
            outcome = book.simulate(market, capture, arm, 'fixed100', cost, lag, entry_by_side=overrides)
            entries = [{**trade, 'at': trade['entry_ms']} for trade in outcome['trades']]
            if outcome['unclosed']:
                entries.append({**outcome['unclosed'], 'at': outcome['unclosed']['opened']})
            outcome['signed_coverage'] = dual.directional_coverage(moves, entries)
            scores[arm][case] = outcome
    return {'surges': moves, 'scores': scores, 'signal_coverage': signal_coverage,
            'observation_count': len(observed)}


def entry_ids(outcomes, side):
    return {(index, t['signal_ms']) for index, outcome in enumerate(outcomes)
            for t in outcome['trades'] if t['direction'] == side}


def summarize(rows, variants):
    summary = {}
    for arm in variants:
        ideal = [row['scores'][arm]['double_lag0s'] for row in rows]
        summary[arm] = {}
        for case, (cost, lag) in CASES.items():
            outcomes = [row['scores'][arm][case] for row in rows]
            result = {name: dual.aggregate(rows, arm, case, side) for name, side in (('up', 1), ('down', -1))}
            trades = [t for score in outcomes for t in score['trades']]
            net = sum(t['net'] for t in trades)
            result['total_net_usdt'] = round(net, 4)
            result['net_without_best_usdt'] = round(net-max((t['net'] for t in trades), default=0), 4)
            result['marked_net_usdt'] = round(sum(score['net_marked'] for score in outcomes), 4)
            if cost == 2 and lag:
                for name, side in (('up', 1), ('down', -1)):
                    previous, current = entry_ids(ideal, side), entry_ids(outcomes, side)
                    result[name]['matched_same_signal'] = len(previous & current)
                    result[name]['baseline_only_signals'] = len(previous-current)
                    result[name]['delay_only_signals'] = len(current-previous)
            summary[arm][case] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--windows', nargs='+', choices=WINDOWS, default=tuple(WINDOWS))
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=tuple(VARIANTS))
    args = parser.parse_args()
    summary_path = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or summary_path.exists():
        raise FileExistsError(args.output)
    markets = audit.load(args.context, True)['symbols']
    candles = audit.load(args.minutes, True)['symbols']
    details = {}
    windows = {name: WINDOWS[name] for name in args.windows}
    variants = {name: VARIANTS[name] for name in args.variants}
    for symbol, account in audit.ACCOUNTS.items():
        market = study.Market(symbol, markets[symbol])
        bars = minute.MinuteBars(candles[symbol])
        path = audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for name, dates in windows.items():
            result = replay(market, bars, path, *map(millis, dates), variants)
            details[symbol][name] = result
            print(symbol, name, result['observation_count'], 'snapshots', flush=True)
    result = {'places_orders': False, 'windows': windows, 'variants': variants, 'scenarios': CASES,
              'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (args.context, args.minutes)},
              'summary': {name: summarize([by_window[name] for by_window in details.values()], variants)
                          for name in windows}}
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump({**result, 'details': details}, handle, indent=2, allow_nan=False)
    with summary_path.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
