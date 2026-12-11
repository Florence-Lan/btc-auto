"""Compare new minute-level long triggers with the existing long/short replay."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from download_stock_swing_snapshot import millis
import research_stock_surge_entries as study
import research_stock_surge_minutes as minute
import research_surge_book_audit as audit
import research_surge_both_directions as dual
import research_surge_capacity as book
import research_surge_short_execution as execution

M = minute.MINUTE
ARMS = ('control', 'acceleration_2m', 'local_low_reclaim', 'volume_breakout_20m')
EXECUTION_ARMS = {
    'control': ('control', ()),
    'control_short': ('control', (-1,)),
    'acceleration_short': ('acceleration_2m', (-1,)),
    'acceleration_both': ('acceleration_2m', (1, -1)),
    'breakout_short': ('volume_breakout_20m', (-1,)),
    'breakout_both': ('volume_breakout_20m', (1, -1)),
}
GROUPS = {'historical': execution.HISTORY, 'nov24_26': execution.FRESH,
          'nov23_case': ('nov23_case',)}


def detect(bars, at, atr):
    """Read only fully closed candles and keep the quote band tied to the trigger."""
    last = bars.values[at-M]
    before = bars.values[at-2*M]
    if min(last[4], before[4]) <= 0:
        return {}
    prior = [bars.values[t] for t in range(at-32*M, at-2*M, M) if bars.values[t][4] > 0]
    if len(prior) < 8:
        return {}
    current, previous = last[3], before[3]
    if current <= previous or current < last[2]+.6*(last[1]-last[2]):
        return {}

    volume_ratio = (last[4]+before[4])/(2*median(row[4] for row in prior))
    earlier = bars.values[at-3*M]
    base = earlier[3]
    close_range = min(before[2], last[2])
    cap = current+min(.25*atr, .006*current)
    signals = {}

    impulse = max(.0045*base, .32*atr)
    if earlier[4] > 0 and previous < base+impulse <= current and volume_ratio >= 1.15:
        signals['acceleration_2m'] = dual.candidate(at, 1, base+impulse, cap, close_range, atr)

    trough = min(prior, key=lambda row: row[2])
    trough_index = prior.index(trough)
    peak = max((row[1] for row in prior[:trough_index]), default=trough[2])
    rebound = trough[2]+max(.005*trough[2], .32*atr)
    if (peak-trough[2] >= .65*atr and previous < rebound <= current
            and current-base >= .17*atr and volume_ratio >= 1.0):
        signals['local_low_reclaim'] = dual.candidate(at, 1, rebound, min(cap, trough[2]*1.025),
                                                      close_range, atr)

    swing = [bars.values[t] for t in range(at-22*M, at-2*M, M) if bars.values[t][4] > 0]
    if len(swing) >= 6 and volume_ratio >= 1.85:
        ceiling = max(row[1] for row in swing)
        if previous <= ceiling < current and current-base >= .20*atr:
            signals['volume_breakout_20m'] = dual.candidate(at, 1, ceiling, min(cap, ceiling+.5*atr),
                                                             close_range, atr)
    return {name: {**intent, 'signal_close': current} for name, intent in signals.items() if intent}


def generate(market, bars, left, right, control):
    short_signals = {t: intent for t, intent in control.items() if intent['direction'] == -1}
    arms = {'control': control, **{name: dict(short_signals) for name in ARMS[1:]}}
    continuity = {}
    for at in range(left, right, M):
        if at-32*M not in bars.values or at-M not in bars.values:
            continue
        context = market.hourly_context(at//study.HOUR*study.HOUR)
        if not context or not context['active'] or not market.entry_allowed_at(at):
            continue
        bucket = at//study.FIVE*study.FIVE
        if bucket not in continuity:
            continuity[bucket] = market.continuous_five(bucket, 26) is not None
        if continuity[bucket]:
            for name, intent in detect(bars, at, context['atr']).items():
                # The replay stores one intent per minute. Preserve any original short at a tie.
                arms[name].setdefault(at, intent)
    return arms


def signal_stats(moves, intents, bars):
    """Count signal coverage at the last traded close and measure off-event alerts."""
    counts = {}
    for name, side in (('up', 1), ('down', -1)):
        events = [move for move in moves if move['direction'] == side]
        candidates = [intent for intent in intents if intent['direction'] == side]
        hits = Counter()
        matched_signals = 0
        lead = []
        for intent in candidates:
            at = intent['at']
            close = intent.get('signal_close', bars.values[at-M][3])
            matches = [e for e in events if e['origin_ms'] <= at < e['cross_ms']
                       and side*(close-e['base']*(1+side*.025)) <= 0]
            if matches:
                matched_signals += 1
            for event in matches:
                cross = event['cross_ms']
                if not hits[cross]:
                    lead.append((cross-at)/M)
                hits[cross] += 1
        counts[name] = {'events': len(events), 'events_with_early_signal': len(hits),
                        'signals': len(candidates), 'signals_outside_early_events': len(candidates)-matched_signals,
                        'lead_minutes': lead}
    return counts


def score(market, capture, arm, entry_by_side):
    outcomes = {}
    for name, (multiplier, lag) in execution.CASES.items():
        result = book.simulate(market, capture, arm, 'fixed100', multiplier, lag,
                               entry_by_side=entry_by_side)
        entries = [{**row, 'at': row['entry_ms']} for row in result['trades']]
        if result['unclosed']:
            entries.append({**result['unclosed'], 'at': result['unclosed']['opened']})
        result['signed_coverage'] = dual.directional_coverage(capture['surges'], entries)
        outcomes[name] = result
    return outcomes


def audit_longs(market, capture, family, entry_by_side):
    bullish = [move for move in capture['surges'] if move['direction'] == 1]
    alerts = {at: signal for at, signal in capture['signals'][family].items() if signal['direction'] == 1}
    selected = {**capture, 'surges': bullish, 'signals': {execution.ARM: alerts}}
    stamps = [at for at, _ in capture['observed']]
    model, wait, deadlines = entry_by_side.get(1, ('fixed100', book.MAX_WAIT, None))
    return execution.isolated_early_book(market, selected, stamps, 1, 0, wait, deadlines, model)


def summarize(rows, arms, replay):
    summary = {}
    for arm in arms:
        signals = {}
        for side in ('up', 'down'):
            entries = [row['alert_stats'][arm][side] for row in rows]
            leads = [value for entry in entries for value in entry['lead_minutes']]
            signals[side] = {key: sum(entry[key] for entry in entries) for key in entries[0]
                             if key != 'lead_minutes'}
            signals[side]['median_lead_min'] = median(leads) if leads else None
        summary[arm] = {'alerts': signals}
        if 'long_audit' in rows[0]:
            findings = [finding for row in rows for finding in row['long_audit'][arm]]
            reasons = Counter(reason for item in findings if item['signals'] and not item['first_pass']
                              for reason in item['reasons'])
            summary[arm]['long_audit'] = {
                'events_with_early_signal': sum(bool(item['signals']) for item in findings),
                'early_book_pass': sum(item['first_pass'] is not None for item in findings),
                'blocked_event_reasons': dict(reasons),
            }
        if replay:
            summary[arm]['replay'] = {}
            for case in execution.CASES:
                case_stats = {name: dual.aggregate(rows, arm, case, side)
                              for name, side in (('up', 1), ('down', -1))}
                trades = [trade for row in rows for trade in row['scores'][arm][case]['trades']]
                net = sum(trade['net'] for trade in trades)
                case_stats['total_net_usdt'] = round(net, 4)
                case_stats['net_without_best_usdt'] = round(net-max((t['net'] for t in trades), default=0), 4)
                summary[arm]['replay'][case] = case_stats
    return summary


def review(minutes_path, context_path, output, *, replay, variants, execution_check=False, window=None):
    if output.exists() or output.with_name(output.stem+'_summary.json').exists():
        raise FileExistsError(output)
    source = audit.load(context_path, True)['symbols']
    candle_source = audit.load(minutes_path, True)['symbols']
    windows = dual.WINDOWS if window is None else {'independent': tuple(window)}
    groups = GROUPS if window is None else {'independent': ('independent',)}
    details = {}
    for symbol, account in audit.ACCOUNTS.items():
        market = study.Market(symbol, source[symbol])
        bars = minute.MinuteBars(candle_source[symbol])
        path = audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label, dates in windows.items():
            left, right = map(millis, dates)
            control = {at: {**intent, 'signal_close': bars.values[at-M][3]} for at, intent in
                       dual.generate(market, bars, left, right)['fast_velocity_break'].items()}
            signals = generate(market, bars, left, right, control)
            moves = dual.label(market, left, right, 1)+dual.label(market, left, right, -1)
            row = {'surges': moves,
                   'signal_coverage': {arm: dual.directional_coverage(moves, signals[family].values(), signals=True)
                                       for arm, (family, _) in variants.items()},
                   'alert_stats': {arm: signal_stats(moves, signals[family].values(), bars)
                                   for arm, (family, _) in variants.items()}}
            if replay:
                cutoff = min(right+study.MAX_HOLD+30*M, max(market.five_values)+study.FIVE)
                # A pending exit can outlive its nominal hold on a stale or empty book.
                # Use the complete chronological stream so other arms cannot change its available exit quotes.
                snapshots = [(at, book.compact(snap)) for at, snap in audit.observations(path, left, cutoff)]
                capture = {'left': left, 'right': right, 'signals': signals, 'surges': moves, 'observed': snapshots}
                row['scores'] = {}
                if execution_check:
                    row['long_audit'] = {}
                stamps = [at for at, _ in snapshots]
                for arm, (family, sides) in variants.items():
                    deadlines = execution.invalidation_times(signals[family], snapshots, stamps) if sides else {}
                    overrides = {side: ('capacity_fallback', 300_000, deadlines) for side in sides}
                    row['scores'][arm] = score(market, capture, family, overrides)
                    if execution_check:
                        row['long_audit'][arm] = audit_longs(market, capture, family, overrides)
                row['observed_rows'] = len(snapshots)
                print(symbol, label, len(snapshots), 'snapshots', flush=True)
                del capture, snapshots
            else:
                print(symbol, label, {arm: len(signals[family]) for arm, (family, _) in variants.items()}, flush=True)
            details[symbol][label] = row
    result = {'mode': 'replay' if replay else 'signals_only', 'places_orders': False,
              'windows': windows, 'variants': variants, 'cost_delay_cases': execution.CASES,
              'summary': {key: summarize([data[w] for data in details.values() for w in names], variants, replay)
                          for key, names in groups.items()},
              'by_symbol': {symbol: {key: summarize([data[w] for w in names], variants, replay)
                                     for key, names in groups.items()}
                            for symbol, data in details.items()}}
    if replay:
        result['snapshot_sampling'] = 'continuous_within_window'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump({**result, 'details': details}, handle, indent=2, allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--signals-only', action='store_true')
    stage.add_argument('--execution-check', action='store_true')
    parser.add_argument('--window', nargs=2, metavar=('START', 'END'))
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    args = parser.parse_args()
    variants = EXECUTION_ARMS if args.execution_check else {arm: (arm, ()) for arm in args.arms}
    review(args.minutes, args.context, args.output, replay=not args.signals_only,
           variants=variants, execution_check=args.execution_check, window=args.window)
