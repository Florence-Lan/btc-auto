"""Retest early entry barriers on the short side and on a shared long/short account."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import research_surge_book_audit as audit
import research_surge_both_directions as dual
import research_surge_capacity as book
import research_stock_surge_entries as study
import run_parallel_simulation as paper

HISTORY = ('older_october', 'october', 'november_a', 'november_b')
FRESH = ('nov24_26',)
ARM = 'fast_velocity_break'
VARIANTS = {
    'fixed90': ('fixed100', 90_000, False),
    'fixed_valid5m': ('fixed100', 300_000, True),
    'capacity90': ('capacity_fallback', 90_000, False),
    'capacity_valid5m': ('capacity_fallback', 300_000, True),
}
CASES = {
    'normal': (1, 0),
    'double': (2, 0),
    'double_lag30s': (2, 30_000),
    'double_lag60s': (2, 60_000),
}
MIXED_VARIANTS = {'fixed90': (), 'short_only': (-1,), 'long_only': (1,), 'both': (-1, 1)}


def invalidation_times(intents, observed, timestamps, *, horizon_ms=360_000):
    """The first fresh mark reclaiming the breakdown invalidates retries."""
    deadlines = {}
    for value in intents.values():
        at = value['at']
        for stamp, row in observed[bisect_left(timestamps, at):bisect_left(timestamps, at+horizon_ms)]:
            mark = row.get('mark')
            if not mark or (row.get('errors') or {}).get('mark'):
                continue
            try:
                paper.fresh(mark['time'], stamp)
            except (ValueError, TypeError, KeyError):
                continue
            side = value.get('direction', -1)
            breakdown = value['level'] if side == 1 else value['max_quote']
            if side*(float(mark['markPrice'])-breakdown) < -.15*value['atr']:
                deadlines[at] = stamp
                break
    return deadlines


def event_intents(event, intents):
    side = event['direction']
    limit = event['base']*(1+side*.025)
    price_field = 'level' if side == 1 else 'max_quote'
    return [intent for intent in intents.values()
            if event['origin_ms'] <= intent['at'] < event['cross_ms']
            and side*(intent.get('signal_close', intent[price_field])-limit) <= 0]


def isolated_early_book(market, captured, timestamps, multiplier, delay, wait, deadlines, model):
    """One event at a time, assuming a flat 1,000 USDT account, to isolate pipeline barriers."""
    findings = []
    for event in captured['surges']:
        side = event['direction']
        limit = event['base']*(1+side*.025)
        setups = event_intents(event, captured['signals'][ARM])
        if not setups:
            findings.append({'event': event, 'signals': 0, 'first_pass': None, 'reasons': []})
            continue
        result = []
        first_pass = None
        for seed in setups:
            t0 = seed['at']
            end = min(t0+delay+wait, event['cross_ms'])
            if deadlines is not None:
                end = min(end, deadlines.get(t0,end))
            left, right = bisect_left(timestamps,t0+delay),bisect_left(timestamps,end)
            for at, row in captured['observed'][left:right]:
                trial = book.entry(market, at, row, study.INITIAL, seed, multiplier, model)
                reasons = trial.get('reasons') or [trial['status']]
                if trial['status'] == 'recorded_event_block':
                    reasons = (row.get('stock_event_risk') or {}).get('reasons') or reasons
                if trial['status'] == 'book_simulatable':
                    if side*(trial['price']-limit) <= 0:
                        if first_pass is None or first_pass['at'] > at:
                            first_pass = {'at':at,'signal':t0,'price':trial['price'],
                                          'qty':trial['qty'],'reduced':trial.get('reduced',False)}
                        break
                    reasons = ['past_early_price_threshold']
                result.extend(reasons)
        findings.append({'event':event,'signals':len(setups),'first_pass':first_pass,
                         'reasons':sorted(set(result)) if result else ([] if first_pass else ['no_quote_in_window'])})
    return findings


def score(market, cap, side=-1):
    signals = {k:v for k,v in cap['signals'][ARM].items() if v['direction'] == side}
    moves = [v for v in cap['surges'] if v['direction'] == side]
    selected = {**cap, 'signals': {ARM: signals}, 'surges': moves}
    stamps = [r[0] for r in selected['observed']]
    deadlines = invalidation_times(signals, selected['observed'], stamps)
    results = {}
    for label,(model,wait,validate) in VARIANTS.items():
        results[label] = {}
        for case,(multiplier,delay) in CASES.items():
            censor = deadlines if validate else None
            s = book.simulate(market,selected,ARM,model,multiplier,delay,
                              quote_window_ms=wait,signal_deadlines=censor)
            trades = [{**t,'at':t['entry_ms']} for t in s['trades']]
            if s['unclosed']:
                trades.append({**s['unclosed'],'at':s['unclosed']['opened']})
            s['coverage'] = dual.directional_coverage(selected['surges'],trades)
            s['isolated'] = isolated_early_book(market,selected,stamps,multiplier,delay,wait,censor,model)
            results[label][case] = s
    return {'events':len(moves),'signals':len(signals),'scored':results}


def score_mixed(market, cap):
    signals = cap['signals'][ARM]
    deadlines = invalidation_times(signals, cap['observed'], [at for at, _ in cap['observed']])
    results = {}
    for label, sides in MIXED_VARIANTS.items():
        entry_by_side = {side: ('capacity_fallback', 300_000, deadlines) for side in sides}
        results[label] = {}
        for case, (multiplier, delay) in CASES.items():
            outcome = book.simulate(market, cap, ARM, 'fixed100', multiplier, delay,
                                    entry_by_side=entry_by_side)
            trades = [{**trade, 'at': trade['entry_ms']} for trade in outcome['trades']]
            if outcome['unclosed']:
                trades.append({**outcome['unclosed'], 'at': outcome['unclosed']['opened']})
            outcome['signed_coverage'] = dual.directional_coverage(cap['surges'], trades)
            results[label][case] = outcome
    return {'surges': cap['surges'], 'signal_coverage': {ARM: dual.directional_coverage(
        cap['surges'], signals.values(), signals=True)}, 'scores': results}


def summarize_mixed(rows):
    combined = {}
    for label in MIXED_VARIANTS:
        selected = [{**row, 'scores': {ARM: row['scores'][label]}} for row in rows]
        combined[label] = {}
        for case in CASES:
            outcome = {name: dual.aggregate(selected, ARM, case, side)
                       for name, side in (('up', 1), ('down', -1))}
            trades = [trade for row in rows for trade in row['scores'][label][case]['trades']]
            net = sum(trade['net'] for trade in trades)
            outcome['total_net_usdt'] = round(net, 4)
            outcome['net_without_best_usdt'] = round(net-max((t['net'] for t in trades), default=0), 4)
            combined[label][case] = outcome
    return combined


def summarize(rows):
    combined = {}
    for variant in VARIANTS:
        combined[variant] = {}
        for case in CASES:
            outcomes = [r['scored'][variant][case] for r in rows]
            attempts = [x for s in outcomes for x in s['isolated']]
            fills = [x for s in outcomes for x in s['coverage']]
            trades = [t for s in outcomes for t in s['trades']]
            blocked = Counter()
            for item in attempts:
                if item['signals'] and not item['first_pass']:
                    blocked.update(item['reasons'])
            net = sum(s['closed_net'] for s in outcomes)
            combined[variant][case] = {
                'events': len(attempts),
                'events_with_signal': sum(bool(x['signals']) for x in attempts),
                'isolated_book_pass': sum(x['first_pass'] is not None for x in attempts),
                'early_entries':len(fills),
                'early_profitable':sum(x['net'] is not None and x['net'] > 0 for x in fills),
                'median_lead_min':round(median(x['lead_min'] for x in fills),2) if fills else None,
                'closed':len(trades),'reduced':sum(t['reduced'] for t in trades),
                'net':round(net,4), 'net_without_best':round(net-max((x['net'] for x in trades),default=0),4),
                'max_drawdown_pct':round(max(r['max_drawdown_pct'] for r in outcomes),4),
                'unresolved':sum(s['unclosed'] is not None for s in outcomes),
                'blocked_event_reasons':dict(blocked),
            }
    return combined


def review(archive, context, output, *, mixed=False, side=-1):
    source = audit.load(context,True)['symbols']
    markets = {name: study.Market(name, data) for name,data in source.items()}
    summary = summarize_mixed if mixed else summarize
    details = {name:{} for name in source}
    with gzip.open(archive,'rt',encoding='utf-8') as stream:
        for line in stream:
            loaded = json.loads(line)
            symbol,window = loaded['symbol'],loaded['window']
            market = markets[symbol]
            details[symbol][window] = score_mixed(market, loaded) if mixed else score(market, loaded, side)
            print('Checked',symbol,window,flush=True)
    g = {'historical':HISTORY,'holdout':FRESH,'nov23_case':('nov23_case',)}
    with archive.open('rb') as handle:
        digest = hashlib.file_digest(handle,'sha256').hexdigest()
    meta = {'mode':'historical_mixed_execution_replay' if mixed else 'historical_directional_execution_replay',
            'direction':None if mixed else side,
            'places_orders':False,'archive_sha256':digest,
            'variants':MIXED_VARIANTS if mixed else VARIANTS,'cost_delay_cases':CASES,
            'summary':{label:summary([a[w] for a in details.values() for w in names])
                       for label,names in g.items()},
            'by_symbol':{symbol:{label:summary([a[w] for w in names]) for label,names in g.items()}
                         for symbol,a in details.items()}}
    with output.open('x',encoding='utf-8') as handle:
        json.dump({**meta,'details':details},handle,indent=2,allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x',encoding='utf-8') as handle:
        json.dump(meta,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument('--mixed', action='store_true')
    direction.add_argument('--long', action='store_true')
    args = parser.parse_args()
    review(args.archive,args.context,args.output,mixed=args.mixed,side=1 if args.long else -1)
