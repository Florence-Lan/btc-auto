"""Paper replay of original-band quote retries and stress-reserved funding."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import research_surge_latency as common

M = common.minute.MINUTE
FAMILIES = ('volume_breakout_20m', 'acceleration_2m')
OPTIONS = {'control': (False, False), 'retry': (True, False),
           'reserve': (False, True), 'retry_reserve': (True, True)}
CASES = common.execution.CASES


def capture_window(market, bars, path, left, right):
    baseline = common.dual.generate(market, bars, left, right)['fast_velocity_break']
    signals = common.early.generate(market, bars, left, right, baseline)
    cutoff = min(right+common.study.MAX_HOLD+30*M, max(market.five_values)+common.study.FIVE)
    observed = [(at, common.book.compact(row)) for at,row in common.audit.observations(path,left,cutoff)]
    moves = common.dual.label(market,left,right,1)+common.dual.label(market,left,right,-1)
    return {'left': left, 'right': right, 'observed': observed, 'signals': signals, 'surges': moves}


def score(market, cap):
    moves = cap['surges']
    row = {'surges': moves, 'scores': {}, 'signal_coverage': {}, 'isolated_longs': {}}
    stamps = [at for at,_ in cap['observed']]
    for family in FAMILIES:
        source = cap['signals'][family]
        invalid = common.execution.invalidation_times(source, cap['observed'], stamps, horizon_ms=10*M)
        short_policy = ('capacity_fallback', 5*M, common.expiry(source, invalid, 5*M))
        for option,(retry,reserve) in OPTIONS.items():
            arm = f'{family}_{option}'
            intents = {at: {**i,'funding_reserve':True} if reserve and i['direction']==1 else i
                       for at,i in source.items()}
            overrides = {-1: short_policy}
            if retry:
                overrides[1] = ('fixed100', 10*M, common.expiry(source, invalid, 10*M))
            simulated = {**cap, 'signals': {arm:intents}}
            row['scores'][arm] = common.early.score(market, simulated, arm, overrides)
            row['signal_coverage'][arm] = common.dual.directional_coverage(moves, intents.values(), signals=True)
            row['isolated_longs'][arm] = common.early.audit_longs(market, simulated, arm, overrides)
    return row


def summarize(rows):
    result = {}
    for arm in rows[0]['scores']:
        cases = {}
        for case in CASES:
            stats = {name: common.dual.aggregate(rows, arm, case, side)
                     for name,side in (('up',1), ('down',-1))}
            outcomes = [row['scores'][arm][case] for row in rows]
            trades = [t for outcome in outcomes for t in outcome['trades']]
            net = sum(t['net'] for t in trades)
            reserved = [t for t in trades if t['entry_funding_reserve'] > 0]
            cases[case] = {**stats, 'net_usdt':round(net,4),
                           'net_without_best_usdt':round(net-max((t['net'] for t in trades), default=0),4),
                           'marked_net_usdt':round(sum(r['net_marked'] for r in outcomes),4),
                           'reserve_admitted_trades':len(reserved), 'reserve_admitted_net':round(sum(t['net'] for t in reserved),4),
                           'actual_funding_debit_on_reserved_trades':round(sum(t['funding_debit'] for t in reserved),4)}
        audit = [v for row in rows for v in row['isolated_longs'][arm]]
        result[arm] = {'cases':cases, 'isolated': {'early_events':sum(bool(v['first_pass']) for v in audit),
                       'events_with_alert':sum(bool(v['signals']) for v in audit),
                       'blocked_event_reasons':dict(Counter(reason for v in audit if v['signals'] and not v['first_pass']
                                                            for reason in v['reasons']))}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--windows', nargs='+', choices=common.WINDOWS, default=tuple(common.WINDOWS))
    args = parser.parse_args()
    summary_path = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or summary_path.exists():
        raise FileExistsError(args.output)
    markets = common.audit.load(args.context, True)['symbols']
    minute_bars = common.audit.load(args.minutes, True)['symbols']
    windows = {label: common.WINDOWS[label] for label in args.windows}
    details = {}
    for symbol, account in common.audit.ACCOUNTS.items():
        market = common.study.Market(symbol, markets[symbol])
        candles = common.minute.MinuteBars(minute_bars[symbol])
        path = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label,dates in windows.items():
            cap = capture_window(market, candles, path, *map(common.millis,dates))
            details[symbol][label] = score(market, cap)
            print(symbol,label,len(cap['observed']),'snapshots',flush=True)
            del cap
    report = {'places_orders':False, 'windows':windows, 'entry_variants':OPTIONS, 'cases':CASES,
              'hashes':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.minutes,args.context)},
              'summary':{label:summarize([rows[label] for rows in details.values()]) for label in windows}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for path,value in ((args.output,{**report,'details':details}), (summary_path,report)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
