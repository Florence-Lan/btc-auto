"""Compare exits for the breakout and funded acceleration entry candidates."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import research_surge_exits as exits
import research_surge_funding_entry as funding
import research_surge_latency as common

FAMILIES = {'breakout': ('volume_breakout_20m', False), 'acceleration': ('acceleration_2m', True)}
POLICIES = ('original_target', 'take_1r', 'take_2r', 'profit_giveback', 'weak_after_30m')
PARTIAL_POLICIES = {
    'half_at_one_r': ('original_target', 1., .5, False),
    'half_at_one_r_protect': ('original_target', 1., .5, True),
    'half_and_weak_exit': ('weak_after_30m', 1., .5, False),
    'quarter_at_two_r': ('original_target', 2., .25, False),
    'quarter_and_weak_exit': ('weak_after_30m', 2., .25, False),
}
PARTIAL_SUITE = ('original_target', 'weak_after_30m', 'half_at_one_r', 'half_at_one_r_protect', 'half_and_weak_exit')
SMALLER_SUITE = ('original_target', 'weak_after_30m', 'quarter_at_two_r', 'quarter_and_weak_exit')
CASES = {'normal': (1, 0, 0), 'double_lag60s': (2,60_000,0),
         'double_lag60s_exit30s': (2,60_000,30_000)}


def replay(market, capture, policies, families):
    moves = capture['surges']
    times = [at for at, _ in capture['observed']]
    result = {'surges':moves, 'scores':{}, 'signal_coverage':{}}
    for name,(family,reserve) in families.items():
        intents = {at:{**v,'funding_reserve':True} if reserve and v['direction']==1 else v
                   for at,v in capture['signals'][family].items()}
        invalid = common.execution.invalidation_times(intents,capture['observed'],times)
        overrides = {-1: ('capacity_fallback', 300_000, common.expiry(intents,invalid,300_000))}
        panel = {**capture, 'signals':{family:intents}}
        for policy in policies:
            label = f'{name}_{policy}'
            result['signal_coverage'][label] = common.dual.directional_coverage(moves,intents.values(),signals=True)
            result['scores'][label] = {}
            full_policy, multiple, fraction, protect = PARTIAL_POLICIES.get(policy, (policy,None,.5,False))
            for case,(cost,entry_delay,exit_delay) in CASES.items():
                outcome = common.book.simulate(market,panel,family,'fixed100',cost,entry_delay,
                                               entry_by_side=overrides,exit_policy=exits.policy(full_policy),
                                               discretionary_exit_delay_ms=exit_delay,
                                               trim_multiple=multiple,trim_fraction=fraction,protect_remainder=protect)
                entries = [{**t,'at':t['entry_ms']} for t in outcome['trades']]
                if outcome['unclosed']:
                    entries.append({**outcome['unclosed'],'at':outcome['unclosed']['opened']})
                outcome['signed_coverage'] = common.dual.directional_coverage(moves,entries)
                result['scores'][label][case] = outcome
    return result


def by_fill(outcomes):
    return {(index,t['entry_ms'],t['entry'],t['qty'],t['direction']):t
            for index,result in enumerate(outcomes) for t in result['trades']}


def summary(rows, policies, families):
    report = {}
    for family in families:
        for policy in policies:
            arm = f'{family}_{policy}'
            report[arm] = {}
            for case in CASES:
                current = [r['scores'][arm][case] for r in rows]
                original = [r['scores'][f'{family}_original_target'][case] for r in rows]
                trades, control = by_fill(current), by_fill(original)
                common_fills = trades.keys() & control.keys()
                early_fills = {(index, hit['at'], hit['direction'])
                               for index,r in enumerate(current) for hit in r['signed_coverage']}
                early_trades = [t for (idx,at,_,__,direction),t in trades.items()
                                if (idx,at,direction) in early_fills]
                net = sum(t['net'] for t in trades.values())
                report[arm][case] = {
                    **{name: common.dual.aggregate(rows,arm,case,side) for name,side in (('up',1),('down',-1))},
                    'total_net_usdt':round(net,4),
                    'net_without_best_usdt':round(net-max((t['net'] for t in trades.values()),default=0),4),
                    'marked_net_usdt':round(sum(r['net_marked'] for r in current),4),
                    'matched_fills':len(common_fills),
                    'matched_fill_net_change':round(sum(trades[k]['net']-control[k]['net'] for k in common_fills),4),
                    'early_closed_trades':len(early_trades),
                    'early_net_usdt':round(sum(t['net'] for t in early_trades),4),
                    'early_losers_after_positive_peak':sum(t['net'] < 0 < t['peak_net'] for t in early_trades),
                    'early_losers_that_reached_1r':sum(t['net'] < 0 and .0 < t['planned_risk'] <= t['peak_net']
                                                      for t in early_trades),
                    'trimmed_trades':sum(t['trim_filled'] > 0 for t in trades.values()),
                    'trimmed_leg_net_usdt':round(sum(t['trim_net'] for t in trades.values()),4),
                    'early_trimmed_trades':sum(t['trim_filled'] > 0 for t in early_trades),
                    'exit_reasons':dict(Counter(t['exit_reason'] for t in trades.values())),
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',nargs='+',choices=common.WINDOWS,default=tuple(common.WINDOWS))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--partial',action='store_true')
    selection.add_argument('--smaller-trim',action='store_true')
    parser.add_argument('--entry-family',nargs='+',choices=FAMILIES,default=tuple(FAMILIES))
    args = parser.parse_args()
    summary_path = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or summary_path.exists():
        raise FileExistsError(args.output)
    markets = common.audit.load(args.context,True)['symbols']
    minutes = common.audit.load(args.minutes,True)['symbols']
    windows = {name:common.WINDOWS[name] for name in args.windows}
    policies = PARTIAL_SUITE if args.partial else POLICIES
    if args.smaller_trim:
        policies = SMALLER_SUITE
    families = {name:FAMILIES[name] for name in args.entry_family}
    details = {}
    for symbol,account in common.audit.ACCOUNTS.items():
        market = common.study.Market(symbol,markets[symbol])
        bars = common.minute.MinuteBars(minutes[symbol])
        source = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for name,dates in windows.items():
            capture = funding.capture_window(market,bars,source,*map(common.millis,dates))
            details[symbol][name] = replay(market,capture,policies,families)
            print(symbol,name,len(capture['observed']),'snapshots',flush=True)
            del capture
    result = {'places_orders':False,'windows':windows,'entry_families':families,'cases':CASES,
              'policies':policies,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in (args.minutes,args.context)},
              'summary':{name:summary([row[name] for row in details.values()],policies,families) for name in windows}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((args.output,{**result,'details':details}),(summary_path,result)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
