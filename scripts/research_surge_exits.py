"""Compare predetermined exit rules on the same historical entry and depth logic."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import gzip
import hashlib
import json
from pathlib import Path

import research_stock_surge_entries as study
import research_surge_book_audit as audit
import research_surge_capacity as capacity

POLICIES = {
    'original_target': (None, False, False),
    'take_1r': (1., False, False),
    'take_2r': (2., False, False),
    'profit_giveback': (None, True, False),
    'weak_after_30m': (None, False, True),
    'take_2r_and_weak': (2., False, True),
    'giveback_and_weak': (None, True, True),
}
TRAIN = ('october', 'november_a')
CHECK = ('older_october', 'november_b', 'nov24_26')
HISTORICAL = ('older_october', 'october', 'november_a', 'november_b')


def exit_reason(trade, at, executable, *, take, trail, weak):
    risk = trade.planned_risk
    if risk <= 0:
        return None
    if take is not None and executable >= take*risk:
        return 'net_r_target'
    if trail and trade.peak_net >= 1.5*risk and executable <= max(.5*risk, trade.peak_net-.75*risk):
        return 'profit_giveback'
    if (weak and at-trade.opened >= 30*60_000
            and trade.peak_net < .5*risk and executable <= -.35*risk):
        return 'weak_after_30m'
    return None


def policy(name):
    if name == 'original_target':
        return None
    take, trail, weak = POLICIES[name]
    return partial(exit_reason, take=take, trail=trail, weak=weak)


def aggregate(rows):
    trades = [t for r in rows for t in r['trades']]
    net_pnl = sum(r['closed_net'] for r in rows)
    return {'closed': len(trades), 'net': round(net_pnl, 4),
            'net_without_best': round(net_pnl-max((t['net'] for t in trades), default=0), 4),
            'marked_net': round(sum(r['net_marked'] for r in rows), 4),
            'max_drawdown_pct': round(max(r['max_drawdown_pct'] for r in rows), 4),
            'early': sum(r['coverage']['early'] for r in rows),
            'unresolved': sum(r['unclosed'] is not None for r in rows),
            'exits': dict(Counter(t['exit_reason'] for t in trades))}


def summarize(details, windows):
    return {arm: {variant: {case: aggregate([
        series[w][arm][variant][case] for series in details.values() for w in windows])
        for case in capacity.CASES} for variant in POLICIES} for arm in capacity.SIGNALS}


def screen(details):
    """Make a per-contract choice from TRAIN before examining other windows."""
    report = {}
    for symbol, rows in details.items():
        viable = []
        for arm in capacity.SIGNALS:
            for variant in POLICIES:
                sample = {case: aggregate([rows[w][arm][variant][case] for w in TRAIN])
                          for case in capacity.CASES}
                stressed = sample['double_lag1']
                if (stressed['closed'] >= 4 and stressed['net_without_best'] > 0
                        and all(r['net'] > 0 and r['max_drawdown_pct'] <= 8 and r['unresolved'] == 0
                                for r in sample.values())):
                    viable.append((stressed['net_without_best'], arm, variant, sample))
        if not viable:
            report[symbol] = {'chosen': None}
            continue
        _, arm, variant, sample = max(viable, key=lambda item: item[0])
        report[symbol] = {
            'chosen': [arm, variant], 'train': sample,
            'check': {case: aggregate([rows[w][arm][variant][case] for w in CHECK])
                      for case in capacity.CASES},
        }
    return report


def run(archives, context, output):
    source = audit.load(context, True)['symbols']
    markets = {name: study.Market(name, data) for name, data in source.items()}
    details = {name: {} for name in source}
    hashes = {}
    for path in archives:
        with path.open('rb') as handle:
            hashes[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            for line in handle:
                cap = json.loads(line)
                name, w = cap['symbol'], cap['window']
                if w in details[name]:
                    raise ValueError(f'Duplicate {name} {w}')
                details[name][w] = {
                    arm: {variant: {
                        case: capacity.simulate(markets[name], cap, arm, 'fixed100', *settings,
                                                exit_policy=policy(variant))
                        for case,settings in capacity.CASES.items()}
                        for variant in POLICIES}
                    for arm in capacity.SIGNALS}
                print(name, w, 'exit comparison complete', flush=True)
    all_windows = tuple(dict.fromkeys((*HISTORICAL, 'nov23_case', 'nov24_26')))
    groups = {'historical': HISTORICAL, 'train': TRAIN, 'check': CHECK,
              **{w: (w,) for w in all_windows}}
    report = {'mode': 'offline_orderbook_replay', 'places_orders': False,
              'archives_sha256': hashes, 'policies': POLICIES, 'train_windows': TRAIN,
              'check_windows': CHECK, 'screen': screen(details),
              'summary': {key: summarize(details, windows) for key,windows in groups.items()},
              'by_symbol': {name: {key: summarize({name: rows}, windows)
                                   for key,windows in groups.items()} for name,rows in details.items()}}
    with output.open('x', encoding='utf-8') as handle:
        json.dump({**report, 'details': details}, handle, indent=2, allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('archives', type=Path, nargs='+')
    args = parser.parse_args()
    run(args.archives, args.context, args.output)
