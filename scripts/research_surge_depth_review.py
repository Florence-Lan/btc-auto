"""Score archived executions against multiple sizes of two-hour moves."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import research_surge_latency as common


def summarize(report, window, labels, case, arm):
    summary = report['summary'][window][arm]['cases'][case]
    stats = {key: summary[key] for key in ('net_usdt', 'net_without_best', 'completed_net_reversals')}
    stats['max_account_drawdown_pct'] = summary['up']['max_account_drawdown_pct']
    stats['events'] = {}
    stats['net_reversal_trades'] = []
    for symbol, by_window in report['details'].items():
        row = by_window[window]
        score = row['scores'][arm][case]
        fills = [{**t, 'at': t['entry_ms']} for t in score['trades']]
        if position := score['unclosed']:
            fills.append({**position, 'at': position['opened']})
        for trade in score['trades']:
            if trade['net_order_qty']:
                stats['net_reversal_trades'].append({'symbol': symbol, **{
                    key: trade[key] for key in ('signal_ms', 'entry_ms', 'qty', 'entry', 'net_order_qty', 'net')}})
        for percent, moves in labels[symbol][window].items():
            hits = common.dual.directional_coverage(moves, fills)
            if percent == 5 and (row['surges'] != moves or score['signed_coverage'] != hits):
                raise ValueError(f'5% coverage mismatch for {symbol}, {window}, {case}, {arm}')
            counts = stats['events'].setdefault(percent, {})
            for name, side in [('up', 1), ('down', -1)]:
                bucket = counts.setdefault(name, {'moves': 0, 'early_fills': 0, 'profitable_early_fills': 0})
                bucket['moves'] += sum(m['direction'] == side for m in moves)
                matched = [h for h in hits if h['direction'] == side]
                bucket['early_fills'] += len(matched)
                bucket['profitable_early_fills'] += sum(h['net'] is not None and h['net'] > 0 for h in matched)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('reports', nargs='+', type=Path)
    args = parser.parse_args()
    context_digest = hashlib.sha256(args.context.read_bytes()).hexdigest()
    markets = common.audit.load(args.context, True)['symbols']
    labels = {}
    for symbol in common.audit.ACCOUNTS:
        market = common.study.Market(symbol, markets[symbol])
        labels[symbol] = {}
        for window, dates in common.WINDOWS.items():
            left, right = map(common.millis, dates)
            labels[symbol][window] = {
                pct: [m for side in (1, -1) for m in common.dual.label(market, left, right, side, fraction=pct/100)]
                for pct in (5, 10, 20)}
    windows = {}
    frozen = {}
    source = None
    for path in args.reports:
        report = json.loads(path.read_text(encoding='utf-8'))
        hashes = report['source_sha256']
        if hashes[args.context.name] != context_digest or (source is not None and source != hashes):
            raise ValueError(f'Mismatched source data in {path}')
        source = hashes
        depth = report.get('execution_depth_fraction', 1.0)
        for window, dates in report['windows'].items():
            if tuple(dates) != common.WINDOWS[window]:
                raise ValueError(f'Mismatched dates in {path}')
            scores = windows.setdefault(window, {})
            if depth in scores:
                raise ValueError(f'Duplicate {window} at {depth}')
            signals = [(row[window]['signal_totals'], row[window]['signal_coverage'])
                       for _, row in sorted(report['details'].items())]
            if frozen.setdefault(window, signals) != signals:
                raise ValueError(f'Alert coverage changed for {window} at {depth}')
            scores[depth] = {arm: {case: summarize(report, window, labels, case, arm)
                                   for case in ('normal', 'double_lag60s_exit30s')}
                             for arm in report['variants']}
    with args.output.open('x', encoding='utf-8') as out:
        json.dump({'windows': common.WINDOWS, 'source_sha256': source, 'results': windows},
                  out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
