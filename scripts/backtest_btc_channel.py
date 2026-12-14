"""Reproducible offline tests of a standalone BTC channel strategy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import btc_channel_trend as model
from download_stock_swing_snapshot import millis


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'data/snapshots/btcusdt_20200101_20260628.json.gz'
RECENT = ROOT/'data/research/btc_trend_20261212/inputs/BTCUSDT.json.gz'


def load_history(archive, recent):
    with gzip.open(recent) as stream:
        tail = json.load(stream)
    with gzip.open(archive) as stream:
        old = json.load(stream)
    if tail['symbol'] != 'BTCUSDT' or old['metadata']['symbol'] != 'BTCUSDT':
        raise ValueError('BTCUSDT required')
    cut = tail['trade'][0][0]
    if cut > old['intervals']['5m'][-1][0]:
        raise ValueError('Need overlapping history')
    rows = [tuple(r[:5]) for r in old['intervals']['5m'] if r[0] < cut]
    del old['intervals']
    for r in tail['trade']:
        if int(r[6]) != r[0]+model.FIVE-1 or int(r[6]) >= tail['end_ms']:
            raise ValueError('Unexpected candle close')
        rows.append((r[0], *map(float, r[1:5])))
    funding = {t//model.FIVE*model.FIVE: (rate, None) for t,rate in old['funding_rates'] if t < cut}
    for event in tail['funding']:
        at = int(event['fundingTime'])//model.FIVE*model.FIVE
        if at in funding:
            raise ValueError('Duplicate funding')
        funding[at] = float(event['fundingRate']), float(event['markPrice'])
    model.validate_history(rows, funding)
    return rows, funding


def periods(development, end):
    def january(year):
        return millis(f'{year}-01-01T00:00:00Z')
    if development:
        return {str(y):(january(y), january(y+1)) for y in range(2020,2024)}
    cutoff = millis('2026-12-10T23:00:00+08:00')
    return {'validation': (january(2024), january(2026)),
            '2024':(january(2024), january(2025)), '2025':(january(2025), january(2026)),
            '2026':(january(2026), end), 'previous_30d':(cutoff-30*model.DAY, cutoff),
            'latest_30d':(end-30*model.DAY, end), 'latest_90d':(end-90*model.DAY, end),
            'continuous':(january(2020), end)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--recent', type=Path, default=RECENT)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--regime', choices=['scaled', 'aligned', 'unfiltered'], default='scaled')
    parser.add_argument('--days', type=int, choices=[3,7,14,28], required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bars, funding = load_history(args.archive, args.recent)
    end = bars[-1][0]+model.FIVE
    if args.development:
        cutoff = millis('2024-01-01T00:00:00Z')
        bars = [r for r in bars if r[0] < cutoff]
    decisions = model.schedule(bars, args.days, args.regime)
    results = {}
    for name, (start, stop) in periods(args.development, end).items():
        results[name] = {'start_ms':start, 'end_exclusive_ms':stop}
        for cost in (1, 2):
            run = model.replay(bars, funding, decisions, start, stop, cost)
            results[name][f'cost{cost}'] = run
            print(name, cost, *(round(run[k], 3) for k in ('return_pct','drawdown_pct','count','wins','long_net','short_net')))
    report = {'places_orders':False, 'days':args.days, 'regime':args.regime, 'initial_usdt':1000,
              'hashes':{p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (args.archive, args.recent, Path(model.__file__), Path(__file__))},
              'funding':'Settlement bar open proxies missing historical marks',
              'results':results}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
