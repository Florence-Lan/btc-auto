"""Compare 1m, 3m and 5m entry clocks in a common, isolated 1m price replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import requests

from download_stock_swing_snapshot import VENUES, get, millis
import research_stock_surge_entries as study

MINUTE = 60_000
WINDOWS = {
    'october': ('2026-10-15T00:00:00+08:00', '2026-11-01T00:00:00+08:00'),
    'november': ('2026-11-09T00:00:00+08:00', '2026-11-23T18:00:00+08:00'),
    'nov23_case': ('2026-11-23T18:00:00+08:00', '2026-11-24T12:00:00+08:00'),
    'nov24_26': ('2026-11-24T12:00:00+08:00', '2026-11-26T22:00:00+08:00'),
}
CADENCES = (1, 3, 5)
CASES = {'normal': (1, 0), 'double': (2, 0), 'double_lag1': (2, 1), 'double_lag5': (2, 5)}


def download(path, *, ranges=None):
    if path.exists():
        raise FileExistsError(path)
    base, prefix = VENUES['aster']
    if ranges is None:
        left = millis(WINDOWS['october'][0]) - 3*study.HOUR
        october_end = millis(WINDOWS['october'][1])
        november_start = millis(WINDOWS['november'][0]) - 3*study.HOUR
        end = millis(WINDOWS['nov24_26'][1])
        ranges = [(left, october_end), (november_start, end)]
    with requests.Session() as session:
        checked = get(session, base, prefix, '/time')['serverTime']
    if max(stop for _, stop in ranges) > int(checked):
        raise ValueError('Snapshot cutoff is not yet available')

    def read_symbol(symbol):
        minutes = {}
        with requests.Session() as session:
            for start, stop in ranges:
                for cursor in range(start, stop, 1500*MINUTE):
                    page_end = min(cursor+1500*MINUTE, stop)
                    params = {'symbol': symbol, 'interval': '1m', 'startTime': cursor,
                              'endTime': page_end-1, 'limit': 1500}
                    for attempt in range(3):
                        try:
                            page = get(session, base, prefix, '/klines', params)
                            if not isinstance(page, list):
                                raise ValueError('Unexpected 1m candle payload')
                            break
                        except (requests.RequestException, ValueError):
                            if attempt == 2:
                                raise
                            time.sleep(attempt+1)
                    for row in page:
                        opened = int(row[0])
                        if cursor <= opened < page_end and int(row[6]) == opened+MINUTE-1:
                            minutes[opened] = row
        expected = {t for a,b in ranges for t in range(a,b,MINUTE)}
        if expected != minutes.keys():
            raise ValueError(f'{symbol}: {len(expected-minutes.keys())} one-minute candles missing')
        print(f'{symbol}: retained {len(minutes)} completed one-minute candles', flush=True)
        return [minutes[t] for t in sorted(minutes)]

    with ThreadPoolExecutor(max_workers=3) as pool:
        candles = dict(zip(study.SYMBOLS, pool.map(read_symbol, study.SYMBOLS)))
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = {'source': base+prefix+'/klines', 'interval': '1m',
               'source_server_time': checked, 'symbols': candles}
    with path.open('xb') as output:
        output.write(gzip.compress(json.dumps(archive, separators=(',', ':')).encode(), mtime=0))


class MinuteBars:
    def __init__(self, rows):
        self.raw = {int(row[0]): row for row in rows}
        self.values = {int(row[0]): tuple(map(float, row[1:6])) for row in rows}
        self.aggregated = {}

    def preceding(self, end, length):
        if length == 1:
            return self.values[end-MINUTE]
        key = (end, length)
        if key not in self.aggregated:
            rows = [self.values[t] for t in range(end-length*MINUTE, end, MINUTE)]
            # Ignore the carry-forward price in an inactive minute when forming a
            # bar with real trades elsewhere in the same interval.
            active = [bar for bar in rows if bar[4] > 0] or rows
            self.aggregated[key] = (active[0][0], max(b[1] for b in active),
                                    min(b[2] for b in active), active[-1][3], sum(b[4] for b in active))
        return self.aggregated[key]

    def quote(self, at):
        row = self.values.get(at)
        return row[0] if row and row[4] > 0 else None

    def volume(self, at):
        # Use the same last aligned, completed 5m bucket for all entry clocks.
        return self.preceding(at//study.FIVE*study.FIVE, 5)[4]


def rebound_intent(bars, at, length, stride, atr):
    last = bars.preceding(at, length)
    previous = bars.preceding(at-stride*MINUTE, length)
    if last[4] <= 0 or last[3]-previous[3] < .25*atr*math.sqrt(stride/5):
        return None
    base = min(bars.values[t][3] for t in range(at-65*MINUTE, at-10*MINUTE, MINUTE))
    pivot = base + max(.01*base, .5*atr)
    if not previous[3] < pivot <= last[3]:
        return None
    # Same 2h volume lookback for every interval and explicit inactivity filter.
    lookback = [bars.preceding(t, length)[4]
                for t in range(at-120*MINUTE+length*MINUTE, at, length*MINUTE)]
    active = [value for value in lookback if value > 0]
    if len(active) < max(6, math.ceil(len(lookback)*.2)) or last[4] < 1.5*statistics.median(active):
        return None
    cap = min(base*1.025, last[3]+.35*atr)
    return {'at': at, 'atr': atr, 'level': pivot, 'max_quote': cap,
            'low': min(bars.preceding(at-i*stride*MINUTE, length)[2] for i in range(3))}


def qualified_quote(intent, bars, at):
    price = bars.quote(at)
    return price is not None and intent['level'] <= price <= intent['max_quote']


def generate(market, bars, left, right, length, stride):
    direct, reclaims = {}, {}
    pending = []
    safe_buckets = {}
    for at in range(left, right, stride*MINUTE):
        if at-130*MINUTE not in bars.values:
            continue
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        bucket = at//study.FIVE*study.FIVE
        if bucket not in safe_buckets:
            safe_buckets[bucket] = market.continuous_five(bucket, 26) is not None
        safe = market.entry_allowed_at(at) and safe_buckets[bucket]
        if not ctx or not ctx['active'] or not safe:
            pending.clear()
            continue
        atr = ctx['atr']
        recent = bars.preceding(at, length)
        previous = bars.preceding(at-stride*MINUTE, length)
        remaining = []
        for seed, touched, low in pending:
            if at-seed['at'] > 30*MINUTE:
                continue
            if at-length*MINUTE < seed['at']:
                remaining.append((seed, touched, low))
                continue
            if recent[3] < seed['level']-.15*seed['atr']:
                continue
            low = min(low, recent[2])
            if touched and recent[4] > 0 and recent[3] > max(previous[1], recent[0]):
                intent = {**seed, 'at': at, 'origin_ms': seed['at'], 'low': low,
                          'max_quote': min(seed['level']+.6*seed['atr'], recent[3]+.25*seed['atr'])}
                if qualified_quote(intent, bars, at):
                    reclaims.setdefault(at, intent)
                    continue
            touched = touched or recent[2] <= seed['level']+.1*seed['atr']
            remaining.append((seed, touched, low))
        pending = remaining
        seed = rebound_intent(bars, at, length, stride, atr)
        if seed:
            if qualified_quote(seed, bars, at):
                direct[at] = seed
            pending.append((seed, False, seed['low']))
    return direct, reclaims


def lag_entries(intents, bars, delay, end):
    if not delay:
        return intents
    result = {}
    for signal_at, intent in intents.items():
        at = signal_at + delay*MINUTE
        if at >= end or not qualified_quote(intent, bars, at):
            continue
        if any(bars.values[t][3] < intent['level'] for t in range(signal_at, at, MINUTE)):
            continue
        result[at] = {**intent, 'at': at, 'signal_ms': signal_at}
    return result


def old_control(market, bars, left, right):
    result = {}
    for at in range(left, right, study.FIVE):
        quote = bars.quote(at)
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        if quote is None or not ctx or not ctx['active'] or not market.entry_allowed_at(at):
            continue
        prefix = market.continuous_five(at, 51)
        if prefix is None:
            continue
        intent = study.rebound_intent(prefix, at=at, opening=quote, atr=ctx['atr'])
        if intent:
            base = min(row[3] for row in prefix[-13:-2])
            intent['max_quote'] = min(base*1.025, prefix[-1][3]+.35*ctx['atr'])
            result[at] = intent
    return result


def summarize(records, windows):
    scores = {}
    for arm in next(iter(records.values()))[windows[0]]['arms']:
        cases = {}
        group = [result[w]['arms'][arm] for result in records.values() for w in windows]
        for case in CASES:
            block = [item['cases'][case] for item in group]
            net = [deal['net'] for item in block for deal in item['deals']]
            lead = [match['lead_min'] for item in block for match in item['coverage']['matches']]
            cases[case] = {'trades': len(net), 'net': round(sum(net), 4),
                           'net_except_best': round(sum(net)-max(net, default=0), 4),
                           'early': len(lead), 'median_lead_minutes': statistics.median(lead) if lead else None,
                           'max_drawdown_pct': max(item['max_drawdown_pct'] for item in block)}
        scores[arm] = {'raw_early': sum(item['price_signal_coverage']['early'] for item in group), 'cases': cases}
    return {'windows': windows, 'events': sum(len(row[w]['surges']) for row in records.values() for w in windows),
            'arms': scores}


def review(minute_path, context_path, output):
    minute_bytes, context_bytes = minute_path.read_bytes(), context_path.read_bytes()
    raw = json.loads(gzip.decompress(minute_bytes))
    context = json.loads(gzip.decompress(context_bytes))
    details = {}
    for name, source in context['symbols'].items():
        market = study.Market(name, source)
        bars = MinuteBars(raw['symbols'][name])
        replay = copy(market)
        replay.five = bars.raw
        details[name] = {}
        for window, dates in WINDOWS.items():
            left, right = map(millis, dates)
            moves = study.label_surges(market, left, right)
            arms = {'original_5m': old_control(market, bars, left, right)}
            for length, stride in [(n, n) for n in CADENCES] + [(5, 1)]:
                direct, retest = generate(market, bars, left, right, length, stride)
                tag = f'{length}m' if length == stride else 'rolling5m_step1m'
                arms[tag+'_direct'], arms[tag+'_retest'] = direct, retest
            result = {}
            for arm, intents in arms.items():
                quoted = [(at, bars.quote(at)) for at in intents]
                group = {'price_signal_coverage': study.coverage(moves, quoted), 'cases': {}}
                for case, (cost, delay) in CASES.items():
                    disposition = lag_entries(intents, bars, delay, right)
                    score = study.simulate(replay, disposition, left, right, cost, 'main_budget',
                                           bar_step=MINUTE, liquidity_at=bars.volume)
                    score['coverage'] = study.coverage(
                        moves, [(deal['entry_ms'], deal['entry']) for deal in score['deals']])
                    group['cases'][case] = score
                result[arm] = group
            details[name][window] = {'surges': moves, 'arms': result}
        nonempty = sum(row[4] > 0 for row in bars.values.values())
        print(f'{name}: {nonempty}/{len(bars.values)} minute bars with trades', flush=True)
    groups = (('october',), ('november',), ('october','november'), ('nov23_case',), ('nov24_26',))
    meta = {'minute_sha256': hashlib.sha256(minute_bytes).hexdigest(),
            'hour_context_sha256': hashlib.sha256(context_bytes).hexdigest(),
            'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'windows': WINDOWS, 'summary': {'_'.join(w): summarize(details, w) for w in groups}}
    with output.open('x', encoding='utf-8') as handle:
        json.dump({**meta, 'details': details}, handle, indent=2, allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--context', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.download and not (args.context and args.output):
        parser.error('Use --download or both --context and --output')
    if args.download:
        download(args.minutes)
    if args.context and args.output:
        review(args.minutes, args.context, args.output)


if __name__ == '__main__':
    main()
