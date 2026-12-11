"""Paper-only order-book replay for early upside and downside impulses."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from download_stock_swing_snapshot import millis
import research_stock_surge_entries as study
import research_stock_surge_minutes as minute
import research_surge_book_audit as audit
import research_surge_capacity as book

M = minute.MINUTE
ARMS = ('mirrored_reversal', 'compressed_range_break', 'fast_velocity_break')
WINDOWS = {'older_october': ('2026-10-15T00:00:00+08:00', '2026-10-24T00:00:00+08:00'),
           **book.W}


def prices(bar, side):
    opening, high, low, close, volume = bar
    if side == 1:
        return bar
    return -opening, -low, -high, -close, volume


def candidate(at, side, level, cap, extreme, atr):
    if cap < level:
        return None
    return {'at': at, 'direction': side, 'atr': atr, 'low': side*extreme,
            'level': min(side*level, side*cap), 'max_quote': max(side*level, side*cap)}


def detect(bars, at, atr, side):
    recent = prices(bars.preceding(at, 5), side)
    previous = prices(bars.preceding(at-M, 5), side)
    change = recent[3] - previous[3]
    base = min(side*bars.values[t][3] for t in range(at-65*M, at-10*M, M))
    pivot = base + max(.01*abs(base), .5*atr)
    result = {}
    if recent[4] > 0 and change >= .25*atr*math.sqrt(.2) and previous[3] < pivot <= recent[3]:
        volumes = [bars.preceding(t, 5)[4] for t in range(at-115*M, at, 5*M)]
        active = [v for v in volumes if v > 0]
        if len(active) >= 6 and recent[4] >= 1.5*median(active):
            extreme = min(prices(bars.preceding(at-i*M, 5), side)[2] for i in range(3))
            result['mirrored_reversal'] = candidate(
                at, side, pivot, min(base+.025*abs(base), recent[3]+.35*atr), extreme, atr)

    last = prices(bars.preceding(at, 3), side)
    before = prices(bars.preceding(at-3*M, 1), side)
    if last[4] <= 0 or last[3]-before[3] < .3*atr:
        return {key: value for key,value in result.items() if value}
    prior = [prices(bars.values[t], side) for t in range(at-33*M, at-3*M, M)
             if bars.values[t][4] > 0]
    if len(prior) < 6:
        return {key: value for key,value in result.items() if value}
    volumes = [bars.preceding(t, 3)[4] for t in range(at-93*M, at-3*M, 3*M)]
    active = [v for v in volumes if v > 0]
    if len(active) < 8 or last[4] < 1.4*median(active):
        return {key: value for key,value in result.items() if value}
    high, low = max(row[1] for row in prior), min(row[2] for row in prior)
    max_chase = min(base+.025*abs(base), last[3]+.3*atr)
    if high-low <= 1.5*atr and before[3] <= high < last[3]:
        result['compressed_range_break'] = candidate(
            at, side, high, min(high+.5*atr, max_chase), last[2], atr)
    small = [prices(bars.values[t], side) for t in range(at-18*M, at-3*M, M)
             if bars.values[t][4] > 0]
    if len(small) >= 4:
        local_high = max(row[1] for row in small)
        if before[3] <= local_high < last[3] and last[3]-before[3] >= .5*atr:
            result['fast_velocity_break'] = candidate(
                at, side, local_high, min(local_high+.65*atr, max_chase), last[2], atr)
    return {key: value for key,value in result.items() if value}


def generate(market, bars, left, right):
    arms = {name: {} for name in ARMS}
    valid_buckets = {}
    for at in range(left, right, M):
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        if not ctx or not ctx['active'] or not market.entry_allowed_at(at):
            continue
        bucket = at//study.FIVE*study.FIVE
        if bucket not in valid_buckets:
            valid_buckets[bucket] = market.continuous_five(bucket, 26) is not None
        if not valid_buckets[bucket]:
            continue
        for side in (1, -1):
            for key, intent in detect(bars, at, ctx['atr'], side).items():
                arms[key][at] = intent
    return arms


def label(market, left, right, side, *, fraction=.05):
    moves = []
    wait_until = 0
    for at in range(left+25*study.FIVE, right+1, study.FIVE):
        if at <= wait_until:
            continue
        rows = market.continuous_five(at, 25)
        if not rows:
            continue
        values = [side*row[3] for row in rows]
        idx = min(range(24), key=values.__getitem__)
        base = values[idx]
        threshold = base + fraction*abs(base)
        if values[-1] < threshold or any(v >= threshold for v in values[idx+1:-1]):
            continue
        moves.append({'origin_ms': at-(24-idx)*study.FIVE, 'cross_ms': at,
                      'base': side*base, 'cross': side*values[-1], 'direction': side})
        wait_until = at+3*study.HOUR
    return moves


def extract(minute_path, context_path, output):
    if output.exists():
        raise FileExistsError(output)
    source = audit.load(context_path, True)['symbols']
    bars = audit.load(minute_path, True)['symbols']
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, 'xt', encoding='utf-8', compresslevel=3) as handle:
        for name, account in audit.ACCOUNTS.items():
            market = study.Market(name, source[name])
            minute_bars = minute.MinuteBars(bars[name])
            for window, dates in WINDOWS.items():
                left,right = map(millis, dates)
                signals = generate(market, minute_bars, left, right)
                slices = book.ranges_around((t for arm in signals.values() for t in arm),
                                           min(right+study.MAX_HOLD+30*M, book.CAPTURE_END))
                path = audit.MAIN/account/'observations.jsonl'
                obs = [(at, book.compact(row)) for a,b in slices for at,row in audit.observations(path,a,b)]
                events = label(market,left,right,1) + label(market,left,right,-1)
                handle.write(json.dumps({'symbol': name, 'window': window, 'left': left, 'right': right,
                                         'signals': signals, 'surges': events, 'observed': obs},
                                        separators=(',', ':'))+'\n')
                print(name,window,len(obs),{k:len(v) for k,v in signals.items()},flush=True)


def directional_coverage(moves, entries, *, signals=False):
    matched = []
    for move in moves:
        side = move['direction']
        limit = move['base']*(1+side*.025)
        setup = []
        for item in entries:
            if item['direction'] != side or not move['origin_ms'] <= item['at'] < move['cross_ms']:
                continue
            quote = (item['level'] if side == 1 else item['max_quote']) if signals else item['entry']
            if side*(quote-limit) <= 0:
                setup.append(item)
        if setup:
            first = min(setup, key=lambda item:item['at'])
            matched.append({'origin_ms': move['origin_ms'], 'cross_ms': move['cross_ms'],
                            'at': first['at'], 'direction': side,
                            'lead_min': (move['cross_ms']-first['at'])/60_000,
                            'entry': first.get('entry'), 'net': first.get('net')})
    return matched


def aggregate(rows, arm, case, side):
    scores = [row['scores'][arm][case] for row in rows]
    trades = [trade for score in scores for trade in score['trades'] if trade['direction']==side]
    selected = [hit for score in scores for hit in score['signed_coverage'] if hit['direction']==side]
    signal_hits = [hit for row in rows for hit in row['signal_coverage'][arm] if hit['direction']==side]
    return {
        'events': sum(sum(m['direction']==side for m in row['surges']) for row in rows),
        'early_signals': len(signal_hits), 'early_entries': len(selected),
        'early_profitable': sum(hit['net'] is not None and hit['net'] > 0 for hit in selected),
        'median_lead_min': round(median(hit['lead_min'] for hit in selected), 2) if selected else None,
        'closed': len(trades), 'net_usdt': round(sum(t['net'] for t in trades), 4),
        'net_without_best': round(sum(t['net'] for t in trades)-max((t['net'] for t in trades),default=0),4),
        'unclosed': sum(r['unclosed'] is not None and r['unclosed']['direction']==side for r in scores),
        'max_account_drawdown_pct': round(max(r['max_drawdown_pct'] for r in scores),4),
    }


def summarize(rows):
    return {arm: {case: {('up' if side==1 else 'down'): aggregate(rows,arm,case,side)
                         for side in (1,-1)} for case in book.CASES} for arm in ARMS}


def review(archive, context, output):
    source = audit.load(context,True)['symbols']
    markets = {name: study.Market(name, data) for name,data in source.items()}
    details = {name: {} for name in markets}
    with gzip.open(archive,'rt',encoding='utf-8') as stream:
        for line in stream:
            captured = json.loads(line)
            name, window = captured['symbol'], captured['window']
            scores = {}
            sig_coverage = {}
            for arm in ARMS:
                scores[arm] = {}
                sig_coverage[arm] = directional_coverage(captured['surges'],
                                                         list(captured['signals'][arm].values()), signals=True)
                for case, (cost, delay) in book.CASES.items():
                    score = book.simulate(markets[name],captured,arm,'fixed100',cost,delay)
                    entries = [{**t,'at':t['entry_ms']} for t in score['trades']]
                    if score['unclosed']:
                        entries.append({**score['unclosed'],'at':score['unclosed']['opened']})
                    score['signed_coverage'] = directional_coverage(captured['surges'],entries)
                    del score['coverage']
                    scores[arm][case] = score
            details[name][window] = {'surges':captured['surges'], 'scores':scores,
                                     'signals': {a:len(v) for a,v in captured['signals'].items()},
                                     'signal_coverage':sig_coverage, 'rows':len(captured['observed'])}
            print('scored',name,window,flush=True)
    hist = ('older_october','october','november_a','november_b')
    groups = {'historical': hist, **{w:(w,) for w in WINDOWS}}
    with archive.open('rb') as handle:
        digest = hashlib.file_digest(handle,'sha256').hexdigest()
    result = {'mode':'offline_two_direction_book_replay','places_orders':False,
              'archive_sha256':digest,'windows':WINDOWS,
              'summary':{k:summarize([data[w] for data in details.values() for w in ws])
                         for k,ws in groups.items()},
              'by_symbol':{name:{k:summarize([data[w] for w in ws]) for k,ws in groups.items()}
                           for name,data in details.items()}}
    with output.open('x',encoding='utf-8') as handle:
        json.dump({**result,'details':details},handle,indent=2,allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x',encoding='utf-8') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('--minutes',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.minutes and not args.output:
        parser.error('Use --minutes to extract or --output to score')
    if args.minutes:
        extract(args.minutes,args.context,args.archive)
    if args.output:
        review(args.archive,args.context,args.output)
