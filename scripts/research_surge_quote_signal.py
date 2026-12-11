"""Compare observed order-book signals with candle-led entries in offline replay."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import research_surge_exit_followup as base
import research_surge_exits as exits
import research_surge_funding_entry as funding
import research_surge_latency as common

M = common.minute.MINUTE
CASES = base.CASES
ARMS = ('control', 'quote_acceleration', 'quote_with_imbalance', 'hybrid_with_imbalance')
SHORT_ARMS = ('control', 'hybrid_quote_shorts', 'hybrid_imbalance_shorts')
LOOKBACK = 90_000
MAX_SPAN = 130_000
MAX_GAP = 65_000
QUOTE_EXPIRY = 120_000


@dataclass(frozen=True)
class Quote:
    at: int
    book_time: int
    book_id: int | str
    mid: float
    mark: float
    spread: float
    bid_share: float


def read_quote(at, row):
    book, mark, errors = row.get('book'), row.get('mark'), row.get('errors') or {}
    if not book or not mark or errors.get('book') or errors.get('mark'):
        return None
    try:
        book_time = int(book.get('T') or book['E'])
        if not at-15_000 <= book_time <= at+5_000 or not at-15_000 <= int(mark['time']) <= at+5_000:
            return None
        bid, ask = float(book['bids'][0][0]), float(book['asks'][0][0])
        ref = float(mark['markPrice'])
        if not 0 < bid <= ask or not all(math.isfinite(x) and x > 0 for x in (bid, ask, ref)):
            return None
        bid_size, ask_size = (sum(float(qty) for raw,qty in book[side] if abs(float(raw)/best-1) <= .0015)
                              for side,best in (('bids',bid), ('asks',ask)))
        size = bid_size+ask_size
        if size <= 0 or not all(math.isfinite(qty) and qty >= 0 for qty in (bid_size,ask_size)):
            return None
        return Quote(at,book_time,book.get('lastUpdateId') or book_time,(bid+ask)/2,ref,
                     2*(ask-bid)/(bid+ask),bid_size/size)
    except (KeyError,IndexError,TypeError,ValueError,OverflowError,ZeroDivisionError):
        return None


def detect(history, atr, max_spread):
    now = history[-1]
    start = next((q for q in reversed(history) if q.at <= now.at-LOOKBACK), None)
    if start is None or now.at-start.at > MAX_SPAN or now.spread > max_spread:
        return None, False
    path = [q for q in history if q.at >= start.at]
    if len(path) < 3 or any(b.at-a.at > MAX_GAP for a,b in zip(path,path[1:])):
        return None, False
    side = 1 if now.mid > start.mid else -1
    threshold = max(.0045*start.mid,.35*atr)
    if (side*(now.mid-start.mid) < threshold or side*(now.mark-start.mark) < .65*threshold
            or side*(now.mid-path[-2].mid) <= 0 or side*(path[-2].mid-path[-3].mid) <= 0):
        return None, False
    level = side*start.mid+threshold
    cap = min(side*now.mid+.20*atr, level+.40*atr)
    extreme = min(side*q.mid for q in path)
    intent = common.dual.candidate(now.at,side,level,cap,extreme,atr)
    if intent is None:
        return None, False
    shares = [q.bid_share if side == 1 else 1-q.bid_share for q in path[-3:]]
    confirmed = shares[-1] >= .58 and median(shares) >= .58
    return {**intent,'signal_close':now.mid,'trigger_book_id':now.book_id,
            'trigger_book_time':now.book_time,'source':'quote'}, confirmed


def quote_alerts(market, capture):
    result = {'quote_acceleration':{}, 'quote_with_imbalance':{}}
    last_signal = {name:{1:0,-1:0} for name in result}
    history = deque()
    buckets = {}
    for at,row in capture['observed']:
        if at >= capture['right']:
            break
        while history and history[0].at < at-MAX_SPAN:
            history.popleft()
        q = read_quote(at,row)
        if q is None or (history and (q.book_time <= history[-1].book_time or q.book_id == history[-1].book_id)):
            continue
        history.append(q)
        if len(history) < 3 or history[0].at > at-LOOKBACK or not market.entry_allowed_at(at):
            continue
        context = market.hourly_context(at//common.study.HOUR*common.study.HOUR)
        if not context or not context['active']:
            continue
        bucket = at//common.study.FIVE*common.study.FIVE
        if bucket not in buckets:
            buckets[bucket] = market.continuous_five(bucket,26) is not None
        if not buckets[bucket]:
            continue
        intent,confirmed = detect(history,context['atr'],market.rule.get('max_entry_spread_fraction',.001))
        if intent is None:
            continue
        side = intent['direction']
        for name in result:
            if (name == 'quote_acceleration' or confirmed) and at-last_signal[name][side] >= 5*M:
                result[name][at] = intent
                last_signal[name][side] = at
    return result


def candle_alerts(bars, capture):
    return {at:{**v,'signal_close':bars.values[at-M][3],'source':'minute'}
            for at,v in capture['signals']['volume_breakout_20m'].items()}


def replay(market, bars, capture, *, quote_funding=False, compare_shorts=False):
    minute = candle_alerts(bars, capture)
    signals = {'control':minute, **quote_alerts(market,capture)}
    signals['hybrid_with_imbalance'] = {**signals['quote_with_imbalance'],**minute}
    if compare_shorts:
        scoped = {'control':minute}
        for label, arm in zip(SHORT_ARMS[1:],('quote_acceleration','quote_with_imbalance')):
            quote_shorts = {at:v for at,v in signals[arm].items() if v['direction']==-1}
            scoped[label] = {**quote_shorts,**minute}
        signals = scoped
    return score_signals(market, capture, signals, quote_funding=quote_funding)


def score_signals(market, capture, signals, *, quote_funding=False, probe_priority_by_arm=None):
    timestamps = [at for at,_ in capture['observed']]
    moves = capture['surges']
    result = {'surges':moves,'scores':{},'signal_coverage':{},'signal_totals':{}}
    for arm,intents in signals.items():
        if quote_funding:
            intents = {at:{**v,'funding_reserve':True} if v['source']=='quote' and v['direction']==1 else v
                       for at,v in intents.items()}
        invalid = common.execution.invalidation_times(intents,capture['observed'],timestamps)
        deadlines = {at:min(at+QUOTE_EXPIRY,invalid.get(at,at+QUOTE_EXPIRY))
                     for at,v in intents.items() if v['source']=='quote'}
        short_expiry = {**common.expiry(intents,invalid,5*M),**deadlines}
        overrides = {-1:('capacity_fallback',5*M,short_expiry)}
        prepared = {**capture,'signals':{arm:intents}}
        confirmed = [v for v in intents.values() if not v.get('watch')]
        quoted_alerts = [{**v,'entry':v['signal_close']} for v in confirmed]
        result['signal_coverage'][arm] = common.dual.directional_coverage(moves,quoted_alerts)
        result['signal_totals'][arm] = dict(Counter(v['direction'] for v in confirmed))
        if len(confirmed) < len(intents):
            result.setdefault('watches', {})[arm] = len(intents) - len(confirmed)
        result['scores'][arm] = {}
        for case,(cost,entry_lag,exit_lag) in CASES.items():
            score = common.book.simulate(market,prepared,arm,'fixed100',cost,entry_lag,
                                         entry_by_side=overrides,signal_deadlines=deadlines,
                                         exit_policy=exits.policy('weak_after_30m'),
                                         discretionary_exit_delay_ms=exit_lag,
                                         probe_priority=(probe_priority_by_arm or {}).get(arm))
            for trade in score['trades']:
                trade['source'] = intents[trade['signal_ms']]['source']
            fills = [{**t,'at':t['entry_ms']} for t in score['trades']]
            if score['unclosed']:
                score['unclosed']['source'] = intents[score['unclosed']['signal']]['source']
                fills.append({**score['unclosed'],'at':score['unclosed']['opened']})
            score['signed_coverage'] = common.dual.directional_coverage(moves,fills)
            result['scores'][arm][case] = score
    return result


def summarize(rows, arms):
    result = {}
    for arm in arms:
        coverage = {}
        for name,side in (('up',1),('down',-1)):
            moves,new_moves,advance = 0,0,[]
            for row in rows:
                control = {v['cross_ms']:v for v in row['signal_coverage']['control'] if v['direction']==side}
                alerts = {v['cross_ms']:v for v in row['signal_coverage'][arm] if v['direction']==side}
                moves += len(alerts)
                new_moves += len(alerts.keys()-control.keys())
                advance.extend((control[at]['at']-v['at'])/M for at,v in alerts.items() if at in control)
            coverage[name] = {'covered_events':moves,'additional_events':new_moves,
                              'median_lead_vs_minute_min':median(advance) if advance else None,
                              'alerts':sum(row['signal_totals'][arm].get(side,0) for row in rows)}
        result[arm] = {'alerts':coverage,'cases':{}}
        for case in CASES:
            outcomes = [row['scores'][arm][case] for row in rows]
            trades = [t for score in outcomes for t in score['trades']]
            quote = [t for t in trades if t['source']=='quote']
            net = sum(t['net'] for t in trades)
            result[arm]['cases'][case] = {
                **{name:common.dual.aggregate(rows,arm,case,side) for name,side in (('up',1),('down',-1))},
                'net_usdt':round(net,4),'net_without_best':round(net-max((t['net'] for t in trades),default=0),4),
                'quote_trades':len(quote),'quote_net_usdt':round(sum(t['net'] for t in quote),4),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',nargs='+',choices=common.WINDOWS,default=tuple(common.WINDOWS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--quote-funding',action='store_true')
    mode.add_argument('--compare-shorts',action='store_true')
    args = parser.parse_args()
    meta = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or meta.exists():
        raise FileExistsError(args.output)
    source = common.audit.load(args.context,True)['symbols']
    bars = common.audit.load(args.minutes,True)['symbols']
    windows = {name:common.WINDOWS[name] for name in args.windows}
    details = {}
    for symbol,account in common.audit.ACCOUNTS.items():
        market = common.study.Market(symbol,source[symbol])
        minutes = common.minute.MinuteBars(bars[symbol])
        path = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label,dates in windows.items():
            cap = funding.capture_window(market,minutes,path,*map(common.millis,dates))
            details[symbol][label] = replay(market,minutes,cap,quote_funding=args.quote_funding,
                                            compare_shorts=args.compare_shorts)
            print(symbol,label,len(cap['observed']),'snapshots',flush=True)
            del cap
    summary = {'places_orders':False,'windows':windows,'cases':CASES,'quote_funding_for_longs':args.quote_funding,
               'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.minutes,args.context)},
               'summary':{name:summarize([d[name] for d in details.values()],SHORT_ARMS if args.compare_shorts else ARMS)
                          for name in windows}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((args.output,{**summary,'details':details}),(meta,summary)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
