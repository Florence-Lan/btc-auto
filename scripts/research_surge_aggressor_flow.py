"""Check executed taker flow as an entry trigger and as a quote-short filter."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import research_surge_funding_entry as funding
import research_surge_latency as common
import research_surge_quote_signal as quotes

M = common.minute.MINUTE
ARMS = ('control','book_shorts','book_and_flow_shorts','book_shorts_flow_longs','flow_shorts_and_longs')
RESILIENCE_ARMS = ('control','book_shorts','book_shorts_flow_without_volume','book_shorts_opposing_flow')


@dataclass(frozen=True)
class Flow:
    total: float
    buys: float
    trades: int
    active_minutes: int

    def share(self, side):
        return (self.buys if side == 1 else self.total-self.buys)/self.total if self.total else 0.


def parse_prints(row, opened):
    try:
        total, buys, count = float(row[5]), float(row[9]), int(row[8])
        if (int(row[0]) != opened or int(row[6]) != opened+M-1 or count < 0
                or not math.isfinite(total) or not math.isfinite(buys) or not 0 <= buys <= total
                or (total > 0) != (count > 0)):
            return None
        return total, buys, count
    except (TypeError, KeyError, IndexError, ValueError, OverflowError):
        return None


class ClosedFlow:
    def __init__(self, bars):
        self.prints = {opened:parse_prints(row,opened) for opened,row in bars.raw.items()}
        self.cache = {}

    def preceding(self, at):
        end = at//M*M
        if end not in self.cache:
            points = [self.prints.get(end-i*M) for i in (3,2,1)]
            self.cache[end] = (None if any(point is None for point in points) else
                               Flow(sum(p[0] for p in points),sum(p[1] for p in points),
                                    sum(p[2] for p in points),sum(p[0] > 0 for p in points)))
        return self.cache[end]


def confirmed(flow, side, *, min_trades=4):
    return (flow is not None and flow.active_minutes >= 2 and flow.trades >= min_trades
            and flow.share(side) >= .65)


def flow_longs(market, bars, flow, left, right, *, aggressor_side=1, volume_multiple=1.5):
    signals = {}
    last_signal = 0
    buckets = {}
    for at in range(left,right,M):
        now = flow.preceding(at)
        if (at-last_signal < 5*M or not confirmed(now,aggressor_side,min_trades=6)
                or not market.entry_allowed_at(at) or at-4*M not in bars.values):
            continue
        context = market.hourly_context(at//common.study.HOUR*common.study.HOUR)
        if not context or not context['active']:
            continue
        bucket = at//common.study.FIVE*common.study.FIVE
        if bucket not in buckets:
            buckets[bucket] = market.continuous_five(bucket,26) is not None
        if not buckets[bucket]:
            continue
        atr = context['atr']
        recent = [bars.values[at-i*M] for i in (3,2,1)]
        last = recent[-1]
        base = bars.values[at-4*M][3]
        level = base+max(.004*base,.26*atr)
        if last[4] <= 0 or last[3] < level or last[3] <= recent[-2][3]:
            continue
        if volume_multiple is not None:
            reference = [p.total for i in range(3,61,3)
                         if (p:=flow.preceding(at-i*M)) and p.active_minutes >= 2]
            if len(reference) < 6 or now.total < volume_multiple*median(reference):
                continue
        cap = min(last[3]+.20*atr,level+.45*atr)
        signal = common.dual.candidate(at,1,level,cap,min(v[2] for v in recent if v[4] > 0),atr)
        if signal:
            signals[at] = {**signal,'signal_close':last[3],'source':'flow','funding_reserve':True}
            last_signal = at
    return signals


def replay(market, bars, capture, *, price_resilience=False):
    candle = quotes.candle_alerts(bars,capture)
    flow = ClosedFlow(bars)
    book_shorts = {at:v for at,v in quotes.quote_alerts(market,capture)['quote_with_imbalance'].items()
                   if v['direction']==-1}
    signals = {'control':candle, 'book_shorts':{**book_shorts,**candle}}
    limits = capture['left'],capture['right']
    if price_resilience:
        for arm,side in zip(RESILIENCE_ARMS[2:],(1,-1)):
            longs = flow_longs(market,bars,flow,*limits,aggressor_side=side,volume_multiple=None)
            signals[arm] = {**book_shorts,**longs,**candle}
    else:
        confirmed_shorts = {at:v for at,v in book_shorts.items() if confirmed(flow.preceding(at),-1)}
        longs = flow_longs(market,bars,flow,*limits)
        signals.update(book_and_flow_shorts={**confirmed_shorts,**candle},
                       book_shorts_flow_longs={**book_shorts,**longs,**candle},
                       flow_shorts_and_longs={**confirmed_shorts,**longs,**candle})
    return quotes.score_signals(market,capture,signals)


def summarize(rows, arms):
    summary = quotes.summarize(rows,arms)
    for name,arm in summary.items():
        for case,result in arm['cases'].items():
            trades = [t for r in rows for t in r['scores'][name][case]['trades'] if t['source']=='flow']
            result['flow_trades'] = len(trades)
            result['flow_net_usdt'] = round(sum(t['net'] for t in trades),4)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',nargs='+',choices=common.WINDOWS,default=tuple(common.WINDOWS))
    parser.add_argument('--price-resilience',action='store_true')
    args = parser.parse_args()
    meta = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or meta.exists():
        raise FileExistsError(args.output)
    sources = common.audit.load(args.context,True)['symbols']
    candles = common.audit.load(args.minutes,True)['symbols']
    windows = {name:common.WINDOWS[name] for name in args.windows}
    arms = RESILIENCE_ARMS if args.price_resilience else ARMS
    details = {}
    for symbol,account in common.audit.ACCOUNTS.items():
        market = common.study.Market(symbol,sources[symbol])
        bars = common.minute.MinuteBars(candles[symbol])
        path = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label,dates in windows.items():
            cap = funding.capture_window(market,bars,path,*map(common.millis,dates))
            details[symbol][label] = replay(market,bars,cap,price_resilience=args.price_resilience)
            print(symbol,label,len(cap['observed']),'snapshots',flush=True)
            del cap
    report = {'places_orders':False,'windows':windows,'cases':quotes.CASES,'variants':arms,
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.minutes,args.context)},
              'summary':{name:summarize([r[name] for r in details.values()],arms) for name in windows}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((args.output,{**report,'details':details}),(meta,report)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
