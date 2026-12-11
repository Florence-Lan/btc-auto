"""Check synchronized peer returns as a filter for supplementary acceleration longs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import research_surge_funding_entry as funding
import research_surge_latency as common
import research_surge_quote_signal as quotes

M = common.minute.MINUTE
ARMS = ('control','add_acceleration','add_peer_breadth','add_relative_strength')


def recent_return(market, bars, at):
    """Use completed minute closes with independently observed recent trade activity."""
    if at % M:
        return None
    bucket = at//common.study.FIVE*common.study.FIVE
    if market.continuous_five(bucket,4) is None:
        return None
    rows = [bars.values.get(t) for t in range(at-11*M,at,M)]
    if any(row is None for row in rows):
        return None
    if sum(row[4]>0 for row in rows[1:]) < 3 or not any(row[4]>0 for row in rows[-2:]):
        return None
    if rows[0][3] <= 0:
        return None
    return rows[-1][3]/rows[0][3]-1


def peer_checks(own_return, peer_returns):
    if own_return is None or len(peer_returns) != 2 or any(value is None for value in peer_returns):
        return False,False
    breadth = max(peer_returns) >= .0035 and min(peer_returns) >= -.0035
    relative = own_return >= .0035 and own_return-median(peer_returns) >= .0045
    return breadth,relative


def replay(symbol, markets, bars, capture):
    own = markets[symbol]
    candle = quotes.candle_alerts(bars[symbol],capture)
    book_shorts = {at:v for at,v in quotes.quote_alerts(own,capture)['quote_with_imbalance'].items()
                   if v['direction']==-1}
    baseline = {**book_shorts,**candle}
    acceleration = capture['signals']['acceleration_2m']
    extras = {arm:{} for arm in ARMS[1:]}
    peers = [name for name in markets if name!=symbol]
    context_counts = {'candidates':0,'missing_peer_returns':0}
    for at,v in acceleration.items():
        if v['direction'] != 1 or at in baseline:
            continue
        values = [recent_return(markets[name],bars[name],at) for name in peers]
        context_counts['candidates'] += 1
        context_counts['missing_peer_returns'] += any(x is None for x in values)
        own_return = recent_return(own,bars[symbol],at)
        breadth,relative = peer_checks(own_return,values)
        intent = {**v,'source':'peer_acceleration','funding_reserve':True}
        extras['add_acceleration'][at] = intent
        if breadth:
            extras['add_peer_breadth'][at] = intent
        if relative:
            extras['add_relative_strength'][at] = intent
    signals = {'control':baseline, **{arm:{**intents,**baseline} for arm,intents in extras.items()}}
    result = quotes.score_signals(own,capture,signals)
    result['peer_context'] = context_counts
    result['supplemental_signals'] = {arm:len(intents) for arm,intents in extras.items()}
    return result


def summarize(rows):
    summary = quotes.summarize(rows,ARMS)
    for name, arm in summary.items():
        arm['supplemental_signals'] = sum(row['supplemental_signals'].get(name,0) for row in rows)
        for case,result in arm['cases'].items():
            extra = [t for r in rows for t in r['scores'][name][case]['trades'] if t['source']=='peer_acceleration']
            result['acceleration_trades'] = len(extra)
            result['acceleration_net_usdt'] = round(sum(t['net'] for t in extra),4)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',nargs='+',choices=common.WINDOWS,default=tuple(common.WINDOWS))
    args = parser.parse_args()
    meta = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or meta.exists():
        raise FileExistsError(args.output)
    symbols = common.audit.load(args.context,True)['symbols']
    candles = common.audit.load(args.minutes,True)['symbols']
    markets = {name:common.study.Market(name,raw) for name,raw in symbols.items()}
    bars = {name:common.minute.MinuteBars(raw) for name,raw in candles.items()}
    windows = {name:common.WINDOWS[name] for name in args.windows}
    details = {}
    for symbol,account in common.audit.ACCOUNTS.items():
        path = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label,dates in windows.items():
            cap = funding.capture_window(markets[symbol],bars[symbol],path,*map(common.millis,dates))
            details[symbol][label] = replay(symbol,markets,bars,cap)
            print(symbol,label,len(cap['observed']),'snapshots',flush=True)
            del cap
    report = {'places_orders':False,'windows':windows,'cases':quotes.CASES,'variants':ARMS,
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.minutes,args.context)},
              'summary':{name:summarize([r[name] for r in details.values()]) for name in windows}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((args.output,{**report,'details':details}),(meta,report)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
