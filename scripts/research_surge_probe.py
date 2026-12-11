"""Compare supplemental acceleration sizing while the core strategy stays fixed."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import research_surge_funding_entry as funding
import research_surge_aggressor_flow as flow
import research_surge_latency as common
import research_surge_quote_signal as quotes
import research_surge_peer_lead as lead

PROBE = 'peer_acceleration'
SUPPLEMENTAL = {PROBE, 'breakout_watch', lead.SOURCE}
OPTIONS = {'full':{}, 'quarter':{'probe_fraction':.25},
           'full_2h':{'max_hold_ms':2*common.study.HOUR},
           'quarter_2h':{'probe_fraction':.25,'max_hold_ms':2*common.study.HOUR}}
ARMS = ('control',*OPTIONS)
PRIORITY_MODES = {'quarter_on_alert':'on_alert','quarter_after_entry_delay':'after_entry_delay'}
PRIORITY_ARMS = ('control','quarter',*PRIORITY_MODES)
REVERSAL_MODES = {'quarter_after_entry_delay':'after_entry_delay','quarter_net_reversal':'net_reversal'}
REVERSAL_ARMS = ('control','quarter',*REVERSAL_MODES)
BREAKOUT_MODES = {name: 'net_reversal' for name in ('quarter_net_reversal', 'quote_headroom', 'armed_breakout')}
BREAKOUT_ARMS = ('control', *BREAKOUT_MODES)
FILTER_ARMS = ('watch_rising_lows', 'watch_buy_flow', 'watch_both')
FILTER_MODES = {name: 'net_reversal' for name in ('quarter_net_reversal', *FILTER_ARMS)}
PROMOTION_MODES = {name: 'net_reversal' for name in
                   ('quarter_net_reversal', 'quarter_promoted', 'watch_both', 'watch_promoted')}


def rising_lows(bars, at):
    """Compare traded lows and closing prices in two completed five-minute windows."""
    minute = common.minute.MINUTE
    halves = []
    for end in (at - 5*minute, at):
        rows = [bars.values.get(t) for t in range(end-5*minute, end, minute)]
        if any(row is None for row in rows):
            return False
        active = [row for row in rows if row[4] > 0]
        if len(active) < 2:
            return False
        halves.append((min(row[2] for row in active), active[-1][3]))
    return halves[1][0] > halves[0][0] and halves[1][1] > halves[0][1]


def breakout_watch(market, bars, left, right):
    """Prepare a two-minute watch below resistance using only completed minutes."""
    minute = common.minute.MINUTE
    period = 2 * minute
    watches = {}
    for at in range((left + period - 1) // period * period, right, period):
        if not market.entry_allowed_at(at):
            continue
        rows = [bars.values.get(t) for t in range(at-20*minute, at, minute)]
        if any(row is None for row in rows) or not any(row[4] > 0 for row in rows[-5:]):
            continue
        active = [row for row in rows if row[4] > 0]
        if len(active) < 6:
            continue
        ctx = market.hourly_context(at//common.study.HOUR*common.study.HOUR)
        if not ctx or not ctx['active']:
            continue
        atr = ctx['atr']
        level = max(row[1] for row in active)
        close = rows[-1][3]
        if not 0 < level-close <= atr or level-min(row[2] for row in active) > 2*atr:
            continue
        bucket = at//common.study.FIVE*common.study.FIVE
        if market.continuous_five(bucket, 26) is None:
            continue
        cap = level + min(.5*atr, .006*level)
        low = min(row[2] for row in rows[-5:] if row[4] > 0)
        watches[at] = {**common.dual.candidate(at, 1, level, cap, low, atr),
                       'source':'breakout_watch', 'signal_close':close, 'watch':True,
                       'probe_fraction':.25, 'funding_reserve':True}
    return watches


def execution_row(row, depth_fraction):
    book = row.get('book')
    if not book:
        return row
    scaled = dict(book)
    fraction = Decimal(str(depth_fraction))
    for side in ('bids', 'asks'):
        if book.get(side):
            scaled[side] = [(price, str(Decimal(str(qty)) * fraction)) for price, qty in book[side]]
    return {**row, 'book': scaled}


def replay(market, bars, cap, arms_to_score, priority_modes, *, depth_fraction=1.0, peer_signals=None):
    candle = quotes.candle_alerts(bars,cap)
    book_shorts = {at:v for at,v in quotes.quote_alerts(market,cap)['quote_with_imbalance'].items()
                   if v['direction']==-1}
    core = {**book_shorts,**candle}
    acceleration = {at:{**v,'source':PROBE,'funding_reserve':True}
                    for at,v in cap['signals']['acceleration_2m'].items()
                    if v['direction']==1 and at not in core}
    arms = {'control':core}
    variants = ({name:OPTIONS['quarter'] for name in arms_to_score[1:]} if priority_modes else OPTIONS)
    for name,options in variants.items():
        changed = {at:{**v,**options} for at,v in acceleration.items()}
        arms[name] = {**changed,**core}
    if peer_signals is not None:
        base = arms['quarter_net_reversal']
        for name, signals in peer_signals.items():
            arms[name] = {**signals, **base}
    if 'armed_breakout' in arms or 'watch_both' in arms:
        base = arms['quarter_net_reversal']
        watches = breakout_watch(market, bars, cap['left'], cap['right'])
    if 'armed_breakout' in arms:
        arms['quote_headroom'] = {
            at: {**v, 'max_quote': max(v['max_quote'], min(v['signal_close']*1.005, v['level']+v['atr']))}
            if v['direction'] == 1 and v['source'] == 'minute' else v for at, v in base.items()}
        arms['armed_breakout'] = {**watches, **base}
    if 'watch_both' in arms:
        prints = flow.ClosedFlow(bars)
        rising = {at:v for at,v in watches.items() if rising_lows(bars, at)}
        buying = {at:v for at,v in watches.items() if flow.confirmed(prints.preceding(at), 1)}
        if 'watch_rising_lows' in arms:
            arms['watch_rising_lows'] = {**rising, **base}
            arms['watch_buy_flow'] = {**buying, **base}
        arms['watch_both'] = {**{at:v for at,v in rising.items() if at in buying}, **base}
    if 'quarter_promoted' in arms:
        for name, original in (('quarter_promoted','quarter_net_reversal'),('watch_promoted','watch_both')):
            arms[name] = {at: {**v, 'allow_promotion':True} if 'probe_fraction' in v else v
                          for at, v in arms[original].items()}
    if 'basis_wait' in arms:
        for name, policy in (('basis_wait','wait'),('basis_wait_reserve','reserve')):
            arms[name] = {at: {**v,'basis_retry':policy} if v['direction']==1 and v['source']=='minute' else v
                          for at,v in arms['quarter_net_reversal'].items()}
    # Alerts use the recorded book. Only execution and exit-capacity checks see reduced size.
    if depth_fraction != 1.0:
        cap = {**cap, 'observed': [(at, execution_row(row, depth_fraction)) for at, row in cap['observed']]}
    result = quotes.score_signals(market,cap,arms,probe_priority_by_arm=priority_modes)
    result['cooldown_ms'] = market.rule['cooldown_signal_bars']*common.study.HOUR
    return result


def conflicts(control, candidate, cooldown_ms):
    """Locate missing core fills during an actual supplemental holding or cooldown."""
    kept = {t['signal_ms'] for t in candidate['trades'] if t['source'] not in SUPPLEMENTAL}
    if candidate['unclosed'] and candidate['unclosed'].get('source') not in SUPPLEMENTAL:
        kept.add(candidate['unclosed']['signal'])
    supplemental = [t for t in candidate['trades'] if t['source'] in SUPPLEMENTAL]
    open_probe = candidate['unclosed'] if candidate['unclosed'] and candidate['unclosed'].get('source') in SUPPLEMENTAL else None
    missed = [t for t in control['trades'] if t['signal_ms'] not in kept]
    holding, cooldown, other = [],[],[]
    for trade in missed:
        at = trade['entry_ms']
        if any(p['entry_ms'] <= at < p['exit_ms'] for p in supplemental) or (open_probe and open_probe['opened']<=at):
            holding.append(trade)
        elif any(p['exit_ms'] <= at < p['exit_ms']+cooldown_ms for p in supplemental):
            cooldown.append(trade)
        else:
            other.append(trade)
    return {'holding':holding,'cooldown':cooldown,'other':other}


def summarize(rows, arms):
    summary = quotes.summarize(rows,arms)
    for name,arm in summary.items():
        for case,result in arm['cases'].items():
            trades = [t for row in rows for t in row['scores'][name][case]['trades'] if t['source'] in SUPPLEMENTAL]
            result['supplemental'] = {'trades':len(trades),'net_usdt':round(sum(t['net'] for t in trades),4),
                                      'risk_usdt_total':round(sum(t['planned_risk'] for t in trades),4)}
            transitions = [t for row in rows for t in row['scores'][name][case]['trades']]
            result['priority_exits'] = sum(t['exit_reason']=='core_priority_exit' for t in transitions)
            result['successful_handoffs'] = sum(t['handoff_entry'] for t in transitions)
            result['completed_net_reversals'] = sum(t['net_order_qty']>0 for t in transitions)
            missing = [conflicts(r['scores']['control'][case],r['scores'][name][case],r['cooldown_ms'])
                       for r in rows]
            result['missing_baseline_core_fills'] = {
                key:{'trades':sum(len(row[key]) for row in missing),
                     'original_net_usdt':round(sum(t['net'] for row in missing for t in row[key]),4)}
                for key in ('holding','cooldown','other')}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes',type=Path)
    parser.add_argument('context',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',nargs='+',choices=common.WINDOWS,default=tuple(common.WINDOWS))
    parser.add_argument('--execution-depth', type=float, default=1.0,
                        help='Fraction of each displayed quantity available to the execution model.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--priority',action='store_true')
    mode.add_argument('--net-reversal',action='store_true')
    mode.add_argument('--breakout-entry',action='store_true')
    mode.add_argument('--watch-filters',action='store_true')
    mode.add_argument('--promote',action='store_true')
    mode.add_argument('--peer-lead',action='store_true')
    mode.add_argument('--basis-retry',action='store_true')
    args = parser.parse_args()
    if not 0 < args.execution_depth <= 1:
        parser.error('--execution-depth must be in (0, 1]')
    summary_path = args.output.with_name(args.output.stem+'_summary.json')
    if args.output.exists() or summary_path.exists():
        raise FileExistsError(args.output)
    markets = common.audit.load(args.context,True)['symbols']
    minutes = common.audit.load(args.minutes,True)['symbols']
    windows = {label:common.WINDOWS[label] for label in args.windows}
    arms = REVERSAL_ARMS if args.net_reversal else PRIORITY_ARMS if args.priority else ARMS
    priority_modes = REVERSAL_MODES if args.net_reversal else PRIORITY_MODES if args.priority else {}
    if args.breakout_entry:
        arms, priority_modes = BREAKOUT_ARMS, BREAKOUT_MODES
    if args.watch_filters:
        arms, priority_modes = ('control', *FILTER_MODES), FILTER_MODES
    if args.promote:
        arms, priority_modes = ('control', *PROMOTION_MODES), PROMOTION_MODES
    if args.basis_retry:
        priority_modes = dict.fromkeys(('quarter_net_reversal','basis_wait','basis_wait_reserve'),'net_reversal')
        arms = ('control', *priority_modes)
    peer_signals = {}
    if args.peer_lead:
        priority_modes = {name:'net_reversal' for name in ('quarter_net_reversal', *lead.ARMS)}
        arms = ('control', *priority_modes)
        peer_markets = {s:common.study.Market(s,markets[s]) for s in common.audit.ACCOUNTS}
        peer_bars = {s:common.minute.MinuteBars(minutes[s]) for s in peer_markets}
        peer_signals = {label:lead.generate(peer_markets,peer_bars,*map(common.millis,dates))
                        for label,dates in windows.items()}
        del peer_markets, peer_bars
    details = {}
    for symbol,account in common.audit.ACCOUNTS.items():
        market = common.study.Market(symbol,markets[symbol])
        bars = common.minute.MinuteBars(minutes[symbol])
        journal = common.audit.MAIN/account/'observations.jsonl'
        details[symbol] = {}
        for label,dates in windows.items():
            cap = funding.capture_window(market,bars,journal,*map(common.millis,dates))
            extras = peer_signals[label][symbol] if args.peer_lead else None
            details[symbol][label] = replay(market,bars,cap,arms,priority_modes,depth_fraction=args.execution_depth,
                                            peer_signals=extras)
            print(symbol,label,len(cap['observed']),'snapshots',flush=True)
            del cap
    report = {'places_orders':False,'windows':windows,'variants':arms,'cases':quotes.CASES,
              'probe_priority_modes':priority_modes,'execution_depth_fraction':args.execution_depth,
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.minutes,args.context)},
              'summary':{name:summarize([d[name] for d in details.values()],arms) for name in windows}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for path,value in ((args.output,{**report,'details':details}),(summary_path,report)):
        with path.open('x',encoding='utf-8') as handle:
            json.dump(value,handle,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
