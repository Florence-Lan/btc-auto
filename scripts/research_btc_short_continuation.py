"""Offline BTCUSDT second-breakdown paper strategy on closed hourly and 5m bars."""
import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import gzip
import hashlib
import json
from pathlib import Path

import event_risk
import multifactor
import public_context
from download_stock_swing_snapshot import millis
from simulate_range_swing import candle_from_kline, ema


HOUR = 3_600_000
STEP = 300_000
DAY = 24 * HOUR


@dataclass(frozen=True)
class Breakdown:
    first_close_ms: int
    signal_close_ms: int
    level: float
    stop: float


def breakdowns(hours):
    closes = [bar.close for bar in hours]
    fast, slow = ema(closes, 48), ema(closes, 240)
    first = None
    paused = False
    events = {}
    for i in range(239, len(hours)):
        bar = hours[i]
        at = bar.close_time_ms + 1
        if (slow[i] - fast[i]) / bar.close < .004:
            first, paused = None, False
            continue
        if first and at - first[0] > 48 * HOUR:
            first, paused = None, False
        level = min(b.low for b in hours[i-20:i])
        if bar.close >= level:
            paused = True
            continue
        if first and paused and bar.close < first[1]:
            stop = max(b.high for b in hours[i-2:i+1])
            events[at + STEP] = Breakdown(first[0], at, level, stop)
            first, paused = None, False
        elif first is None:
            first, paused = (at, bar.close), False
        else:
            paused = False
    return events


def load_admission(directory, events):
    public = json.loads((directory/'public_context_latest.json').read_bytes())
    calendar = event_risk.events_from_payload(public)
    factors = multifactor.load_snapshot(directory/'multifactor_latest.json.gz', 'first_seen')
    profile = multifactor.load_profile(directory/'btc_pullback_entry_20261011.json')
    results = {}
    for at in events:
        healthy, missing = public_context.health_at(public, at)
        event = event_risk.event_decision_at(calendar, at)
        factor = multifactor.decision_at(factors, at, 'short', profile, public)
        reasons = list(missing) + list(factor.reasons if not factor.allowed else ())
        if not event.allowed:
            reasons.append('calendar_blocks_entry')
        allowed = healthy and event.allowed and factor.allowed
        scale = event.risk_multiplier * factor.risk_multiplier if allowed else 0.
        results[at] = (scale, reasons)
    return results


def snap(value, step, rounding):
    step = Decimal(str(step))
    return float((Decimal(str(value)) / step).to_integral_value(rounding=rounding) * step)


def exit_quote(bar, pos, until):
    if bar.open >= pos['stop']:
        return bar.open, 'stop'
    if bar.open <= pos['target']:
        return pos['target'], 'target'
    if bar.open_time_ms >= until:
        return bar.open, 'time'
    # Unobserved intrabar path: give the stop precedence when both levels trade.
    if bar.high >= pos['stop']:
        return pos['stop'], 'stop'
    if bar.low <= pos['target']:
        return pos['target'], 'target'
    return None


def replay(bars, events, admission, funding, filters, cfg, start, end, cost):
    fee = cfg['taker_fee'] * cost
    enter_slip = cfg['entry_slippage_bps'] * cost / 10000
    exit_slip = cfg['exit_slippage_bps'] * cost / 10000
    lot = filters['MARKET_LOT_SIZE']
    tick = filters['PRICE_FILTER']['tickSize']
    cash = peak = 1000.
    drawdown = 0.
    position = None
    next_entry = start
    trades, blocked = [], Counter()
    signals = 0
    for bar in bars:
        at = bar.open_time_ms
        if not start <= at < end:
            continue
        if position and at in funding:
            rate, mark = funding[at]
            credit = position['qty'] * mark * rate
            cash += credit
            position['funding'] += credit
        event = events.get(at)
        if event and event.signal_close_ms >= start:
            signals += 1
            scale, reasons = admission.get(at, (1., []))
            if position or at < next_entry:
                blocked['holding_or_cooldown'] += 1
            elif scale <= 0:
                blocked.update(reasons or ['zero_admission'])
            elif bar.open >= event.level:
                blocked['breakdown_reclaimed'] += 1
            else:
                sell = bar.open * (1 - enter_slip)
                stop = snap(event.stop, tick, ROUND_CEILING)
                stop_fill = stop * (1 + exit_slip)
                unit_risk = stop_fill - sell + fee * (sell + stop_fill)
                if sell >= stop or unit_risk <= 0:
                    raise ValueError('Invalid short stop')
                qty = snap(min(cash * .005 * scale / unit_risk, cash / sell,
                               float(lot['maxQty'])), lot['stepSize'], ROUND_FLOOR)
                target = snap(sell - 2 * (stop - sell), tick, ROUND_FLOOR)
                if (qty < float(lot['minQty']) or qty * sell < float(filters['MIN_NOTIONAL']['notional'])
                        or target <= 0):
                    blocked['contract_minimum_or_invalid_target'] += 1
                else:
                    entry_fee = qty * sell * fee
                    cash -= entry_fee
                    position = dict(at=at, first=event.first_close_ms, entry=sell, stop=stop,
                                    target=target, qty=qty, funding=0., entry_fee=entry_fee)
        if position:
            close = exit_quote(bar, position, position['at'] + DAY)
            if not close and bar.close_time_ms + 1 == end:
                close = (bar.close, 'period_end')
            if close:
                quote, reason = close
                buy = quote * (1 + exit_slip)
                exit_fee = position['qty'] * buy * fee
                pnl = position['qty'] * (position['entry'] - buy) - exit_fee
                cash += pnl
                trades.append({**position, 'exit_bar_ms': at, 'exit': buy, 'reason': reason,
                               'net': pnl - position['entry_fee'] + position['funding'], 'exit_fee': exit_fee})
                position = None
                next_entry = bar.close_time_ms + 1 + 3 * HOUR
        equity = cash + (position['qty'] * (position['entry'] - bar.close) if position else 0.)
        peak = max(peak, equity)
        drawdown = max(drawdown, 100 * (1 - equity / peak))
    if position or abs(cash - 1000 - sum(t['net'] for t in trades)) > 1e-7:
        raise ValueError('Incomplete replay or unreconciled ledger')
    return dict(net=cash-1000, return_pct=(cash-1000)/10, drawdown_pct=drawdown, signals=signals,
                trades_count=len(trades), wins=sum(t['net'] > 0 for t in trades), trades=trades,
                blocked_checks=dict(blocked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('start')
    parser.add_argument('end')
    args = parser.parse_args()
    start, end = millis(args.start), millis(args.end)
    names = ('BTCUSDT.json.gz', 'btc_pullback_entry_20261011.json', 'frozen_strategy_candidate_20260917.json',
             'multifactor_latest.json.gz', 'public_context_latest.json')
    with gzip.open(args.inputs/names[0]) as handle:
        market = json.load(handle)
    if market['symbol'] != 'BTCUSDT' or market['base'] != 'https://fapi.binance.com/fapi/v1':
        raise ValueError('Expected Binance USD-M BTCUSDT')
    hourly, five = ([candle_from_kline(row) for row in market[k]] for k in ('hourly', 'trade'))
    for bars, step in ((hourly, HOUR), (five, STEP)):
        if (start >= end or start % HOUR or end % HOUR or bars[0].open_time_ms > start - 240*HOUR
                or bars[-1].close_time_ms < end-1
                or any(b.open_time_ms != bars[0].open_time_ms+i*step or b.close_time_ms != b.open_time_ms+step-1
                       for i,b in enumerate(bars))):
            raise ValueError('Incomplete candles or invalid replay window')
    funding = {}
    for row in market['funding']:
        at = int(row['fundingTime'])
        if at % STEP > 1000 or at//STEP*STEP in funding:
            raise ValueError('Unexpected funding timestamp')
        funding[at//STEP*STEP] = float(row['fundingRate']), float(row['markPrice'])
    if any(at not in funding for at in range((start+8*HOUR-1)//(8*HOUR)*(8*HOUR), end, 8*HOUR)):
        raise ValueError('Missing BTC settlement history')
    events = {at:e for at,e in breakdowns(hourly).items() if start <= e.signal_close_ms and at < end}
    admission = load_admission(args.inputs, events)
    cfg = json.loads((args.inputs/names[2]).read_bytes())['config']
    filters = {row['filterType']: row for row in market['rules']['filters']}
    report = {'start': args.start, 'end_exclusive': args.end, 'places_orders': False,
              'initial_usdt': 1000, 'input_sha256': {n:hashlib.sha256((args.inputs/n).read_bytes()).hexdigest() for n in names},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'runs': {}}
    for name, gates in (('price_only', {}), ('with_context', admission)):
        for cost in (1, 2):
            result = replay(five, events, gates, funding, filters, cfg, start, end, cost)
            report['runs'][f'{name}_cost{cost}'] = result
            print(name, cost, {k:v for k,v in result.items() if k not in ('trades','blocked_checks')})
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
