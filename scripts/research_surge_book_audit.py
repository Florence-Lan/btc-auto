"""Case audit using the archived paper order books. No strategy or ledger writes."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import json
import math
from pathlib import Path

import main_stock_execution_guard as guard
from replay_missed_stock_entries import MAIN, row_time
import research_stock_surge_entries as study
from research_stock_surge_minutes import MINUTE, MinuteBars, rebound_intent
import run_parallel_simulation as paper
import trade_profit_budget as budget

ACCOUNTS = {'MUUSDT': 'mu', 'SNDKUSDT': 'sndk', 'SKHYNIXUSDT': 'skhynix'}
CASES = ('nov23_case', 'nov24_26')
MAX_QUOTE_WAIT_MS = 90_000


def observations(path, left, right):
    """Seek around the relevant timestamps in the multi-gigabyte JSONL."""
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        lo, hi = 0, size
        while hi-lo > 65_536:
            middle = (lo+hi)//2
            stream.seek(middle)
            stream.readline()
            payload = stream.readline()
            if payload.endswith(b'\n') and row_time(json.loads(payload)) < left:
                lo = stream.tell()
            else:
                hi = middle
        stream.seek(lo)
        for payload in stream:
            if stream.tell() > size or not payload.endswith(b'\n'):
                break
            row = json.loads(payload)
            at = row_time(row)
            if at >= right:
                break
            if at >= left:
                yield at, row


def current_volume(row, at):
    wanted = at//study.FIVE*study.FIVE - study.FIVE
    for bar in reversed(row.get('preceding_candles_5m') or []):
        if int(bar[0]) == wanted and int(bar[6]) < at:
            return float(bar[5])
    return None


def stop_for(intent, entry, rule):
    atr = intent['atr']
    direction = intent.get('direction', 1)
    floor = entry*rule['min_stop_fraction']
    distance = max(direction*(entry-intent['low'])+.1*atr, floor)
    ceiling = min(max(rule['stop_atr']*atr, floor), entry*rule['max_stop_fraction'])
    return entry-direction*distance if distance <= ceiling else None


def estimated_funding_reserve(market, at, mark, quote, adverse_rate):
    """Reserve twice the adverse indication across a causal settlement schedule."""
    try:
        next_settlement = int(mark['nextFundingTime'])
        reference = float(mark['markPrice'])
        if not all(math.isfinite(value) and value > 0 for value in (adverse_rate, reference, quote)):
            return None
        known = bisect_left(market.funding_times, at)
        minutes = sorted({stamp//MINUTE for stamp in market.funding_times[max(0, known-5):known]})
        if len(minutes) < 3 or not at < next_settlement <= at+8*study.HOUR:
            return None
        interval = min((b-a)*MINUTE for a,b in zip(minutes, minutes[1:]))
        last_due = at+study.MAX_HOLD+30*MINUTE
        settlements = max(0, (last_due-next_settlement)//interval+1)
        reserve = 2*adverse_rate*max(reference, quote)*settlements
        limit = .5*market.rule['max_funding_debit_fraction_initial_margin']*quote/market.rule['leverage']
        return reserve if reserve <= limit else None
    except (KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError):
        return None


def execution(market, at, row, intent, *, multiplier=1):
    cfg = dict(market.rule)
    cfg['taker_fee_rate_assumption'] *= multiplier
    cfg['adverse_slippage_fraction_assumption'] *= multiplier
    slip = cfg['adverse_slippage_fraction_assumption']
    direction = intent.get('direction', 1)
    errors = row.get('errors') or {}
    unavailable = sorted(k for k in ('book', 'mark', 'five', 'funding', 'clock', 'rules') if errors.get(k))
    if unavailable:
        return {'status': 'source_unavailable', 'reasons': unavailable}
    if row.get('position_qty'):
        return {'status': 'position_exists'}
    book, mark = row.get('book'), row.get('mark')
    volume = current_volume(row, at)
    if not book or not mark or volume is None:
        return {'status': 'source_unavailable', 'reasons': ['book_mark_or_completed_volume_missing']}
    try:
        paper.fresh(book.get('T') or book['E'], at)
        paper.fresh(mark['time'], at)
    except (KeyError, ValueError, TypeError):
        return {'status': 'source_unavailable', 'reasons': ['book_or_mark_stale']}
    bid, ask = float(book['bids'][0][0]), float(book['asks'][0][0])
    quote = ask if direction == 1 else bid
    reference, index = float(mark['markPrice']), float(mark['indexPrice'])
    result = {'bid': bid, 'ask': ask, 'mark': reference, 'previous_five_volume': volume}
    adverse_rate = direction*float(mark['lastFundingRate'])
    funding_blocked = adverse_rate > cfg['entry_max_adverse_funding_rate']
    reserve = 0.
    if funding_blocked and intent.get('funding_reserve'):
        estimate = estimated_funding_reserve(market, at, mark, quote, adverse_rate)
        if estimate is not None:
            reserve = estimate
            funding_blocked = False
            result['funding_reserve_per_unit'] = reserve
    checks = {
        'quote_outside_entry_band': not intent['level'] <= quote <= intent['max_quote'],
        'zero_observed_volume': volume <= 0,
        'bid_ask_spread': 2*(ask-bid)/(bid+ask) > cfg.get('max_entry_spread_fraction', .001),
        'mark_index_basis': abs(reference/index-1) > cfg['max_mark_index_basis_fraction'],
        'book_mark_basis': abs(quote/reference-1) > cfg['max_contract_mark_basis_fraction'],
        'funding_gate': funding_blocked,
    }
    gate_reasons = [key for key, failed in checks.items() if failed]
    if gate_reasons:
        return {**result, 'status': 'quote_or_market_gate', 'reasons': gate_reasons}
    limits = {'step': market.step, 'direction': direction, 'minimum_qty': market.min_qty,
              'maximum_qty': market.max_qty, 'minimum_notional': market.min_notional,
              'liquidity_qty': .1*volume, 'equity': row['equity'], 'funding_debit_per_unit': reserve}
    entry = quote*(1+direction*slip)
    stop = stop_for(intent, entry, cfg)
    if not stop:
        return {**result, 'status': 'risk_budget', 'reasons': ['structural_stop_width']}
    plan = budget.stock_plan(cfg, entry=entry, stop=stop, **limits)
    if not plan['allowed']:
        caps = plan.get('quantity_caps') or {}
        detail = {'required_qty': plan.get('required_qty'), 'quantity_caps': caps}
        if plan['reasons'] == ['required_quantity_exceeds_liquidity_cap'] and caps.get('liquidity', 0) > 0:
            qty_cap = caps['liquidity']
            partial = paper.book_fill(book, direction*qty_cap, market.step, slip)
            reverse = paper.book_fill(book, -direction*partial['qty'], market.step, slip) if partial['qty'] else None
            detail['smaller_size_diagnostic'] = {
                'observable_entry_qty': partial['qty'],
                'observable_reverse_qty': reverse['qty'] if reverse else 0.,
                'net_at_configured_target_before_future_funding': (
                    partial['qty'] * partial['price'] * cfg['target_margin_return'] / cfg.get('leverage', 10)
                    if partial['qty'] else 0.),
                'admitted_under_current_rules': False,
            }
        return {**result, 'status': 'risk_budget', 'reasons': plan['reasons'], **detail}
    qty = plan['admitted_quantity']
    buy = paper.book_fill(book, direction*qty, market.step, slip)
    sell = paper.book_fill(book, -direction*qty, market.step, slip)
    if buy['qty'] < qty:
        return {**result, 'status': 'depth', 'reasons': ['partial_entry_depth'],
                'requested_qty': qty, 'observable_qty': buy['qty']}
    stop = stop_for(intent, buy['price'], cfg)
    if not stop:
        return {**result, 'status': 'risk_budget', 'reasons': ['actual_fill_stop_width']}
    plan = budget.stock_plan(cfg, entry=buy['price'], stop=stop, actual_qty=buy['qty'], **limits)
    check = guard.entry_decision(cfg, plan, direction=direction, mark_price=reference, exit_fill=sell)
    return {**result, 'status': 'book_simulatable' if check['allowed'] else 'risk_or_reverse_depth',
            'reasons': check['reasons'], 'price': buy['price'], 'qty': buy['qty'],
            'stop': stop, 'reverse_qty': sell['qty'], 'planned_risk': check.get('planned_loss_usdt')}


def candle_candidates(market, candle, move, length):
    origin, cross = move['origin_ms'], move['cross_ms']
    result = []
    for at in range(origin, cross, MINUTE):
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        if not ctx or not ctx['active'] or not market.entry_allowed_at(at):
            continue
        if intent := rebound_intent(candle, at, length, 1, ctx['atr']):
            result.append(intent)
    return result


def book_candidates(market, observed, move):
    """Exploratory quote-led signal using only observations already recorded."""
    quotes = []
    result = []
    for at, row in observed:
        mark = row.get('mark')
        if not mark or (row.get('errors') or {}).get('mark'):
            continue
        try:
            paper.fresh(mark['time'], at)
        except (KeyError, TypeError, ValueError):
            continue
        price = float(mark['markPrice'])
        quotes.append((at, price))
        if at < move['origin_ms'] or not market.entry_allowed_at(at):
            continue
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        if not ctx or not ctx['active']:
            continue
        prior = [v for t, v in quotes if at-60*MINUTE <= t <= at-5*MINUTE]
        recent = [(t,v) for t,v in quotes if at-2*MINUTE <= t < at]
        if len(prior) < 8 or len(recent) < 2:
            continue
        atr, base = ctx['atr'], min(prior)
        level = base + max(base*.01, atr*.5)
        if recent[-1][1] < level <= price and price-recent[0][1] >= .25*atr:
            result.append({'at': at, 'atr': atr, 'level': level,
                           'max_quote': min(base*1.025, price+.35*atr),
                           'low': min(v for _, v in recent)})
    return result


def trace(market, observed, move, seeds, multiplier):
    counts = Counter()
    reasons = Counter()
    first = None
    trials = []
    for seed in seeds:
        at0 = seed['at']
        for at, row in observed:
            if not at0 <= at < min(at0+MAX_QUOTE_WAIT_MS, move['cross_ms']):
                continue
            result = execution(market, at, row, seed, multiplier=multiplier)
            if result['status'] == 'book_simulatable' and result['price'] > 1.025*move['base']:
                result.update(status='too_late_by_price', reasons=['above_early_price_threshold'])
            counts[result['status']] += 1
            reasons.update(result.get('reasons', []))
            attempt = {'signal_ms': at0, 'quote_ms': at, **result}
            trials.append(attempt)
            if result['status'] == 'book_simulatable':
                if first is None or first['quote_ms'] > at:
                    first = attempt
                break
    status = ('no_price_signal' if not seeds else 'no_recent_snapshot' if not trials
              else 'book_simulatable' if first else 'all_snapshots_blocked')
    return {'status': status, 'price_signals': len(seeds), 'first_signal_ms': seeds[0]['at'] if seeds else None,
            'first_book_pass': first, 'snapshot_status_counts': dict(counts),
            'snapshot_reason_counts': dict(reasons), 'snapshots': trials}


def load(path, compressed=False):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if compressed else data)


def run(minute_path, context_path, events_path, output):
    per_symbol = load(minute_path, True)['symbols']
    source = load(context_path, True)['symbols']
    events = load(events_path)['details']
    result = {}
    for symbol, account in ACCOUNTS.items():
        market = study.Market(symbol, source[symbol])
        bars = MinuteBars(per_symbol[symbol])
        steps = []
        for window in CASES:
            for move in events[symbol][window]['surges']:
                path = MAIN/account/'observations.jsonl'
                sample = list(observations(path, move['origin_ms']-65*MINUTE, move['cross_ms']))
                usable = [(at,row) for at,row in sample if at >= move['origin_ms']]
                candidates = {
                    'native_1m': candle_candidates(market, bars, move, 1),
                    'rolling_5m': candle_candidates(market, bars, move, 5),
                    'quote_led': book_candidates(market, sample, move),
                }
                for at in range(-(-move['origin_ms']//study.FIVE)*study.FIVE, move['cross_ms'], study.FIVE):
                    ctx = market.hourly_context(at//study.HOUR*study.HOUR)
                    rows = market.continuous_five(at, 51)
                    if not ctx or not ctx['active'] or not rows:
                        continue
                    price = market.five_values[at][0]
                    old = study.rebound_intent(rows, at=at, opening=price, atr=ctx['atr'])
                    if old:
                        base = min(row[3] for row in rows[-13:-2])
                        old['max_quote'] = min(base*1.025, rows[-1][3]+.35*ctx['atr'])
                        candidates.setdefault('previous_5m', []).append(old)
                steps.append({
                    'window': window, 'move': move, 'observations': len(usable),
                    'observed_from_ms': usable[0][0] if usable else None,
                    'observed_to_ms': usable[-1][0] if usable else None,
                    'original_entry_statuses': dict(Counter(row.get('signal_status') for _,row in usable)),
                    'arms': {arm: {f'{cost}x': trace(market, usable, move, signals, cost)
                                   for cost in (1,2)} for arm, signals in candidates.items()},
                })
                print(symbol, window, len(usable), {arm: len(v) for arm,v in candidates.items()}, flush=True)
        result[symbol] = steps
    record = {'mode': 'retrospective_case_audit', 'order_sending': False,
              'scope': 'Six known surges; entry depth and budget only, no historical order, exit replay or expectancy.',
              'max_quote_wait_ms': MAX_QUOTE_WAIT_MS, 'cases': result}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(record, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('minutes', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('events', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.minutes, args.context, args.events, args.output)
