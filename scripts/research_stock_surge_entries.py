"""Offline long-entry study for three Aster perpetuals, with a frozen public snapshot."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import requests

from download_stock_swing_snapshot import VENUES, fetch_funding, get, millis, utc
from main_stock_runtime import (
    SNDK_SPLIT_HOUR_MS,
    _sndk_split_adjusted_hours,
)
import main_stock_entry_trend as trend
import main_trend_pullback_entry as pullback
import stock_entry_quality as quality
import stock_swing_profiles as profiles
import stock_swing_signals as signals
import trade_profit_budget as budget

ROOT = Path(__file__).resolve().parents[1]
FIVE = 300_000
HOUR = 12 * FIVE
INITIAL = 1000.0
SYMBOLS = ('MUUSDT', 'SNDKUSDT', 'SKHYNIXUSDT')
ARMS = ('hourly_retest', 'five_minute_squeeze', 'five_minute_hold',
        'fifteen_minute_volume_breakout', 'fifteen_minute_sector_impulse',
        'five_minute_rebound', 'five_minute_sector_rebound')
REBOUND_ARMS = ('five_minute_rebound', 'five_minute_sector_rebound')
WINDOWS = {
    'development': ('2026-08-15T00:00:00+08:00', '2026-10-01T00:00:00+08:00'),
    'validation': ('2026-10-01T00:00:00+08:00', '2026-11-01T00:00:00+08:00'),
    'later_history': ('2026-11-01T00:00:00+08:00', '2026-11-23T18:00:00+08:00'),
    'nov23_case': ('2026-11-23T18:00:00+08:00', '2026-11-24T12:00:00+08:00'),
}
MAX_HOLD = 12 * HOUR
SPLIT_REOPEN_MS = SNDK_SPLIT_HOUR_MS + 2 * FIVE


def snapshot(path):
    """Freeze source prices, funding and the declared strategy before scoring any arm."""
    if path.exists():
        raise FileExistsError(path)
    base, prefix = VENUES['aster']
    start = millis(WINDOWS['development'][0])
    end = millis(WINDOWS['nov23_case'][1])
    plan = json.loads((ROOT / 'config/parallel_simulation_plan_20261005.json').read_text(encoding='utf-8'))
    rule_paths = {a['symbol']: ROOT / a['state_path'] for a in plan['accounts']
                  if a['symbol'] in SYMBOLS}
    with requests.Session() as session:
        contract_data = get(session, base, prefix, '/exchangeInfo')
        clock = get(session, base, prefix, '/time')
    if end >= int(clock['serverTime']):
        raise ValueError('Snapshot cutoff must already be past')
    rules = {row['symbol']: row for row in contract_data['symbols'] if row['symbol'] in SYMBOLS}

    def load(symbol):
        with requests.Session() as session:
            def candles(interval, step, earliest):
                data = {}
                for left in range(earliest, end, 1000 * step):
                    right = min(left + 1000 * step, end)
                    params = {'interval': interval, 'symbol': symbol,
                              'startTime': left, 'endTime': right - 1, 'limit': 1000}
                    for attempt in range(3):
                        try:
                            page = get(session, base, prefix, '/klines', params)
                            if not isinstance(page, list):
                                raise ValueError('Unexpected candle response')
                            break
                        except (requests.RequestException, ValueError):
                            if attempt == 2:
                                raise
                            time.sleep(attempt + 1)
                    for row in page:
                        opened = int(row[0])
                        if left <= opened < right and int(row[6]) == opened + step - 1:
                            data[opened] = row
                return [data[t] for t in sorted(data)]

            hourly = candles('1h', HOUR, start - 505 * HOUR)
            five = candles('5m', FIVE, start - 60 * FIVE)
            funding = fetch_funding(session, base, prefix, symbol, start, end)
        state = json.loads(rule_paths[symbol].read_text(encoding='utf-8'))
        activation_keys = ('short_confirmation_active_after_ms', 'main_trend_active_after_ms',
                           'entry_trend_active_after_ms')
        print(f'{symbol}: {len(hourly)} hourly, {len(five)} five-minute, {len(funding)} funding events', flush=True)
        return {'hourly': hourly, 'five': five, 'funding': funding, 'rule': state['rule'],
                'runtime_activation': {key: state.get(key) for key in activation_keys},
                'contract': rules[symbol]}

    with ThreadPoolExecutor(max_workers=3) as workers:
        series = dict(zip(SYMBOLS, workers.map(load, SYMBOLS)))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'venue': base + prefix, 'source_server_time': clock['serverTime'], 'symbols': series}
    with path.open('xb') as output:
        output.write(gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), mtime=0))


class Market:
    def __init__(self, symbol, source):
        self.symbol = symbol
        self.rule = source['rule']
        self.five = {int(row[0]): row for row in source['five']}
        self.five_values = {t: tuple(float(value) for value in row[1:6])
                            for t, row in self.five.items()}
        self.hourly = {int(row[0]): row for row in source['hourly']}
        filters = {row['filterType']: row for row in source['contract']['filters']}
        lot = filters.get('MARKET_LOT_SIZE') or filters['LOT_SIZE']
        self.step = float(lot['stepSize'])
        self.min_qty = float(lot['minQty'])
        self.max_qty = float(lot['maxQty'])
        self.min_notional = float(filters.get('MIN_NOTIONAL', {}).get('notional', 0))
        self.funding = sorted((int(row['fundingTime']), float(row['fundingRate']), row.get('markPrice'))
                              for row in source['funding'])
        self.funding_times = [event[0] for event in self.funding]
        self.context = {}

    def continuous_five(self, end, count):
        left = end - count * FIVE
        if self.symbol == 'SNDKUSDT' and left < SPLIT_REOPEN_MS and end > SNDK_SPLIT_HOUR_MS - 2*HOUR:
            return None
        rows = [self.five_values.get(t) for t in range(left, end, FIVE)]
        if any(row is None for row in rows):
            return None
        return rows

    def hourly_context(self, end):
        if end not in self.context:
            rows = [self.hourly.get(t) for t in range(end - 500 * HOUR, end, HOUR)]
            if any(row is None for row in rows):
                self.context[end] = None
                return None
            if self.symbol == 'SNDKUSDT':
                rows = _sndk_split_adjusted_hours(rows)
            candles = [signals.Candle(int(row[0]), *(float(value) for value in row[1:6]))
                       for row in rows]
            indicators = signals.compute_indicators(candles, self.rule)
            i = len(candles) - 1
            atr = indicators['atr'][i]
            active = atr > 0 and atr / candles[i].close <= self.rule['max_atr_fraction']
            admitted = active and trend.evaluate_confirmation(candles, i, self.rule, 1)['allowed']
            raw = profiles.raw_signal_at(candles, indicators, i, self.rule) if admitted else None
            long_signal = (raw if raw and raw.direction == 1
                           and quality.evaluate(candles, indicators, i, self.rule, 1)['allowed'] else None)
            self.context[end] = {
                'atr': atr, 'ema': indicators['ema_slow'][i], 'active': active, 'admitted': admitted,
                'high20': max(row.high for row in candles[-20:]),
                'previous_high20': max(row.high for row in candles[-21:-1]), 'raw': long_signal,
            }
        return self.context[end]

    def entry_allowed_at(self, at):
        return (self.symbol != 'SNDKUSDT'
                or at + MAX_HOLD <= SNDK_SPLIT_HOUR_MS - 2*HOUR
                or at >= SPLIT_REOPEN_MS)


def new_retest(market, ctx, at):
    signal = ctx['raw']
    if not signal or not market.entry_allowed_at(at):
        return None
    info = {'signal': asdict(signal), 'boundary_ms': at,
            'entry_trigger': {'family': 'donchian20', 'boundary_ms': at, 'direction': 1,
                              'breakout_level': ctx['previous_high20']}}
    return pullback.seed(info, timestamp=at + 1, active_after=0)


def retest_intent(market, setup, at):
    """One completed 5m update, with execution at the next observed candle open."""
    if setup is None or setup['status'] in pullback.TERMINAL:
        return setup, None
    row = market.five.get(at - FIVE)
    if row is None or not market.entry_allowed_at(at):
        return None, None
    setup = pullback.advance(setup, [row], timestamp=at)
    if setup['status'] != 'ready' or at not in market.five or float(row[5]) <= 0:
        return setup, None
    signal = signals.Signal(**setup['signal'])
    opening = float(market.five[at][1])
    verdict = pullback.evaluate({'family': 'trend_pullback', 'setup': setup}, signal,
                                market.rule, reference_price=opening, mark_price=opening)
    if verdict['cancel_pending']:
        return None, None
    if not verdict['allowed']:
        return setup, None
    return setup, {'at': at, 'atr': signal.atr, 'setup': setup}


def remaining_arm_levels(rows, ctx, at, sector_up):
    """Derive levels using only the completed prefix and the prior hourly context."""
    previous, last = rows[-2:]
    close = last[3]
    atr = ctx['atr']
    high = ctx['high20']
    result = {}
    if rows[-3][3] <= high < previous[3] < close and last[2] > high and previous[4] > 0:
        result['five_minute_hold'] = (high, min(previous[2], last[2]))
    range_rows = rows[-13:-1]
    high = max(row[1] for row in range_rows)
    low = min(row[2] for row in range_rows)
    typical = statistics.median(row[4] for row in rows[-25:-1])
    if typical > 0 and high - low <= 1.25 * atr and close > high and last[4] >= 2 * typical:
        result['five_minute_squeeze'] = (high, min(last[2], high))
    if at % (3 * FIVE) == 0:
        recent = rows[-3:]
        volume = sum(row[4] for row in recent)
        typical_15m = statistics.median(
            sum(row[4] for row in rows[i:i+3]) for i in range(len(rows)-27, len(rows)-3, 3))
        high = max(row[1] for row in rows[-51:-3])
        low = min(row[2] for row in recent)
        if typical_15m > 0 and close > high and volume >= 1.5 * typical_15m:
            result['fifteen_minute_volume_breakout'] = (high, min(low, high))
        high = max(row[1] for row in rows[-15:-3])
        if (sector_up >= 2 and typical_15m > 0 and volume >= typical_15m
                and close > high and close - rows[-4][3] >= .5 * atr):
            result['fifteen_minute_sector_impulse'] = (high, min(low, high))
    return result


def rebound_intent(rows, *, at, opening, atr):
    """First short-horizon recovery from a past low, independent of the slow EMA."""
    base = min(row[3] for row in rows[-13:-2])
    trigger = base + max(.01 * base, .5 * atr)
    previous, latest = rows[-2:]
    typical_volume = statistics.median(row[4] for row in rows[-25:-1])
    if (typical_volume <= 0 or latest[4] < 1.5 * typical_volume
            or not previous[3] < trigger <= latest[3] or latest[3] - previous[3] < .25 * atr
            or not trigger <= opening <= min(base * 1.025, latest[3] + .35 * atr)):
        return None
    return {'at': at, 'atr': atr, 'low': min(row[2] for row in rows[-3:]), 'level': trigger}


def generate(market, markets, start, end):
    candidate = {arm: {} for arm in ARMS}
    setup = None
    for at in range(start, end, FIVE):
        hour = at // HOUR * HOUR
        ctx = market.hourly_context(hour)
        if ctx is None:
            setup = None
            continue
        if at == hour and (setup is None or setup['status'] in pullback.TERMINAL
                           or at >= setup['expires_at_ms']):
            setup = new_retest(market, ctx, at)
        setup, intent = retest_intent(market, setup, at)
        if intent is not None:
            candidate['hourly_retest'][at] = intent
        if not ctx['active'] or not market.entry_allowed_at(at) or at not in market.five:
            continue
        rows = market.continuous_five(at, 51)
        if not rows or rows[-1][4] <= 0:
            continue
        opening = market.five_values[at][0]
        rebound = rebound_intent(rows, at=at, opening=opening, atr=ctx['atr'])
        sector_up = 0
        if rebound or (ctx['admitted'] and at % (3 * FIVE) == 0):
            for peer in markets.values():
                recent = peer.continuous_five(at, 7)
                sector_up += bool(recent and recent[-1][3] / recent[0][3] >= 1.01)
        if rebound:
            candidate['five_minute_rebound'][at] = rebound
            if sector_up >= 2:
                candidate['five_minute_sector_rebound'][at] = rebound
        if not ctx['admitted']:
            continue
        for arm, (level, low) in remaining_arm_levels(rows, ctx, at, sector_up).items():
            if max(level, ctx['ema']) < opening <= min(level + ctx['atr'], rows[-1][3] + .5 * ctx['atr']):
                candidate[arm][at] = {'at': at, 'atr': ctx['atr'], 'low': low, 'level': level}
    return candidate


def execution_terms(market, intent, equity, multiplier, model, *, volume=None):
    cfg = market.rule
    at = intent['at']
    opening = float(market.five[at][1])
    if volume is None:
        volume = float(market.five[at - FIVE][5])
    fee = cfg['taker_fee_rate_assumption'] * multiplier
    slip = cfg['adverse_slippage_fraction_assumption'] * multiplier
    entry = opening * (1 + slip)
    atr = intent['atr']
    if 'setup' in intent:
        setup = intent['setup']
        verdict = pullback.evaluate({'family': 'trend_pullback', 'setup': setup}, setup['signal'],
                                    cfg, reference_price=opening, mark_price=opening, fill_price=entry)
        stop = pullback.initial_stop(setup, entry, cfg) if verdict['allowed'] else None
    else:
        floor = entry * cfg['min_stop_fraction']
        distance = max(entry - (intent['low'] - .1 * atr), floor)
        ceiling = min(max(cfg['stop_atr'] * atr, floor), entry * cfg['max_stop_fraction'])
        stop = entry - distance if distance <= ceiling else None
    if not stop or not 0 < stop < entry:
        return None, ('structural_stop_or_fill_price',)
    per_risk = signals.per_unit_stop_risk(entry, stop, fee, slip)
    cap = min(20, .02 * equity)
    if model == 'main_budget':
        plan = budget.stock_plan(cfg, equity=equity, entry=entry, stop=stop, direction=1,
                                 step=market.step, fee_rate=fee, slippage=slip,
                                 maximum_qty=market.max_qty, minimum_qty=market.min_qty,
                                 minimum_notional=market.min_notional, liquidity_qty=.1 * volume)
        if not plan['allowed']:
            return None, plan['reasons']
        if plan['planned_loss_usdt'] > cap:
            return None, ('execution_risk_reserve',)
        qty = plan['quantity']
        per_target = entry * cfg['target_margin_return'] / cfg.get('leverage', 10)
    else:
        leverage = min(cfg.get('leverage', 10), 10)
        raw_qty = min(cap / per_risk, .1 * volume, market.max_qty,
                      equity / (entry / leverage + fee * entry))
        qty = math.floor(raw_qty / market.step) * market.step
        if qty < market.min_qty or qty * entry < market.min_notional:
            return None, ('participation_or_exchange_minimum',)
        per_target = 2 * per_risk
    return {'entry': entry, 'qty': qty, 'stop': stop, 'fee': fee, 'slip': slip,
            'net_target_per_unit': per_target, 'planned_risk': per_risk * qty}, ()


def simulate(market, intents, start, end, multiplier, model, *, bar_step=FIVE, liquidity_at=None):
    cash = peak = INITIAL
    drawdown = 0.0
    trade = None
    cooldown_until = 0
    deals = []
    rejects = Counter()
    funding_index = bisect_left(market.funding_times, start)
    last_close = None

    def settle(price, at, reason):
        nonlocal cash, trade, cooldown_until
        filled = price * (1 - trade['slip'])
        unit = filled * (1 - trade['fee']) - trade['entry'] * (1 + trade['fee'])
        net = (unit - trade['funding_per_unit']) * trade['qty']
        cash += net
        deals.append({**trade, 'exit_ms': at, 'exit_fill': filled, 'reason': reason,
                      'net': net, 'net_r': net / trade['planned_risk']})
        trade = None
        cooldown_until = at + market.rule['cooldown_signal_bars'] * HOUR

    for at in range(start, end, bar_step):
        row = market.five.get(at)
        if not row:
            if trade:
                raise ValueError('Missing five-minute data during a modeled holding period')
            continue
        opening, high, low, close = map(float, row[1:5])
        last_close = close
        while funding_index < len(market.funding) and market.funding[funding_index][0] <= at:
            stamp, rate, mark = market.funding[funding_index]
            if trade and trade['entry_ms'] < stamp:
                trade['funding_per_unit'] += rate * (float(mark) if mark else opening)
            funding_index += 1
        if trade and at >= trade['entry_ms'] + MAX_HOLD:
            settle(opening, at, 'time_exit')
        if not trade and at >= cooldown_until and at in intents and cash > 0:
            if liquidity_at is None:
                terms, reasons = execution_terms(market, intents[at], cash, multiplier, model)
            else:
                terms, reasons = execution_terms(market, intents[at], cash, multiplier, model,
                                                 volume=liquidity_at(at))
            if terms:
                trade = {**terms, 'entry_ms': at, 'opening_quote': opening, 'funding_per_unit': 0.0}
            else:
                rejects.update(reasons)
        if trade:
            quoted_target = (trade['entry'] * (1 + trade['fee']) + trade['funding_per_unit']
                             + trade['net_target_per_unit']) / ((1 - trade['fee']) * (1 - trade['slip']))
            if low <= trade['stop']:
                settle(min(opening, trade['stop']), at, 'stop')
            elif high >= quoted_target:
                settle(quoted_target, at, 'target')
        if trade:
            marked = cash + (close * (1 - trade['slip']) * (1 - trade['fee'])
                             - trade['entry'] * (1 + trade['fee']) - trade['funding_per_unit']) * trade['qty']
        else:
            marked = cash
        peak = max(peak, marked)
        drawdown = max(drawdown, (peak - marked) / peak * 100)
    if trade:
        settle(last_close, end, 'window_exit')
    wins = sum(deal['net'] > 0 for deal in deals)
    return {'n': len(deals), 'wins': wins, 'net_usdt': round(cash-INITIAL, 4),
            'max_drawdown_pct': round(drawdown, 4),
            'net_r': round(sum(deal['net_r'] for deal in deals), 4),
            'hit_target': sum(deal['reason'] == 'target' for deal in deals),
            'rejections': dict(rejects), 'deals': deals}


def label_surges(market, start, end):
    """Ex post labels used only for coverage. First +5% close from a prior 2h low."""
    moves = []
    blocked_until = 0
    for at in range(start + 25*FIVE, end + 1, FIVE):
        if at <= blocked_until:
            continue
        rows = market.continuous_five(at, 25)
        if rows is None:
            continue
        prices = [row[3] for row in rows]
        idx = min(range(24), key=prices.__getitem__)
        low = prices[idx]
        if prices[-1] < 1.05 * low:
            continue
        origin = at - (24 - idx) * FIVE
        already_crossed = any(price >= 1.05*low for price in prices[idx+1:-1])
        if already_crossed:
            continue
        moves.append({'origin_ms': origin, 'cross_ms': at, 'base': low, 'cross': prices[-1]})
        blocked_until = at + 3*HOUR
    return moves


def coverage(moves, entries):
    matches = []
    for move in moves:
        eligible = [row for row in entries if move['origin_ms'] <= row[0] < move['cross_ms']
                    and row[1] <= move['base'] * 1.025]
        if eligible:
            at, price = eligible[0]
            matches.append({'cross_ms': move['cross_ms'], 'entry_ms': at, 'price': price,
                            'lead_min': (move['cross_ms'] - at) // 60_000})
    return {'events': len(moves), 'early': len(matches), 'matches': matches}


def review(snapshot_path, output):
    frozen = snapshot_path.read_bytes()
    source = json.loads(gzip.decompress(frozen))
    markets = {name: Market(name, raw) for name, raw in source['symbols'].items()}
    start = millis(WINDOWS['development'][0])
    end = millis(WINDOWS['nov23_case'][1])
    result = {'snapshot_sha256': hashlib.sha256(frozen).hexdigest(), 'windows': WINDOWS,
              'exploratory_followup_arms': REBOUND_ARMS,
              'created_from_server_utc': utc(source['source_server_time']), 'results': {}}
    for symbol, market in markets.items():
        expected = set(range(start, end, FIVE))
        missing = expected - market.five.keys()
        if missing:
            raise ValueError(f'{symbol}: {len(missing)} missing 5m bars, first {utc(min(missing))}')
        candidates = generate(market, markets, start, end)
        result['results'][symbol] = {}
        for window, (left, right) in WINDOWS.items():
            left, right = millis(left), millis(right)
            moves = label_surges(market, left, right)
            evaluations = {}
            for arm, intents in candidates.items():
                times = [at for at in intents if left <= at < right]
                trigger = [(at, float(market.five[at][1])) for at in times]
                scores = {}
                for model in ('common_2r', 'main_budget'):
                    for cost in (1, 2):
                        score = simulate(market, intents, left, right, cost, model)
                        score['coverage'] = coverage(moves, [(trade['entry_ms'], trade['entry'])
                                                              for trade in score['deals']])
                        scores[f'{model}_{cost}x'] = score
                evaluations[arm] = {'intents': len(times), 'intent_coverage': coverage(moves, trigger),
                                    'cases': scores}
                if window == 'nov23_case':
                    evaluations[arm]['trigger_times'] = times
            result['results'][symbol][window] = {'surges': moves, 'arms': evaluations}
        print(f'{symbol}: evaluated {sum(len(arm) for arm in candidates.values())} entry intents', flush=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if not args.download and args.output is None:
        parser.error('Use --download or supply --output')
    if args.download:
        snapshot(args.snapshot)
    if args.output:
        review(args.snapshot, args.output)


if __name__ == '__main__':
    main()
