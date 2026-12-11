"""Paired archive replay of fixed net100 and smaller depth-supported paper entries."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import research_stock_surge_entries as study
import research_stock_surge_minutes as minute
import research_surge_book_audit as audit
import run_parallel_simulation as paper
import main_stock_execution_guard as guard
import trade_profit_budget as budget
from download_stock_swing_snapshot import millis

W = {
    'october': ('2026-10-24T00:00:00+08:00', '2026-11-01T00:00:00+08:00'),
    'november_a': ('2026-11-09T00:00:00+08:00', '2026-11-16T00:00:00+08:00'),
    'november_b': ('2026-11-16T00:00:00+08:00', '2026-11-23T18:00:00+08:00'),
    'nov23_case': minute.WINDOWS['nov23_case'],
    'nov24_26': minute.WINDOWS['nov24_26'],
}
CAPTURE_END = millis(W['nov24_26'][1])
SIGNALS = ('original_5m', 'rolling_5m')
MODELS = ('fixed100', 'capacity_fallback')
CASES = {'normal': (1, 0), 'double': (2, 0), 'double_lag1': (2, minute.MINUTE)}
MAX_WAIT = audit.MAX_QUOTE_WAIT_MS


def candidates(market, bars, left, right):
    inputs = {arm: {} for arm in SIGNALS}
    for at in range(left, right, minute.MINUTE):
        ctx = market.hourly_context(at//study.HOUR*study.HOUR)
        if not ctx or not ctx['active'] or not market.entry_allowed_at(at):
            continue
        # Avoid any short-interval lookback spanning the SNDK split/reopen.
        if not market.continuous_five(at//study.FIVE*study.FIVE, 26):
            continue
        if intent := minute.rebound_intent(bars, at, 5, 1, ctx['atr']):
            inputs['rolling_5m'][at] = intent
        if at % study.FIVE:
            continue
        prefix = market.continuous_five(at, 51)
        if not prefix:
            continue
        opening = market.five_values[at][0]
        signal = study.rebound_intent(prefix, at=at, opening=opening, atr=ctx['atr'])
        if signal:
            base = min(row[3] for row in prefix[-13:-2])
            inputs['original_5m'][at] = {
                **signal, 'max_quote': min(base*1.025, prefix[-1][3]+.35*ctx['atr'])}
    return inputs


def ranges_around(times, cutoff):
    merged = []
    for start in sorted(set(times)):
        end = min(start + study.MAX_HOLD + 30*minute.MINUTE, cutoff)
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def compact(row):
    keys = ('book', 'mark', 'errors', 'stock_event_risk', 'preceding_candles_5m')
    reduced = {key: row[key] for key in keys if key in row}
    if book := row.get('book'):
        reduced['book'] = dict(book)
        for side in ('bids', 'asks'):
            if levels := book.get(side):
                best = float(levels[0][0])
                reduced['book'][side] = [level for level in levels if abs(float(level[0])/best-1) <= .00501]
    if 'preceding_candles_5m' in reduced:
        reduced['preceding_candles_5m'] = reduced['preceding_candles_5m'][-2:]
    return reduced


def extract(minute_path, context_path, output, *, windows=None):
    if output.exists():
        raise FileExistsError(output)
    per_symbol = audit.load(minute_path, True)['symbols']
    source = audit.load(context_path, True)['symbols']
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, 'xt', encoding='utf-8', compresslevel=3) as stream:
        for name, account in audit.ACCOUNTS.items():
            market = study.Market(name, source[name])
            bars = minute.MinuteBars(per_symbol[name])
            path = audit.MAIN/account/'observations.jsonl'
            for window, dates in (W if windows is None else windows).items():
                left, right = map(millis, dates)
                signals = candidates(market, bars, left, right)
                segments = ranges_around((t for entries in signals.values() for t in entries),
                                         min(right+study.MAX_HOLD+30*minute.MINUTE, CAPTURE_END))
                sample = [(at, compact(row)) for start,end in segments for at,row in audit.observations(path,start,end)]
                stream.write(json.dumps({'symbol': name, 'window': window, 'left': left, 'right': right,
                                         'source_log_size': path.stat().st_size, 'segments': segments,
                                         'surges': study.label_surges(market, left, right),
                                         'signals': signals, 'observed': sample}, separators=(',', ':'))+'\n')
                print(name, window, sum(map(len, signals.values())), 'signals;', len(sample), 'archive rows', flush=True)


def entry(market, at, row, equity, intent, multiplier, model):
    if (row.get('stock_event_risk') or {}).get('allowed') is False:
        return {'status': 'recorded_event_block'}
    book = row.get('book') or {}
    if not book.get('bids') or not book.get('asks'):
        return {'status': 'source_unavailable', 'reasons': ['missing_depth']}
    if intent.get('watch'):
        mark = row.get('mark') or {}
        try:
            price = float(mark['markPrice'])
            observed_after_setup = min(int(book.get('T') or book['E']), int(mark['time'])) >= intent['at']
        except (KeyError, TypeError, ValueError, OverflowError):
            return {'status': 'awaiting_breakout_confirmation'}
        if not observed_after_setup or not math.isfinite(price) or price < intent['level']:
            return {'status': 'awaiting_breakout_confirmation'}
    if 'trigger_book_time' in intent:
        try:
            at_book = int(book.get('T') or book['E'])
        except (KeyError, TypeError, ValueError, OverflowError):
            return {'status': 'source_unavailable', 'reasons': ['invalid_book_clock']}
        if (at <= intent['at'] or at_book <= intent['trigger_book_time']
                or (book.get('lastUpdateId') or at_book) == intent['trigger_book_id']):
            return {'status': 'waiting_for_new_book'}
    direction = intent.get('direction', 1)
    trial = audit.execution(market, at, {**row, 'equity': equity}, intent, multiplier=multiplier)
    fraction = intent.get('probe_fraction')
    if trial['status'] == 'book_simulatable':
        raw_fill = trial['price']/(1+direction*market.rule['adverse_slippage_fraction_assumption']*multiplier)
        if not intent['level'] <= raw_fill <= intent['max_quote']:
            return {**trial, 'status': 'fill_outside_entry_band', 'reasons': ['fill_outside_entry_band']}
        if fraction is None:
            return trial
        if type(fraction) not in (int,float) or not 0 < fraction < 1:
            return {'status': 'invalid_probe_fraction'}
        demand = trial['qty']*fraction
        failure = {**trial, 'status': 'probe_size_rejected', 'reasons': ['probe_size_rejected']}
    else:
        if model != 'capacity_fallback' or fraction is not None:
            return trial
        reasons = set(trial.get('reasons', ()))
        capacity_reasons = {'required_quantity_exceeds_liquidity_cap', 'partial_entry_depth',
                            'main_execution_reverse_depth_insufficient'}
        if not reasons or not reasons <= capacity_reasons:
            return trial
        demand = trial.get('required_qty') or trial.get('requested_qty') or trial.get('qty')
        failure = trial
    cfg = dict(market.rule)
    cfg['taker_fee_rate_assumption'] *= multiplier
    cfg['adverse_slippage_fraction_assumption'] *= multiplier
    slip = cfg['adverse_slippage_fraction_assumption']
    if not demand:
        return failure
    book = row['book']
    volume = trial['previous_five_volume']
    requested = paper.floor_qty(min(demand, .1*volume), market.step)
    buy = paper.book_fill(book, direction*requested, market.step, slip) if requested > 0 else {'qty': 0}
    sell = paper.book_fill(book, -direction*buy['qty'], market.step, slip) if buy['qty'] else {'qty': 0}
    qty = min(buy['qty'], sell['qty'])
    if not qty or qty < market.min_qty:
        return failure
    if qty < buy['qty']:
        buy = paper.book_fill(book, direction*qty, market.step, slip)
    entry_price = buy['price']
    stop = audit.stop_for(intent, entry_price, cfg)
    if stop is None or not intent['level'] <= entry_price/(1+direction*slip) <= intent['max_quote']:
        return failure
    plan = budget.stock_plan(cfg, equity=equity, entry=entry_price, stop=stop, step=market.step,
                             direction=direction, maximum_qty=market.max_qty, minimum_qty=market.min_qty,
                             minimum_notional=market.min_notional, liquidity_qty=.1*volume,
                             actual_qty=buy['qty'], funding_debit_per_unit=trial.get('funding_reserve_per_unit', 0.))
    if (plan.get('status') == 'unavailable'
            or set(plan.get('reasons', ())) - {'actual_quantity_below_net_profit_goal'}):
        return failure
    # The experiment only removes the absolute profit floor. It still calls
    # the actual reserve, adverse basis and reverse-depth checks on this size.
    check = guard.entry_decision(cfg, {**plan, 'allowed': True}, direction=direction,
                                 mark_price=trial['mark'], exit_fill=sell)
    if not check['allowed']:
        return {**trial, 'status': 'fallback_risk_or_depth', 'reasons': check['reasons']}
    return {**trial, 'status': 'book_simulatable', 'reasons': [], 'price': entry_price,
            'qty': buy['qty'], 'stop': stop, 'reduced': True,
            'planned_risk': check['planned_loss_usdt'], 'from_required_qty': demand}


@dataclass
class Trade:
    signal: int
    opened: int
    entry: float
    qty: float
    left: float
    stop: float
    fee: float
    slip: float
    target: float
    reduced: bool
    funding: float = 0.
    proceeds: float = 0.
    pending: str | None = None
    last_exit_book: int | None = None
    planned_risk: float = 0.
    peak_net: float = 0.
    direction: int = 1
    entry_funding_reserve: float = 0.
    exit_ready_at: int = 0
    exit_trigger_book: int | str | None = None
    remaining_funding: float = 0.
    trim_ready_at: int | None = None
    trim_trigger_book: int | str | None = None
    trim_filled: float = 0.
    trim_net: float = 0.
    max_hold_ms: int = study.MAX_HOLD
    priority_signal: int | None = None
    priority_expires: int = 0
    handoff_entry: bool = False
    net_order_qty: float = 0.
    promotion: dict | None = None
    opening_book: tuple | None = None
    basis_retry_at: int | None = None

    def value(self, quote):
        return (self.proceeds + self.left*quote*(self.direction-self.fee)
                - self.entry*self.qty*(self.direction+self.fee) - self.funding)

    def remainder_value(self, quote):
        return self.left*(quote*(self.direction-self.fee)-self.entry*(self.direction+self.fee))-self.remaining_funding

    def apply_exit(self, fill, step, book_id):
        self.last_exit_book = book_id
        self.proceeds += fill['qty']*fill['price']*(self.direction-self.fee)
        remaining = paper.floor_qty(self.left-fill['qty']+1e-12, step)
        self.remaining_funding *= remaining/self.left
        self.left = remaining

    def protect_trimmed_remainder(self):
        close_price = (self.entry*(self.direction+self.fee)+self.remaining_funding/self.left)/(self.direction-self.fee)
        trigger = close_price/(1-self.direction*self.slip)
        if self.direction*(trigger-self.stop) > 0:
            self.stop = trigger


def valid_exit(at, row, direction=1):
    book, mark = row.get('book'), row.get('mark')
    errors = row.get('errors') or {}
    if (not book or not book.get('bids' if direction == 1 else 'asks')
            or not mark or errors.get('book') or errors.get('mark')):
        return False
    try:
        paper.fresh(book.get('T') or book['E'], at)
        paper.fresh(mark['time'], at)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def next_core_signal(core_signals, at, trade, side_overrides, default_entry, delay, mode, max_wait, *, same_side=False):
    end = at if mode == 'on_alert' else at-delay
    start = max(trade.opened,at-delay-max_wait)
    for signal_at, side in core_signals[bisect_right(core_signals,(start, 1)):bisect_right(core_signals,(end, 1))]:
        if side == (trade.direction if same_side else -trade.direction):
            _,wait,deadlines = side_overrides.get(side,default_entry)
            expires = min(signal_at+delay+wait,deadlines.get(signal_at,float('inf')))
            if at < expires:
                return signal_at,expires
    return None


def net_reversal(market, at, row, equity, trade, close_fill, intent, multiplier, model):
    """Use one book prefix, then price and re-admit only the incremental opening quantity."""
    settled_equity = equity+trade.value(close_fill['price'])
    if settled_equity <= 0:
        return {'status':'net_reversal_insufficient_equity'}
    trial = entry(market,at,row,settled_equity,intent,multiplier,model)
    if trial['status'] != 'book_simulatable':
        return trial
    side = -trade.direction
    cfg = dict(market.rule)
    cfg['taker_fee_rate_assumption'] *= multiplier
    cfg['adverse_slippage_fraction_assumption'] *= multiplier
    slip = cfg['adverse_slippage_fraction_assumption']
    book, volume = row['book'],trial['previous_five_volume']
    requested = min(trade.left+trial['qty'],.1*volume,market.max_qty)
    joint = paper.book_fill(book,side*requested,market.step,slip)
    qty = paper.floor_qty(joint['qty']-trade.left+1e-12,market.step)
    if qty < market.min_qty or (qty < trial['qty'] and model != 'capacity_fallback'):
        return {'status':'net_reversal_shared_depth'}
    price = (joint['qty']*joint['price']-trade.left*close_fill['price'])/qty
    if not intent['level'] <= price/(1+side*slip) <= intent['max_quote']:
        return {'status':'net_reversal_entry_band'}
    stop = audit.stop_for(intent,price,cfg)
    if stop is None:
        return {'status':'net_reversal_stop_width'}
    reserve = trial.get('funding_reserve_per_unit',0.)
    plan = budget.stock_plan(cfg,equity=settled_equity,entry=price,stop=stop,step=market.step,
                             direction=side,maximum_qty=market.max_qty,minimum_qty=market.min_qty,
                             minimum_notional=market.min_notional,liquidity_qty=.1*volume,
                             actual_qty=qty,funding_debit_per_unit=reserve)
    exempt = {'actual_quantity_below_net_profit_goal'} if model == 'capacity_fallback' and (qty < trial['qty'] or trial.get('reduced')) else set()
    if plan['status']=='unavailable' or set(plan.get('reasons',()))-exempt:
        return {'status':'net_reversal_risk_budget','reasons':plan.get('reasons',[])}
    reverse = paper.book_fill(book,-side*qty,market.step,slip)
    check = guard.entry_decision(cfg,{**plan,'allowed':True},direction=side,
                                 mark_price=trial['mark'],exit_fill=reverse)
    if not check['allowed']:
        return {'status':'net_reversal_execution_guard','reasons':check['reasons']}
    return {**trial,'price':price,'qty':qty,'stop':stop,'planned_risk':check['planned_loss_usdt'],
            'reduced':trial.get('reduced',False) or qty<trial['qty'],'net_order_qty':joint['qty']}


def open_trade(signal_time, at, side, intent, attempt, cfg, multiplier, *, handoff=False):
    qty,price = attempt['qty'],attempt['price']
    target = qty*price*cfg['target_margin_return']/cfg.get('leverage',10)
    return Trade(signal_time,at,price,qty,qty,attempt['stop'],
                 cfg['taker_fee_rate_assumption']*multiplier,cfg['adverse_slippage_fraction_assumption']*multiplier,
                 target,attempt.get('reduced',False),planned_risk=attempt.get('planned_risk') or 0.,
                 entry_funding_reserve=qty*attempt.get('funding_reserve_per_unit',0.),
                 max_hold_ms=intent.get('max_hold_ms',study.MAX_HOLD),handoff_entry=handoff,
                 net_order_qty=attempt.get('net_order_qty',0.),direction=side)


def promote_long(market, at, row, equity, trade, intent, multiplier, close_price):
    """Top up one intact long to its independently admitted core quantity."""
    available = equity + min(0., trade.value(close_price))
    if available <= 0 or trade.direction != 1 or trade.left != trade.qty or trade.promotion:
        return 'ineligible'
    book = row['book']
    book_time = int(book.get('T') or book['E'])
    if book_time < intent['at'] or (trade.opening_book and
            (book_time <= trade.opening_book[0] or (book.get('lastUpdateId') or book_time) == trade.opening_book[1])):
        return 'waiting_for_new_book'
    trial = entry(market, at, row, available, intent, multiplier, 'fixed100')
    if trial['status'] != 'book_simulatable':
        return trial['status']
    total = trial['qty']
    add = paper.floor_qty(total-trade.qty+1e-12, market.step)
    if add < market.min_qty or add <= 0:
        return 'minimum_quantity'
    buy = paper.book_fill(row['book'], add, market.step, trade.slip)
    if buy['qty'] != add or add*buy['price'] < market.min_notional:
        return 'incremental_depth_or_notional'
    price = buy['price']
    if not intent['level'] <= price/(1+trade.slip) <= intent['max_quote']:
        return 'incremental_price_band'
    cfg = {**market.rule, 'taker_fee_rate_assumption': trade.fee,
           'adverse_slippage_fraction_assumption': trade.slip}
    core_stop = audit.stop_for(intent, price, cfg)
    if core_stop is None:
        return 'core_stop_width'
    stop = max(core_stop, trade.stop)
    if stop >= trial['mark']:
        return 'stop_already_triggered'
    reserved = max(trade.entry_funding_reserve + add*trial.get('funding_reserve_per_unit', 0.),
                   total*trial.get('funding_reserve_per_unit', 0.))
    # Charge the whole quantity at the worse basis and retain the original funding reserve.
    risk_entry = max(price, trade.entry)
    plan = budget.stock_plan(cfg, equity=available, entry=risk_entry, stop=stop, step=market.step,
                             direction=1, maximum_qty=market.max_qty, minimum_qty=market.min_qty,
                             minimum_notional=market.min_notional, liquidity_qty=.1*trial['previous_five_volume'],
                             actual_qty=total, funding_debit_per_unit=(reserved+max(0.,trade.funding))/total)
    if not plan.get('allowed'):
        return 'combined_budget:' + ','.join(plan.get('reasons', []))
    reverse = paper.book_fill(row['book'], -total, market.step, trade.slip)
    check = guard.entry_decision(cfg, plan, direction=1, mark_price=trial['mark'], exit_fill=reverse)
    if not check['allowed']:
        return 'combined_guard:' + ','.join(check['reasons'])
    trade.promotion = {'signal_ms':intent['at'], 'at':at, 'first_price':trade.entry, 'first_qty':trade.qty,
                       'add_price':price, 'add_qty':add, 'total_qty':total, 'prior_stop':trade.stop, 'stop':stop,
                       'stress_loss':check['stress_loss_usdt'], 'loss_budget':check['nominal_loss_budget_usdt']}
    trade.entry = (trade.entry*trade.qty + price*add)/total
    trade.qty = trade.left = total
    trade.stop = stop
    trade.planned_risk = check['planned_loss_usdt']
    trade.entry_funding_reserve = reserved
    trade.target = total*risk_entry*cfg['target_margin_return']/cfg.get('leverage',10)
    return 'added'


def simulate(market, captured, arm, model, multiplier, delay, *, exit_policy=None,
             quote_window_ms=MAX_WAIT, signal_deadlines=None, entry_by_side=None,
             discretionary_exit_delay_ms=0, trim_multiple=None, trim_fraction=.5, protect_remainder=False,
             probe_priority=None):
    intents = {int(t): row for t, row in captured['signals'][arm].items()}
    signals = sorted(intents)
    default_entry = (model, quote_window_ms, signal_deadlines or {})
    entry_by_side = entry_by_side or {}
    max_quote_window = max((quote_window_ms, *(value[1] for value in entry_by_side.values())))
    core_signals = [(at,intents[at].get('direction',1)) for at in signals
                    if probe_priority and 'probe_fraction' not in intents[at]]
    equity = high = study.INITIAL
    drawdown = 0.
    trade = None
    cooldown = 0
    handoff = None
    pending_basis = {}
    canceled_basis = set()
    rejects = Counter()
    dealt = []
    last_mark = None
    funding_index = bisect_left(market.funding_times, captured['left'])
    cfg = market.rule
    for at, row in captured['observed']:
        if pending_basis:
            bid = float(row['book']['bids'][0][0]) if valid_exit(at,row,1) else None
            for t in list(pending_basis):
                if (at >= t+15*minute.MINUTE or (bid is not None and bid < intents[t]['low'])
                        or (row.get('stock_event_risk') or {}).get('allowed') is False):
                    del pending_basis[t]
                    canceled_basis.add(t)
        mark = row.get('mark')
        mark_price = float(mark['markPrice']) if mark else None
        while funding_index < len(market.funding) and market.funding[funding_index][0] <= at:
            ts, rate, reference = market.funding[funding_index]
            if trade and trade.opened < ts and trade.left:
                debit = trade.direction*rate*trade.left*(float(reference) if reference else last_mark or trade.entry)
                trade.funding += debit
                trade.remaining_funding += debit
            funding_index += 1
        if mark_price and not (row.get('errors') or {}).get('mark'):
            last_mark = mark_price
        if trade:
            pending_priority = trade.pending == 'core_priority_exit' and trade.left == trade.qty
            if pending_priority and at >= trade.priority_expires:
                trade.pending = None
                trade.exit_ready_at = 0
                trade.exit_trigger_book = None
                trade.priority_signal = None
                pending_priority = False
            if protect_remainder and trade.trim_filled:
                trade.protect_trimmed_remainder()
            if mark and not (row.get('errors') or {}).get('mark'):
                try:
                    paper.fresh(mark['time'], at)
                except (KeyError, TypeError, ValueError):
                    pass
                else:
                    if trade.direction*(mark_price-trade.stop) <= 0 and (not trade.pending or trade.exit_trigger_book is not None or pending_priority):
                        trade.pending = 'stop'
                        trade.exit_ready_at = 0
                        trade.exit_trigger_book = None
            if at >= min(trade.opened+trade.max_hold_ms, captured['right']) and (not trade.pending or trade.exit_trigger_book is not None or pending_priority):
                trade.pending = 'time_or_window_exit'
                trade.exit_ready_at = 0
                trade.exit_trigger_book = None
            if probe_priority and not trade.pending and not trade.promotion and 'probe_fraction' in intents[trade.signal]:
                priority = next_core_signal(core_signals,at,trade,entry_by_side,default_entry,
                                            delay,probe_priority,max_quote_window)
                if priority:
                    trade.priority_signal,trade.priority_expires = priority
                    trade.pending = 'core_priority_exit'
                    trade.exit_ready_at = at+discretionary_exit_delay_ms
                    if discretionary_exit_delay_ms and (observed_book:=row.get('book')):
                        trade.exit_trigger_book = observed_book.get('lastUpdateId') or observed_book.get('T') or observed_book.get('E')
            if valid_exit(at, row, trade.direction):
                book = row['book']
                book_id = book.get('lastUpdateId') or book.get('T') or book.get('E')
                fill = paper.book_fill(book, -trade.direction*trade.left, market.step, trade.slip)
                full = fill['qty'] >= trade.left
                executable = trade.value(fill['price']) if full else None
                target = executable is not None and executable >= trade.target
                if full and trade.trim_filled:
                    target = trade.remainder_value(fill['price']) >= trade.target*trade.left/trade.qty
                if executable is not None:
                    trade.peak_net = max(trade.peak_net, executable)
                    if exit_policy and not trade.pending:
                        trade.pending = exit_policy(trade, at, executable)
                if discretionary_exit_delay_ms and not trade.exit_ready_at and (trade.pending not in (None, 'stop', 'time_or_window_exit') or (target and not trade.pending)):
                    trade.pending = trade.pending or 'target'
                    trade.exit_ready_at = at+discretionary_exit_delay_ms
                    trade.exit_trigger_book = book_id
                ready = at >= trade.exit_ready_at and (trade.exit_trigger_book is None or book_id != trade.exit_trigger_book)
                if fill['qty'] > 0 and ready and (trade.pending or target) and book_id != trade.last_exit_book:
                    reversal = None
                    if (probe_priority=='net_reversal' and full and trade.pending=='core_priority_exit'
                            and at<trade.priority_expires):
                        priority_intent = intents[trade.priority_signal]
                        priority_model = entry_by_side.get(-trade.direction,default_entry)[0]
                        attempt = net_reversal(market,at,row,equity,trade,fill,priority_intent,multiplier,priority_model)
                        if attempt['status']=='book_simulatable':
                            reversal = open_trade(trade.priority_signal,at,-trade.direction,priority_intent,
                                                  attempt,cfg,multiplier,handoff=True)
                        else:
                            rejects.update(['net_reversal:'+attempt['status']])
                    trade.exit_trigger_book = None
                    trade.apply_exit(fill, market.step, book_id)
                    if trade.left <= 0:
                        net = trade.value(0)
                        equity += net
                        dealt.append({'signal_ms': trade.signal, 'entry_ms': trade.opened,
                                      'exit_ms': at, 'entry': trade.promotion['first_price'] if trade.promotion else trade.entry, 'qty': trade.qty,
                                      **({'promotion':trade.promotion,'average_entry':trade.entry} if trade.promotion else {}),
                                      **({'basis_retry_at':trade.basis_retry_at} if trade.basis_retry_at is not None else {}),
                                      'exit_reason': trade.pending or 'target', 'reduced': trade.reduced,
                                      'peak_net': trade.peak_net, 'planned_risk': trade.planned_risk,
                                      'direction': trade.direction,
                                      'entry_funding_reserve': trade.entry_funding_reserve,
                                      'funding_debit': trade.funding,
                                      'trim_filled': trade.trim_filled, 'trim_net': trade.trim_net,
                                      'max_hold_ms': trade.max_hold_ms,
                                      'priority_signal': trade.priority_signal if trade.pending=='core_priority_exit' else None,
                                      'handoff_entry': trade.handoff_entry,
                                      'net_order_qty': trade.net_order_qty,
                                      'net': net})
                        if reversal is None and trade.pending == 'core_priority_exit' and at < trade.priority_expires:
                            handoff = (trade.priority_signal,trade.priority_expires,at,book_id,int(book.get('T') or book['E']))
                        trade = reversal
                        cooldown = at + cfg['cooldown_signal_bars']*study.HOUR
                elif trim_multiple is not None and not trade.pending and not target and trade.trim_ready_at != -1:
                    if trade.trim_ready_at is None and executable is not None and 0 < trade.planned_risk*trim_multiple <= executable:
                        trade.trim_ready_at = at+discretionary_exit_delay_ms
                        trade.trim_trigger_book = book_id if discretionary_exit_delay_ms else None
                    if (trade.trim_ready_at is not None and at >= trade.trim_ready_at
                            and book_id != trade.trim_trigger_book and book_id != trade.last_exit_book):
                        trade.trim_ready_at = -1  # One IOC attempt; any unfilled trim quantity is cancelled.
                        quantity = paper.floor_qty(trade.left*trim_fraction, market.step)
                        if quantity >= market.min_qty and trade.left-quantity >= market.min_qty-1e-12:
                            piece = paper.book_fill(book, -trade.direction*quantity, market.step, trade.slip)
                            if piece['qty'] >= market.min_qty:
                                trade.trim_filled = piece['qty']
                                trade.trim_net = piece['qty']*trade.remainder_value(piece['price'])/trade.left
                                trade.apply_exit(piece, market.step, book_id)
                elif (not trade.pending and not target and full and not trade.promotion
                      and intents[trade.signal].get('allow_promotion')):
                    candidate = next_core_signal(core_signals, at, trade, entry_by_side, default_entry,
                                                 delay, probe_priority, max_quote_window, same_side=True)
                    if candidate:
                        status = promote_long(market, at, row, equity, trade, intents[candidate[0]],
                                              multiplier, fill['price'])
                        if status != 'added':
                            rejects.update(['promotion:'+status])
        if handoff and at >= handoff[1]:
            handoff = None
        if not trade and at < captured['right'] and equity > 0 and (at >= cooldown or handoff):
            lo = bisect_right(signals, at-delay-max_quote_window)
            hi = bisect_right(signals, at-delay)
            for t in signals[lo:hi]:
                priority_entry = handoff is not None and t == handoff[0]
                if at < cooldown and not priority_entry:
                    continue
                side = intents[t].get('direction', 1)
                entry_model, wait, deadlines = entry_by_side.get(side, default_entry)
                if at >= t+delay+wait or at >= deadlines.get(t, float('inf')):
                    continue
                intent = intents[t]
                if priority_entry:
                    released_at, previous_id, previous_book_time = handoff[2:]
                    if at <= released_at:
                        continue
                    intent = {**intent,'trigger_book_id':previous_id,
                              'trigger_book_time':max(previous_book_time,intent.get('trigger_book_time',0))}
                attempt = entry(market, at, row, equity, intent, multiplier, entry_model)
                if attempt['status'] != 'book_simulatable':
                    rejects.update(attempt.get('reasons') or [attempt['status']])
                    if (intent.get('basis_retry') and t not in canceled_basis and not priority_entry and
                            attempt.get('reasons') == ['book_mark_basis'] and attempt['bid'] >= intent['low']):
                        b = row['book']
                        stamp = int(b.get('T') or b['E'])
                        pending_basis.setdefault(t,(at,stamp,b.get('lastUpdateId') or stamp))
                    continue
                trade = open_trade(t,at,side,intent,attempt,cfg,multiplier,handoff=priority_entry)
                if intent.get('allow_promotion'):
                    book_time = int(row['book'].get('T') or row['book']['E'])
                    trade.opening_book = (book_time, row['book'].get('lastUpdateId') or book_time)
                handoff = None
                break
            if not trade and not handoff and at >= cooldown:
                for t in list(reversed(pending_basis)):
                    if at < t+delay+quote_window_ms:
                        continue
                    since, stamp, identity = pending_basis[t]
                    intent = {**intents[t],'trigger_book_time':stamp,'trigger_book_id':identity}
                    if intent['basis_retry'] == 'reserve':
                        intent = {**intent,'funding_reserve':True}
                    attempt = entry(market,at,row,equity,intent,multiplier,model)
                    if attempt['status'] != 'book_simulatable':
                        rejects.update('basis_retry:'+reason for reason in
                                       (attempt.get('reasons') or [attempt['status']]))
                        continue
                    if attempt['mark'] <= attempt['stop']:
                        rejects.update(['basis_retry:stop_already_triggered'])
                        canceled_basis.add(t)
                        del pending_basis[t]
                        continue
                    trade = open_trade(t,at,1,intent,attempt,cfg,multiplier)
                    trade.basis_retry_at = since
                    break
        if trade and pending_basis:
            pending_basis.clear()
        marked = equity + (trade.value((last_mark or trade.entry)*(1-trade.direction*trade.slip)) if trade else 0.)
        high = max(high, marked)
        drawdown = max(drawdown, (high-marked)/high*100)
    fills = [(d['entry_ms'], d['entry']) for d in dealt]
    if trade:
        fills.append((trade.opened, trade.promotion['first_price'] if trade.promotion else trade.entry))
    unclosed = vars(trade).copy() if trade else None
    if trade and trade.promotion:
        unclosed.update(entry=trade.promotion['first_price'], average_entry=trade.entry)
    return {'trades': dealt, 'coverage': study.coverage(captured['surges'], fills),
            'unclosed': unclosed, 'closed_net': equity-study.INITIAL,
            'net_marked': marked-study.INITIAL if captured['observed'] else 0.,
            'max_drawdown_pct': drawdown, 'rejections': dict(rejects)}


def summary(details, windows):
    sets = [data[w] for data in details.values() for w in windows]
    combined = {}
    for arm in SIGNALS:
        combined[arm] = {}
        for model in MODELS:
            combined[arm][model] = {}
            for case in CASES:
                rows = [record['results'][arm][model][case] for record in sets]
                deals = [deal for row in rows for deal in row['trades']]
                leads = [hit['lead_min'] for row in rows for hit in row['coverage']['matches']]
                shrunk = [d for d in deals if d['reduced']]
                combined[arm][model][case] = {
                    'closed': len(deals), 'closed_net': round(sum(r['closed_net'] for r in rows), 4),
                    'net_marked': round(sum(r['net_marked'] for r in rows), 4),
                    'closed_net_without_best': round(sum(r['closed_net'] for r in rows)
                                                     - max((d['net'] for d in deals), default=0), 4),
                    'reduced': len(shrunk), 'reduced_net': round(sum(d['net'] for d in shrunk), 4),
                    'open_at_cutoff': sum(r['unclosed'] is not None for r in rows),
                    'early': len(leads), 'median_lead_min': median(leads) if leads else None,
                    'max_drawdown_pct': round(max(r['max_drawdown_pct'] for r in rows), 4),
                }
    return {'windows': windows, 'surges': sum(r['surges'] for r in sets),
            'observation_rows': sum(r['rows'] for r in sets), 'models': combined}


def review(archive, context, output):
    source = audit.load(context, True)['symbols']
    markets = {name: study.Market(name, data) for name, data in source.items()}
    details = {name: {} for name in source}
    with gzip.open(archive, 'rt', encoding='utf-8') as handle:
        for line in handle:
            captured = json.loads(line)
            name, window = captured['symbol'], captured['window']
            market = markets[name]
            results = {arm: {model: {case: simulate(market, captured, arm, model, *params)
                                     for case,params in CASES.items()} for model in MODELS}
                       for arm in SIGNALS}
            details[name][window] = {'rows': len(captured['observed']), 'surges': len(captured['surges']),
                                     'results': results,
                                     'signals': {arm: len(items) for arm,items in captured['signals'].items()}}
            print('Scored', name, window, flush=True)
    subsets = [(w,) for w in W] + [('october','november_a','november_b')]
    with archive.open('rb') as handle:
        evidence = hashlib.file_digest(handle, 'sha256').hexdigest()
    result = {'mode': 'offline_orderbook_replay', 'places_orders': False,
              'archive_sha256': evidence, 'windows': W,
              'summary': {'_'.join(s): summary(details, s) for s in subsets}}
    with output.open('x', encoding='utf-8') as handle:
        json.dump({**result, 'details': details}, handle, indent=2, allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('context', type=Path)
    parser.add_argument('--minutes', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.minutes and not args.output:
        parser.error('Use --minutes to extract, or --output to score')
    if args.minutes:
        extract(args.minutes, args.context, args.archive)
    if args.output:
        review(args.archive, args.context, args.output)
