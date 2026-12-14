#!/usr/bin/env python3
"""Four segregated forward paper accounts. Public GETs only; no order API."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from process_lock import exclusive_process_lock
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import threading
import time
from urllib.parse import urlencode

import requests

import backtest_stock_swing_120 as arithmetic
from binance_terminal_client import BinanceTerminalClient
import decision_runtime
import execution_entry_gate
import market_data_runtime
import btc_entry_timing
import btc_pullback_entry
import stock_entry_timing
import stock_event_risk
import simulation_risk_monitor
import stock_swing_profiles
import stock_swing_signals as signals
import stock_profit_exits as profit_exits
import stock_trend_exits as trend_exits
import stock_entry_quality as entry_quality
import stock_swing_confirmation as swing_confirmation
import stock_research_entry_policy as entry_policy
from public_request_deadline import PublicRequestDeadline
from public_transport import (InvalidPublicResponse, PublicCurlError, PublicTransportError,
                              public_curl_environment, safe_transport_error)
from trading_execution import SimulationAccount, execute_report, read_json, write_json, profit_reentry_blocked

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'config/parallel_simulation_plan_20261005.json'
FOUR_HOURS = 14_400_000
FIVE_MINUTES = 300_000
SIGNAL_INTERVALS = {'5m': FIVE_MINUTES, '15m': 900_000, '30m': 1_800_000,
                    '1h': 3_600_000, '4h': FOUR_HOURS}
STOP = threading.Event()


def now_ms():
    return int(time.time() * 1000)


def journal(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def floor_qty(qty, step):
    unit = Decimal(str(step))
    return float((Decimal(str(qty)) / unit).to_integral_value(rounding=ROUND_DOWN) * unit)


def fresh(timestamp, reference, limit=60_000):
    if not -5_000 <= reference - int(timestamp) <= limit:
        raise ValueError('Stale or future market observation')


class PublicClockValidationError(ValueError):
    """Fixed diagnostic reason; the established clock admission stays unchanged."""
    def __init__(self, message, reason_code):
        super().__init__(message)
        self.reason_code = reason_code


def public_response_code(payload):
    """Keep valid API error handling, route malformed codes through fallback."""
    if not isinstance(payload, dict):
        return 0
    try:
        return int(payload.get('code', 0))
    except (TypeError, ValueError, OverflowError):
        raise InvalidPublicResponse('Invalid public API response code',
                                    reason_code='api_code_invalid') from None


def verified_public_clock(payload, started, received):
    """Validate the successful network sample, never an earlier failed attempt.

    Receipt timing is captured by the transport worker before a shared read is
    returned. A joined caller must not make that observation younger. Venues
    without transport metadata retain the original outer-call timing checks.
    """
    if not isinstance(payload, dict):
        raise PublicClockValidationError('Invalid public exchange clock', 'clock_payload_invalid')
    timestamp = payload.get('serverTime')
    if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp <= 0:
        raise PublicClockValidationError('Invalid public exchange clock', 'clock_timestamp_invalid')
    timing = payload.get('_public_clock_timing')
    if '_public_clock_timing' in payload:
        if (not isinstance(timing, dict) or set(timing) != {
                'started_monotonic', 'received_monotonic', 'transport'}
                or timing['transport'] not in ('requests', 'curl')):
            raise PublicClockValidationError('Invalid public clock timing', 'clock_timing_invalid')
        sample_started, sample_received = timing['started_monotonic'], timing['received_monotonic']
    else:
        sample_started, sample_received = started, received
    values = (sample_started, sample_received, received)
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in values):
        raise PublicClockValidationError('Invalid public clock timing', 'clock_timing_invalid')
    if not sample_started <= sample_received <= received:
        raise PublicClockValidationError('Invalid public clock timing', 'clock_timing_invalid')
    roundtrip = sample_received - sample_started
    if roundtrip > 5:
        raise PublicClockValidationError('Exchange clock roundtrip exceeded five seconds',
                                         'clock_roundtrip_exceeded')
    if received - sample_received > 15:
        raise PublicClockValidationError('Stale public exchange clock receipt', 'clock_receipt_stale')
    return timestamp, sample_received, roundtrip


def stock_signal_observation(diagnostics, raw_signal, research_rejection):
    """Add signal-only evidence; this never grants execution admission."""
    return {**diagnostics, 'schema_version': 1, 'decision_scope': 'signal_candidate_only',
            'legacy_raw_signal_stage': 'after_confirmation_and_quality_before_research_policy',
            'research_policy': {'evaluated': raw_signal is not None, 'rejection': research_rejection},
            'signal_after_research_policy': None if research_rejection else raw_signal,
            'final_stage': 'research_policy_rejected' if research_rejection
                           else diagnostics['admission']['stage']}


def book_fill(book, signed_qty, step, slip=0.0002, participation=0.1):
    """IOC paper fill using <=10% of each visible level within a 50bps band."""
    levels = book['asks' if signed_qty > 0 else 'bids']
    try:
        parsed = [(Decimal(str(p)), Decimal(str(q))) for p, q in levels]
    except InvalidOperation as exc:
        raise ValueError('Invalid book levels') from exc
    if not parsed or any(not p.is_finite() or not q.is_finite() or p <= 0 or q < 0 for p, q in parsed):
        raise ValueError('Invalid book levels')
    best = parsed[0][0]
    band = best * Decimal('0.005')
    share = Decimal(str(participation))
    requested = Decimal(str(abs(signed_qty)))
    unit = Decimal(str(step))
    capacity = Decimal(0)
    for price, available in parsed:
        if abs(price - best) > band:
            break
        capacity += available * share
        if capacity >= requested:
            break
    rounded = (min(requested, capacity) / unit).to_integral_value(rounding=ROUND_DOWN) * unit
    if rounded <= 0:
        return {'qty': 0.0, 'price': None, 'requested_qty': abs(signed_qty), 'partial': True}
    # Quantity rounding cancels the tail of the IOC, including its deeper prices.
    # Compute VWAP from the executable prefix actually booked to the account.
    remaining, notional = rounded, Decimal(0)
    for price, available in parsed:
        if abs(price - best) > band:
            break
        take = min(remaining, available * share)
        notional += take * price
        remaining -= take
        if not remaining:
            break
    return {'qty': float(rounded), 'price': float(notional / rounded) * (1 + (1 if signed_qty > 0 else -1) * slip),
            'requested_qty': abs(signed_qty), 'partial': rounded < requested - unit / 2,
            'model': 'visible_depth_10pct_ioc_plus_adverse_slippage',
            'book_time_ms': int(book.get('T') or book.get('E')),
            'last_update_id': book.get('lastUpdateId')}


class PublicAster:
    """Allowlisted credential-free reads, verified TLS on both transports."""
    allowed = {'time', 'exchangeInfo', 'premiumIndex', 'depth', 'klines', 'fundingRate', 'markPriceKlines'}

    def __init__(self):
        self.cooldown = 0
        self.lock = threading.Lock()
        self.deadline = PublicRequestDeadline(timeout_seconds=17, max_pending=32)
        self._curl_preferred_until = 0.0
        self.last_public_transport = {}

    def get(self, endpoint, params=None):
        if endpoint not in self.allowed:
            raise ValueError('Only public market endpoints allowed')
        if now_ms() < self.cooldown:
            raise RuntimeError('Aster public cooldown active')
        url = 'https://fapi.asterdex.com/fapi/v3/' + endpoint
        def clock_payload(payload, started, transport):
            code = public_response_code(payload)
            if endpoint != 'time' or code < 0:
                return payload
            received = time.monotonic()
            if not isinstance(payload, dict):
                raise InvalidPublicResponse('Invalid public exchange clock',
                                            reason_code='clock_payload_invalid')
            observed = {**payload, '_public_clock_timing': {
                'started_monotonic': started, 'received_monotonic': received, 'transport': transport}}
            try:
                verified_public_clock(observed, started, received)
            except PublicClockValidationError as exc:
                raise InvalidPublicResponse('Invalid public exchange clock',
                                            reason_code=exc.reason_code) from None
            return observed
        def request():
            started = time.monotonic()
            response = None
            try:
                response = requests.get(url, params=params, timeout=12)
                # Read/decode on the guarded thread too: a trickling response must
                # not occupy an account worker past the wall-clock deadline.
                status = response.status_code
                if status in (418, 429):
                    with self.lock:
                        self.cooldown = now_ms() + 120_000
                if status != 200:
                    return status, None
                try:
                    payload = response.json()
                except ValueError:
                    raise InvalidPublicResponse('Aster public response is not JSON',
                                                reason_code='response_not_json') from None
                if payload is None:
                    raise InvalidPublicResponse('Aster public response is null', reason_code='response_null')
                return status, clock_payload(payload, started, 'requests')
            except (requests.RequestException, OSError, ValueError) as exc:
                exc.elapsed_ms = max(0., (time.monotonic() - started) * 1000)
                exc.elapsed_scope = 'network'
                raise
            finally:
                if response is not None:
                    response.close()
        def curl_request():
            executable = shutil.which('curl.exe') or shutil.which('curl')
            if not executable:
                raise PublicCurlError('curl unavailable', category='transport_unavailable')
            query = '?' + urlencode(params) if params else ''
            started = time.monotonic()
            try:
                result = subprocess.run([executable, '-q', '--silent', '--show-error', '--proto', '=https',
                                         '--connect-timeout', '5', '--max-time', '15',
                                         '--write-out', '\n%{http_code}', '--url', url + query],
                                        capture_output=True, text=True, encoding='utf-8', timeout=18,
                                        env=public_curl_environment(),
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                if result.returncode:
                    raise PublicCurlError('curl public read failed', curl_exit_code=result.returncode)
                body, _, status = result.stdout.rpartition('\n')
                status = int(status)
                if status in (418, 429):
                    with self.lock:
                        self.cooldown = now_ms() + 120_000
                if status != 200:
                    return status, None
                try:
                    payload = json.loads(body)
                except ValueError:
                    raise InvalidPublicResponse('Aster curl public response is not JSON',
                                                reason_code='response_not_json') from None
                if payload is None:
                    raise InvalidPublicResponse('Aster curl public response is null', reason_code='response_null')
                return status, clock_payload(payload, started, 'curl')
            except (requests.RequestException, OSError, subprocess.SubprocessError, ValueError) as exc:
                exc.elapsed_ms = max(0., (time.monotonic() - started) * 1000)
                exc.elapsed_scope = 'network'
                raise

        transports = ('curl', 'requests') if time.monotonic() < self._curl_preferred_until else ('requests', 'curl')
        failures = []
        attempts = []
        for index, transport in enumerate(transports):
            if now_ms() < self.cooldown:
                raise RuntimeError('Aster public cooldown active') from None
            attempt_started = time.monotonic()
            try:
                if transport == 'requests':
                    request_params = params or {}
                    status, payload = self.deadline.run(
                        (endpoint, request_params.get('symbol'), request_params.get('interval')), request,
                        join_pending=endpoint in ('time', 'exchangeInfo') and not request_params)
                else:
                    status, payload = curl_request()
            except (requests.RequestException, OSError, subprocess.SubprocessError, ValueError) as exc:
                failure = {'transport': transport, **safe_transport_error(exc)}
                # Joined reads can wait less than the originating network call.
                # A deadline/budget rejection has only caller-wait timing.
                if 'elapsed_ms' not in failure:
                    failure.update(elapsed_ms=max(0., (time.monotonic() - attempt_started) * 1000),
                                   elapsed_scope='caller_wait')
                failures.append(failure)
                attempts.append({**failure, 'ok': False})
                self.last_public_transport = {'transport': transport, 'endpoint': endpoint,
                    'ok': False, 'failures': list(failures), 'attempts': list(attempts)}
                if transport == 'curl':
                    self._curl_preferred_until = 0.0
                if now_ms() < self.cooldown:
                    raise RuntimeError('Aster public cooldown active') from None
                if index:
                    message = ('Public verified fallback curl transport unavailable'
                               if failures[-1]['category'] == 'transport_unavailable'
                               else 'Public verified fallback transport failed')
                    raise PublicTransportError(message, failures) from None
                continue
            if status in (418, 429):
                with self.lock:
                    self.cooldown = now_ms() + 120_000
            if status != 200 or public_response_code(payload) < 0:
                raise RuntimeError(f'Aster public {endpoint} HTTP {status}') from None
            if transport == 'curl':
                self._curl_preferred_until = time.monotonic() + 300
            observation = {'transport': transport, 'ok': True,
                'elapsed_ms': max(0., (time.monotonic() - attempt_started) * 1000),
                'elapsed_scope': 'caller_wait'}
            if endpoint == 'time':
                timing = payload['_public_clock_timing']
                observation.update(network_elapsed_ms=(timing['received_monotonic']
                                                       - timing['started_monotonic']) * 1000)
            attempts.append(observation)
            self.last_public_transport = {'transport': transport, 'endpoint': endpoint,
                'ok': True, 'failures': list(failures), 'attempts': list(attempts)}
            if endpoint == 'time':
                return {**payload, '_public_clock_timing': dict(payload['_public_clock_timing']),
                        '_public_clock_attempts': [dict(item) for item in attempts]}
            return payload


def initial_stock(symbol, start, config):
    return {'version': 1, 'mode': 'simulation', 'places_orders': False, 'symbol': symbol,
            'created_at_utc': arithmetic.iso(start), 'start_ms': start, 'initial_balance': 1000.0,
            'wallet_balance': 1000.0, 'equity': 1000.0, 'realized_pnl': 0.0,
            'fees_paid': 0.0, 'funding_pnl': 0.0, 'max_leverage': 10,
            'peak_equity': 1000.0, 'max_drawdown_pct': 0.0, 'position': None,
            'position_history': [], 'settled_funding': [], 'fills': [], 'fill_count_total': 0,
            'last_signal_time_ms': None, 'cooldown_until_ms': 0, 'risk_halted': False,
            'observations': 0, 'rule': config, 'status': 'starting'}


class StockAccount:
    def __init__(self, path, venue, symbol, config):
        self.path, self.venue, self.symbol, self.config = path, venue, symbol, config
        self.rules = None
        self.rules_at_ms = 0
        self.signal_timeframe = config.get('signal_timeframe', '4h')
        self.signal_interval_ms = SIGNAL_INTERVALS[self.signal_timeframe]
        entry_policy.validate({**config, 'symbols': [symbol]}, FIVE_MINUTES)
        profit_exits.validate(config)
        entry_quality.validate(config)
        swing_confirmation.validate(config)
        stock_entry_timing.validate(config)
        if config.get('trend_exit_policy') is not None:
            trend_exits.validate(config['trend_exit_policy'])
        self.signal_bars = []
        self.five = []
        self.candle_bucket = None
        self.exchange_clock_anchor = None

    def now_ms(self):
        if self.exchange_clock_anchor is None:
            return now_ms()
        server_ms, received = self.exchange_clock_anchor
        return server_ms + int((time.monotonic() - received) * 1000)

    def funding(self, state, events, timestamp):
        known = set(state['settled_funding'])
        for event in sorted(events, key=lambda x: int(x['fundingTime'])):
            event_time = int(event['fundingTime'])
            key = hashlib.sha256(json.dumps(event, sort_keys=True).encode()).hexdigest()
            if key in known or not state['start_ms'] <= event_time <= timestamp:
                continue
            qty = 0.0
            for point in state['position_history']:
                if point['time_ms'] >= event_time:
                    break  # An entry at the settlement time does not get that settlement.
                qty = point['signed_qty']
            if qty:
                price = event.get('markPrice')
                method = 'published_settlement_mark'
                if not price:
                    rows = self.venue.get('markPriceKlines', {'symbol': self.symbol, 'interval': '1m',
                        'startTime': event_time // 60_000 * 60_000, 'limit': 1})
                    if not rows or int(rows[0][0]) != event_time // 60_000 * 60_000:
                        raise ValueError('Funding mark proxy unavailable')
                    price = rows[0][1]
                    method = 'one_minute_mark_open_proxy'
                debit = qty * float(price) * float(event['fundingRate'])
                state['wallet_balance'] -= debit
                state['funding_pnl'] -= debit
                open_debit = 0.0
                if state['position'] and event_time > state['position']['entry_time']:
                    # A late event can refer to inventory larger than today's residual.
                    open_debit = debit * min(1.0, state['position']['qty'] / abs(qty))
                    state['position']['funding'] += open_debit
                journal(self.path.with_name('funding.jsonl'), {**event, 'debit': debit,
                    'inventory_qty': qty, 'settlement_price': float(price), 'price_method': method,
                    'open_funding_debit': open_debit, 'closed_funding_debit': debit - open_debit})
            state['settled_funding'].append(key)
            known.add(key)

    def fill(self, state, result, timestamp, direction, reason, trigger_ms=None):
        record = {**result, 'time_ms': timestamp, 'time_utc': arithmetic.iso(timestamp),
                  'symbol': self.symbol, 'side': 'BUY' if direction == 1 else 'SELL',
                  'reason': reason, 'mode': 'simulation', 'places_orders': False,
                  'sequence': state['fill_count_total'] + 1,
                  'trigger_observed_at_ms': trigger_ms,
                  'observed_trigger_to_fill_ms': timestamp - trigger_ms if trigger_ms else None}
        state['fees_paid'] += result['qty'] * result['price'] * self.config['taker_fee_rate_assumption']
        state['wallet_balance'] -= result['qty'] * result['price'] * self.config['taker_fee_rate_assumption']
        record['fee'] = result['qty'] * result['price'] * self.config['taker_fee_rate_assumption']
        state['fills'].append(record)
        state['fills'] = state['fills'][-100:]
        state['fill_count_total'] += 1
        journal(self.path.with_name('fills.jsonl'), record)
        return record

    def market_data(self, force_rules=False, force_signal=False):
        state = json.loads(self.path.read_text(encoding='utf-8'))  # Corrupt ledgers never reset silently.
        def fetch(label, endpoint, params):
            try:
                started = time.monotonic()
                payload = self.venue.get(endpoint, params)
                if label == 'clock':
                    received = time.monotonic()
                    _, sample_received, _ = verified_public_clock(payload, started, received)
                    payload = {**payload, '_received_monotonic': sample_received}
                return label, payload, None
            except Exception as exc:
                # Aggregated transport errors contain only fixed labels, safe
                # enums and numbers. Keep both attempts instead of truncating
                # the fallback reason/timing out of the persisted observation.
                limit = 1024 if isinstance(exc, PublicTransportError) else 160
                return label, None, type(exc).__name__ + ': ' + str(exc)[:limit]
        requests_to_make = [('clock', 'time', {}), ('mark', 'premiumIndex', {'symbol': self.symbol}),
                            ('book', 'depth', {'symbol': self.symbol, 'limit': 100}),
                            ('funding', 'fundingRate', {'symbol': self.symbol,
                                'startTime': max(state['start_ms'], state.get('funding_through_ms', state['start_ms']) - 3_600_000),
                                'limit': 1000}),
                            # Closed volumes can be revised after their first publication.
                            # Refresh execution liquidity on every poll, independently of signals.
                            ('five', 'klines', {'symbol': self.symbol, 'interval': '5m', 'limit': 12})]
        if force_rules or self.rules is None or self.now_ms() - self.rules_at_ms >= 3_600_000:
            requests_to_make.append(('rules', 'exchangeInfo', {}))
        if force_signal or self.candle_bucket != self.now_ms() // FIVE_MINUTES:
            requests_to_make.append(('signal', 'klines', {'symbol': self.symbol, 'interval': self.signal_timeframe, 'limit': 500}))
        with ThreadPoolExecutor(max_workers=7) as pool:
            return list(pool.map(lambda args: fetch(*args), requests_to_make))

    def entry_quantity(self, state, equity, signal, entry, stop, step, lot, volume, minimum):
        """Default legacy sizing; main-only policies may impose a stricter plan."""
        return signals.position_size(equity, entry, stop, step,
            self.config['risk_fraction_per_trade'], self.config['taker_fee_rate_assumption'],
            self.config['adverse_slippage_fraction_assumption'])

    def prepare_pending_entry(self, state, pending, data, errors, timestamp):
        return pending

    def strategy_signal_bars(self, closed):
        return closed

    def initial_entry_stop(self, state, signal, entry):
        return signals.initial_stop(entry, signal.direction, signal.atr, self.config)

    def entry_fill_admission(self, state, equity, signal, candidate, result, step, lot, volume, minimum):
        return {'enabled': False, 'allowed': True, 'reasons': []}

    def allow_profit_target(self, state, position, data, errors, timestamp):
        return True

    def close(self, state, pos, book, requested, reason, trigger_ms, step, min_qty):
        """Book one observed exit leg and allocate costs to that leg exactly once."""
        result = book_fill(book, -pos['direction'] * requested, step,
                           self.config['adverse_slippage_fraction_assumption'])
        if result['qty'] < min_qty:
            return pos
        record = self.fill(state, result, self.now_ms(), -pos['direction'], reason, trigger_ms)
        gross = pos['direction'] * result['qty'] * (result['price'] - pos['entry'])
        state['wallet_balance'] += gross
        state['realized_pnl'] += gross
        fraction = result['qty'] / pos['qty']
        remainder = floor_qty(Decimal(str(pos['qty'])) - Decimal(str(result['qty'])), step)
        journal(self.path.with_name('closed_trades.jsonl'), {**record, 'gross_pnl': gross,
            'allocated_entry_fee': pos['entry_fee'] * fraction,
            'allocated_funding_debit': pos['funding'] * fraction,
            'net_pnl': gross - record['fee'] - pos['entry_fee'] * fraction - pos['funding'] * fraction,
            'entry_time_ms': pos['entry_time'], 'signal_time_ms': pos['signal_time'],
            'position_closed': remainder <= 0, 'remaining_qty': remainder})
        if reason == 'one_r_partial':
            profit_exits.record_partial(pos, result['qty'], step)
        pos['qty'] = remainder
        for key in ('margin', 'entry_fee', 'funding'):
            pos[key] *= 1 - fraction
        if remainder <= 0:
            state['position'] = None
            state['cooldown_until_ms'] = self.now_ms() + (
                self.config['cooldown_signal_bars'] * self.signal_interval_ms
                if 'cooldown_signal_bars' in self.config else self.config['cooldown_4h_bars'] * FOUR_HOURS)
        state['position_history'].append({'time_ms': record['time_ms'],
            'signed_qty': pos['direction'] * remainder})
        return pos if remainder > 0 else None

    def additional_exit_reason(self, state, position, data, errors, timestamp):
        """Optional confirmed invalidation, after stop/account/funding guards."""
        if self.config.get('trend_exit_policy') is None:
            return None
        outcome = {'status': 'unavailable', 'triggered': False}
        try:
            if data.get('clock') and not errors.get('signal') and self.signal_bars:
                if any(int(r[6]) != int(r[0]) + self.signal_interval_ms - 1 for r in self.signal_bars):
                    raise ValueError('Invalid candle closing time')
                bars = [arithmetic.candle(r) for r in self.signal_bars]
                outcome = trend_exits.evaluate(position, bars, self.config, timestamp,
                    self.signal_interval_ms, state.get('trend_exit_active_after_ms', state['start_ms']))
            if position.get('pending_exit') == 'trend_reversal_exit':
                outcome['status'] = 'exit_pending'
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            outcome = {'status': 'unavailable', 'triggered': False, 'reason': str(exc)[:180]}
        state['trend_exit_status'] = {**outcome, 'checked_at_ms': self.now_ms()}
        if outcome['triggered'] and not position.get('pending_exit'):
            journal(self.path.with_name('trend_decisions.jsonl'), {
                'observed_at_ms': self.now_ms(), 'position_direction': position['direction'], **outcome})
            return 'trend_reversal_exit'
        return None

    def record_entry_timing(self, state, pending, decision, phase):
        if not decision['enabled']:
            return decision
        outcome = {**decision, 'checked_at_ms': self.now_ms(), 'phase': phase,
                   'boundary_ms': pending['boundary_ms']}
        state['stock_entry_timing'] = outcome
        if decision['cancel_pending']:
            state.update(pending_signal=None, last_signal_result='entry_timing_cancelled',
                         signal_status='entry_signal_invalidated', entry_blockers=decision['reasons'])
            journal(self.path.with_name('entry_timing_decisions.jsonl'), outcome)
        return decision

    def record_stock_event_risk(self, state, phase, reference_ms=None):
        """Entry-only check; invalid calendars must never interrupt exits."""
        if not stock_event_risk.enabled(self.config):
            state['stock_event_risk'] = None
            return {'enabled': False, 'allowed': True, 'reasons': []}
        event_config = self.config
        if (state.get('mode') == 'simulation' and state.get('places_orders') is False
                and 'live_orders_allowed' not in self.config):
            # The paper-only context is private; frozen account rules stay intact.
            event_config = {**self.config, 'live_orders_allowed': False}
        outcome = stock_event_risk.evaluate(event_config, self.symbol,
            self.now_ms() if reference_ms is None else reference_ms,
            closed_hourly_bars=self.signal_bars if self.signal_timeframe == '1h' else None,
            root=ROOT, reference_clock=self.now_ms)
        outcome['phase'] = phase
        state['stock_event_risk'] = outcome
        return outcome

    def step(self, market_data=None):
        state = json.loads(self.path.read_text(encoding='utf-8'))  # Corrupt ledgers never reset silently.
        cfg = self.config
        errors = {}
        responses = self.market_data() if market_data is None else market_data
        data = {}
        for label, payload, error in responses:
            data[label] = payload
            if error:
                errors[label] = error
        clock = data.get('clock')
        pending_clock_anchor = None
        try:
            if not clock or errors.get('clock'):
                raise ValueError(errors.get('clock') or 'No current exchange clock')
            timestamp = int(clock['serverTime'])
            if isinstance(clock['serverTime'], bool) or timestamp <= 0:
                raise ValueError('Invalid exchange clock')
            if '_received_monotonic' in clock:
                received = float(clock['_received_monotonic'])
                elapsed = time.monotonic() - received
                if not math.isfinite(received) or not 0 <= elapsed <= 15:
                    raise ValueError('Exchange clock observation is stale or invalid')
                # Bound a new clock against the previous reference, allowing
                # modest host skew. Commit only after a separate mark agrees
                # under the original quote-age limits below.
                if abs(timestamp + int(elapsed * 1000) - self.now_ms()) > 15_000:
                    raise ValueError('Exchange clock observation is stale or invalid')
                pending_clock_anchor = (timestamp, received)
            else:
                fresh(timestamp, self.now_ms(), 15_000)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            # A bad strategy clock must not hide an independently fresh mark.
            # Keep it absent from every entry/confirmed-exit gate below.
            errors.setdefault('clock', type(exc).__name__ + ': ' + str(exc)[:160])
            data['clock'] = clock = None
            timestamp = self.now_ms()
        mark = data.get('mark')
        book = data.get('book')
        state['observations'] += 1
        state['checked_at_utc'] = arithmetic.iso(self.now_ms())
        state['errors'] = errors
        self.record_stock_event_risk(state, 'observation')
        prior_risk = state.get('risk_monitor') or {}
        risk = {'mode': 'simulation', 'places_orders': False,
                'checked_at_ms': now_ms(), 'checked_at_utc': arithmetic.iso(now_ms()),
                'status': 'unavailable', 'assessment': 'not_evaluated',
                'clock_source': 'exchange' if clock else 'mark_endpoint',
                'last_success_at_ms': prior_risk.get('last_success_at_ms'),
                'last_success_mark_time_ms': prior_risk.get('last_success_mark_time_ms'),
                'consecutive_failures': int(prior_risk.get('consecutive_failures') or 0) + 1,
                'errors': {}}
        state['risk_monitor'] = risk
        def mark_reference_now():
            if pending_clock_anchor is not None:
                server_ms, received = pending_clock_anchor
                return server_ms + int((time.monotonic() - received) * 1000)
            return self.now_ms()
        def unavailable_mark(exc):
            errors['mark'] = type(exc).__name__ + ': ' + str(exc)[:160]
            risk['errors'] = {key: errors[key] for key in ('clock', 'mark') if key in errors}
            try:
                risk['mark_age_ms'] = mark_reference_now() - int((mark or {})['time'])
            except (ValueError, KeyError, TypeError, OverflowError):
                pass
            state['status'] = 'degraded'
            write_json(self.path, state)
            journal(self.path.with_name('observations.jsonl'), {'checked_at_utc': state['checked_at_utc'],
                'errors': errors, 'risk_monitor': risk})
            return state
        if data.get('rules'):
            try:
                rules = next(row for row in data['rules']['symbols'] if row['symbol'] == self.symbol)
                filters = {row['filterType']: row for row in rules['filters']}
                lot = filters.get('MARKET_LOT_SIZE') or filters['LOT_SIZE']
                if not all(math.isfinite(float(v)) and float(v) > 0 for v in (
                        lot['stepSize'], lot['minQty'], lot['maxQty'], filters['PRICE_FILTER']['tickSize'])):
                    raise ValueError('Invalid contract filters')
                if rules['status'] != 'TRADING':
                    errors['rules'] = 'Contract is not trading'
                self.rules = rules
                self.rules_at_ms = self.now_ms()
                write_json(self.path.with_name('contract_rules.json'), self.rules)
            except (ValueError, KeyError, TypeError, IndexError, StopIteration, OverflowError) as exc:
                errors['rules'] = type(exc).__name__ + ': ' + str(exc)[:160]
        for key in ('signal', 'five'):
            try:
                if data.get(key):
                    closed = [row for row in data[key] if int(row[6]) < timestamp]
                    if not closed:
                        raise ValueError('Completed candle response is empty')
                    if any(int(b[0]) - int(a[0]) != (self.signal_interval_ms if key == 'signal' else FIVE_MINUTES)
                           for a, b in zip(closed, closed[1:])):
                        raise ValueError('Nonconsecutive completed candles')
                    for row in closed:
                        candle = arithmetic.candle(row)
                        if not all(math.isfinite(v) and v > 0 for v in (
                                candle.open, candle.high, candle.low, candle.close)) or not math.isfinite(candle.volume):
                            raise ValueError('Invalid completed candle')
                    if key == 'signal':
                        self.signal_bars = self.strategy_signal_bars(closed)
                    else:
                        self.five = closed
                if key in data and not errors.get(key) and not data.get(key):
                    raise ValueError('Completed candle response is empty')
            except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
                message = str(exc)[:160]
                errors[key] = (message if message in ('Completed candle response is empty',
                    'Nonconsecutive completed candles') else type(exc).__name__ + ': ' + message)
        if 'signal' in data:
            # Certify only the completed-bar snapshot validated against this
            # batch's exchange clock, never the later processing-time bucket.
            complete_snapshot = (clock and data.get('signal') and data.get('five')
                and not errors.get('signal') and not errors.get('five')
                and self.signal_bars and self.five
                and int(self.signal_bars[-1][0]) + self.signal_interval_ms
                    == timestamp // self.signal_interval_ms * self.signal_interval_ms
                and int(self.five[-1][0]) + FIVE_MINUTES
                    == timestamp // FIVE_MINUTES * FIVE_MINUTES)
            self.candle_bucket = timestamp // FIVE_MINUTES if complete_snapshot else None
        mark_source_available = bool(mark) and not errors.get('mark')
        try:
            if not mark or errors.get('mark'):
                raise ValueError(errors.get('mark') or 'No current mark-price observation')
            fresh(mark['time'], mark_reference_now())
            price = float(mark['markPrice'])
            if not math.isfinite(price) or price <= 0:
                raise ValueError('Invalid mark price')
            if state.get('position_history') and int(mark['time']) < int(state['position_history'][-1]['time_ms']):
                raise ValueError('Mark observation predates the latest inventory')
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            unavailable = unavailable_mark(exc)
            if mark_source_available:
                raise
            return unavailable
        if pending_clock_anchor is not None:
            self.exchange_clock_anchor = pending_clock_anchor
        # The index is an entry-basis input; it is not required to observe risk.
        index = None
        try:
            index = float(mark['indexPrice'])
            if not math.isfinite(index) or index <= 0:
                raise ValueError('Invalid index price')
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            errors['index'] = type(exc).__name__ + ': ' + str(exc)[:160]
        fresh_book = False
        try:
            if not book:
                raise ValueError('No current depth')
            fresh(book.get('T') or book.get('E'), self.now_ms())
            bid, ask = float(book['bids'][0][0]), float(book['asks'][0][0])
            if not 0 < bid <= ask or not math.isfinite(ask):
                raise ValueError('Invalid crossed/empty book')
            for levels in (book['bids'], book['asks']):
                if any(not math.isfinite(float(p)) or float(p) <= 0
                       or not math.isfinite(float(q)) or float(q) < 0 for p, q in levels):
                    raise ValueError('Invalid book levels')
            fresh_book = True
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            errors['book'] = str(exc)
        if not clock:
            errors.setdefault('funding', 'Settlement deferred without a verified exchange clock')
        elif data.get('funding') is not None:
            try:
                if len(data['funding']) >= 1000:
                    raise ValueError('Funding history pagination required; new risk blocked')
                self.funding(state, data['funding'], timestamp)
                pending = state.get('next_funding_ms')
                if pending and timestamp >= pending and not any(pending <= int(e['fundingTime']) <= pending + 5000 for e in data['funding']):
                    errors['funding'] = 'Settlement publication pending'
                else:
                    state['funding_through_ms'] = timestamp
                    state['next_funding_ms'] = int(mark['nextFundingTime'])
            except Exception as exc:
                errors['funding'] = type(exc).__name__ + ': ' + str(exc)[:160]
        # A settlement mark fallback may itself take time. Never assess or fill
        # using a mark that expired while that unrelated request was pending.
        try:
            fresh(mark['time'], self.now_ms())
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            unavailable_mark(exc)
            raise
        if fresh_book:
            try:
                fresh(book.get('T') or book.get('E'), self.now_ms())
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                fresh_book = False
                errors['book'] = str(exc)
        pos = state['position']
        equity = state['wallet_balance'] + (pos['direction'] * pos['qty'] * (price - pos['entry']) if pos else 0)
        state['peak_equity'] = max(state['peak_equity'], equity)
        dd = max(0, 1 - equity / state['peak_equity'])
        state['max_drawdown_pct'] = max(state['max_drawdown_pct'], dd * 100)
        state['risk_halted'] |= dd >= cfg['account_hard_drawdown_fraction'] or equity <= 0
        filters = {row['filterType']: row for row in (self.rules or {}).get('filters', [])}
        lot = filters.get('MARKET_LOT_SIZE') or filters.get('LOT_SIZE')
        if lot:
            step = float(lot['stepSize'])
            tick = float(filters['PRICE_FILTER']['tickSize'])
            minimum = float(filters.get('MIN_NOTIONAL', {}).get('notional', filters.get('MIN_NOTIONAL', {}).get('minNotional', 5)))
        if pos:
            side = pos['direction']
            executable = (bid if side == 1 else ask) if fresh_book else price
            managed = profit_exits.enabled(cfg)
            atr = atr_bar_ms = None
            if managed and fresh_book and lot:
                profit_exits.observe(pos, executable, cfg, timestamp, step,
                                     float(lot['minQty']), minimum)
                if self.signal_bars and not errors.get('signal'):
                    latest = self.signal_bars[-1]
                    if timestamp - self.signal_interval_ms - 5000 <= int(latest[6]) < timestamp:
                        try:
                            bars = [arithmetic.candle(row) for row in self.signal_bars]
                            atr = signals.compute_indicators(bars, cfg)['atr'][-1]
                            atr_bar_ms = int(latest[6])
                        except (ValueError, KeyError, IndexError, TypeError) as exc:
                            errors['profit_atr'] = type(exc).__name__ + ': ' + str(exc)[:160]
                profit_exits.protect(pos, cfg, tick, atr, atr_bar_ms)
            target = None if managed else signals.target_exit_price(pos['entry'], side, pos['funding'] / pos['qty'],
                cfg['taker_fee_rate_assumption'], cfg['target_margin_return'], cfg['leverage'],
                entry_fee_per_unit=pos['entry_fee'] / pos['qty'])
            reason = None
            if state['risk_halted']:
                reason = 'account_hard_stop'
            elif side * (price - arithmetic.liquidation_price(pos, cfg['maintenance_margin_fraction_assumption'])) <= 0:
                reason = 'liquidation_stress'
            elif side * (executable - pos['stop']) <= 0:
                reason = 'protective_stop'
            elif (not managed and fresh_book and self.allow_profit_target(state, pos, data, errors, timestamp)
                    and side * (executable * (1 - side * cfg['adverse_slippage_fraction_assumption']) - target) >= 0):
                reason = 'net120_target'
            elif timestamp - pos['entry_time'] >= cfg['max_holding_calendar_days'] * 86_400_000:
                reason = 'time_stop'
            elif pos['funding'] > pos['margin'] * cfg['max_funding_debit_fraction_initial_margin']:
                reason = 'funding_budget'
            else:
                reason = self.additional_exit_reason(state, pos, data, errors, timestamp)
            if reason and not pos.get('pending_exit'):
                pos['pending_exit'] = reason
                pos['trigger_observed_at_ms'] = self.now_ms()
            if pos.get('pending_exit') and fresh_book and lot:
                fresh(book.get('T') or book.get('E'), self.now_ms())
                fresh(mark['time'], self.now_ms())
                result = book_fill(book, -side * pos['qty'], step, cfg['adverse_slippage_fraction_assumption'])
                if result['qty'] >= float(lot['minQty']):
                    pos = self.close(state, pos, book, pos['qty'], pos['pending_exit'],
                                     pos['trigger_observed_at_ms'], step, float(lot['minQty']))
            elif managed and fresh_book and lot and not pos.get('pending_exit'):
                requested = profit_exits.requested_qty(pos, step)
                if requested >= float(lot['minQty']):
                    fresh(book.get('T') or book.get('E'), self.now_ms())
                    fresh(mark['time'], self.now_ms())
                    pos = self.close(state, pos, book, requested, 'one_r_partial',
                                     pos['profit_exit']['trigger_observed_at_ms'], step, float(lot['minQty']))
                    if pos:
                        profit_exits.protect(pos, cfg, tick, atr, atr_bar_ms)
            # Trailing update only from a newly closed signal bar and AFTER current-stop checks.
            if not managed and pos and self.signal_bars and not errors.get('signal'):
                latest = self.signal_bars[-1]
                if int(latest[6]) > pos.get('last_trail_bar_ms', 0):
                    bars = [arithmetic.candle(row) for row in self.signal_bars]
                    atr = signals.compute_indicators(bars, cfg)['atr'][-1]
                    gain = side * (bars[-1].close / pos['entry'] - 1)
                    pos['best_close_return'] = max(pos.get('best_close_return', 0), gain)
                    if atr and pos['best_close_return'] >= cfg['trail_activation_underlying_return']:
                        lock = pos['entry'] * (1 + side * cfg['trail_locked_underlying_return'])
                        trail = bars[-1].close - side * cfg['trail_atr'] * atr
                        candidate = max(lock, trail) if side == 1 else min(lock, trail)
                        if side * (candidate - pos['stop']) > 0:
                            pos['stop'] = arithmetic.round_tick(candidate, tick, side == 1)
                    pos['last_trail_bar_ms'] = int(latest[6])
        state['signal_timeframe'] = self.signal_timeframe
        state['signal_family'] = cfg.get('signal_family', 'breakout')
        state['entry_direction'] = cfg.get('entry_direction', 'both')
        state['next_signal_time_ms'] = (timestamp // self.signal_interval_ms + 1) * self.signal_interval_ms
        state['signal_status'] = 'holding' if pos else 'waiting_for_new_closed_bar'
        state['entry_checks'] = None
        state['entry_blockers'] = []
        event_gate = self.record_stock_event_risk(state, 'retry')
        if cfg.get('swing_confirmation_policy') is not None and (errors.get('signal') or not self.signal_bars):
            state['swing_confirmation'] = {'enabled': True, 'allowed': False,
                'reasons': ['swing_hourly_data_unavailable'], 'confirmation_timeframe': '4h',
                'source_error': errors.get('signal') or 'No completed hourly candles'}
            if not pos:
                state['signal_status'] = 'swing_confirmation_blocked'
                state['entry_blockers'] = ['swing_hourly_data_unavailable']
        pending = state.get('pending_signal')
        if pending and timestamp >= pending['expires_at_ms']:
            state['pending_signal'] = pending = None
            state['signal_status'] = 'signal_expired'
        if not pos and self.signal_bars and clock and not errors.get('signal') and not errors.get('profit_atr'):
            boundary = int(self.signal_bars[-1][0]) + self.signal_interval_ms
            active_after = state.get('signal_active_after_ms', state['start_ms'])
            if (boundary >= active_after and boundary == timestamp // self.signal_interval_ms * self.signal_interval_ms
                    and state['last_signal_time_ms'] != boundary):
                bars = [arithmetic.candle(row) for row in self.signal_bars]
                indicators = signals.compute_indicators(bars, cfg)
                # signal_at is the [0] wrapper of this same pipeline. Retain
                # its pre-filter evidence without computing a second signal.
                sig, diagnostics = stock_swing_profiles.signal_with_diagnostics(
                    bars, indicators, len(bars) - 1, cfg)
                confirmation = diagnostics['swing_confirmation']
                state['swing_confirmation'] = confirmation if confirmation['enabled'] else None
                rejected = entry_policy.rejection(cfg, self.symbol, timestamp, sig.direction) if sig else None
                raw_signal = asdict(sig) if sig else None
                state['signal_diagnostics'] = stock_signal_observation(diagnostics, raw_signal, rejected)
                if rejected:
                    sig = None
                state['last_signal_time_ms'] = boundary
                swing_blocked = confirmation['enabled'] and not confirmation['allowed']
                state['last_signal_result'] = rejected or (
                    'swing_confirmation_filtered' if swing_blocked else 'signal' if sig else 'none')
                state['pending_signal'] = pending = ({'signal': asdict(sig), 'boundary_ms': boundary,
                    'expires_at_ms': boundary + self.signal_interval_ms} if sig else None)
                state['stock_entry_timing'] = None
                trigger_error = None
                if pending and stock_entry_timing.enabled(cfg):
                    try:
                        pending['entry_trigger'] = stock_entry_timing.build_trigger(
                            bars, sig, cfg, boundary, observed_at_ms=timestamp)
                    except ValueError as exc:
                        trigger_error = str(exc)
                        self.record_entry_timing(state, pending, {'enabled': True, 'allowed': False,
                            'cancel_pending': True, 'reasons': [trigger_error]}, 'signal')
                        pending = None
                state['signal_status'] = 'direction_filtered' if rejected else 'no_signal' if sig is None else 'signal_observed'
                if trigger_error:
                    state['signal_status'] = 'entry_signal_invalidated'
                if swing_blocked:
                    state['signal_status'] = 'swing_confirmation_blocked'
                    state['entry_blockers'] = confirmation['reasons']
                journal(self.path.with_name('signals.jsonl'), {'time_utc': arithmetic.iso(timestamp),
                    'signal_timeframe': self.signal_timeframe, 'boundary_ms': boundary,
                    'pending_signal': pending, 'raw_signal': raw_signal, 'rejection': rejected,
                    'signal_diagnostics': state['signal_diagnostics'],
                    'rule_candidate_id': cfg.get('candidate_id'),
                    'stock_entry_timing': state.get('stock_entry_timing'),
                    'swing_confirmation': state['swing_confirmation']})
            elif boundary < active_after:
                state['signal_status'] = 'waiting_for_first_forward_candle'
            elif state['last_signal_time_ms'] == boundary and state.get('last_signal_result') == 'none':
                state['signal_status'] = 'no_signal'
            elif state['last_signal_time_ms'] == boundary and state.get('last_signal_result') == 'swing_confirmation_filtered':
                state['signal_status'] = 'swing_confirmation_blocked'
                state['entry_blockers'] = state.get('swing_confirmation', {}).get('reasons', [])
            elif state['last_signal_time_ms'] == boundary and state.get('last_signal_result') in ('research_direction', 'research_session_clock'):
                state['signal_status'] = 'direction_filtered'
            elif state['last_signal_time_ms'] == boundary and state.get('last_signal_result') == 'entry_timing_cancelled':
                state['signal_status'] = 'entry_signal_invalidated'
                state['entry_blockers'] = state.get('stock_entry_timing', {}).get('reasons', [])
        if not pos and cfg.get('main_trend_pullback_entry_policy') is not None:
            pending = self.prepare_pending_entry(state, pending, data, errors, timestamp)
            state['pending_signal'] = pending
        if not pos and pending and cfg.get('entry_enabled', True):
            state['signal_status'] = 'entry_data_unavailable'
            state['entry_blockers'] = list(errors) or ['entry_data_unavailable']
            if not event_gate['allowed']:
                state['signal_status'] = 'stock_event_blocked'
                state['entry_blockers'] = event_gate['reasons']
            elif self.five and lot and fresh_book and not errors and clock:
                sig = signals.Signal(**pending['signal'])
                boundary = pending['boundary_ms']
                state['signal_status'] = 'risk_halted' if state['risk_halted'] or dd >= cfg['account_soft_drawdown_fraction'] else 'cooldown'
                state['entry_blockers'] = [state['signal_status']]
                if not state['risk_halted'] and dd < cfg['account_soft_drawdown_fraction'] and timestamp >= state['cooldown_until_ms']:
                    expected_bar = timestamp // FIVE_MINUTES * FIVE_MINUTES - FIVE_MINUTES
                    volume = float(self.five[-1][5]) if int(self.five[-1][0]) == expected_bar else 0
                    reference = ask if sig.direction == 1 else bid
                    timing = self.record_entry_timing(state, pending, stock_entry_timing.evaluate(
                        pending.get('entry_trigger'), sig, cfg,
                        reference_price=reference, mark_price=price), 'quote')
                    checks = {
                        'prior_5m_volume': math.isfinite(volume) and volume > 0,
                        'funding': sig.direction * float(mark['lastFundingRate']) <= cfg['entry_max_adverse_funding_rate'],
                        'mark_index_basis': abs(price / index - 1) <= cfg['max_mark_index_basis_fraction'],
                        'book_mark_basis': abs(reference / price - 1) <= cfg['max_contract_mark_basis_fraction'],
                        'entry_gap': signals.entry_gap_allowed(sig, reference, cfg),
                    }
                    spread_fraction = 2 * (ask - bid) / (ask + bid)
                    if cfg.get('max_entry_spread_fraction') is not None:
                        checks['bid_ask_spread'] = spread_fraction <= cfg['max_entry_spread_fraction']
                    if timing['enabled']:
                        checks['entry_timing'] = timing['allowed']
                    state['entry_checks'] = {'passed': checks, 'volume_bar_time_ms': int(self.five[-1][0]),
                        'expected_volume_bar_time_ms': expected_bar, 'prior_5m_volume': volume,
                        'checked_at_ms': timestamp, 'reference_price': reference,
                        'adverse_gap': sig.direction * (reference - sig.close),
                        'max_adverse_gap': cfg['entry_gap_atr'] * sig.atr,
                        'spread_fraction': spread_fraction,
                        'max_spread_fraction': cfg.get('max_entry_spread_fraction')}
                    state['entry_blockers'] = [key for key, passed in checks.items()
                                               if not passed and key != 'entry_timing'] + timing['reasons']
                    if not state['entry_blockers']:
                        entry_estimate = reference * (1 + sig.direction * cfg['adverse_slippage_fraction_assumption'])
                        stop = self.initial_entry_stop(state, sig, entry_estimate)
                        if stop:
                            stop = arithmetic.round_tick(stop, tick, sig.direction == -1)
                            qty = self.entry_quantity(state, equity, sig, entry_estimate, stop,
                                step, lot, volume, minimum)
                            qty = min(qty, equity * cfg['portfolio_gross_notional_fraction'] / entry_estimate,
                                      volume * 0.1, float(lot['maxQty']), equity * 10 / entry_estimate)
                            result = book_fill(book, sig.direction * floor_qty(qty, step), step, cfg['adverse_slippage_fraction_assumption'])
                            if result['qty'] >= float(lot['minQty']) and result['qty'] * result['price'] >= minimum:
                                stop = self.initial_entry_stop(state, sig, result['price'])
                                if stop:
                                    stop = arithmetic.round_tick(stop, tick, sig.direction == -1)
                                    actual_risk = result['qty'] * signals.per_unit_stop_risk(result['price'], stop,
                                        cfg['taker_fee_rate_assumption'], cfg['adverse_slippage_fraction_assumption'])
                                    candidate = {'entry': result['price'], 'qty': result['qty'], 'direction': sig.direction,
                                        'entry_time': self.now_ms(), 'signal_time': boundary, 'stop': stop,
                                        'initial_stop': stop,
                                        'entry_fee': result['qty'] * result['price'] * cfg['taker_fee_rate_assumption'],
                                        'margin': result['qty'] * result['price'] / 10, 'funding': 0.0, 'atr': sig.atr}
                                    liq = arithmetic.liquidation_price(candidate, cfg['maintenance_margin_fraction_assumption'])
                                    fill_timing = self.record_entry_timing(state, pending, stock_entry_timing.evaluate(
                                        pending.get('entry_trigger'), sig, cfg, reference_price=reference,
                                        mark_price=price, fill_price=result['price']), 'fill')
                                    budget_admission = self.entry_fill_admission(state, equity, sig,
                                        candidate, result, step, lot, volume, minimum)
                                    if (fill_timing['allowed'] and budget_admission['allowed']
                                            and self.now_ms() < pending['expires_at_ms']
                                            and actual_risk <= equity * cfg['risk_fraction_per_trade'] + 1e-9
                                            and abs(stop / result['price'] - 1) <= cfg['max_stop_fraction'] + 1e-12
                                            and sig.direction * (stop - liq) / result['price'] >= cfg['minimum_liquidation_distance_buffer']):
                                        fresh(book.get('T') or book.get('E'), self.now_ms())
                                        fresh(mark['time'], self.now_ms())
                                        fill_at_ms = self.now_ms()
                                        fill_event = self.record_stock_event_risk(state, 'fill', fill_at_ms)
                                        if fill_event['allowed']:
                                            fill_at_ms = fill_event.get('checked_at_ms', fill_at_ms)
                                            fresh(book.get('T') or book.get('E'), fill_at_ms)
                                            fresh(mark['time'], fill_at_ms)
                                            candidate['entry_time'] = fill_at_ms
                                            record = self.fill(state, result, fill_at_ms, sig.direction,
                                                'fresh_closed_' + self.signal_timeframe + '_signal')
                                            state['position'] = pos = candidate
                                            state['pending_signal'] = None
                                            state['position_history'].append({'time_ms': record['time_ms'], 'signed_qty': sig.direction * result['qty']})
                                            state['signal_status'] = 'entered' if not result['partial'] else 'entered_partial_ioc_remainder_cancelled'
                                        else:
                                            state['signal_status'] = 'stock_event_blocked'
                                            state['entry_blockers'] = fill_event['reasons']
                                    else:
                                        if not budget_admission['allowed']:
                                            state['signal_status'] = 'trade_profit_budget_blocked'
                                            state['entry_blockers'] = budget_admission['reasons']
                                        elif not fill_timing['allowed']:
                                            state['signal_status'] = ('entry_signal_invalidated' if fill_timing['cancel_pending']
                                                                      else 'entry_timing_blocked')
                                            state['entry_blockers'] = fill_timing['reasons']
                                        else:
                                            state['signal_status'] = 'risk_or_liquidation_buffer_blocked'
                                        if self.now_ms() >= pending['expires_at_ms']:
                                            state['pending_signal'] = None
                                            state['signal_status'] = 'signal_expired'
                                else:
                                    state['signal_status'] = 'stop_distance_blocked'
                            else:
                                state['signal_status'] = 'insufficient_observed_liquidity_or_minimum_quantity'
                        else:
                            state['signal_status'] = 'stop_distance_blocked'
                    else:
                        state['signal_status'] = ('entry_signal_invalidated' if timing['cancel_pending'] else
                            'entry_timing_blocked' if not timing['allowed'] else
                            'entry_data_gap_basis_funding_or_volume_blocked')
        state['entry_qualification'] = cfg.get('entry_qualification')
        if not pos and not cfg.get('entry_enabled', True):
            state['signal_status'] = 'strategy_not_qualified'
            state['entry_blockers'] = ['strategy_not_qualified']
        elif not pos and stock_event_risk.enabled(cfg):
            current_event = state.get('stock_event_risk') or {}
            if not current_event.get('allowed', False):
                state['signal_status'] = 'stock_event_blocked'
                state['entry_blockers'] = list(dict.fromkeys(
                    state['entry_blockers'] + current_event.get('reasons', [])))
        state['equity'] = state['wallet_balance'] + (pos['direction'] * pos['qty'] * (price - pos['entry']) if pos else 0)
        state['return_pct'] = (state['equity'] / 1000 - 1) * 100
        state['position_qty'] = pos['direction'] * pos['qty'] if pos else 0
        state['last_mark_price'] = price
        state['updated_at_utc'] = arithmetic.iso(self.now_ms())
        risk.update(status='healthy' if clock and (not pos or fresh_book and lot) else 'degraded',
                    assessment='evaluated', assessment_time_ms=self.now_ms(),
                    mark_price=price, mark_time_ms=int(mark['time']),
                    mark_age_ms=self.now_ms() - int(mark['time']),
                    last_success_at_ms=now_ms(), last_success_mark_time_ms=int(mark['time']),
                    consecutive_failures=0, protection_fill_available=bool(fresh_book and lot),
                    pending_exit=pos.get('pending_exit') if pos else None,
                    errors={key: errors[key] for key in ('clock', 'book', 'rules') if key in errors})
        state['status'] = 'degraded' if errors else 'healthy'
        state['errors'] = errors
        # Exact independent cash identity, including late funding of already closed inventory.
        expected = 1000 + state['realized_pnl'] - state['fees_paid'] + state['funding_pnl']
        if abs(expected - state['wallet_balance']) > 1e-7:
            raise RuntimeError('Stock ledger identity failed')
        observation = {'time_utc': state['updated_at_utc'], 'symbol': self.symbol, 'mark': mark,
            'book': book, 'errors': errors, 'equity': state['equity'], 'position_qty': state['position_qty'],
            'signal_status': state['signal_status'], 'funding_events': data.get('funding')}
        observation['signal_timeframe'] = self.signal_timeframe
        observation['last_signal_time_ms'] = state['last_signal_time_ms']
        observation['pending_signal'] = state.get('pending_signal')
        observation['entry_checks'] = state['entry_checks']
        observation['entry_blockers'] = state['entry_blockers']
        observation['swing_confirmation'] = state.get('swing_confirmation')
        observation['stock_entry_timing'] = state.get('stock_entry_timing')
        observation['stock_event_risk'] = state.get('stock_event_risk')
        observation['risk_monitor'] = risk
        state['profit_exit_status'] = ({**pos.get('profit_exit', {}), 'stop': pos['stop']}
            if pos and profit_exits.enabled(cfg) else None)
        if cfg.get('trend_exit_policy') is not None and not pos:
            state['trend_exit_status'] = {'status': 'flat', 'triggered': False, 'checked_at_ms': self.now_ms()}
        observation['profit_exit_status'] = state['profit_exit_status']
        if 'signal' in data:
            observation['signal_candles'] = self.signal_bars
        if 'five' in data and not errors.get('five'):
            observation['preceding_candles_5m'] = self.five
        journal(self.path.with_name('observations.jsonl'), observation)
        write_json(self.path, state)
        return state


def stock_config(plan, symbol):
    profile = json.loads((ROOT / plan['stock_research_profile']).read_text(encoding='utf-8'))
    base = json.loads((ROOT / profile['base_config']).read_text(encoding='utf-8'))
    common = {key: profile[key] for key in ('signal_timeframe', 'execution_timeframe', 'cooldown_signal_bars',
                                          'max_entry_spread_fraction', 'profit_exit_policy', 'trend_exit_policy',
                                          'entry_quality_policy', 'swing_confirmation_policy',
                                          'entry_timing_policy', 'stock_event_risk_policy',
                                          'short_confirmation_policy', 'trade_profit_budget_policy',
                                          'main_stock_trend_policy', 'main_stock_entry_trend_policy',
                                          'main_stock_execution_guard_policy',
                                          'main_trend_pullback_entry_policy') if key in profile}
    cfg = {**base, **common, **profile['symbol_profiles'][symbol],
        'candidate_id': profile['symbol_profiles'][symbol].get('candidate_id', profile['candidate_id']),
        'risk_fraction_per_trade': profile['risk_fraction_per_bucket_trade'],
        'initial_equity_usdt': 1000, 'leverage': 10}
    if plan.get('stock_thin_volume_probe') is True:
        cfg['stock_thin_volume_probe'] = True
    SIGNAL_INTERVALS[cfg['signal_timeframe']]  # Validate before changing any account.
    profit_exits.validate(cfg)
    entry_quality.validate(cfg)
    swing_confirmation.validate(cfg)
    stock_entry_timing.validate(cfg)
    if 'short_confirmation_policy' in cfg:
        import stock_short_confirmation
        stock_short_confirmation.validate(cfg)
    if 'trade_profit_budget_policy' in cfg:
        import trade_profit_budget
        trade_profit_budget.validate(cfg)
    if 'main_stock_trend_policy' in cfg:
        import main_stock_trend
        main_stock_trend.validate(cfg)
    if 'main_stock_entry_trend_policy' in cfg:
        import main_stock_entry_trend
        main_stock_entry_trend.validate(cfg)
    if 'main_stock_execution_guard_policy' in cfg:
        import main_stock_execution_guard
        main_stock_execution_guard.validate(cfg)
    if 'main_trend_pullback_entry_policy' in cfg:
        import main_trend_pullback_entry
        main_trend_pullback_entry.validate(cfg)
    if cfg.get('trend_exit_policy') is not None:
        trend_exits.validate(cfg['trend_exit_policy'])
    return cfg


def synchronize_stock_rules(plan, root, manifest):
    """Apply an authorized paper-rule revision under the runner lock, without resetting cash."""
    configs = {a['account_id']: stock_config(plan, a['symbol']) for a in plan['accounts']
               if a['account_id'] != 'btc'}
    activated = now_ms()
    revisions = []
    for account in plan['accounts']:
        account_id = account['account_id']
        if account_id == 'btc':
            continue
        path = ROOT / account['state_path']
        state = json.loads(path.read_text(encoding='utf-8'))
        cfg = configs[account_id]
        if state['rule'] == cfg:
            continue
        probe_only = plan.get('stock_rule_revision_scope') == 'thin_volume_probe_only'
        if probe_only and (state.get('mode') != 'simulation' or state.get('places_orders') is not False
                or plan.get('main_stock_runtime') != 'price_led_short_v1'
                or not cfg.get('main_stock_execution_guard_policy') or not cfg.get('trade_profit_budget_policy')
                or cfg != {**state['rule'], 'stock_thin_volume_probe': True}
                or type(state.get('pullback_entry_active_after_ms')) is not int
                or activated <= state['pullback_entry_active_after_ms']):
            raise ValueError('Volume probe revision requires the existing guarded paper rule')
        mu_lock_only = plan.get('stock_rule_revision_scope') == 'mu_profit_lock_only'
        if mu_lock_only:
            if (account_id != 'mu' or state.get('symbol') != 'MUUSDT'
                    or state.get('places_orders') is not False or state.get('mode') != 'simulation'
                    or state.get('position') or state.get('position_qty', 0) != 0
                    or state['rule'].get('trail_activation_underlying_return') != .08
                    or cfg != {**state['rule'], 'trail_activation_underlying_return': .04}
                    or type(state.get('pullback_entry_active_after_ms')) is not int
                    or activated <= state['pullback_entry_active_after_ms']):
                raise ValueError('MU profit-lock revision requires a flat paper account and only the 8% to 4% change')
        exit_only = plan.get('stock_rule_revision_scope') == 'profit_exits_only'
        timing_only = plan.get('stock_rule_revision_scope') == 'entry_timing_only'
        event_only = plan.get('stock_rule_revision_scope') == 'stock_event_risk_only'
        short_only = plan.get('stock_rule_revision_scope') == 'short_confirmation_only'
        execution_only = plan.get('stock_rule_revision_scope') == 'execution_guard_only'
        pullback_only = plan.get('stock_rule_revision_scope') == 'trend_pullback_entry_only'
        if pullback_only:
            import main_trend_pullback_entry as pullback
            if (pullback.POLICY_KEY in state['rule']
                    or cfg != {**state['rule'], pullback.POLICY_KEY: pullback.POLICY}
                    or plan.get('main_stock_runtime') != 'price_led_short_v1'
                    or type(state.get('execution_guard_active_after_ms')) is not int
                    or activated <= state['execution_guard_active_after_ms']):
                raise ValueError('Pullback migration can only add the explicit entry policy after execution guards')
        if execution_only:
            import main_stock_execution_guard as guard
            if (guard.POLICY_KEY in state['rule'] or cfg != {**state['rule'], guard.POLICY_KEY: guard.POLICY}
                    or plan.get('main_stock_runtime') != 'price_led_short_v1'):
                raise ValueError('Execution-guard migration cannot change signals, technical exits or original budgets')
        budget_only = plan.get('stock_rule_revision_scope') == 'profit_budget_only'
        main_trend_only = plan.get('stock_rule_revision_scope') == 'main_trend_only'
        entry_trend_only = plan.get('stock_rule_revision_scope') == 'entry_trend_only'
        if entry_trend_only:
            import main_stock_entry_trend as entry_trend
            expected = {**state['rule'], entry_trend.POLICY_KEY: entry_trend.POLICY}
            if (entry_trend.POLICY_KEY in state['rule'] or cfg != expected
                    or plan.get('main_stock_runtime') != 'price_led_short_v1'
                    or type(state.get('main_trend_active_after_ms')) is not int
                    or activated <= state['main_trend_active_after_ms']):
                raise ValueError('Entry-trend migration cannot alter existing signals, risk, exits or clocks')
        if main_trend_only:
            import main_stock_trend as main_trend
            expected = {**state['rule'], main_trend.POLICY_KEY: main_trend.POLICY}
            if (main_trend.POLICY_KEY in state['rule'] or cfg != expected
                    or plan.get('main_stock_runtime') != 'price_led_short_v1'):
                raise ValueError('Main-trend migration cannot alter original sizing, stops or ledger rules')
        if budget_only:
            import trade_profit_budget as budget
            expected = {**state['rule'], budget.POLICY_KEY: budget.POLICY,
                'risk_fraction_per_trade': .025, 'portfolio_gross_notional_fraction': 10.0}
            if budget.POLICY_KEY in state['rule'] or cfg != expected:
                raise ValueError('Profit-budget migration cannot alter technical signals, stops or exits')
        if short_only:
            ignored = {'short_confirmation_policy'}
            if ({k: v for k, v in state['rule'].items() if k not in ignored}
                    != {k: v for k, v in cfg.items() if k not in ignored}
                    or 'short_confirmation_policy' in state['rule']
                    or 'short_confirmation_policy' not in cfg):
                raise ValueError('Short-confirmation migration cannot alter other signals, exits or risk settings')
            if plan.get('main_stock_runtime') != 'price_led_short_v1':
                raise ValueError('Short-confirmation migration requires the main paper runtime')
        if event_only:
            ignored = {'stock_event_risk_policy', 'candidate_id'}
            if ({k: v for k, v in state['rule'].items() if k not in ignored}
                    != {k: v for k, v in cfg.items() if k not in ignored}):
                raise ValueError('Stock-event migration cannot alter signals, exits or risk settings')
        if timing_only:
            ignored = {'entry_timing_policy', 'candidate_id'}
            if ({k: v for k, v in state['rule'].items() if k not in ignored}
                    != {k: v for k, v in cfg.items() if k not in ignored}):
                raise ValueError('Entry-timing migration cannot alter signals, exits or risk settings')
        if exit_only:
            ignored = {'profit_exit_policy', 'trend_exit_policy', 'candidate_id'}
            if ({k: v for k, v in state['rule'].items() if k not in ignored}
                    != {k: v for k, v in cfg.items() if k not in ignored}):
                raise ValueError('Exit-only migration cannot alter entry or risk settings')
        write_json(root / 'rule_revisions' / str(activated) / account_id / 'previous_state.json', state)
        revision = {'activated_at_ms': activated, 'activated_at_utc': arithmetic.iso(activated),
            'previous_rule': state['rule'], 'new_rule': cfg,
            'source_hash': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'reason': plan.get('stock_rule_revision_reason', 'User authorized independent per-account strategies and shorter stock signal cycles; closed-bar signals with 30s entry retries.')}
        if short_only:
            revision['scope'] = 'short_confirmation_only'
        if mu_lock_only:
            revision['scope'] = 'mu_profit_lock_only'
        if probe_only:
            revision['scope'] = 'thin_volume_probe_only'
            state['stock_probe_active_after_ms'] = activated
        if execution_only:
            revision['scope'] = 'execution_guard_only'
        if pullback_only:
            revision['scope'] = 'trend_pullback_entry_only'
        if budget_only:
            revision['scope'] = 'profit_budget_only'
        if main_trend_only:
            revision['scope'] = 'main_trend_only'
        if entry_trend_only:
            revision['scope'] = 'entry_trend_only'
        state.setdefault('rule_history', []).append(revision)
        state.update(rule=cfg, signal_timeframe=cfg['signal_timeframe'])
        if cfg.get('trend_exit_policy') != revision['previous_rule'].get('trend_exit_policy'):
            state['trend_exit_active_after_ms'] = activated
            state.pop('trend_exit_status', None)
        if pullback_only:
            state['pullback_entry_active_after_ms'] = activated
            state.update(pending_signal=None, trend_pullback_setup=None, last_signal_result='pullback_revision_wait',
                signal_status='holding' if state.get('position') else 'trend_pullback_waiting_signal')
        elif execution_only:
            state['execution_guard_active_after_ms'] = activated
            state.update(pending_signal=None, last_signal_result='execution_guard_revision_wait',
                signal_status='holding' if state.get('position') else 'waiting_for_new_closed_bar')
        elif entry_trend_only:
            state['entry_trend_active_after_ms'] = activated
            state.update(pending_signal=None, last_signal_result='entry_trend_revision_wait',
                signal_status='holding' if state.get('position') else 'waiting_for_new_closed_bar')
        elif main_trend_only:
            state['main_trend_active_after_ms'] = activated
            state.update(signal_active_after_ms=activated, pending_signal=None)
        elif budget_only:
            state['trade_profit_budget_active_after_ms'] = activated
            if state.get('position'):
                state['trade_profit_budget_legacy_position_rule'] = revision['previous_rule']
            state.update(signal_active_after_ms=activated, pending_signal=None)
            state['entry_profit_budget'] = {'enabled': True, 'allowed': False,
                'status': 'awaiting_new_signal', 'reasons': ['profit_budget_awaiting_new_signal'],
                'net_profit_target_usdt': 100., 'maximum_planned_loss_usdt': 25.}
        elif short_only:
            # Apply the alternative only to newly completed hours. Retain consumed
            # signals, existing pending identity, activation epoch and every ledger.
            state['short_confirmation_active_after_ms'] = activated
        elif event_only:
            # An event gate is entry admission, not a new signal experiment.
            # Preserve pending identity/expiry, consumed candles, activation and
            # all financial/inventory fields; every retry/fill checks the gate.
            state.pop('stock_event_risk', None)
        elif timing_only:
            # Consume no old candle again, and carry all existing inventory/ledger state.
            state.update(signal_active_after_ms=activated, pending_signal=None,
                last_signal_result='entry_timing_revision_wait',
                signal_status='holding' if state.get('position') else 'waiting_for_new_closed_bar')
        elif not (exit_only or mu_lock_only or probe_only):
            state.update(signal_active_after_ms=activated, last_signal_time_ms=None,
                last_signal_result=None, pending_signal=None, signal_status='waiting_for_first_forward_candle')
        write_json(path, state)
        journal(path.with_name('rule_revisions.jsonl'), revision)
        revisions.append({'account_id': account_id, **revision})
    if revisions:
        manifest.setdefault('rule_revisions', []).extend(revisions)
        write_json(root / 'manifest.json', manifest)


def synchronize_btc_profit_budget(plan, root, manifest):
    """Record the authorized main BTC budget without changing its producer."""
    policy = plan.get('trade_profit_budget_policy')
    if policy is None:
        return
    import trade_profit_budget as budget
    budget.validate({budget.POLICY_KEY: policy})
    account = next(account for account in plan['accounts'] if account['account_id'] == 'btc')
    path = ROOT/account['state_path']
    state = read_json(path)
    if state.get(budget.POLICY_KEY) == policy:
        if type(state.get('trade_profit_budget_active_after_ms')) is not int:
            raise ValueError('Existing BTC profit budget has no activation timestamp')
        return
    if budget.POLICY_KEY in state:
        raise ValueError('Incompatible existing BTC trade profit budget')
    activated = now_ms()
    revision = {'scope': 'profit_budget_only', 'activated_at_ms': activated,
        'activated_at_utc': arithmetic.iso(activated), 'previous_policy': None,
        'new_policy': policy, 'source_hash': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'reason': 'User authorized each main account net100 target and planned loss <=25, minimum net reward/risk 4; new forward signals only.'}
    write_json(root/'rule_revisions'/str(activated)/'btc'/'previous_state.json', state)
    state[budget.POLICY_KEY] = policy
    state['trade_profit_budget_active_after_ms'] = activated
    state.setdefault('trade_profit_budget_history', []).append(revision)
    state['entry_profit_budget'] = {'enabled': True, 'allowed': False,
        'status': 'awaiting_new_signal', 'reasons': ['profit_budget_awaiting_new_signal'],
        'net_profit_target_usdt': 100., 'maximum_planned_loss_usdt': 25.}
    write_json(path, state)
    journal(path.with_name('rule_revisions.jsonl'), revision)
    manifest.setdefault('trade_profit_budget_revisions', []).append({'account_id': 'btc', **revision})
    write_json(root/'manifest.json', manifest)


def prepare_profit_comparison(plan, root):
    """Clone cash/inventory before exit migration; the old-rule control has its own ledger."""
    comparison = plan.get('profit_exit_comparison')
    if not comparison:
        return None
    path = root / comparison['directory']
    manifest_path = path / 'manifest.json'
    stocks = [a for a in plan['accounts'] if a['account_id'] != 'btc']
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        for account in stocks:
            if not (path / account['account_id'] / 'state.json').exists():
                raise RuntimeError('Existing profit comparison missing a control ledger')
        return path, manifest
    if path.exists():
        raise RuntimeError('Incomplete profit comparison; refusing to reset controls')
    path.mkdir(parents=True)
    timestamp = now_ms()
    manifest = {'activated_at_ms': timestamp, 'activated_at_utc': arithmetic.iso(timestamp),
        'places_orders': False, 'baseline': {}, 'control_rules': {},
        'comparison_basis': 'equity/wallet changes from identical activation inventory; same public responses',
        'existing_positions': 'new exit extrema begin at first post-activation executable quote'}
    for account in stocks:
        state = read_json(ROOT / account['state_path'])
        if profit_exits.enabled(state['rule']):
            raise RuntimeError('Control must be captured before profit-rule activation')
        account_id = account['account_id']
        write_json(path / account_id / 'state.json', state)
        manifest['baseline'][account_id] = {k: state.get(k) for k in (
            'equity', 'wallet_balance', 'realized_pnl', 'fees_paid', 'funding_pnl', 'fill_count_total', 'position_qty')}
        manifest['control_rules'][account_id] = state['rule']
    write_json(manifest_path, manifest)
    return path, manifest


def bootstrap(plan):
    root = ROOT / 'data/parallel_simulation' / plan['plan_id']
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for account in plan['accounts']:
            if not (ROOT / account['state_path']).exists():
                raise RuntimeError('Existing generation is missing an account; refusing to reset')
        return root, manifest
    start = now_ms()
    manifest = {'plan_id': plan['plan_id'], 'start_ms': start, 'start_utc': arithmetic.iso(start),
        'places_orders': False, 'initial_balance_each': 1000, 'total_initial_balance': 4000,
        'max_leverage': 10, 'stock_rule': plan.get('stock_research_profile', 'not_applicable'),
        'stock_selection_reason': 'User authorized a fresh four-account generation using the latest declared rules.',
        'independent_holdout_after_start_only': True, 'forward_validated': False,
        'btc_signal_source': 'existing selected BTC supervisor, forward targets only',
        'btc_execution_model': 'existing verified mark_price_slippage_model',
        'stock_execution_model': 'observed_depth_10pct_ioc_plus_2bps; 30s protective polling',
        'funding_mark_fallback': 'published mark else 1-minute mark open proxy explicitly journaled',
        'source_hashes': {name: hashlib.sha256((ROOT / 'scripts' / name).read_bytes()).hexdigest()
            for name in ('run_parallel_simulation.py', 'stock_swing_signals.py', 'stock_swing_profiles.py', 'trading_execution.py')}}
    for account in plan['accounts']:
        path = ROOT / account['state_path']
        if path.exists():
            raise RuntimeError('Refusing to overwrite an existing paper account')
        if account['account_id'] == 'btc':
            SimulationAccount(path).reset(1000, now_ms=start)
        else:
            cfg = stock_config(plan, account['symbol'])
            write_json(path, initial_stock(account['symbol'], start, cfg))
    write_json(manifest_path, manifest)
    return root, manifest


def btc_entry_view(report, point, timestamp, clock_source):
    """Refresh entry diagnostics without executing or modifying an account."""
    quantity = float(point.get('signed_qty') or 0)
    sides = ('long', 'short') if not quantity else ('long' if quantity > 0 else 'short',)
    decisions = {side: execution_entry_gate.decision_at(report, timestamp, side) for side in sides}
    allowed = any(decision['allowed'] for decision in decisions.values())
    reasons = list(dict.fromkeys(reason for decision in decisions.values()
        for reason in decision.get('reasons', []))) if not allowed else []
    gate = {'allowed': allowed, 'status': 'allowed' if allowed else 'blocked',
            'checked_at_ms': timestamp, 'side': 'both' if len(sides) == 2 else sides[0],
            'reasons': reasons, 'by_side': decisions}
    unavailable = any(reason in ('execution_entry_context_missing', 'event_snapshot_missing',
        'factor_profile_missing', 'macro_snapshot_missing', 'current_public_sources_unavailable',
        'current_factor:missing_or_stale_factors') or reason.startswith('entry_context_unavailable:')
        for reason in reasons)
    signal_time = int(point.get('time_ms') or 0)
    sources = next((decision['factor_source_status'] for decision in decisions.values()
                    if decision.get('factor_source_status')), {})
    return {'execution_entry_gate': gate, 'entry_blockers': reasons,
            'entry_data_unavailable': unavailable,
            'entry_source_status': {'checked_at_ms': timestamp, 'clock_source': clock_source,
                'report_generated_at_utc': report.get('generated_at_utc'),
                'signal_time_ms': point.get('time_ms'),
                'signal_available_time_ms': point.get('available_time_ms'),
                'signal_age_ms': timestamp - signal_time,
                'signal_stale': signal_time < timestamp - 900_000, 'factors': sources}}


def btc_llm_entry_blocker(point, state, equity):
    """Expose the review that blocked this entry, without labelling reductions blocked."""
    gate = state.get('llm_trade_gate') or {}
    quantity = float(point.get('signed_qty') or 0)
    requested = float(gate.get('requested_target_leverage') or 0)
    if (gate.get('enabled') is not True or gate.get('status') not in
            ('rejected', 'cached_rejected', 'error_blocked') or quantity * requested <= 0):
        return None
    side = 'long' if quantity > 0 else 'short'
    if gate.get('decision_key') != f"{point.get('position_id')}:{side}":
        return None  # A past signal's rejection does not describe this one.
    current = float(state.get('position_qty') or 0) * float(state.get('last_mark_price') or 0) / equity if equity > 0 else 0
    increases = (abs(current) <= 1e-12 or current * requested < 0
                 or abs(requested) > abs(current) + 1e-9)
    if not increases:
        return None
    return 'llm_trade_gate_unavailable' if gate['status'] == 'error_blocked' else 'llm_trade_gate_rejected'


BTC_PULLBACK_RETRY_STATUSES = frozenset({
    'waiting_retrace', 'waiting_confirmation', 'ready', 'data_unavailable',
})


def btc_pullback_retry(state, point, profile):
    """Retry only an unfilled direction; existing inventory keeps candle cadence."""
    if profile.get('btc_pullback_entry_policy') is None:
        return False
    quantity = float(point.get('signed_qty') or 0)
    held = float(state.get('position_qty') or 0)
    if held and quantity * held > 0:
        return False
    pending = state.get('btc_pullback_pending') or {}
    decision = state.get('btc_pullback_entry') or {}
    if isinstance(pending, dict) and pending.get('status') in BTC_PULLBACK_RETRY_STATUSES:
        return True  # Also deliver flat/source changes and expiry for cancellation.
    if isinstance(pending, dict) and pending.get('status') in {
            'no_structure', 'expired', 'structure_invalidated', 'cancelled', 'invalid_source'}:
        source = f"{point.get('position_id')}:{point.get('origin_signal_time_ms')}:{'long' if quantity > 0 else 'short'}"
        return bool(quantity and pending.get('source_key') and pending['source_key'] != source)
    return (bool(quantity) and isinstance(decision, dict)
            and decision.get('status') in BTC_PULLBACK_RETRY_STATUSES)


def btc_pullback_market_data(client, point, asof_ms, policy=None):
    """Load the original hourly prefix and subsequent closed 5m confirmation bars.

    Reuse the validated interval cache without fetching a second funding history.
    Opening-only ticks stay outside OHLC input, even when already in that cache.
    A failed source is attached to the report so execution can still reduce risk.
    """
    result = {'hourly': [], 'five_minute': [], 'asof_ms': asof_ms,
              'complete': False, 'diagnostics': {}}
    origin = point.get('origin_signal_time_ms')
    if (not isinstance(origin, int) or isinstance(origin, bool)
            or origin <= 0 or origin > asof_ms or origin % SIGNAL_INTERVALS['1h']):
        return {**result, 'reason': 'btc_pullback_data_unavailable',
                'missing_reason': 'Original hourly signal timestamp is unavailable or invalid'}
    cache = ROOT / 'data/runtime/market_cache'
    try:
        selected = btc_pullback_entry.validate_policy(
            policy if policy is not None else {'mode': btc_pullback_entry.MODE})
        # The default includes the signal candle and 48 earlier completed hours.
        # Longer valid policies also need their complete original indicator prefix.
        history_hours = max(selected['lookback_hours'], selected['atr_period'] + 1, 49)
        hourly_start = max(0, origin - history_hours * SIGNAL_INTERVALS['1h'])
        hours, _, diagnostics = market_data_runtime._load_interval(
            client, 'BTCUSDT', '1h', hourly_start, asof_ms, cache)
        result['hourly'] = [market_data_runtime.sim.candle_to_compact(bar) for bar in hours
                            if bar.close_time_ms <= asof_ms]
        result['diagnostics']['1h'] = diagnostics
        # Before the first post-signal 5m close, empty confirmation input is valid.
        if origin + FIVE_MINUTES - 1 <= asof_ms:
            five, _, diagnostics = market_data_runtime._load_interval(
                client, 'BTCUSDT', '5m', origin, asof_ms, cache)
            result['five_minute'] = [market_data_runtime.sim.candle_to_compact(bar) for bar in five
                                     if origin <= bar.open_time_ms and bar.close_time_ms <= asof_ms]
            result['diagnostics']['5m'] = diagnostics
        result['complete'] = True
        return result
    except Exception as exc:
        if isinstance(exc, market_data_runtime.MarketDataUnavailable):
            result['diagnostics']['unavailable'] = exc.diagnostics
        return {**result, 'reason': 'btc_pullback_data_unavailable',
                'missing_reason': f'{type(exc).__name__}: {exc}'[:240]}


def btc_step(account, root, manifest, client):
    path = ROOT / account['state_path']
    profile = json.loads((ROOT / account['strategy_path']).read_text(encoding='utf-8'))
    saved = read_json(path) if path.exists() else {}
    if saved.get('trade_profit_budget_policy') is not None:
        from main_btc_budget_runtime import BudgetSimulationAccount
        execution = BudgetSimulationAccount(path, policy=saved['trade_profit_budget_policy'],
            active_after_ms=saved['trade_profit_budget_active_after_ms'])
    else:
        execution = SimulationAccount(path, profit_exit_policy=profile.get('profit_exit_policy'))
    try:
        clock = decision_runtime.resolve_clock(client)
    except Exception as exc:
        # Risk observation has its own timestamped-mark fallback. A failed
        # decision clock must not prevent that independent protective attempt.
        clock = {'time_ms': now_ms(), 'source': 'unavailable',
                 'primary_error': type(exc).__name__ + ': ' + str(exc)[:240]}
    clock_monotonic = time.monotonic()
    health = simulation_risk_monitor.monitor(client, clock['time_ms'], account=execution,
        status_path=path.with_name('risk_monitor.json'), clock_source=clock['source'],
        clock_available=clock['source'] == 'exchange', clock_error=clock.get('primary_error'),
        mark_observation=clock.get('mark_observation'),
        freshness_reference_ms=clock.get('freshness_reference_ms'),
        reference_received_monotonic=clock.get('reference_received_monotonic'))
    if clock['source'] != 'exchange':
        state = execution.load()
        snapshot = execution.snapshot(state.get('last_mark_price'))
        risk = (health or {}).get('monitor') or {}
        return {'symbol': 'BTCUSDT', 'status': 'degraded', 'checked_at_utc': arithmetic.iso(now_ms()),
                'equity': snapshot['account']['margin_balance'], 'wallet_balance': state['wallet_balance'],
                'return_pct': snapshot['account']['realized_return_pct'], 'position_qty': state['position_qty'],
                'fill_count_total': state['fill_count_total'], 'fees_paid': state['fees_paid'],
                'funding_pnl': state['funding_pnl'], 'max_drawdown_pct': state['max_drawdown_pct'],
                'last_mark_price': state.get('last_mark_price'), 'entry_price': state.get('entry_price'),
                'signal_status': 'entry_data_unavailable', 'entry_blockers': ['exchange_clock_unavailable'],
                'profit_exit_status': state.get('profit_exit_status'), 'risk_monitor': risk,
                'entry_profit_budget': state.get('main_btc_profit_budget') or state.get('entry_profit_budget'),
                'errors': {**risk.get('errors', {}),
                           'exchange_clock': clock.get('primary_error') or 'No current exchange clock'}}
    report_path = ROOT / account.get('strategy_report_path',
        'data/paper_trading/' + profile['candidate_id'] + '_report.json')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if 'entry_timing_policy' in profile:
        report.setdefault('shadow_profile', {})['entry_timing_policy'] = profile['entry_timing_policy']
    if profile.get('btc_pullback_entry_policy') is not None:
        report.setdefault('shadow_profile', {})['btc_pullback_entry_policy'] = profile['btc_pullback_entry_policy']
    elif isinstance(report.get('shadow_profile'), dict):
        # The selected profile controls opt-in, including a stale producer report.
        report['shadow_profile'].pop('btc_pullback_entry_policy', None)
    if 'profit_exit_policy' in profile:
        report.setdefault('shadow_profile', {})['profit_exit_policy'] = profile['profit_exit_policy']
    if 'entry_qualification' in account:
        report['strategy_qualification'] = account['entry_qualification']
    point = report.get('execution_target') or (report.get('summary') or {}).get('last_equity_point') or {}
    state = execution.load()
    status = 'waiting_for_first_forward_candle'
    pullback_data = None
    if int(point.get('available_time_ms') or point.get('time_ms') or 0) >= manifest['start_ms']:
        if (state.get('last_signal_time_ms') != point.get('time_ms')
                or btc_pullback_retry(state, point, profile)):
            # Do not inherit a pre-generation position even after observing a flat target.
            origin = point.get('origin_signal_time_ms')
            if point.get('signed_qty') and (origin is None or int(origin) < manifest['start_ms']):
                report = json.loads(json.dumps(report))
                report['execution_target'] = {**point, 'signed_qty': 0, 'position_id': 'flat'}
            execution_point = report.get('execution_target') or point
            requested = float(execution_point.get('signed_qty') or 0)
            held = float(state.get('position_qty') or 0)
            if (profile.get('btc_pullback_entry_policy') is not None and requested
                    and (not held or requested * held < 0)):
                cutoff_ms = clock['time_ms'] + max(0, int((time.monotonic() - clock_monotonic) * 1000))
                window = btc_entry_timing.decision_at(report, execution_point,
                    current_qty=held, now_ms=cutoff_ms)
                if window['allowed']:
                    pullback_data = btc_pullback_market_data(client, execution_point, cutoff_ms,
                        profile['btc_pullback_entry_policy'])
                    report['btc_pullback_market_data'] = pullback_data
            write_json(path.with_name('last_report.json'), report)
            result = execute_report('simulation', report, client, account=execution)
            journal(path.with_name('execution.jsonl'), {'time_utc': arithmetic.iso(now_ms()), 'result': result,
                'report_generated_at_utc': report.get('generated_at_utc')})
        status = 'healthy'
    if int(point.get('time_ms') or 0) < clock['time_ms'] - 900_000:
        status = 'degraded'
    state = execution.load()
    snapshot = execution.snapshot(state.get('last_mark_price'))
    if (health or {}).get('monitor', {}).get('status') != 'healthy':
        status = 'degraded'
    # Reports advance on candles; snapshot availability can change on every poll.
    # Reevaluate current sources even when this target was already reconciled.
    checked_ms = clock['time_ms'] + max(0, int((time.monotonic() - clock_monotonic) * 1000))
    entry_view = btc_entry_view(report, point, checked_ms, clock['source'])
    timing = btc_entry_timing.decision_at(report, point,
        current_qty=float(state.get('position_qty') or 0), now_ms=checked_ms)
    entry_view['btc_entry_timing'] = timing
    entry_view['entry_blockers'].extend(timing['reasons'])
    target_view = {**point, 'target_leverage': point.get('signed_qty', 0)}
    if profit_reentry_blocked(state, target_view):
        entry_view['entry_blockers'].append('profit_target_signal_consumed')
    unavailable = entry_view.pop('entry_data_unavailable')
    llm_blocker = btc_llm_entry_blocker(point, state, snapshot['account']['margin_balance'])
    if llm_blocker:
        entry_view['entry_blockers'].append(llm_blocker)
        unavailable = unavailable or llm_blocker == 'llm_trade_gate_unavailable'
    pullback = state.get('btc_pullback_entry')
    if (profile.get('btc_pullback_entry_policy') is not None and isinstance(pullback, dict)
            and timing['requires_new_direction']):
        entry_view['entry_blockers'].extend(pullback.get('reasons') or [])
        unavailable = unavailable or pullback.get('status') == 'data_unavailable'
    if pullback_data is not None and not pullback_data['complete']:
        unavailable = True
        if 'btc_pullback_data_unavailable' not in entry_view['entry_blockers']:
            entry_view['entry_blockers'].append('btc_pullback_data_unavailable')
    signal_status = 'no_signal' if not point.get('signed_qty') else 'signal_observed'
    if 'strategy_not_qualified' in entry_view['entry_blockers']:
        signal_status = 'strategy_not_qualified'
    elif unavailable:
        status, signal_status = 'degraded', 'entry_data_unavailable'
    elif entry_view['entry_blockers']:
        signal_status = 'entry_blocked'
    return {'symbol': 'BTCUSDT', 'status': status, 'checked_at_utc': arithmetic.iso(now_ms()),
            'equity': snapshot['account']['margin_balance'], 'wallet_balance': state['wallet_balance'],
            'return_pct': snapshot['account']['realized_return_pct'], 'position_qty': state['position_qty'],
            'fill_count_total': state['fill_count_total'], 'fees_paid': state['fees_paid'],
            'funding_pnl': state['funding_pnl'], 'max_drawdown_pct': state['max_drawdown_pct'],
            'last_mark_price': state.get('last_mark_price'), 'signal_time_ms': point.get('time_ms'),
            'entry_price': state.get('entry_price'),
            'signal_status': signal_status,
            'entry_profit_budget': state.get('main_btc_profit_budget') or state.get('entry_profit_budget'),
            'llm_trade_gate': state.get('llm_trade_gate'),
            'profit_exit_status': state.get('profit_exit_status'),
            'btc_pullback_entry': pullback if profile.get('btc_pullback_entry_policy') is not None else None,
            'entry_qualification': account.get('entry_qualification'),
            'risk_monitor': (health or {}).get('monitor'),
            **entry_view,
            'errors': (health or {}).get('monitor', {}).get('errors', {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=30)
    parser.add_argument('--require-existing', action='store_true',
                        help='Refuse to initialize accounts when switching an existing service')
    args = parser.parse_args()
    if args.poll_seconds < 5:
        raise ValueError('Poll interval must be at least five seconds')
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if plan['execution_mode'] != 'simulation' or plan['live_orders_allowed'] is not False:
        raise ValueError('Only simulation plans are accepted')
    root = ROOT / 'data/parallel_simulation' / plan['plan_id']
    if args.require_existing:
        require_existing_accounts(plan, root)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_process_lock(root / 'runner.lock'):
        _run_locked(plan, root, args)


def require_existing_accounts(plan, root):
    missing = [a['account_id'] for a in plan['accounts'] if not (ROOT / a['state_path']).exists()]
    if not (root / 'manifest.json').exists() or missing:
        raise RuntimeError('Original four-account generation unavailable; refusing to create/reset accounts. '
                           'Missing ledgers: ' + ', '.join(missing))


def comparison_responses(worker, responses):
    """Share execution observations while honoring the control signal interval."""
    try:
        payload = worker.venue.get('klines', {'symbol':worker.symbol,
            'interval':worker.signal_timeframe, 'limit':500})
        signal_response = ('signal', payload, None)
    except Exception as exc:
        signal_response = ('signal', None, type(exc).__name__ + ': ' + str(exc)[:160])
    return [row for row in responses if row[0] != 'signal'] + [signal_response]


def heartbeat_views(accounts, completed_at, observed_at, poll_seconds):
    """Mark stalled workers without presenting old quotes as a fresh poll."""
    stale_after = max(90, 3 * poll_seconds)
    result = {}
    for account_id, account in accounts.items():
        age = max(0.0, observed_at - completed_at[account_id])
        view = {**account, 'heartbeat_age_seconds': round(age, 3),
                'heartbeat_stale': age >= stale_after}
        if view['heartbeat_stale']:
            view['status'] = 'degraded'
            view['errors'] = {**(account.get('errors') or {}),
                'worker_heartbeat': f'No completed account poll for {int(age)} seconds'}
        result[account_id] = view
    return result


def runner_journal(path, row):
    """Best-effort diagnostics must not terminate an account worker."""
    try:
        journal(path, row)
    except OSError:
        pass


def publish_status(path, payload):
    """A transient status-file sharing error is retried by the next heartbeat."""
    try:
        write_json(path, payload)
        return True
    except OSError as exc:
        runner_journal(path.with_name('runner_errors.jsonl'), {
            'time_utc': arithmetic.iso(now_ms()), 'operation': 'publish_status',
            'error': type(exc).__name__ + ': ' + str(exc)[:180]})
        return False


def _run_locked(plan, root, args):
    root, manifest = bootstrap(plan)
    comparison = prepare_profit_comparison(plan, root)
    synchronize_stock_rules(plan, root, manifest)
    synchronize_btc_profit_budget(plan, root, manifest)
    status_path = root / 'status.json'
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    venue = PublicAster()
    client = BinanceTerminalClient()
    workers = {}
    controls = {}
    control_shared = {}
    shared = {}
    completed_at = {account['account_id']: time.monotonic() for account in plan['accounts']}
    for account in plan['accounts']:
        shared[account['account_id']] = {'symbol': account['symbol'], 'status': 'starting',
            'checked_at_utc': None, 'errors': {}}
    mutex = threading.Lock()
    def publish():
        with mutex:
            publish_status(status_path, {'plan_id': plan['plan_id'], 'mode': 'SIMULATION', 'places_orders': False,
                'pid': os.getpid(), 'running': not STOP.is_set(), 'started_at_utc': manifest['start_utc'],
                'updated_at_utc': arithmetic.iso(now_ms()), 'poll_seconds': args.poll_seconds,
                'accounts': heartbeat_views(shared, completed_at, time.monotonic(), args.poll_seconds),
                'forward_validated': False,
                'profit_exit_comparison': ({'activated_at_utc': comparison[1]['activated_at_utc'],
                    'baseline': comparison[1]['baseline'], 'controls': dict(control_shared)} if comparison else None)})
    for account in plan['accounts']:
        if account['account_id'] != 'btc':
            state = json.loads((ROOT / account['state_path']).read_text(encoding='utf-8'))
            account_type = StockAccount
            if 'short_confirmation_policy' in state['rule']:
                if plan.get('main_stock_runtime') != 'price_led_short_v1':
                    raise ValueError('Main short-confirmation runtime must be explicitly enabled')
                from main_stock_runtime import MainStockAccount
                account_type = MainStockAccount
            workers[account['account_id']] = account_type(ROOT / account['state_path'], venue,
                account['symbol'], state['rule'])
            if comparison:
                path = comparison[0] / account['account_id'] / 'state.json'
                controls[account['account_id']] = StockAccount(path, venue, account['symbol'], read_json(path)['rule'])
    def run(account):
        account_id = account['account_id']
        while not STOP.is_set():
            try:
                if account_id == 'btc':
                    result = btc_step(account, root, manifest, client)
                elif account_id in controls:
                    responses = workers[account_id].market_data(
                        force_rules=controls[account_id].rules is None,
                        force_signal=controls[account_id].candle_bucket != now_ms() // FIVE_MINUTES)
                    # Read once for both arms, including contract rules and closed candles.
                    try:
                        control_responses = (comparison_responses(controls[account_id], responses)
                            if controls[account_id].signal_timeframe != workers[account_id].signal_timeframe
                            else responses)
                        control = controls[account_id].step(control_responses)
                        control_view = {k: control.get(k) for k in ('equity', 'wallet_balance',
                            'realized_pnl', 'fees_paid', 'funding_pnl', 'position_qty', 'fill_count_total',
                            'status', 'checked_at_utc', 'errors')}
                    except Exception as exc:
                        control_view = {'status': 'degraded', 'checked_at_utc': arithmetic.iso(now_ms()),
                            'errors': {'worker': type(exc).__name__ + ': ' + str(exc)[:180]}}
                        journal(controls[account_id].path.with_name('errors.jsonl'), control_view)
                    with mutex:
                        control_shared[account_id] = control_view
                    result = workers[account_id].step(responses)
                else:
                    result = workers[account_id].step()
                view = {k: result.get(k) for k in ('symbol', 'status', 'checked_at_utc', 'equity', 'wallet_balance',
                    'return_pct', 'position_qty', 'fill_count_total', 'fees_paid', 'funding_pnl', 'max_drawdown_pct',
                    'last_mark_price', 'entry_price', 'signal_status', 'signal_timeframe', 'signal_family', 'entry_direction', 'next_signal_time_ms',
                    'last_signal_time_ms', 'signal_active_after_ms', 'entry_checks', 'entry_blockers', 'entry_qualification',
                    'swing_confirmation', 'short_confirmation', 'long_confirmation', 'main_stock_runtime',
                    'current_trend', 'entry_trend_confirmation', 'entry_trend_runtime', 'trend_pullback_setup',
                    'entry_trend_execution', 'entry_trend_active_after_ms',
                    'main_trend_exit_status', 'main_sector_status',
                    'main_trend_profit_protection', 'main_trend_active_after_ms', 'entry_profit_budget',
                    'execution_entry_gate', 'entry_source_status', 'llm_trade_gate', 'errors', 'observations',
                    'btc_entry_timing', 'btc_pullback_entry', 'stock_entry_timing', 'stock_event_risk',
                    'profit_exit_status', 'realized_pnl', 'risk_monitor')}
                # Heartbeats share the host clock used by the local UI. Market
                # timestamps keep their exchange clock for freshness validation.
                view['market_checked_at_utc'] = result.get('checked_at_utc')
                view['checked_at_utc'] = arithmetic.iso(now_ms())
                with mutex:
                    shared[account_id] = view
                    completed_at[account_id] = time.monotonic()
            except Exception as exc:
                with mutex:
                    prior = dict(shared.get(account_id, {}))
                errors = {'worker': type(exc).__name__ + ': ' + str(exc)[:180]}
                try:
                    ledger = json.loads((ROOT / account['state_path']).read_text(encoding='utf-8'))
                except (OSError, ValueError, UnicodeError) as ledger_exc:
                    ledger = {}
                    errors['ledger'] = type(ledger_exc).__name__ + ': ' + str(ledger_exc)[:180]
                if prior.get('status') == 'starting' and ledger:
                    prior = {k: ledger.get(k) for k in ('wallet_balance', 'fill_count_total', 'fees_paid',
                        'funding_pnl', 'max_drawdown_pct', 'position_qty', 'last_mark_price')}
                    prior['equity'] = ledger.get('equity')
                    if prior['equity'] is None and not ledger.get('position_qty'):
                        prior['equity'] = ledger['wallet_balance']
                    prior['return_pct'] = (prior['equity'] / 1000 - 1) * 100 if prior['equity'] is not None else None
                with mutex:
                    shared[account_id] = {**prior, 'symbol': account['symbol'], 'status': 'degraded',
                        'checked_at_utc': arithmetic.iso(now_ms()), 'errors': errors,
                        'risk_monitor': ledger.get('risk_monitor') or prior.get('risk_monitor')}
                    completed_at[account_id] = time.monotonic()
                    failed_view = dict(shared[account_id])
                runner_journal(root / account_id / 'errors.jsonl', failed_view)
            publish()
            if args.once:
                break
            STOP.wait(args.poll_seconds)
    publish()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(run, account): account['account_id'] for account in plan['accounts']}
            def check_future(future):
                try:
                    future.result()
                except BaseException as exc:
                    account_id = futures[future]
                    with mutex:
                        shared[account_id] = {**shared[account_id], 'status': 'degraded',
                            'checked_at_utc': arithmetic.iso(now_ms()),
                            'errors': {'worker': type(exc).__name__ + ': ' + str(exc)[:180]}}
                        completed_at[account_id] = time.monotonic()
                    raise
            try:
                if args.once:
                    for future in as_completed(futures):
                        check_future(future)
                else:
                    while not STOP.wait(min(5, args.poll_seconds)):
                        publish()
                        for future in futures:
                            if future.done():
                                check_future(future)
            except BaseException as exc:
                STOP.set()
                runner_journal(root / 'runner_errors.jsonl', {
                    'time_utc': arithmetic.iso(now_ms()), 'operation': 'worker_coordinator',
                    'error': type(exc).__name__ + ': ' + str(exc)[:180]})
                raise
    finally:
        STOP.set()
        publish()


if __name__ == '__main__':
    main()
