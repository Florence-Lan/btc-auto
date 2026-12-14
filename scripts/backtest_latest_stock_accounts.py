"""Replay the currently loaded stock accounts against recorded paper snapshots."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import main_stock_runtime as runtime
import main_stock_sector as sector
import research_surge_book_audit as audit
import research_surge_both_directions as directional
import research_stock_surge_entries as study
from replay_missed_stock_entries import recorded_responses
import run_parallel_simulation as paper

EVENT_MODULE = paper.stock_event_risk
CASES = {'normal': (1, 0), 'double': (2, 0), 'double_lag60s': (2, 60_000)}
ACTIVATIONS = ('trade_profit_budget', 'short_confirmation', 'main_trend', 'entry_trend',
               'execution_guard', 'pullback_entry')


class MemoryState:
    def __init__(self, value):
        self.value = value

    def __fspath__(self):
        return 'state.json'

    def read_text(self, encoding=None):
        return json.dumps(self.value)

    def with_name(self, name):
        return Path(name)


class RecordedEvents:
    def __init__(self):
        self.current = None

    def __getattr__(self, name):
        return getattr(EVENT_MODULE, name)

    def evaluate(self, config, symbol, reference_ms, **kwargs):
        return dict(self.current or {'enabled': True, 'allowed': False, 'status': 'unavailable',
                                     'reasons': ['recorded_calendar_decision_unavailable']})


class SettlementMarks:
    def __init__(self, directory, market):
        self.symbol = market.symbol
        self.prices = {at//60_000*60_000: price for at, _, price in market.funding if price}
        self.missing = set()
        path = directory/'funding.jsonl'
        if path.exists():
            for row in read_lines(path):
                if row.get('price_method') == 'one_minute_mark_open_proxy':
                    self.prices[int(row['fundingTime'])//60_000*60_000] = row['settlement_price']

    def get(self, endpoint, params):
        if endpoint != 'markPriceKlines' or params.get('symbol') != self.symbol:
            raise ValueError('Historical requests are disabled')
        at = int(params['startTime'])
        if at in self.prices:
            return [[at, self.prices[at]]]
        self.missing.add(at)
        raise ValueError('Recorded settlement mark is unavailable')


def read_lines(path):
    with path.open('rb') as handle:
        for line in handle:
            if line.endswith(b'\n'):
                yield json.loads(line)


class ArchivedSector:
    def __init__(self, directory, inception):
        self.inception = inception
        self.rows = sorted(read_lines(directory/'main_sector_quotes.jsonl'), key=lambda row: row['ingested_at_ms'])
        self.times = [row['ingested_at_ms'] for row in self.rows]
        self.conflicts = defaultdict(list)
        for row in self.rows:
            if row.get('record_type') == 'conflict':
                self.conflicts[row['observed_date']].append(row)

    def decision(self, timestamp, **kwargs):
        end = bisect_right(self.times, timestamp)
        if not end:
            return sector.evaluate([], timestamp=timestamp, inception_ms=self.inception)
        last = self.rows[end-1]
        start = bisect_right(self.times, timestamp-sector.HISTORY_MS)
        current = [row for row in self.rows[start:end] if row['observed_date'] == last['observed_date']]
        conflicts = [row for row in self.conflicts[last['observed_date']] if row['ingested_at_ms'] <= timestamp]
        return sector.evaluate(current+conflicts, timestamp=timestamp, inception_ms=self.inception)


class ReplayAccount(runtime.MainStockAccount):
    def __init__(self, memory, venue, symbol, cfg, sector_source, lag):
        super().__init__(memory, venue, symbol, cfg)
        self.sector_source = sector_source
        self.lag = lag
        self.at = 0
        self.ready = {}

    def now_ms(self):
        return self.at

    def sector_loader(self, timestamp, *, phase='observation'):
        return self.sector_source.decision(timestamp)

    def _current_diagnostics(self, state):
        # Report-only computed fields. The base step and phase-specific gates remain active.
        return None

    def record_stock_event_risk(self, state, phase, reference_ms=None):
        result = super().record_stock_event_risk(state, phase, reference_ms)
        if phase != 'fill' or not self.lag or not result.get('allowed'):
            return result
        pending = state['pending_signal']
        key = (pending['boundary_ms'], pending['signal']['direction'])
        first = self.ready.setdefault(key, self.at)
        if self.at < first+self.lag:
            return {**result, 'allowed': False, 'reasons': ['replay_entry_order_latency']}
        return result


def run(directory, market, cfg, sector_inception, start, end, multiplier, delay):
    symbol = market.symbol
    scenarios = deepcopy(cfg)
    scenarios['taker_fee_rate_assumption'] *= multiplier
    scenarios['adverse_slippage_fraction_assumption'] *= multiplier
    scenarios['stock_event_risk_policy']['effective_from_ms'] = start-10
    seed = paper.initial_stock(symbol, start, scenarios)
    seed.update({f'{key}_active_after_ms': start-9+i for i, key in enumerate(ACTIVATIONS)})
    memory = MemoryState(seed)
    calendar = RecordedEvents()
    venue = SettlementMarks(directory, market)
    logs = defaultdict(list)
    statuses, blockers = Counter(), Counter()
    equity = []
    longest_gap = 0
    previous = start
    evidence_rows = 0
    split_inventory = None
    indicator_cache = {}
    compute = paper.signals.compute_indicators

    def write(path, value):
        if isinstance(path, MemoryState):
            memory.value = value

    def journal(path, value):
        name = Path(path).name
        if name in ('closed_trades.jsonl', 'fills.jsonl', 'funding.jsonl', 'signals.jsonl'):
            logs[name].append(deepcopy(value))

    def indicators(bars, config):
        key = (bars[0].time_ms, bars[-1].time_ms, len(bars))
        if key not in indicator_cache:
            if len(indicator_cache) >= 8:
                indicator_cache.clear()
            indicator_cache[key] = compute(bars, config)
        return indicator_cache[key]

    clock = [start]
    with patch.multiple(paper, read_json=lambda path: memory.value, write_json=write,
                        journal=journal, runner_journal=journal, now_ms=lambda: clock[0],
                        stock_event_risk=calendar), patch.object(runtime, '_BASE_WRITE', write), \
            patch.object(paper.signals, 'compute_indicators', indicators):
        worker = ReplayAccount(memory, venue, symbol, scenarios, ArchivedSector(directory, sector_inception), delay)
        worker.rules = json.loads((directory/'contract_rules.json').read_text(encoding='utf-8'))
        for at, row in audit.observations(directory/'observations.jsonl', start, end):
            if symbol == 'SNDKUSDT' and previous < runtime.SNDK_SPLIT_HOUR_MS <= at:
                split_inventory = memory.value.get('position_qty', 0)
                if split_inventory:
                    raise ValueError('Open virtual inventory at SNDK split requires a corporate-action replay')
            longest_gap = max(longest_gap, at-previous)
            previous = at
            worker.at = clock[0] = at
            calendar.current = row.get('stock_event_risk')
            evidence_rows += calendar.current is not None
            # A later phase-specific sector veto must be recomputed for this replay's direction.
            responses = recorded_responses(row)
            archived_errors = row.get('errors') or {}
            if archived_errors.get('rules'):
                responses.append(('rules', None, archived_errors['rules']))
            # Only a 12-bar tail was archived. It spans the production entry
            # and pullback lookbacks; retain the source's omissions and errors.
            try:
                state = worker.step(responses)
            except ValueError:
                if not (memory.value.get('errors') or {}).get('mark'):
                    raise
                state = memory.value
            statuses[state.get('signal_status') or 'unavailable'] += 1
            blockers.update(state.get('entry_blockers', []))
            equity.append((at, state['equity']))
            if len(equity) % 20_000 == 0:
                print(symbol, multiplier, delay, len(equity), 'snapshots', flush=True)
    if not equity:
        raise ValueError('No archived observations in replay window')
    state = memory.value
    high, drawdown = 1000., 0.
    for _, balance in equity:
        high = max(high, balance)
        drawdown = max(drawdown, (high-balance)/high*100)
    closed = defaultdict(lambda: {'net': 0., 'complete': False})
    for fill in logs['closed_trades.jsonl']:
        trade = closed[fill['entry_time_ms']]
        trade['net'] += fill['net_pnl']
        trade['complete'] |= fill['position_closed']
    entries = [{'at': row['time_ms'], 'entry': row['price'], 'direction': 1 if row['side'] == 'BUY' else -1,
                'net': closed[row['time_ms']]['net'] if closed[row['time_ms']]['complete'] else None}
               for row in logs['fills.jsonl'] if row['reason'].startswith('fresh_closed_')]
    moves = directional.label(market, start, end, 1)+directional.label(market, start, end, -1)
    coverage = directional.directional_coverage(moves, entries)
    round_trips = [record['net'] for record in closed.values() if record['complete']]
    return {'summary': {'symbol': symbol, 'equity': state['equity'], 'net_usdt': state['equity']-1000,
                        'drawdown_pct': drawdown, 'round_trips': len(round_trips),
                        'wins': sum(net > 0 for net in round_trips), 'entries': len(entries),
                        'fees_usdt': state['fees_paid'], 'funding_pnl_usdt': state['funding_pnl'],
                        'open_quantity': state['position_qty'], 'observations': len(equity),
                        'recorded_calendar_observations': evidence_rows, 'largest_gap_ms': max(longest_gap,end-previous),
                        'early_up': sum(row['direction'] == 1 for row in coverage),
                        'early_down': sum(row['direction'] == -1 for row in coverage),
                        'up_events': sum(row['direction'] == 1 for row in moves),
                        'down_events': sum(row['direction'] == -1 for row in moves),
                        'missing_settlement_mark_minutes': sorted(venue.missing), 'split_inventory': split_inventory},
            'equity_curve': equity, 'covers': coverage, 'entries': entries,
            'journals': dict(logs), 'statuses': dict(statuses), 'blockers': dict(blockers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('context', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('start')
    parser.add_argument('end')
    parser.add_argument('--account', choices=audit.ACCOUNTS.values(), required=True)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=tuple(CASES))
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument('--stock-budget-fraction', type=float, choices=(0.25, 1.0),
                        help='Override the paper profit and loss budgets for this replay only.')
    sizing.add_argument('--thin-volume-probe', action='store_true',
                        help='Try a quarter budget only when the full order exceeds the prior volume cap alone.')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start, end = map(paper.arithmetic.parse_time, (args.start, args.end))
    symbol = next(symbol for symbol, account in audit.ACCOUNTS.items() if account == args.account)
    directory = audit.MAIN/args.account
    active = json.loads((directory/'state.json').read_text(encoding='utf-8'))
    assert active['mode'] == 'simulation' and active['places_orders'] is False
    rule = dict(active['rule'])
    if args.stock_budget_fraction is not None:
        rule['stock_profit_budget_fraction'] = args.stock_budget_fraction
        rule.pop('stock_thin_volume_probe', None)
    if args.thin_volume_probe:
        rule['stock_thin_volume_probe'] = True
        rule.pop('stock_profit_budget_fraction', None)
    market = study.Market(symbol, audit.load(args.context, True)['symbols'][symbol])
    results = {case: run(directory, market, rule, active['main_trend_active_after_ms'], start, end,
                         *CASES[case]) for case in args.cases}
    report = {'mode': 'recorded_snapshots_current_main_stock_account_replay', 'places_orders': False,
              'start_ms': start, 'end_exclusive_ms': end,
              'rule_sha256': hashlib.sha256(json.dumps(rule, sort_keys=True).encode()).hexdigest(),
              'current_rule': rule, 'stock_budget_fraction_override': args.stock_budget_fraction, 'cases': results,
              'inputs': {'book_candle_funding': 'archived paper observations',
                         'calendar': 'recorded decisions', 'sector': 'archived causal NQ journal',
                         'funding_mark_fallback': 'archived or public one-minute mark open at settlement',
                         'contract_filters': 'current saved rules', 'activation': 'current strategy backcast',
                         'stress_delay': 'after first otherwise executable entry; exits run normally'}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(symbol, json.dumps({k:v['summary'] for k,v in results.items()}), flush=True)


if __name__ == '__main__':
    main()
