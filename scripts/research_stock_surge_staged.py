"""Research-only staged stock entries using the frozen rebound and retest signals."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import requests

from download_stock_swing_snapshot import VENUES, fetch_funding, get, millis
import research_stock_surge_entries as study
import research_stock_surge_followup as follow

FIVE, HOUR = study.FIVE, study.HOUR
START = millis('2026-07-01T00:00:00+08:00')
END = millis('2026-11-26T22:00:00+08:00')
WINDOWS = {
    'new_older_july': ('2026-07-01T00:00:00+08:00', '2026-07-24T00:00:00+08:00'),
    'new_older_august': ('2026-07-24T00:00:00+08:00', study.WINDOWS['development'][0]),
    **follow.WINDOWS,
    'new_nov26': (follow.WINDOWS['unseen_nov24_26'][1], '2026-11-26T22:00:00+08:00'),
}
CONTROLS = ('hourly_retest', 'five_minute_rebound', 'first_retest_reclaim')
PLANS = {
    'probe25_net100_exit30': (.25, 30, 'net100'),
    'probe50_net100_exit30': (.50, 30, 'net100'),
    'probe25_net100_hold': (.25, None, 'net100'),
    'probe25_risk_only_exit30': (.25, 30, 'risk_only'),
}
CASES = {'normal': (1, False), 'double': (2, False), 'double_lag5': (2, True)}


def extend_snapshot(original, target):
    raw = original.read_bytes()
    source = json.loads(gzip.decompress(raw))
    base, prefix = VENUES['aster']
    previous_start = millis(study.WINDOWS['development'][0])
    with requests.Session() as session:
        clock = get(session, base, prefix, '/time')
    if END > int(clock['serverTime']) or target.exists():
        raise ValueError('Snapshot cutoff unavailable or output already exists')

    def extend(symbol):
        data = source['symbols'][symbol]
        with requests.Session() as session:
            def fetch(left, right, step, interval):
                rows = {}
                for first in range(left, right, 1000*step):
                    last = min(first + 1000*step, right)
                    args = {'symbol': symbol, 'interval': interval, 'startTime': first,
                            'endTime': last-1, 'limit': 1000}
                    for attempt in range(3):
                        try:
                            batch = get(session, base, prefix, '/klines', args)
                            break
                        except requests.RequestException:
                            if attempt == 2:
                                raise
                    for row in batch:
                        opened = int(row[0])
                        if first <= opened < last and int(row[6]) == opened + step - 1:
                            rows[opened] = row
                if sorted(rows) != list(range(left, right, step)):
                    raise ValueError(f'Incomplete {symbol} {interval} extension')
                return [rows[t] for t in sorted(rows)]

            for key, interval, step, start in (
                ('hourly', '1h', HOUR, START - 505*HOUR), ('five', '5m', FIVE, START - 60*FIVE),
            ):
                known = data[key]
                data[key] = (fetch(start, int(known[0][0]), step, interval) + known
                             + fetch(follow.NEW_END, END, step, interval))
            data['funding'] = (fetch_funding(session, base, prefix, symbol, START, previous_start)
                               + data['funding']
                               + fetch_funding(session, base, prefix, symbol, follow.NEW_END, END))
        print(f'{symbol}: {len(data["five"])} fixed five-minute bars', flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extend, study.SYMBOLS))
    source.update(parent_snapshot_sha256=hashlib.sha256(raw).hexdigest(),
                  latest_server_time=clock['serverTime'])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as handle:
        handle.write(gzip.compress(json.dumps(source, separators=(',', ':')).encode(), mtime=0))


def round_qty(value, step, *, up=False):
    increment = Decimal(str(step))
    units = (Decimal(str(max(0., value))) / increment).to_integral_value(
        rounding=ROUND_CEILING if up else ROUND_FLOOR)
    return float(units * increment)


@dataclass
class Position:
    signal_ms: int
    entry_ms: int
    entry: float
    qty: float
    basis: float
    fee: float
    slip: float
    stop: float
    planned: float
    goal: float
    funding: float = 0.0
    added_ms: int | None = None
    add_qty: float = 0.0
    add_entry: float = 0.0

    def value_at(self, quote):
        filled = quote * (1 - self.slip)
        return self.qty * filled * (1 - self.fee) - self.basis * (1 + self.fee) - self.funding

    def target_quote(self):
        return ((self.basis * (1+self.fee) + self.funding + self.goal)
                / (self.qty * (1-self.fee) * (1-self.slip)))


def risk_cap(equity):
    return min(20., .02 * equity)


def start_probe(market, intent, equity, multiplier, allocation):
    terms, reasons = study.execution_terms(market, intent, equity, multiplier, 'common_2r')
    if not terms:
        return None, reasons
    per_risk = terms['planned_risk'] / terms['qty']
    qty = round_qty(min(terms['qty'], risk_cap(equity)*allocation/per_risk), market.step)
    entry = terms['entry']
    if qty < market.min_qty or entry*qty < market.min_notional:
        return None, ('probe_below_minimum',)
    at = intent['at']
    return Position(intent.get('signal_ms', at), at, entry, qty, qty*entry,
                    terms['fee'], terms['slip'], terms['stop'], per_risk*qty, 2*per_risk*qty), ()


def add_after_reclaim(market, pos, intent, equity, multiplier, sizing):
    terms, reasons = study.execution_terms(market, intent, equity, multiplier, 'common_2r')
    if not terms:
        return reasons
    entry = terms['entry']
    stop = max(pos.stop, terms['stop'])
    if stop >= entry:
        return ('add_below_protective_stop',)
    stop_net = stop*(1-pos.slip)*(1-pos.fee)
    pilot_risk = max(0., pos.basis*(1+pos.fee) - pos.qty*stop_net) + max(0., pos.funding)
    unit_risk = entry*(1+pos.fee)-stop_net
    leverage = min(market.rule.get('leverage', 10), 10)
    margin_remaining = equity - pos.basis*(1/leverage+pos.fee)
    usable_qty = min((risk_cap(equity)-pilot_risk)/unit_risk, market.max_qty-pos.qty,
                     margin_remaining/(entry*(1/leverage+pos.fee)),
                     .1*market.five_values[intent['at']-FIVE][4])
    if sizing == 'net100':
        fraction = market.rule['target_margin_return']/leverage
        qty = round_qty(max(market.min_qty, market.min_notional/entry,
                            (100/fraction-pos.basis)/entry), market.step, up=True)
        goal = (pos.basis + qty*entry)*fraction
        if goal + 1e-7 < 100 or goal < 4*(pilot_risk+qty*unit_risk):
            return ('combined_net_target_or_reward_risk',)
    else:
        qty = round_qty(usable_qty, market.step)
        goal = 2*(pilot_risk+qty*unit_risk)
    if qty <= 0 or qty < market.min_qty or qty*entry < market.min_notional:
        return ('add_below_minimum',)
    if qty > usable_qty + 1e-9:
        return ('combined_risk_margin_or_participation_cap',)
    pos.qty += qty
    pos.basis += qty*entry
    pos.stop = stop
    pos.planned = pilot_risk + qty*unit_risk
    pos.goal = goal
    pos.added_ms = intent['at']
    pos.add_qty = qty
    pos.add_entry = entry
    return ()


def simulate_staged(market, probes, confirmations, start, end, multiplier, plan):
    allocation, expire_minutes, sizing = plan
    equity = peak = study.INITIAL
    drawdown = 0.
    position = None
    cooldown_until = 0
    losses = Counter()
    trades = []
    funding_index = bisect_left(market.funding_times, start)

    def close(quote, at, reason):
        nonlocal equity, position, cooldown_until
        pnl = position.value_at(quote)
        equity += pnl
        trades.append({'entry_ms': position.entry_ms, 'entry': position.entry,
                       'signal_ms': position.signal_ms, 'added_ms': position.added_ms,
                       'add_qty': position.add_qty, 'add_entry': position.add_entry,
                       'exit_ms': at, 'net': pnl, 'reason': reason,
                       'exit_fill': quote*(1-position.slip), 'qty': position.qty,
                       'planned_risk': position.planned, 'funding_debit': position.funding})
        position = None
        cooldown_until = at + market.rule['cooldown_signal_bars']*HOUR

    for at in range(start, end, FIVE):
        opening, high, low, last_close, _ = market.five_values[at]
        while funding_index < len(market.funding) and market.funding[funding_index][0] <= at:
            stamp, rate, mark = market.funding[funding_index]
            if position and position.entry_ms < stamp:
                position.funding += rate * position.qty * (float(mark) if mark else opening)
            funding_index += 1
        if position and opening <= position.stop:
            close(opening, at, 'gap_stop')
        if position and at >= position.entry_ms + study.MAX_HOLD:
            close(opening, at, 'time_exit')
        if not position and at >= cooldown_until and at in probes and equity > 0:
            position, reasons = start_probe(market, probes[at], equity, multiplier, allocation)
            losses.update(reasons)
        confirm = confirmations.get(at)
        if (position and position.added_ms is None and confirm
                and position.entry_ms < at <= position.signal_ms + 30*60_000
                and confirm['origin_ms'] == position.signal_ms):
            losses.update(add_after_reclaim(market, position, confirm, equity, multiplier, sizing))
        if (position and position.added_ms is None and expire_minutes is not None
                and at >= position.signal_ms + expire_minutes*60_000):
            close(opening, at, 'unconfirmed_probe_exit')
        if position:
            target = position.target_quote()
            if low <= position.stop:
                close(position.stop, at, 'stop')
            elif high >= target:
                close(target, at, 'target')
        marked = equity + (position.value_at(last_close) if position else 0)
        peak = max(peak, marked)
        drawdown = max(drawdown, (peak-marked)/peak*100)
    if position:
        close(last_close, end, 'window_exit')
    return {'n': len(trades), 'wins': sum(t['net'] > 0 for t in trades),
            'adds': sum(t['added_ms'] is not None for t in trades),
            'net_usdt': round(equity-study.INITIAL, 4), 'max_drawdown_pct': round(drawdown, 4),
            'rejections': dict(losses), 'deals': trades}


def extract_reclaims(market, probes, start, end):
    entries = {}
    used_origins = set()
    for at in range(start, end, FIVE):
        if not any(at-n*FIVE in probes for n in range(2, 7)):
            continue
        ctx = market.hourly_context(at//HOUR*HOUR)
        if not ctx or not ctx['active'] or not market.entry_allowed_at(at):
            continue
        rows = market.continuous_five(at, 51)
        if not rows or rows[-1][4] <= 0:
            continue
        intent = follow.wait_for_structure(market, probes, at, rows, market.five_values[at][0]).get('first_retest_reclaim')
        if intent and intent['origin_ms'] not in used_origins:
            entries[at] = intent
            used_origins.add(intent['origin_ms'])
    return entries


def coverage(moves, score, staged):
    first = [(d['entry_ms'], d['entry']) for d in score['deals']]
    full = [(d['added_ms'], d['add_entry']) for d in score['deals'] if d['added_ms'] is not None] if staged else first
    score['early'] = study.coverage(moves, first)
    score['early_full'] = study.coverage(moves, full)
    cross_by_entry = {m['entry_ms']: m['cross_ms'] for m in score['early']['matches']}
    score['early_open_at_cross'] = sum(d['exit_ms'] >= cross_by_entry[d['entry_ms']]
                                       for d in score['deals'] if d['entry_ms'] in cross_by_entry)
    return score


def summarize(results, windows):
    aggregate = {}
    for arm in (*CONTROLS, *PLANS):
        aggregate[arm] = {}
        for case in CASES:
            groups = {symbol: [row[w]['scores'][arm][case] for w in windows]
                      for symbol, row in results.items()}
            scores = [s for group in groups.values() for s in group]
            nets = [deal['net'] for score in scores for deal in score['deals']]
            leads = [m['lead_min'] for s in scores for m in s['early']['matches']]
            aggregate[arm][case] = {
                'net_usdt': round(sum(nets), 4),
                'net_minus_best': round(sum(nets) - max(nets, default=0), 4),
                'n': len(nets), 'adds': sum(s.get('adds', 0) for s in scores),
                'max_drawdown_pct': max(s['max_drawdown_pct'] for s in scores),
                'early': len(leads), 'median_lead_min': median(leads) if leads else None,
                'early_full': sum(s['early_full']['early'] for s in scores),
                'early_open_at_cross': sum(s['early_open_at_cross'] for s in scores),
                'by_symbol': {symbol: round(sum(s['net_usdt'] for s in group), 4)
                              for symbol, group in groups.items()}}
    return {'windows': windows,
            'events': sum(len(row[w]['surges']) for row in results.values() for w in windows),
            'arms': aggregate}


def review(snapshot, output):
    raw = snapshot.read_bytes()
    source = json.loads(gzip.decompress(raw))
    markets = {name: study.Market(name, data) for name, data in source['symbols'].items()}
    results = {}
    for name, market in markets.items():
        if set(range(START, END, FIVE)) - market.five.keys():
            raise ValueError(f'{name}: missing five-minute input')
        generated = study.generate(market, markets, START, END)
        base = {arm: generated[arm] for arm in CONTROLS[:2]}
        probes = base['five_minute_rebound']
        confirmed = extract_reclaims(market, probes, START, END)
        base['first_retest_reclaim'] = confirmed
        results[name] = {}
        for window, dates in WINDOWS.items():
            left, right = map(millis, dates)
            moves = study.label_surges(market, left, right)
            cases = {arm: {} for arm in (*CONTROLS, *PLANS)}
            regular = {arm: {t: intent for t, intent in entries.items() if left <= t < right}
                       for arm, entries in base.items()}
            delayed = {arm: follow.delayed_intents(market, entries, right)
                       for arm, entries in regular.items()}
            for tag, (cost, lag) in CASES.items():
                existing = delayed if lag else regular
                for arm, entries in existing.items():
                    score = study.simulate(market, entries, left, right, cost, 'main_budget')
                    cases[arm][tag] = coverage(moves, score, False)
                for arm, plan in PLANS.items():
                    score = simulate_staged(market, existing['five_minute_rebound'],
                                            existing['first_retest_reclaim'], left, right, cost, plan)
                    cases[arm][tag] = coverage(moves, score, True)
            results[name][window] = {'surges': moves, 'scores': cases}
        print(f'{name}: {len(probes)} initial signals and {len(confirmed)} first reclaims', flush=True)

    groups = {
        'same_historical_comparison': ('validation', 'later_history'),
        'additional_old_history': ('new_older_july', 'new_older_august'),
        'nov23_replay': ('nov23_case',),
        'most_recent': ('new_nov26',),
    }
    summary = {name: summarize(results, subset) for name, subset in groups.items()}
    meta = {'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
            'prior_snapshot_sha256': source['parent_snapshot_sha256'],
            'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'windows': WINDOWS, 'plans': PLANS, 'summary': summary}
    with output.open('x', encoding='utf-8') as handle:
        json.dump({**meta, 'details': results}, handle, indent=2, allow_nan=False)
    with output.with_name(output.stem+'_summary.json').open('x', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--extend-from', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.extend_from and not args.output:
        parser.error('Use --extend-from or --output')
    if args.extend_from:
        extend_snapshot(args.extend_from, args.snapshot)
    if args.output:
        review(args.snapshot, args.output)


if __name__ == '__main__':
    main()
