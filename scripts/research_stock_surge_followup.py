"""Second-round price/volume entry study for paper accounts. Never sends orders."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import requests

from download_stock_swing_snapshot import VENUES, fetch_funding, get, millis
import research_stock_surge_entries as study

FIVE = study.FIVE
HOUR = study.HOUR
OLD_END = millis(study.WINDOWS['nov23_case'][1])
NEW_END = millis('2026-11-26T08:00:00+08:00')
WINDOWS = {**study.WINDOWS,
           'unseen_nov24_26': (study.WINDOWS['nov23_case'][1], '2026-11-26T08:00:00+08:00')}
CONTROLS = ('hourly_retest', 'five_minute_rebound', 'five_minute_sector_rebound')
ARMS = ('hold_above_rebound', 'first_retest_reclaim', 'rolling_vwap_reclaim',
        'taker_buy_imbalance', 'peer_leads_laggard', 'relative_strength_leader',
        'trend_pullback_rebound', 'us_open_range')
ET = ZoneInfo('America/New_York')
CASES = ('main_1x', 'main_2x', 'main_2x_lag5', 'small_2r_2x')


def extend_snapshot(original, output):
    base, prefix = VENUES['aster']
    frozen = original.read_bytes()
    payload = json.loads(gzip.decompress(frozen))
    with requests.Session() as session:
        clock = get(session, base, prefix, '/time')
    if NEW_END > int(clock['serverTime']):
        raise ValueError('Unseen window has not ended')

    def extend(symbol):
        source = payload['symbols'][symbol]
        with requests.Session() as session:
            for name, interval, step in [('hourly', '1h', HOUR), ('five', '5m', FIVE)]:
                rows = get(session, base, prefix, '/klines',
                           {'symbol': symbol, 'interval': interval, 'startTime': OLD_END,
                            'endTime': NEW_END-1, 'limit': 1000})
                observed = {int(row[0]): row for row in rows
                            if OLD_END <= int(row[0]) < NEW_END and int(row[6]) == int(row[0])+step-1}
                expected = list(range(OLD_END, NEW_END, step))
                if sorted(observed) != expected or int(source[name][-1][0]) + step != OLD_END:
                    raise ValueError(f'{symbol}: incomplete {interval} extension')
                source[name].extend(observed[t] for t in expected)
            source['funding'].extend(fetch_funding(session, base, prefix, symbol, OLD_END, NEW_END))
        print(f'{symbol}: {len(source["five"])} five-minute bars after extension', flush=True)

    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(extend, study.SYMBOLS))
    payload.update(original_sha256=hashlib.sha256(frozen).hexdigest(),
                   extension_server_time=clock['serverTime'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        handle.write(gzip.compress(json.dumps(payload, separators=(',', ':')).encode(), mtime=0))


def quote_intent(at, opening, close, atr, support, swing_low, *, allowance=.45):
    """The candidate is executable only while its next quote stays in range."""
    cap = min(support + allowance * atr, close + .25 * atr)
    if not support <= opening <= cap:
        return None
    return {'at': at, 'atr': atr, 'low': swing_low, 'level': support, 'max_quote': cap}


def wait_for_structure(market, raw, at, rows, opening):
    pending = {}
    origin = raw.get(at-FIVE)
    last = rows[-1]
    if origin and last[2] >= origin['level'] and last[3] >= market.five_values[at-FIVE][0]:
        aim = quote_intent(at, opening, last[3], origin['atr'], origin['level'],
                           min(last[2], origin['low']), allowance=.75)
        if aim:
            pending['hold_above_rebound'] = aim
    for waited in range(2, 7):
        origin = raw.get(at-waited*FIVE)
        if not origin:
            continue
        seen = rows[-waited:]
        level, atr = origin['level'], origin['atr']
        if min(x[3] for x in seen) < level - .15 * atr:
            continue
        if min(x[2] for x in seen[:-1]) <= level + .1 * atr and last[3] > max(seen[-2][1], last[0]):
            aim = quote_intent(at, opening, last[3], atr, level, min(x[2] for x in seen), allowance=.6)
            if aim:
                pending['first_retest_reclaim'] = {**aim, 'origin_ms': at-waited*FIVE}
            break
    return pending


def raw_candidates(market, at, rows, peers, origin, ctx, opening):
    atr = ctx['atr']
    last = rows[-1]
    close = last[3]
    swing = min(row[2] for row in rows[-3:])
    typical = median(row[4] for row in rows[-25:-1])
    if typical <= 0:
        return {}
    prior = rows[-25:-1]
    volume = sum(row[4] for row in prior)
    vwap = sum((row[1]+row[2]+row[3])/3 * row[4] for row in prior) / volume
    recent_high = max(row[1] for row in rows[-4:-1])
    recent_gain = close / rows[-4][3] - 1
    levels = {}
    if rows[-2][3] < vwap <= close and close - rows[-2][3] >= .2*atr and last[4] >= 1.3*typical:
        levels['rolling_vwap_reclaim'] = (vwap, .45)
    tape = [market.five[t] for t in range(at-3*FIVE, at, FIVE)]
    buy = sum(float(row[9]) for row in tape)
    total = sum(float(row[5]) for row in tape)
    if (total > 0 and .65 <= buy/total <= 1 and last[4] >= typical
            and close > recent_high and 0 < recent_gain <= .018):
        levels['taker_buy_imbalance'] = (recent_high, .45)
    if peers:
        own_previous = rows[-2][3] / rows[-5][3] - 1
        peer_avg = sum(pair[0] for pair in peers)/len(peers)
        if (peer_avg >= .009 and all(pair[0] > 0 for pair in peers)
                and 0 <= own_previous < peer_avg*.5 and close > recent_high and last[4] >= 1.15*typical):
            levels['peer_leads_laggard'] = (recent_high, .45)
        own_30 = close / rows[-7][3] - 1
        hour_high = max(row[1] for row in rows[-13:-1])
        if (own_30 >= .01 and all(own_30 >= pair[1]+.006 for pair in peers)
                and close > hour_high and last[4] >= typical):
            levels['relative_strength_leader'] = (hour_high, .45)
    if origin and ctx['admitted'] and rows[-1][3] > rows[-49][3] and last[4] >= typical:
        levels['trend_pullback_rebound'] = (origin['level'], .6)

    local = datetime.fromtimestamp(at/1000, ET)
    minute = local.hour * 60 + local.minute
    if local.weekday() < 5 and 590 <= minute <= 630:
        opening_bell = at - (minute-570) * 60_000
        opening_range = market.continuous_five(opening_bell+3*FIVE, 3)
        if opening_range:
            high = max(row[1] for row in opening_range)
            if rows[-2][3] <= high < close and last[4] >= 1.5*typical:
                levels['us_open_range'] = (high, .45)
    return {key: item for key, (support, allowance) in levels.items()
            if (item := quote_intent(at, opening, close, atr, support, swing, allowance=allowance))}


def generate(market, markets, controls, start, end):
    result = {arm: controls[arm] for arm in CONTROLS}
    result.update({arm: {} for arm in ARMS})
    raw = controls['five_minute_rebound']
    replayed_reclaims = set()
    for at in range(start, end, FIVE):
        ctx = market.hourly_context(at//HOUR*HOUR)
        if not ctx or not ctx['active'] or at not in market.five or not market.entry_allowed_at(at):
            continue
        rows = market.continuous_five(at, 51)
        if not rows or rows[-1][4] <= 0:
            continue
        opening = market.five_values[at][0]
        candidates = wait_for_structure(market, raw, at, rows, opening)
        peers = []
        for symbol, peer in markets.items():
            if symbol == market.symbol:
                continue
            prior = peer.continuous_five(at, 7)
            if prior:
                peers.append((prior[-2][3]/prior[-5][3]-1, prior[-1][3]/prior[0][3]-1))
        candidates.update(raw_candidates(market, at, rows, peers if len(peers)==2 else [],
                                         raw.get(at), ctx, opening))
        for arm, intent in candidates.items():
            if arm == 'first_retest_reclaim':
                origin = intent['origin_ms']
                if origin in replayed_reclaims:
                    continue
                replayed_reclaims.add(origin)
            result[arm][at] = intent
    return result


def delayed_intents(market, entries, end):
    delayed = {}
    for source_time, intent in entries.items():
        at = source_time + FIVE
        if at >= end or at not in market.five or not market.entry_allowed_at(at):
            continue
        setup = intent.get('setup')
        if setup:
            if at >= setup['confirmation_expires_at_ms']:
                continue
        else:
            source_open, _, _, source_close, _ = market.five_values[source_time]
            cap = intent.get('max_quote', source_open + .35 * intent['atr'])
            if source_close < intent['level'] or not intent['level'] <= market.five_values[at][0] <= cap:
                continue
        delayed[at] = {**intent, 'at': at, 'signal_ms': source_time}
    return delayed


def score_window(market, entries, moves, left, right):
    quoted = [(at, market.five_values[at][0]) for at in entries if left <= at < right]
    intent = study.coverage(moves, quoted)
    delayed = delayed_intents(market, {at: value for at, value in entries.items() if left <= at < right}, right)
    cases = {}
    for name, multiplier, model, source in [
        ('main_1x', 1, 'main_budget', entries),
        ('main_2x', 2, 'main_budget', entries),
        ('main_2x_lag5', 2, 'main_budget', delayed),
        ('small_2r_2x', 2, 'common_2r', entries),
    ]:
        score = study.simulate(market, source, left, right, multiplier, model)
        coverage = study.coverage(moves, [(deal['entry_ms'], deal['entry']) for deal in score['deals']])
        profits = {deal['entry_ms']: deal['net'] for deal in score['deals']}
        coverage['profitable_early'] = sum(profits[match['entry_ms']] > 0 for match in coverage['matches'])
        score['coverage'] = coverage
        cases[name] = score
    return {'intents': len(quoted), 'intent_coverage': intent, 'cases': cases}


def summarize(results):
    arms = CONTROLS + ARMS
    totals = {}
    for window in WINDOWS:
        totals[window] = {'events': sum(len(data[window]['surges']) for data in results.values()), 'arms': {}}
        for arm in arms:
            scored = [data[window]['arms'][arm] for data in results.values()]
            totals[window]['arms'][arm] = {
                'intents': sum(item['intents'] for item in scored),
                'early_signals': sum(item['intent_coverage']['early'] for item in scored), 'cases': {}}
            for case in CASES:
                summaries = [item['cases'][case] for item in scored]
                leads = [match['lead_min'] for item in summaries for match in item['coverage']['matches']]
                totals[window]['arms'][arm]['cases'][case] = {
                    'n': sum(item['n'] for item in summaries),
                    'wins': sum(item['wins'] for item in summaries),
                    'net_usdt': round(sum(item['net_usdt'] for item in summaries), 4),
                    'max_drawdown_pct': max(item['max_drawdown_pct'] for item in summaries),
                    'early': len(leads),
                    'profitable_early': sum(item['coverage']['profitable_early'] for item in summaries),
                    'median_lead_mins': median(leads) if leads else None,
                    'net_by_symbol': dict(zip(results, (item['net_usdt'] for item in summaries))),
                }
    return totals


def qualify(totals):
    """Screen October and early November only. The two case windows never select."""
    splits = ('validation', 'later_history')
    base_early = sum(totals[w]['arms'][CONTROLS[0]]['cases']['main_1x']['early'] for w in splits)
    outcome = {}
    for arm in CONTROLS[1:] + ARMS:
        frames = [totals[w]['arms'][arm]['cases'] for w in splits]
        reasons = []
        if sum(f['main_1x']['early'] for f in frames) <= base_early:
            reasons.append('no_improvement_in_early_fills')
        if sum(f['main_2x']['n'] for f in frames) < 12:
            reasons.append('under_12_double_cost_trades')
        if any(f['main_2x']['net_usdt'] <= 0 for f in frames):
            reasons.append('double_cost_net_not_positive_in_both_windows')
        if sum(f['main_2x_lag5']['net_usdt'] for f in frames) <= 0:
            reasons.append('double_cost_with_five_minute_delay_not_positive')
        if any(f[c]['max_drawdown_pct'] > 8 for f in frames for c in ('main_2x', 'main_2x_lag5')):
            reasons.append('sampled_drawdown_above_eight_percent')
        outcome[arm] = {'eligible': not reasons, 'reasons': reasons}
    return outcome


def review(snapshot_path, output):
    raw = snapshot_path.read_bytes()
    source = json.loads(gzip.decompress(raw))
    markets = {name: study.Market(name, data) for name, data in source['symbols'].items()}
    start = millis(WINDOWS['development'][0])
    results = {}
    for symbol, market in markets.items():
        if set(range(start, NEW_END, FIVE)) - market.five.keys():
            raise ValueError(f'{symbol}: missing 5m source data')
        controls = study.generate(market, markets, start, NEW_END)
        entries = generate(market, markets, controls, start, NEW_END)
        results[symbol] = {}
        for window, limits in WINDOWS.items():
            left, right = map(millis, limits)
            moves = study.label_surges(market, left, right)
            results[symbol][window] = {'surges': moves, 'arms': {
                arm: score_window(market, intents, moves, left, right)
                for arm, intents in entries.items()}}
        print(f'{symbol}: {sum(len(entries[a]) for a in ARMS)} new-candidate entry intents', flush=True)
    totals = summarize(results)
    meta = {'source_sha256': hashlib.sha256(raw).hexdigest(),
            'prior_snapshot_sha256': source['original_sha256'],
            'protocol_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'baseline_engine_sha256': hashlib.sha256(Path(study.__file__).read_bytes()).hexdigest(),
            'windows': WINDOWS, 'qualification': qualify(totals), 'summary': totals}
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
        parser.error('Specify --extend-from or --output')
    if args.extend_from:
        extend_snapshot(args.extend_from, args.snapshot)
    if args.output:
        review(args.snapshot, args.output)


if __name__ == '__main__':
    main()
