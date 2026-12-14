"""Update an isolated, closed-candle BTC simulation from public Binance data."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import btc_channel_trend as trend
from binance_terminal_client import BinanceTerminalClient
from process_lock import exclusive_process_lock
from trading_execution import write_json


STATE = Path(__file__).resolve().parents[1]/'data/paper_trading/btc_channel_14d/state.json'
DAYS = 14


def candles(client, start, end, step):
    interval = '6h' if step == trend.SIX_HOURS else '5m'
    while start < end:
        batch = client.public_get('/fapi/v1/klines', {
            'symbol':'BTCUSDT', 'interval':interval, 'startTime':start,
            'endTime':end-1, 'limit':1000})
        if not batch:
            raise ValueError('Missing public candle batch')
        for row in batch:
            if int(row[0]) != start or int(row[6]) != start + step-1 or start >= end:
                raise ValueError('Incomplete or misaligned public candles')
            yield [start, *map(float, row[1:5])]
            start += step


def update(client, path):
    now = client.server_time_ms()
    end = (now-3000)//trend.FIVE*trend.FIVE
    digest = hashlib.sha256(Path(trend.__file__).read_bytes()).hexdigest()
    if path.exists():
        state = json.loads(path.read_bytes())
        if (state['strategy_sha256'] != digest or state['places_orders'] is not False
                or state['days'] != DAYS):
            raise ValueError('Existing paper ledger belongs to a different rule')
        cursor = state['end_exclusive_ms']
        if cursor >= end:
            return state
    else:
        cursor = end//trend.SIX_HOURS*trend.SIX_HOURS
        warmup = list(candles(client, cursor-90*trend.DAY, cursor, trend.SIX_HOURS))
        trend.validate_bars(warmup, trend.SIX_HOURS)
        state = {'mode':'closed_candle_paper', 'places_orders':False, 'strategy_sha256':digest,
                 'days':DAYS, 'start_ms':(now//trend.FIVE+1)*trend.FIVE, 'initial_usdt':1000.,
                 'warmup':warmup, 'bars':[], 'funding':{},
                 'account':{'equity':1000., 'open_position':None, 'trades':[], 'net':0.}}
    bars = state['bars']
    bars.extend(candles(client, cursor, end, trend.FIVE))
    funding = {int(t):v for t,v in state['funding'].items()}
    settlement = 8*3_600_000
    if (cursor+settlement-1)//settlement*settlement < end:
        for row in client.funding_history(cursor, end-1):
            at = int(row['fundingTime'])//trend.FIVE*trend.FIVE
            if at in funding:
                raise ValueError('Duplicate settlement')
            funding[at] = [float(row['fundingRate']), float(row['markPrice'])]
    if bars:
        trend.validate_history(bars, funding)
    decisions = trend.schedule(bars, DAYS, warmup=state['warmup'])
    if decisions:
        state['last_signal'] = asdict(decisions[max(decisions)])
    if end > state['start_ms']:
        state['account'] = trend.replay(bars, funding, decisions, state['start_ms'], end, settle_end=False)
    state.update(end_exclusive_ms=end, funding=funding)
    write_json(path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    client = BinanceTerminalClient()
    with exclusive_process_lock(STATE.with_suffix('.lock')):
        while True:
            try:
                state = update(client, STATE)
                print(state['end_exclusive_ms'], state['account']['equity'],
                      state['account']['open_position'], flush=True)
            except Exception as error:
                if args.once:
                    raise
                print('Paper update failed:', type(error).__name__, flush=True)
            if args.once:
                break
            time.sleep(300)


if __name__ == '__main__':
    main()
