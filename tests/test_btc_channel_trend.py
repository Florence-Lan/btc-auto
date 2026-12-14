from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import btc_channel_trend as strategy
import run_btc_channel_paper as paper


STEP = strategy.FIVE
HOUR6 = strategy.SIX_HOURS


@pytest.mark.parametrize('side', [-1, 1])
def test_signal_waits_for_closed_break_and_scales_countertrend_risk(side):
    history = [[i*HOUR6, 100, 101, 99, 100] for i in range(361)]
    assert strategy.signal(history, 14).side == 0
    history[-1] = [360*HOUR6, 100, 103, 97, 100+side*2]
    decision = strategy.signal(history, 14)
    assert decision.side == side and decision.risk_scale == 1
    history[0][4] = 100+side*5
    smaller = strategy.signal(history, 14)
    assert smaller.side == side and smaller.risk_scale == .5
    at = decision.boundary+STEP
    assert strategy.open_position(decision, at-STEP, 100, 1000, 0, 0) is None
    position = strategy.open_position(smaller, at, 100, 1000, .00045, .0002)
    loss = abs(position['entry']-position['stop'])*position['qty']
    assert 0 < loss < 6.25


def test_schedule_ignores_partial_bars_and_future_data():
    warmup = [(i*HOUR6, 100, 101, 99, 100) for i in range(-360, 0)]
    bars = [(i*STEP, 100, 104, 99, 103) for i in range(72)]
    assert not strategy.schedule(bars[:-1], 14, warmup=warmup)
    result = strategy.schedule(bars, 14, warmup=warmup)
    assert result[HOUR6+STEP].side == 1
    assert result == strategy.schedule(bars+[(HOUR6, 103, 200, 1, 3)], 14, warmup=warmup)


@pytest.mark.parametrize('side', [-1, 1])
def test_gap_stop_books_actual_open_costs_and_funding_once(side):
    bars = [(i*STEP, 100, 101, 99, 100) for i in range(3)]
    gap = 100-side*10
    bars.append((3*STEP, gap, gap+1, gap-1, gap))
    decisions = {STEP: strategy.Signal(0, side, 5, 95, 105)}
    funding = {STEP:(.001, 100), 2*STEP:(.001, 100)}
    run = strategy.replay(bars, funding, decisions, 0, 4*STEP)
    trade, = run['trades']
    assert trade['exit'] == pytest.approx(gap*(1-side*strategy.SLIP))
    assert run['funding'] == pytest.approx(-side*.1*trade['qty'])
    assert trade['net'] == pytest.approx(run['net'])
    assert run['fees'] == pytest.approx((trade['entry']+trade['exit'])*trade['qty']*strategy.FEE)


def test_paper_restart_does_not_duplicate_data_or_book_pre_start_signal(tmp_path):
    class Venue:
        now = 400*HOUR6+2*STEP+4000

        def server_time_ms(self):
            return self.now

        def public_get(self, path, params):
            step = HOUR6 if params['interval'] == '6h' else STEP
            return [[t, 100, 102, 98, 100, 10, t+step-1]
                    for t in range(params['startTime'], params['endTime']+1, step)]

        def funding_history(self, start, end):
            return [{'fundingTime':start, 'markPrice':'100', 'fundingRate':'0.0001'}]

    path = tmp_path/'ledger.json'
    client = Venue()
    state = paper.update(client, path)
    saved = path.read_bytes()
    paper.update(client, path)
    assert path.read_bytes() == saved
    client.now += STEP*3
    later = paper.update(client, path)
    assert later['start_ms'] == state['start_ms']
    assert len(later['bars']) == 5 and later['account']['equity'] == 1000
    assert not later['account']['trades'] and not later['places_orders']
    client.now += STEP
    client.public_get = lambda *args: []
    saved = path.read_bytes()
    with pytest.raises(ValueError, match='Missing public candle'):
        paper.update(client, path)
    assert path.read_bytes() == saved
