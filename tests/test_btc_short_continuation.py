from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_btc_short_continuation as model


def bar(t, duration, price, high, low, close):
    return SimpleNamespace(open_time_ms=t, close_time_ms=t+duration-1,
                           open=price, high=high, low=low, close=close)


def test_two_distinct_closed_breakdowns_and_delayed_entry():
    hours = [bar(i*model.HOUR, model.HOUR, 1000-i, 1001-i, 999.9-i, 1000-i)
             for i in range(250)]
    assert model.breakdowns(hours) == {}
    hours.append(bar(250*model.HOUR, model.HOUR, 751, 753, 751, 752))
    hours.append(bar(251*model.HOUR, model.HOUR, 752, 754, 746, 747))
    entry_at = 252*model.HOUR + model.STEP
    events = model.breakdowns(hours)
    assert list(events) == [entry_at] and events[entry_at].stop == 754
    assert events[entry_at].signal_close_ms == entry_at - model.STEP
    hours.append(bar(252*model.HOUR, model.HOUR, 747, 800, 700, 705))
    assert model.breakdowns(hours)[entry_at] == events[entry_at]


def test_double_touch_uses_stop_and_gap_uses_adverse_open():
    position = {'target': 90, 'stop': 105}
    assert model.exit_quote(bar(0, model.STEP, 100, 110, 85, 99), position, model.DAY) == (105, 'stop')
    assert model.exit_quote(bar(0, model.STEP, 110, 111, 85, 99), position, model.DAY) == (110, 'stop')


def test_short_receives_positive_funding_and_respects_blocked_context():
    bars = [bar(i*model.STEP, model.STEP, 100, 101, 99, 100) for i in range(3)]
    event = model.Breakdown(-model.HOUR, 0, 101, 105)
    args = dict(bars=bars, events={model.STEP:event}, funding={2*model.STEP:(.001, 100)},
                filters={'MARKET_LOT_SIZE':{'stepSize':'.01','minQty':'.01','maxQty':'10'},
                         'PRICE_FILTER':{'tickSize':'.1'},'MIN_NOTIONAL':{'notional':5}},
                cfg={'taker_fee':0, 'entry_slippage_bps':0, 'exit_slippage_bps':0},
                start=0, end=3*model.STEP, cost=1)
    flat = model.replay(**args, admission={model.STEP:(0, ['unavailable'])})
    assert flat['trades_count'] == 0 and flat['blocked_checks'] == {'unavailable':1}
    run = model.replay(**args, admission={})
    assert run['trades'][0]['qty'] == 1 and run['trades'][0]['reason'] == 'period_end'
    assert run['net'] == pytest.approx(.1)
