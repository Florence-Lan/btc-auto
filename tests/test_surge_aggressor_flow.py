"""Taker-side confirmation uses only valid completed trade data."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_aggressor_flow as replay


def candle(at, total, buys, count):
    return [at, '100', '101', '99', '100', str(total), at+replay.M-1, '1000', count, str(buys)]


def test_confirmed_side_uses_closed_bars_and_requires_more_than_one_active_minute():
    m = replay.M
    rows = {0:candle(0,10,1,2), m:candle(m,10,2,3), 2*m:candle(2*m,0,0,0),
            3*m:candle(3*m,100,100,10)}
    historical = replay.ClosedFlow(SimpleNamespace(raw=rows))
    sample = historical.preceding(3*m+20_000)

    assert sample.total == 20 and sample.share(-1) == pytest.approx(.85)
    assert replay.confirmed(sample,-1)
    assert not replay.confirmed(sample,1)
    assert not replay.confirmed(replay.Flow(100,0,10,1),-1)


def test_invalid_or_missing_flow_does_not_confirm():
    m = replay.M
    rows = {0:candle(0,10,1,2),m:candle(m,10,11,3),2*m:candle(2*m,20,1,4)}
    historical = replay.ClosedFlow(SimpleNamespace(raw=rows))
    assert historical.preceding(3*m) is None
    assert not replay.confirmed(historical.preceding(3*m),-1)
    invalid = candle(0,10,1,2)
    invalid[6] += 1
    assert replay.parse_prints(invalid,0) is None
