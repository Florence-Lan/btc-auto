"""Check that shorter entry clocks never use later bars or unclosed capacity."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_stock_surge_minutes as minutes


def candle(t, opening, high, low, close, volume):
    return [t, opening, high, low, close, volume, t+minutes.MINUTE-1]


def test_bars_use_only_closed_minutes_and_latest_completed_five_minute_volume():
    m = minutes.MINUTE
    rows = [candle(i*m, 100, 101, 99, 100, 2) for i in range(7)]
    rows[0] = candle(0, 999, 999, 999, 999, 0)
    rows[5] = candle(5*m, 200, 999, 1, 300, 9999)
    market = minutes.MinuteBars(rows)
    assert market.preceding(5*m, 5) == (100, 101, 99, 100, 8)
    assert market.volume(6*m) == 8
    assert market.quote(0) is None


def test_delayed_entry_rejects_invalidated_pivot_even_if_price_recovers():
    m = minutes.MINUTE
    market = minutes.MinuteBars([
        candle(m, 100, 100, 98, 99, 5),
        candle(2*m, 101, 102, 100, 101, 5),
    ])
    item = {'at': m, 'level': 100, 'max_quote': 102}
    assert minutes.qualified_quote(item, market, 2*m)
    assert minutes.lag_entries({m: item}, market, 1, 3*m) == {}


def test_one_minute_execution_uses_injected_volume_and_intrabar_stop(monkeypatch):
    m = minutes.MINUTE
    rows = [candle(m, 100, 106, 94, 104, 2000)]
    market = SimpleNamespace(five={m: rows[0]}, funding_times=[], funding=[],
                             rule={'cooldown_signal_bars': 3})
    seen = []

    def terms(_market, _intent, _equity, _cost, _model, *, volume):
        seen.append(volume)
        return {'entry': 100, 'qty': 1, 'fee': 0, 'slip': 0, 'stop': 95,
                'net_target_per_unit': 5, 'planned_risk': 5}, ()

    monkeypatch.setattr(minutes.study, 'execution_terms', terms)
    score = minutes.study.simulate(market, {m: {}}, m, 2*m, 1, 'main_budget',
                                   bar_step=m, liquidity_at=lambda t: 15)
    assert seen == [15]
    assert score['deals'][0]['reason'] == 'stop'
    assert score['net_usdt'] == -5
