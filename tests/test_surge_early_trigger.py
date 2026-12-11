"""Minute-level signal generation must use a completed candle and an honest alert price."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_early_trigger as early


def test_two_minute_acceleration_uses_only_closed_candles():
    m = early.M
    bars = SimpleNamespace(values={t*m: (100, 100.1, 99.9, 100, 10) for t in range(-32, 0)})
    bars.values[-2*m] = (100, 100.2, 100, 100.1, 14)
    bars.values[-m] = (100.1, 100.8, 100.1, 100.75, 18)
    expected = early.detect(bars, 0, 1.0)
    assert expected['acceleration_2m']['signal_close'] == 100.75
    assert expected['acceleration_2m']['level'] == 100.45

    bars.values[0] = (100.75, 105, 95, 95, 100)
    assert early.detect(bars, 0, 1.0) == expected


def test_alert_coverage_requires_signal_close_within_the_early_threshold():
    m = early.M
    bars = SimpleNamespace(values={m: (100, 104, 100, 103, 10)})
    events = [{'direction': 1, 'origin_ms': m, 'cross_ms': 5*m, 'base': 100}]
    alert = {'direction': 1, 'at': 2*m, 'level': 102}
    stats = early.signal_stats(events, [alert], bars)['up']

    assert stats['signals_outside_early_events'] == 1
    assert stats['events_with_early_signal'] == 0
