"""Delayed limit retries retain the trigger anchor and the original expiry."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_latency as replay


def test_price_band_keeps_the_breakout_side_anchored():
    long = {'direction': 1, 'level': 100., 'max_quote': 102., 'atr': 2.}
    short = {'direction': -1, 'level': 98., 'max_quote': 100., 'atr': 2.}
    assert replay.narrow(long, .25, .30) == {**long, 'max_quote': 100.5}
    assert replay.narrow(short, .25, .30) == {**short, 'level': 99.4}
    assert replay.narrow({**long, 'max_quote': 100.1}, .25, .30)['max_quote'] == 100.1


def test_absolute_expiry_uses_the_signal_time_or_an_earlier_invalidation():
    assert replay.expiry({10_000: {}, 20_000: {}}, {10_000: 60_000, 20_000: 300_000}, 180_000) == {
        10_000: 60_000, 20_000: 200_000,
    }
