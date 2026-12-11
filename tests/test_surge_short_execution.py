"""An expired short signal cannot enter on a later quote."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_short_execution as replay


def test_invalidation_requires_a_fresh_mark_above_the_breakdown():
    signal = {'at': 100_000, 'max_quote': 100, 'atr': 2}
    marks = [(110_000, {'mark': {'time': 1, 'markPrice': 102}}),
             (140_000, {'mark': {'time': 140_000, 'markPrice': 100.3}}),
             (150_000, {'mark': {'time': 150_000, 'markPrice': 100.31}})]

    assert replay.invalidation_times({signal['at']: signal}, marks,
                                      [at for at, _ in marks]) == {100_000: 150_000}


def test_extended_quote_window_obeys_expiry_at_the_quote_timestamp(monkeypatch):
    market = SimpleNamespace(funding_times=[], funding=[], rule={
        'target_margin_return': 1.2, 'taker_fee_rate_assumption': .001,
        'adverse_slippage_fraction_assumption': .001,
    })
    capture = {'signals': {replay.ARM: {'0': {'direction': -1}}},
               'observed': [(100_000, {})], 'surges': [], 'left': 0, 'right': 200_000}
    monkeypatch.setattr(replay.book, 'entry', lambda *args: {
        'status': 'book_simulatable', 'qty': 1, 'price': 110, 'stop': 114,
    })

    assert replay.book.simulate(market, capture, replay.ARM, 'fixed100', 1, 0)['unclosed'] is None
    for deadline, expect_fill in ((100_000, False), (100_001, True)):
        result = replay.book.simulate(market, capture, replay.ARM, 'fixed100', 1, 0,
                                      quote_window_ms=300_000, signal_deadlines={0: deadline})
        assert (result['unclosed'] is not None) == expect_fill

    capture['signals'][replay.ARM]['1'] = {'direction': 1}
    mixed = replay.book.simulate(market, capture, replay.ARM, 'fixed100', 1, 0,
                                 entry_by_side={-1: ('capacity_fallback', 300_000, {0: 100_001})})
    assert mixed['unclosed']['direction'] == -1

    mixed = replay.book.simulate(market, capture, replay.ARM, 'fixed100', 1, 0,
                                 entry_by_side={-1: ('capacity_fallback', 300_000, {0: 100_000})})
    assert mixed['unclosed'] is None
