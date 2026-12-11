"""Check exit decisions use the executable net price and a prior peak."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_exits as research


def test_profit_protection_only_arms_after_gains_clear_threshold():
    trade = SimpleNamespace(planned_risk=20, opened=0, peak_net=29)
    check = research.policy('profit_giveback')
    assert check(trade, 60_000, 10) is None
    trade.peak_net = 35
    assert check(trade, 60_000, 22) is None
    assert check(trade, 60_000, 20) == 'profit_giveback'


def test_weak_exit_requires_elapsed_time_and_no_profitable_excursion():
    trade = SimpleNamespace(planned_risk=20, opened=0, peak_net=9.9)
    check = research.policy('weak_after_30m')
    assert check(trade, 29*60_000, -8) is None
    assert check(trade, 30*60_000, -6) is None
    assert check(trade, 30*60_000, -7) == 'weak_after_30m'
    trade.peak_net = 10
    assert check(trade, 31*60_000, -8) is None


def test_exit_delay_waits_for_a_new_book_and_does_not_delay_the_stop(monkeypatch):
    book = research.capacity
    market = SimpleNamespace(step=.01, funding_times=[], funding=[], rule={
        'target_margin_return': 1.2, 'taker_fee_rate_assumption': .001,
        'adverse_slippage_fraction_assumption': .001, 'cooldown_signal_bars': 1,
    })
    monkeypatch.setattr(book, 'entry', lambda *args: {
        'status': 'book_simulatable', 'qty': 1., 'price': 100., 'stop': 97., 'planned_risk': 2.,
    })

    def quote(at, price, update):
        return (at, {'book': {'T': at, 'lastUpdateId': update, 'bids': [[price, 20.]]},
                     'mark': {'time': at, 'markPrice': price}})

    observed = [(1000, {}), quote(10_000, 106., 1), quote(40_000, 106., 1), quote(45_000, 104., 2)]
    capture = {'left': 0, 'right': 100_000, 'signals': {'arm': {1000: {'direction': 1}}},
               'observed': observed, 'surges': []}
    policy = research.policy('take_1r')
    immediate = book.simulate(market, capture, 'arm', 'fixed100', 1, 0, exit_policy=policy)
    delayed = book.simulate(market, capture, 'arm', 'fixed100', 1, 0, exit_policy=policy,
                            discretionary_exit_delay_ms=30_000)
    assert immediate['trades'][0]['exit_ms'] == 10_000
    assert delayed['trades'][0]['exit_ms'] == 45_000

    observed.insert(2, quote(15_000, 96., 3))
    stopped = book.simulate(market, capture, 'arm', 'fixed100', 1, 0, exit_policy=policy,
                            discretionary_exit_delay_ms=30_000)
    assert stopped['trades'][0]['exit_ms'] == 15_000
    assert stopped['trades'][0]['exit_reason'] == 'stop'


def test_half_exit_preserves_the_remaining_target_and_only_funds_open_inventory(monkeypatch):
    book = research.capacity
    market = SimpleNamespace(step=.01, min_qty=.01, funding_times=[20_000],
                             funding=[(20_000, .01, 100.)], rule={
        'target_margin_return': 1.2, 'taker_fee_rate_assumption': 0.,
        'adverse_slippage_fraction_assumption': 0., 'cooldown_signal_bars': 1,
    })
    monkeypatch.setattr(book, 'entry', lambda *args: {
        'status': 'book_simulatable', 'qty': 2., 'price': 100., 'stop': 97., 'planned_risk': 2.,
    })

    def quote(at, price):
        return (at, {'book': {'T': at, 'bids': [[price, 30.]]}, 'mark': {'time': at, 'markPrice': price}})

    capture = {'left': 0, 'right': 100_000, 'signals': {'arm': {1000: {'direction': 1}}},
               'surges': [], 'observed': [(1000, {}), quote(10_000, 101.5),
                                          quote(25_000, 100.5), quote(40_000, 114.)]}
    trade = book.simulate(market, capture, 'arm', 'fixed100', 1, 0, trim_multiple=1.)['trades'][0]
    assert trade['trim_filled'] == 1.
    assert trade['trim_net'] == pytest.approx(1.5)
    assert trade['funding_debit'] == pytest.approx(1.)
    assert trade['exit_ms'] == 40_000
    assert trade['net'] == pytest.approx(14.5)

    trade = book.simulate(market, capture, 'arm', 'fixed100', 1, 0, trim_multiple=1.,
                          protect_remainder=True)['trades'][0]
    assert trade['exit_ms'] == 25_000
    assert trade['exit_reason'] == 'stop'
    assert trade['net'] == pytest.approx(1.)
