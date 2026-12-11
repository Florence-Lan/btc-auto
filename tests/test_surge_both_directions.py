"""Regressions for short entry, reversal quotes, and directional coverage."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_both_directions as replay


def test_short_stop_is_above_entry_and_signed_pnl_charges_fees():
    cfg = {'min_stop_fraction': .02, 'max_stop_fraction': .05, 'stop_atr': 2.}
    stop = replay.audit.stop_for({'direction': -1, 'low': 101., 'atr': 2.}, 100., cfg)
    assert stop == 102.
    trade = replay.book.Trade(1, 2, 100, 4, 4, stop, .001, .0002, 48, False,
                              funding=-.8, direction=-1)
    assert trade.value(90) == pytest.approx(4 * (100 - 90) - .001 * 4 * (100 + 90) + .8)


def test_short_fills_use_bids_then_asks(monkeypatch):
    m = replay.M
    calls = []

    def fill(_book, quantity, step, slip):
        calls.append(quantity)
        return {'qty': abs(quantity), 'price': 98.}

    market = SimpleNamespace(
        rule={'cooldown_signal_bars': 3, 'target_margin_return': 1.2, 'leverage': 10,
              'taker_fee_rate_assumption': 0., 'adverse_slippage_fraction_assumption': 0.},
        step=.01, funding=[], funding_times=[])
    monkeypatch.setattr(replay.book, 'entry', lambda *args: {
        'status':'book_simulatable', 'qty':1., 'price':100., 'stop':102.})
    monkeypatch.setattr(replay.book.paper, 'book_fill', fill)
    row = lambda stamp: {'book':{'T':stamp,'asks':[[98., 10]],'lastUpdateId':stamp},
                         'mark':{'markPrice':98.,'time':stamp}}
    captured = {'left': m, 'right':2*m,'signals':{'short':{m:{'direction':-1}}},
                'observed':[(m,row(m)),(2*m,row(2*m))], 'surges':[]}
    out = replay.book.simulate(market,captured,'short','fixed100',1,0)
    assert calls == [1.]
    assert out['trades'][0]['direction'] == -1
    assert out['closed_net'] == 2.


def test_early_short_requires_correct_direction_and_price_near_high():
    move = {'direction':-1, 'base':100, 'origin_ms':1, 'cross_ms':60_001}
    wrong = {'direction':1, 'at':2, 'entry':99}
    late_price = {'direction':-1, 'at':3, 'entry':96}
    early = {'direction':-1, 'at':4, 'entry':98}
    assert not replay.directional_coverage([move],[wrong,late_price])
    assert replay.directional_coverage([move],[wrong,late_price,early])[0]['at'] == 4
