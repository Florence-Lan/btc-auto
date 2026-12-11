"""Verify combined sizing and the ordering of stops and additions."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_stock_surge_staged as staged


def test_net100_add_cannot_exceed_volume_or_widen_pilot_stop(monkeypatch):
    at = 4 * staged.FIVE
    terms = {'entry': 101, 'stop': 98.5}
    monkeypatch.setattr(staged.study, 'execution_terms', lambda *args: (terms, ()))
    market = SimpleNamespace(
        step=.01, min_qty=.01, max_qty=100, min_notional=1,
        rule={'leverage': 10, 'target_margin_return': 1.2},
        five_values={at-staged.FIVE: (100, 101, 99, 100, 5)},
    )
    pos = staged.Position(at-2*staged.FIVE, at-2*staged.FIVE, 100, 2, 200, 0, 0, 99, 2, 4)
    intent = {'at': at}
    assert staged.add_after_reclaim(market, pos, intent, 1000, 1, 'net100')
    assert pos.qty == 2 and pos.added_ms is None
    market.five_values[at-staged.FIVE] = (100, 101, 99, 100, 100)
    assert staged.add_after_reclaim(market, pos, intent, 1000, 1, 'net100') == ()
    assert pos.stop == 99 and pos.added_ms == at and pos.goal >= 100
    assert pos.planned < staged.risk_cap(1000)
    assert pos.value_at(pos.target_quote()) == pytest.approx(pos.goal)


def test_open_gap_closes_probe_before_it_can_add(monkeypatch):
    bar = staged.FIVE
    market = SimpleNamespace(
        rule={'cooldown_signal_bars': 3},
        five_values={bar: (100, 101, 99, 100, 100), 2*bar: (95, 104, 95, 103, 100)},
        funding_times=[], funding=[],
    )
    pos = staged.Position(bar, bar, 100, 1, 100, 0, 0, 97, 3, 6)
    monkeypatch.setattr(staged, 'start_probe', lambda *args: (pos, ()))

    def reject_call(*args):
        pytest.fail('A gap stop must settle before the confirmation is considered')

    monkeypatch.setattr(staged, 'add_after_reclaim', reject_call)
    score = staged.simulate_staged(market, {bar: {}}, {2*bar: {'origin_ms': bar}},
                                   bar, 3*bar, 1, staged.PLANS['probe25_net100_exit30'])
    assert score['adds'] == 0 and score['net_usdt'] == -5
    assert score['deals'][0]['reason'] == 'gap_stop'
