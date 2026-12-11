"""A funding estimate cannot certify unavailable data or leak future settlement intervals."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_book_audit as audit


def test_reserve_uses_only_settlements_known_before_the_quote():
    hour = audit.study.HOUR
    market = SimpleNamespace(funding_times=[hour, 5*hour, 9*hour, 10*hour, 10*hour+60_000],
                             rule={'max_funding_debit_fraction_initial_margin': .1, 'leverage': 10})
    mark = {'nextFundingTime': 13*hour, 'markPrice': 610}
    assert audit.estimated_funding_reserve(market, 10*hour, mark, 600, .00044) == pytest.approx(1.6104)
    assert audit.estimated_funding_reserve(market, 10*hour, mark, 600, .001) is None
    assert audit.estimated_funding_reserve(market, 10*hour, {'markPrice': 610}, 600, .00044) is None


def test_reserved_funding_is_applied_to_the_risk_sizing(monkeypatch):
    at = 1_800_000
    market = SimpleNamespace(step=.01, min_qty=.01, max_qty=100, min_notional=1,
                             rule={'taker_fee_rate_assumption': .001, 'adverse_slippage_fraction_assumption': .001,
                                   'max_mark_index_basis_fraction': .005, 'max_contract_mark_basis_fraction': .005,
                                   'entry_max_adverse_funding_rate': .0003})
    row = {'equity': 1000., 'mark': {'time': at, 'markPrice': '100', 'indexPrice': '100',
                                    'lastFundingRate': '.00044'},
           'book': {'T': at, 'bids': [[99.98, 10]], 'asks': [[100.01, 10]]},
           'preceding_candles_5m': [[at-300_000, 100, 100, 100, 100, 50, at-1]]}
    intent = {'direction': 1, 'level': 99., 'max_quote': 101.}
    monkeypatch.setattr(audit, 'estimated_funding_reserve', lambda *args: .2)
    monkeypatch.setattr(audit, 'stop_for', lambda *args: 98.)

    def blocked(market_rule, **sizing):
        assert sizing['funding_debit_per_unit'] == .2
        return {'allowed': False, 'reasons': ['planned_loss_exceeds_budget']}

    monkeypatch.setattr(audit.budget, 'stock_plan', blocked)
    assert audit.execution(market, at, row, intent)['reasons'] == ['funding_gate']
    outcome = audit.execution(market, at, row, {**intent, 'funding_reserve': True})
    assert outcome['status'] == 'risk_budget'
    assert outcome['reasons'] == ['planned_loss_exceeds_budget']
