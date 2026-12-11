"""Peer confirmation uses aligned, completed and recently traded candles."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_peer_confirmation as research
import research_surge_peer_lead as lead


def test_peer_return_uses_completed_closes_and_requires_recent_trades():
    m = research.M
    market = SimpleNamespace(continuous_five=lambda *args: [1])
    bars = SimpleNamespace(values={k*m:(100,101,99,100,1.) for k in range(11)})
    bars.values[10*m] = (100,102,99,101,1.)
    bars.values[11*m] = (101,110,100,110,20.)
    assert research.recent_return(market,bars,11*m) == pytest.approx(.01)

    for k in (9,10):
        bars.values[k*m] = (100,102,99,101,0.)
    assert research.recent_return(market,bars,11*m) is None


def test_breadth_and_relative_strength_require_both_peer_returns():
    assert research.peer_checks(.004,[.005,-.002]) == (True,False)
    assert research.peer_checks(.01,[.001,-.001]) == (False,True)
    assert research.peer_checks(.01,[.001,None]) == (False,False)


@pytest.mark.parametrize('side', [1,-1])
def test_peer_leader_uses_closed_prints_and_suppresses_opposed_leaders(side):
    at = 100*lead.M
    market = SimpleNamespace(entry_allowed_at=lambda at:True, hourly_context=lambda at:{'active':True,'atr':1.},
                             continuous_five=lambda at,count:[1])
    markets = dict.fromkeys(('target','a','b'),market)
    bars = {s:SimpleNamespace(values={at-k*lead.M:(100,100,100,100,1) for k in range(5)}) for s in markets}
    def last(s, move, volume=1):
        price = 100+move
        bars[s].values[at-lead.M] = (price,price,price,price,volume)
    last('a',side*2)
    bars['target'].values[at] = (50,50,50,50,1)
    def alerts():
        return lead.generate(markets,bars,at,at+lead.M)['target']
    assert alerts()['peer_both'][at]['direction'] == side
    assert not alerts()['two_peers']
    last('b',side*2)
    assert alerts()['two_peers'][at]['leaders'] == ['a','b']
    last('b',-side*2)
    assert not alerts()['peer_both']
    last('b',side*2)
    last('target',0,volume=0)
    assert not alerts()['peer_both']
