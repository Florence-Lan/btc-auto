from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import btc_pullback_entry as production
import research_btc_window as research
import trade_profit_budget as budget
from test_btc_pullback_entry import ORIGIN, hourly, five, target
from test_main_btc_profit_budget import scenario, RULES


def test_research_window_cannot_change_production_or_persist(tmp_path):
    policy = {**production.DEFAULT_POLICY, 'max_initial_entry_age_seconds':10800}
    with pytest.raises(ValueError): production.validate_policy(policy)
    assert research.RESEARCH_PULLBACK.validate_policy(policy)['max_initial_entry_age_seconds'] == 10800
    with pytest.raises(ValueError): production.validate_policy(policy)
    for kwargs in ({}, {'persist':True}, {'path':tmp_path/'state.json', 'persist':True}):
        with pytest.raises(ValueError):
            research.WindowResearchAccount(policy=budget.POLICY, active_after_ms=1, **kwargs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('side', ['long','short'])
def test_later_confirmation_preserves_original_clock_and_exclusive_expiry(side):
    module = research.RESEARCH_PULLBACK
    policy = {**production.DEFAULT_POLICY, 'max_initial_entry_age_seconds':10800}
    pending = module.build_pending(target(side), hourly(), policy, ORIGIN+1000)
    rows = [five(i, side=side, kind='untouched') for i in range(13)]
    rows += [five(13, side=side, kind='touch'), five(14, side=side)]
    at = rows[-1][7]+1
    saved, decision = module.advance_pending(pending,target(side),rows,
        1003 if side=='long' else 997,at,1,policy)
    assert decision['allowed'] and at > ORIGIN+production.HOUR
    assert saved['signal_origin'] == ORIGIN
    assert saved['expires_at_ms'] == ORIGIN+3*production.HOUR
    terminal, decision = module.advance_pending(saved,target(side),rows,
        1003 if side=='long' else 997,ORIGIN+3*production.HOUR,1,policy)
    assert terminal['status']=='expired' and not decision['allowed']


def test_extended_window_is_used_by_actual_budget_fill_without_relaxing_risk(monkeypatch):
    monkeypatch.setenv('SIM_TAKER_FEE','.00045'); monkeypatch.setenv('SIM_SLIPPAGE_BPS','1')
    _, desired, pending, bars = scenario()
    at = pending['signal_origin']+2*production.HOUR
    original = deepcopy(pending)
    pending['policy']['max_initial_entry_age_seconds']=10800
    pending['expires_at_ms']=pending['signal_origin']+3*production.HOUR
    pending['status']='ready'
    account=research.WindowResearchAccount(persist=False,allow_llm=False,
        policy=budget.POLICY,active_after_ms=pending['signal_origin']-1)
    account.reset(1000,now_ms=pending['signal_origin']-1000)
    state=account.load(); state['btc_pullback_pending']=pending
    state['btc_pullback_entry']={'allowed':True}
    account._budget_target=desired
    account._budget_report={'btc_pullback_market_data':{'hourly':bars,
        'five_minute':[[at-production.FIVE_MINUTES,1000,1004,999,1003,1000,0,at-1]]}}
    fill=account._fill_to(state,5.,1003.,at,pending['signal_origin'],RULES)
    assert fill and state['fill_count_total']==1
    tag=state[research.RESEARCH_PLANNING.POSITION_KEY]
    assert tag['expected_net_profit_usdt']>=100 and tag['planned_loss_usdt']<=25
    assert original['policy']['max_initial_entry_age_seconds']==3600


def test_profile_changes_only_the_declared_window_and_identity():
    profile={'candidate_id':'baseline','entry_timing_policy':{'max_initial_entry_age_seconds':3600},
             'btc_pullback_entry_policy':deepcopy(production.DEFAULT_POLICY),'risk_limits':{'cap':10}}
    before=deepcopy(profile); candidate=research.candidate_profile(profile)
    assert profile==before and candidate['risk_limits']==profile['risk_limits']
    for key in ('entry_timing_policy','btc_pullback_entry_policy'):
        assert candidate[key]=={**profile[key],'max_initial_entry_age_seconds':10800}
