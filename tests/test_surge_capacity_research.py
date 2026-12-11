"""A smaller simulated order retains the ordinary stops and risk reserve."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_capacity as replay


def test_capacity_fallback_still_requires_reverse_depth_and_budget(monkeypatch):
    market = SimpleNamespace(step=.01, min_qty=.01, max_qty=100, min_notional=1,
        rule={'min_stop_fraction': .02, 'stop_atr': 2, 'max_stop_fraction': .05,
              'taker_fee_rate_assumption': .000125, 'adverse_slippage_fraction_assumption': .0002,
              'target_margin_return': 1.2, 'leverage': 10,
              replay.budget.POLICY_KEY: dict(replay.budget.POLICY),
              replay.guard.POLICY_KEY: dict(replay.guard.POLICY)})
    row = {'book': {'T': 1, 'bids': [[99.99, 40]], 'asks': [[100, 100]]}}
    intent = {'level': 99.8, 'max_quote': 100.2, 'atr': 2, 'low': 98}
    blocked = {'status': 'risk_budget', 'reasons': ['required_quantity_exceeds_liquidity_cap'],
               'required_qty': 8.34, 'previous_five_volume': 50, 'mark': 100}
    monkeypatch.setattr(replay.audit, 'execution', lambda *a, **k: blocked)
    assert replay.entry(market, 0, row, 1000, intent, 1, 'fixed100') == blocked
    small = replay.entry(market, 0, row, 1000, intent, 1, 'capacity_fallback')
    assert small['status'] == 'book_simulatable'
    assert small['reduced'] and small['qty'] == 4
    assert small['planned_risk'] < 20
    row['book']['bids'][0][1] = .05
    assert replay.entry(market, 0, row, 1000, intent, 1, 'capacity_fallback') == blocked
    assert replay.entry(market, 0, {**row, 'stock_event_risk': {'allowed': False}},
                        1000, intent, 1, 'capacity_fallback')['status'] == 'recorded_event_block'

    probe = {**intent, 'probe_fraction': .25}
    assert replay.entry(market, 0, row, 1000, probe, 1, 'capacity_fallback') == blocked
    admitted = {**blocked, 'status': 'book_simulatable', 'price': 100.02, 'qty': 8.34, 'reasons': []}
    monkeypatch.setattr(replay.audit, 'execution', lambda *a, **k: admitted)
    assert replay.entry(market, 0, row, 1000, probe, 1, 'fixed100')['status'] == 'probe_size_rejected'
    row['book']['bids'][0][1] = 40
    smaller = replay.entry(market, 0, row, 1000, probe, 1, 'fixed100')
    assert smaller['status'] == 'book_simulatable' and smaller['qty'] == 2.08


def test_target_uses_actual_exit_and_funding_cost():
    position = replay.Trade(1, 2, 100, 4, 3, 98, .001, .0002, 48, False, funding=.8, proceeds=101)
    assert position.value(110) == pytest.approx(101 + 3*110*.999 - 100*4*1.001 - .8)


@pytest.mark.parametrize('late,mark,gate,accepted', [
    (170_000, 100., ['book_mark_basis'], True),
    (170_000, 97., ['book_mark_basis'], False),
    (901_000, 100., ['book_mark_basis'], False),
    (170_000, 100., ['book_mark_basis','funding_gate'], False),
])
def test_deferred_entry_requires_isolated_basis_failure_and_active_stop(monkeypatch,late,mark,gate,accepted):
    market = SimpleNamespace(step=.01, funding_times=[], funding=[], rule={
        'target_margin_return':1.2,'taker_fee_rate_assumption':.001,
        'adverse_slippage_fraction_assumption':.001,'cooldown_signal_bars':1})
    def simulated_entry(market, at, row, equity, intent, multiplier, model):
        if at == 70_000:
            return {'status':'quote_or_market_gate','reasons':gate,'bid':99.}
        assert intent['trigger_book_time'] == 70_000 and intent['funding_reserve']
        return {'status':'book_simulatable','qty':1.,'price':100.,'stop':98.,'mark':mark}
    monkeypatch.setattr(replay,'entry',simulated_entry)
    signal = {'at':1_000,'direction':1,'low':98.,'basis_retry':'reserve'}
    observed = [(at,{'book':{'T':at,'bids':[[99.,20.]],'asks':[[100.,20.]]},
                     'mark':{'time':at,'markPrice':mark}}) for at in (70_000,late)]
    capture = {'right':1_000_000,'left':0,'surges':[],'observed':observed,'signals':{'arm':{1_000:signal}}}
    result = replay.simulate(market,capture,'arm','fixed100',2,60_000)
    assert (result['unclosed'] is not None) == accepted
    if accepted:
        assert result['unclosed']['basis_retry_at'] == 70_000


def test_supplemental_time_limit_uses_the_first_executable_quote_after_expiry(monkeypatch):
    market = SimpleNamespace(step=.01, funding_times=[], funding=[], rule={
        'target_margin_return': 1.2, 'taker_fee_rate_assumption': .001,
        'adverse_slippage_fraction_assumption': .001, 'cooldown_signal_bars': 1,
    })
    monkeypatch.setattr(replay, 'entry', lambda *args: {
        'status':'book_simulatable','qty':1.,'price':100.,'stop':96.,'planned_risk':4.,
    })
    observed = [(1_000,{})]+[(at,{'book':{'T':at,'bids':[[100.1,20.]]},
                                'mark':{'time':at,'markPrice':100.1}}) for at in (20_000,30_000)]
    intent = {'direction':1,'max_hold_ms':20_000}
    captured = {'left':0,'right':100_000,'signals':{'arm':{1000:intent}},'surges':[],'observed':observed}
    trade = replay.simulate(market,captured,'arm','fixed100',1,0)['trades'][0]
    assert trade['exit_ms'] == 30_000 and trade['exit_reason'] == 'time_or_window_exit'
    del intent['max_hold_ms']
    assert replay.simulate(market,captured,'arm','fixed100',1,0)['unclosed']['left'] == 1.


def test_priority_handoff_needs_a_complete_exit_and_a_distinct_later_book(monkeypatch):
    market = SimpleNamespace(step=.01, funding_times=[], funding=[], rule={
        'target_margin_return': 1.2, 'taker_fee_rate_assumption': .001,
        'adverse_slippage_fraction_assumption': .001, 'cooldown_signal_bars': 3,
    })
    original_entry = replay.entry

    def entry_without_sizing(market, at, row, equity, intent, multiplier, model):
        return original_entry(market,at,row,equity,{k:v for k,v in intent.items() if k!='probe_fraction'},
                              multiplier,model)

    def valid_entry(market, at, row, intent, **kwargs):
        return {'status':'book_simulatable','qty':1.,'price':100.,'stop':100.-3*intent['direction']}

    monkeypatch.setattr(replay,'entry',entry_without_sizing)
    monkeypatch.setattr(replay.audit,'execution',valid_entry)

    def quote(at, book_time):
        return (at, {'book':{'T':book_time,'lastUpdateId':book_time,'bids':[[99.99,20.]],'asks':[[100.01,20.]]},
                     'mark':{'time':at,'markPrice':100.}})

    capture = {'left':0,'right':120_000,'surges':[], 'signals':{'arm':{
        1_000:{'at':1_000,'direction':1,'level':98.,'max_quote':102.,'probe_fraction':.25},
        30_000:{'at':30_000,'direction':-1,'level':98.,'max_quote':102.},
    }}, 'observed':[quote(21_000,21_000),quote(31_000,31_000),quote(61_000,31_000),
                     quote(65_000,65_000),quote(66_000,65_000),quote(70_000,70_000)]}
    on_alert = replay.simulate(market,capture,'arm','fixed100',1,20_000,probe_priority='on_alert',
                               discretionary_exit_delay_ms=30_000)
    exit = on_alert['trades'][0]
    assert (exit['exit_ms'],exit['exit_reason'],exit['priority_signal']) == (65_000,'core_priority_exit',30_000)
    assert on_alert['unclosed']['opened'] == 70_000
    assert on_alert['unclosed']['direction'] == -1 and on_alert['unclosed']['handoff_entry']

    delayed = replay.simulate(market,capture,'arm','fixed100',1,20_000,probe_priority='after_entry_delay',
                              discretionary_exit_delay_ms=30_000)
    assert delayed['trades'] == [] and delayed['unclosed']['direction'] == 1

    expired = replay.simulate(market,capture,'arm','fixed100',1,20_000,probe_priority='on_alert',
                              discretionary_exit_delay_ms=30_000,signal_deadlines={30_000:60_000})
    assert expired['trades'] == [] and expired['unclosed']['pending'] is None

    capture['observed'][3][1]['book']['bids'][0][1] = 3.
    partial = replay.simulate(market,capture,'arm','fixed100',1,20_000,probe_priority='on_alert',
                               discretionary_exit_delay_ms=30_000)
    assert len(partial['trades']) == 1 and partial['trades'][0]['exit_ms'] == 70_000
    assert partial['unclosed'] is None

    capture['observed'].append(quote(100_000,100_000))
    monkeypatch.setattr(replay,'net_reversal',lambda *args:{'status':'book_simulatable',
                         'qty':1.,'price':99.99,'stop':103.,'net_order_qty':2.})
    combined = replay.simulate(market,capture,'arm','fixed100',1,20_000,probe_priority='net_reversal',
                                discretionary_exit_delay_ms=30_000)
    assert combined['trades'][0]['exit_ms'] == combined['unclosed']['opened'] == 100_000
    assert combined['unclosed']['direction'] == -1 and combined['unclosed']['net_order_qty'] == 2.


def test_net_reversal_charges_depth_once_and_rechecks_the_incremental_fill(monkeypatch):
    market = SimpleNamespace(step=.01,min_qty=.01,max_qty=100,min_notional=1,
        rule={'min_stop_fraction':.02,'stop_atr':2,'max_stop_fraction':.05,
              'taker_fee_rate_assumption':.000125,'adverse_slippage_fraction_assumption':.0002,
              'target_margin_return':1.2,'leverage':10,
              replay.budget.POLICY_KEY:dict(replay.budget.POLICY),
              replay.guard.POLICY_KEY:dict(replay.guard.POLICY)})
    row = {'book':{'T':1,'bids':[[99.99,10],[99.80,25]],'asks':[[100.02,50]]}}
    trade = replay.Trade(1,2,100.,1.,1.,98.,.000125,.0002,12.,True)
    close_fill = replay.paper.book_fill(row['book'],-1.,market.step,trade.slip)
    intent = {'level':99.7,'max_quote':100.05,'atr':2.,'low':100.2,'direction':-1}
    monkeypatch.setattr(replay,'entry',lambda *args:{'status':'book_simulatable','qty':3.,'mark':100.,
                                                    'previous_five_volume':100.,'reduced':True})
    swap = replay.net_reversal(market,3,row,1000.,trade,close_fill,intent,1,'capacity_fallback')
    assert swap['qty'] == 2.5 and swap['net_order_qty'] == 3.5
    assert swap['price'] == pytest.approx(99.8*(1-trade.slip))
    assert replay.net_reversal(market,3,row,1000.,trade,close_fill,intent,1,'fixed100')['status']=='net_reversal_shared_depth'
    narrow = {**intent,'level':99.85}
    assert replay.net_reversal(market,3,row,1000.,trade,close_fill,narrow,1,'capacity_fallback')['status']=='net_reversal_entry_band'


def test_promotion_checks_combined_liquidity_and_counts_costs_once(monkeypatch):
    market = SimpleNamespace(step=.01,min_qty=.01,max_qty=100,min_notional=1,
        rule={'min_stop_fraction':.02,'stop_atr':2,'max_stop_fraction':.05,
              'taker_fee_rate_assumption':.000125,'adverse_slippage_fraction_assumption':.0002,
              'target_margin_return':1.2,'leverage':10,
              replay.budget.POLICY_KEY:dict(replay.budget.POLICY),
              replay.guard.POLICY_KEY:dict(replay.guard.POLICY)})
    row = {'book':{'T':4,'bids':[[99.99,80]],'asks':[[100.,100]]}}
    trade = replay.Trade(1,2,99.,2.,2.,96.,.000125,.0002,24.,True,
                         funding=.06,remaining_funding=.06,entry_funding_reserve=.1)
    intent = {'direction':1,'at':3,'low':99.,'level':99.,'max_quote':102.,'atr':2.}
    monkeypatch.setattr(replay,'entry',lambda *a: {'status':'book_simulatable','qty':8.34,
                        'previous_five_volume':200,'mark':100.,'funding_reserve_per_unit':.01})
    status = replay.promote_long(market,4,row,1000.,trade,intent,1,99.95)
    assert 'reverse_depth_insufficient' in status and trade.promotion is None
    row['book']['bids'][0][1] = 100
    original_value = trade.value(99.95)
    assert replay.promote_long(market,4,row,1000.,trade,intent,1,99.95) == 'added'
    info = trade.promotion
    assert trade.qty == trade.left == 8.34 and info['add_qty'] == 6.34 and trade.stop >= info['prior_stop']
    assert trade.value(99.95) == pytest.approx(original_value+6.34*(99.95*(1-trade.fee)-info['add_price']*(1+trade.fee)))
    assert trade.funding == .06 and trade.entry_funding_reserve == pytest.approx(.1634)
    assert replay.promote_long(market,5,row,1000.,trade,intent,1,99.95) == 'ineligible'
