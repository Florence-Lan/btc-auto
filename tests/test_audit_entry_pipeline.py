import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_entry_pipeline as audit


def test_volume_cap_is_distinct_from_actual_book_and_stale_checks():
    row={'time_utc':'2026-11-15T00:00:00+00:00','book':{'T':123,'asks':[['100','7']]},
         'entry_checks':{'checked_at_ms':audit.ms('2026-11-15T00:00:00+00:00'),'prior_5m_volume':.7}}
    evidence=audit.quote_evidence(row,1)
    assert evidence['recorded_entry_side_depth_qty']==7
    assert abs(evidence['volume_participation_cap_qty']-.07)<1e-12
    row['entry_checks']['checked_at_ms']-=30000
    assert audit.quote_evidence(row,1)['prior_5m_volume'] is None


def test_setup_statistics_deduplicate_opportunities_and_preserve_ready_history():
    def decision(status,activation=1):
        return {'active_after_ms':activation,'checked_at_ms':2,'setup':{'id':'fixed',
            'signal':{'time_ms':1},'direction':1,'status':status,'reasons':[]}}
    items=audit.setup_index([decision('ready'),decision('ready'),decision('expired'),decision('ready',9)],1)
    assert len(items)==1 and items['fixed']['ready_ever']
    assert items['fixed']['latest_state']=='expired'


def test_equity_excursions_reconcile_partial_legs_without_counting_extra_trades():
    run={'summary':{'initial_equity':1000},'equity_curve':[
        {'time_ms':0,'equity':1000},{'time_ms':10,'equity':999},
        {'time_ms':20,'equity':1030},{'time_ms':30,'equity':1010}],
        'journals':{'closed_trades.jsonl':[
            {'entry_time_ms':10,'time_ms':20,'net_pnl':5,'position_closed':False,'reason':'partial'},
            {'entry_time_ms':10,'time_ms':30,'net_pnl':5,'position_closed':True,'reason':'exit'}]}}
    trades=audit.closed_trade_excursions(run)
    assert len(trades)==1 and trades[0]['net_pnl']==10
    assert trades[0]['sampled_peak_net_pnl']==30
    assert trades[0]['sampled_peak_to_close_giveback']==20
    assert not trades[0]['alternative_exit_fills_simulated']


def test_append_only_follow_does_not_double_count_or_attribute_another_signal(tmp_path):
    source=tmp_path/'source';source.mkdir();out=tmp_path/'out';out.mkdir()
    stamp='2026-11-15T00:00:00+00:00';at=audit.ms(stamp)
    state={'updated_at_utc':stamp,'pullback_entry_active_after_ms':at-1000,
        'entry_profit_budget':{'quantity_caps':{'liquidity':.07},'required_qty':1.67}}
    (source/'state.json').write_text(json.dumps(state))
    decision={'active_after_ms':at-1000,'checked_at_ms':at,'setup':{'id':'fixed',
        'signal':{'time_ms':at-3600000},'direction':1,'status':'ready','reasons':[]}}
    (source/'trend_pullback_decisions.jsonl').write_text(json.dumps(decision)+'\n')
    (source/'fills.jsonl').write_text('')
    record={'time_utc':stamp,'last_signal_time_ms':at,
        'signal_status':'trade_profit_budget_blocked','entry_blockers':['required_quantity_exceeds_liquidity_cap']}
    observations=source/'observations.jsonl';observations.write_text(json.dumps(record)+'\n')
    before=hashlib.sha256((source/'state.json').read_bytes()).hexdigest()
    first=audit.audit_account(source,out,'sndk')
    again=audit.audit_account(source,out,'sndk',first)
    assert again['opportunities']['fixed']['matched_observations']==1
    assert again['distinct_setups_with_budget_rejection']==1
    assert again['last_retained_budget']['volume_participation_cap_qty']==.07
    assert again['last_retained_budget']['book_depth_not_available_from_this_budget_record']
    record['last_signal_time_ms']+=1
    with observations.open('a') as f:f.write(json.dumps(record)+'\n')
    final=audit.audit_account(source,out,'sndk',again)
    assert final['unassigned_observations']==1
    assert final['opportunities']['fixed']['matched_observations']==1
    assert len((out/'sndk_stage_evidence.jsonl').read_text().splitlines())==1
    assert hashlib.sha256((source/'state.json').read_bytes()).hexdigest()==before
