"""Renewed company coverage must be prospective, finite and preserve provenance."""
import json
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stock_event_risk as events
ROOT=Path(__file__).resolve().parents[1]
HOUR=3_600_000
def test_company_review_is_finite_and_does_not_restore_removed_source():
    path='config/stock_event_calendar_20261020.json'
    current=json.loads((ROOT/path).read_text(encoding='utf-8'))
    record=current['verification_history'][-1]
    previous=json.loads((ROOT/record['previous_calendar_archive']).read_text(encoding='utf-8'))
    assert record['review_id']=='official_company_calendar_partial_20261120'
    for key in ('events','first_seen_at_ms','available_at_ms','coverage_start_ms','calendar_id'):
        assert current[key]==previous[key]
    assert current['symbol_reviews']['MUUSDT']==previous['symbol_reviews']['MUUSDT']
    at=current['verified_at_ms'];end=current['valid_until_ms']
    assert at>previous['valid_until_ms']
    assert end==current['coverage_end_ms']==int(datetime.fromisoformat('2026-11-24T00:00:00+08:00').timestamp()*1000)
    cfg={events.POLICY_KEY:{**events.POLICY,'calendar_path':path,'effective_from_ms':current['available_at_ms']},'live_orders_allowed':False}
    bars=[{'time_ms':i*HOUR} for i in range(at//HOUR-2,at//HOUR)]
    for symbol in ('SNDKUSDT','SKHYNIXUSDT'):
        assert events.evaluate(cfg,symbol,at-1,root=ROOT)['reasons']==['stock_event_calendar_not_yet_available']
        assert events.evaluate(cfg,symbol,at,root=ROOT,closed_hourly_bars=bars)['allowed']
        assert events.evaluate(cfg,symbol,end,root=ROOT)['reasons']==['stock_event_calendar_expired']
    assert events.evaluate(cfg,'MUUSDT',end+HOUR,root=ROOT)['status']=='source_removed'
