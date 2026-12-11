"""Renewed company coverage must be prospective, finite and preserve provenance."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stock_event_risk as events
ROOT=Path(__file__).resolve().parents[1]
HOUR=3_600_000
@pytest.mark.parametrize(('path','review_day','expires'), [
    ('config/stock_event_calendar_before_20261124.json','20261120','2026-11-24T00:00:00+08:00'),
    ('config/stock_event_calendar_before_20261130.json','20261124','2026-11-28T00:00:00+08:00'),
    ('config/stock_event_calendar_before_20261204.json','20261130','2026-12-03T00:00:00+08:00'),
    ('config/stock_event_calendar_20261020.json','20261204','2026-12-09T00:00:00+08:00'),
])
def test_company_review_is_finite_and_does_not_restore_removed_source(path,review_day,expires):
    current=json.loads((ROOT/path).read_text(encoding='utf-8'))
    record=current['verification_history'][-1]
    previous_bytes=(ROOT/record['previous_calendar_archive']).read_bytes()
    previous=json.loads(previous_bytes)
    assert record['review_id']==f'official_company_calendar_partial_{review_day}'
    if 'previous_calendar_sha256' in record:
        assert hashlib.sha256(previous_bytes).hexdigest()==record['previous_calendar_sha256']
    for key in ('events','first_seen_at_ms','available_at_ms','coverage_start_ms','calendar_id'):
        assert current[key]==previous[key]
    assert current['symbol_reviews']['MUUSDT']==previous['symbol_reviews']['MUUSDT']
    at=current['verified_at_ms'];end=current['valid_until_ms']
    assert at>previous['valid_until_ms']
    assert end==current['coverage_end_ms']==int(datetime.fromisoformat(expires).timestamp()*1000)
    cfg={events.POLICY_KEY:{**events.POLICY,'calendar_path':path,'effective_from_ms':current['available_at_ms']},'live_orders_allowed':False}
    bars=[{'time_ms':i*HOUR} for i in range(at//HOUR-2,at//HOUR)]
    for symbol in ('SNDKUSDT','SKHYNIXUSDT'):
        assert events.evaluate(cfg,symbol,at-1,root=ROOT)['reasons']==['stock_event_calendar_not_yet_available']
        assert events.evaluate(cfg,symbol,at,root=ROOT,closed_hourly_bars=bars)['allowed']
        assert events.evaluate(cfg,symbol,end,root=ROOT)['reasons']==['stock_event_calendar_expired']
    assert events.evaluate(cfg,'MUUSDT',end+HOUR,root=ROOT)['status']=='source_removed'
