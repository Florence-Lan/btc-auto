"""Read-only opportunity audit; optional file follower, never a trading worker.

Keep observed volume participation separate from quoted order-book depth.
Historical observations do not contain every budget detail: report that absence,
and never attach the last retained budget to a different opportunity.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
TIME=re.compile(rb'"time_utc"\s*:\s*"([^"]+)"')


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def ms(value): return int(datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()*1000)
def save(p,v):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(p)


def setup_index(rows, activation):
    found={}
    for row in rows:
        if row['active_after_ms']!=activation:continue
        setup=row['setup'];key=setup['id']
        item=found.setdefault(key,{'setup_id':key,'signal_time_ms':setup['signal']['time_ms'],
            'direction':setup['direction'],'first_observed_ms':row['checked_at_ms'],
            'ready_ever':False,'latest_state':None,'stage_counts':{},'blocker_observation_counts':{},
            'distinct_observed_stages':[],'matched_observations':0})
        item['ready_ever'] |= setup['status']=='ready'
        item['latest_state']=setup['status'];item['latest_reasons']=setup.get('reasons',[])
    return found


def quote_evidence(row,direction):
    book=row.get('book') or {};side='asks' if direction==1 else 'bids'
    try: depth=sum(float(level[1]) for level in book[side])
    except (KeyError,TypeError,ValueError,IndexError):depth=None
    checks=row.get('entry_checks') or {};at=ms(row['time_utc'])
    # A persisted previous check is not evidence that this observation passed.
    fresh=checks.get('checked_at_ms')==at
    volume=checks.get('prior_5m_volume') if fresh else None
    return {'book_time_ms':book.get('T') or book.get('E'),
        'recorded_entry_side_depth_qty':depth,
        'prior_5m_volume':volume,'volume_participation_cap_qty':volume*.1 if volume is not None else None,
        'entry_checks_current_observation':fresh,
        'entry_checks':checks if fresh else None,
        'quantity_capacity_is_not_book_depth':True}


def closed_trade_excursions(run):
    """Account-equity excursions of complete trades, including partial exits.

    Five-minute samples are bounds on the observed path, not intrabar extrema
    or evidence that a different exit could actually have filled there.
    """
    grouped={};curve=run['equity_curve'];times=[p['time_ms'] for p in curve]
    for leg in run['journals']['closed_trades.jsonl']:
        entry=leg['entry_time_ms']
        item=grouped.setdefault(entry,{'entry_time_ms':entry,'exit_time_ms':0,
            'net_pnl':0.,'closed':False,'exit_reasons':[]})
        item['net_pnl']+=leg['net_pnl'];item['exit_time_ms']=max(item['exit_time_ms'],leg['time_ms'])
        item['closed'] |= leg['position_closed']
        if leg['reason'] not in item['exit_reasons']:item['exit_reasons'].append(leg['reason'])
    result=[]
    for entry,item in sorted(grouped.items()):
        if not item['closed']:continue
        begin=bisect_left(times,entry);end=bisect_right(times,item['exit_time_ms'])
        if begin==end:raise ValueError('Missing equity observations during trade')
        opening=curve[begin-1]['equity'] if begin else run['summary']['initial_equity']
        closing=curve[end-1]['equity'];delta=closing-opening
        if abs(delta-item['net_pnl'])>1e-6:raise ValueError('Equity/trade net reconciliation failed')
        path=[0.]+[point['equity']-opening for point in curve[begin:end]]
        peak=max(path);trough=min(path)
        result.append({**item,'sampled_peak_net_pnl':peak,'sampled_trough_net_pnl':trough,
            'sampled_peak_to_close_giveback':peak-item['net_pnl'],
            'realized_fraction_of_sampled_peak':item['net_pnl']/peak if peak else None,
            'alternative_exit_fills_simulated':False})
    return result


def audit_account(directory,out,key,previous=None):
    source=directory/'state.json';state=read(source);activation=state['pullback_entry_active_after_ms']
    journal=directory/'trend_pullback_decisions.jsonl'
    rows=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines() if line]
    indexed=setup_index(rows,activation)
    # Preserve already processed stages when following newly appended records.
    if previous:
        if previous['activation_ms']!=activation:raise ValueError('Activation changed; start a new audit')
        for identity,old in previous['opportunities'].items():
            if identity in indexed:
                for field in ('stage_counts','blocker_observation_counts','distinct_observed_stages','matched_observations'):
                    indexed[identity][field]=old[field]
    by_signal={v['signal_time_ms']:v for v in indexed.values()}
    timeline=sorted((r['checked_at_ms'],r['setup']['id']) for r in rows
                    if r['active_after_ms']==activation)
    timeline_times=[r[0] for r in timeline]
    observations=directory/'observations.jsonl';boundary=observations.stat().st_size
    offset=previous['observation_offset'] if previous else 0
    if boundary<offset:raise ValueError('Original observation journal truncated')
    count=previous.get('unassigned_observations',0) if previous else 0
    with observations.open('rb') as handle,(out/(key+'_stage_evidence.jsonl')).open('ab') as evidence:
        handle.seek(offset)
        while handle.tell()<boundary:
            begin=handle.tell();raw=handle.readline()
            if not raw.endswith(b'\n'):
                handle.seek(begin);break
            stamp=TIME.search(raw[:256])
            if not stamp or ms(stamp[1].decode())<activation:continue
            row=json.loads(raw)
            # The retained field is the evaluated hour BOUNDARY, whereas the
            # signal carries its preceding candle's OPEN. Pending signals keep
            # the original open across later retries/hours.
            pending=row.get('pending_signal') or {}
            origin=(pending.get('signal') or {}).get('time_ms')
            boundary=row.get('last_signal_time_ms')
            if origin is None and type(boundary) is int:
                origin=boundary-3_600_000
            item=by_signal.get(origin)
            # Expired/cancelled setups can remain visible after another hourly
            # evaluation. Use only journal updates already first-seen by this
            # observation, and only an explicitly pullback-related status.
            if item is None and str(row.get('signal_status','')).startswith('trend_pullback_'):
                i=bisect_right(timeline_times,ms(row['time_utc']))-1
                if i>=0:item=indexed.get(timeline[i][1])
            if item is None or ms(row['time_utc'])<item['first_observed_ms']:
                count+=1;continue
            status=row.get('signal_status');reasons=sorted(set(row.get('entry_blockers') or []))
            item['matched_observations']+=1
            item['stage_counts'][status]=item['stage_counts'].get(status,0)+1
            for reason in reasons:
                item['blocker_observation_counts'][reason]=item['blocker_observation_counts'].get(reason,0)+1
            stage={'status':status,'reasons':reasons}
            if stage not in item['distinct_observed_stages']:
                item['distinct_observed_stages'].append(stage)
                record={'setup_id':item['setup_id'],'signal_time_ms':item['signal_time_ms'],
                    'time_utc':row['time_utc'],'stage':stage,'quote':quote_evidence(row,item['direction']),
                    'source_offset':begin,'source_row_sha256':hashlib.sha256(raw).hexdigest()}
                evidence.write((json.dumps(record)+'\n').encode())
        offset=handle.tell()
    fills=[json.loads(line) for line in (directory/'fills.jsonl').read_text(encoding='utf-8').splitlines() if line]
    retained=state.get('entry_profit_budget') or {};caps=retained.get('quantity_caps') or {}
    budget={'checked_at_ms':retained.get('checked_at_ms'),'signal_time_ms':retained.get('signal_time_ms'),
        'required_qty':retained.get('required_qty'),'volume_participation_cap_qty':caps.get('liquidity'),
        'risk_cap_qty':caps.get('risk'),'reasons':retained.get('reasons'),
        'book_depth_not_available_from_this_budget_record':True,
        'budget_details_for_historical_observations':'not_archived_in_observations; do not invent'}
    return {'activation_ms':activation,'last_retained_update_utc':state['updated_at_utc'],
        'last_retained_update_age_seconds':time.time()-ms(state['updated_at_utc'])/1000,
        'source_observation_path':str(observations),'observation_offset':offset,
        'unassigned_observations':count,'opportunities':indexed,'last_retained_budget':budget,
        'fills_after_activation':sum(r['time_ms']>activation for r in fills),
        'distinct_setups':len(indexed),'distinct_ready_ever':sum(v['ready_ever'] for v in indexed.values()),
        'distinct_setups_with_budget_rejection':sum('trade_profit_budget_blocked' in v['stage_counts'] for v in indexed.values()),
        'distinct_setups_with_liquidity_or_minimum_rejection':sum('insufficient_observed_liquidity_or_minimum_quantity' in v['stage_counts'] for v in indexed.values())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--poll-seconds',type=float,default=30)
    args=parser.parse_args();out=args.output_dir.resolve();out.relative_to(ROOT/'data/research')
    if args.poll_seconds<5:parser.error('poll interval must be at least 5 seconds')
    out.mkdir(parents=True,exist_ok=False)
    plan=read(ROOT/'config/parallel_simulation_plan_20261005.json')
    if plan['live_orders_allowed'] is not False:raise ValueError('Expected simulation plan')
    result={'mode':'READ_ONLY_FILE_AUDIT','places_orders':False,'production_changed':False,
        'independent_trading_accounts_created':False,'pid':os.getpid(),'accounts':{}}
    shutil.copy2(ROOT/'config/parallel_simulation_plan_20261005.json',out/'plan.json')
    while True:
        for account in plan['accounts']:
            if account['account_id']=='btc':continue
            key=account['account_id'];directory=(ROOT/account['state_path']).parent
            result['accounts'][key]=audit_account(directory,out,key,result['accounts'].get(key))
        result['checked_at_utc']=datetime.now(timezone.utc).isoformat()
        result['running']=args.follow;save(out/'report.json',result)
        print(json.dumps({k:{f:v[f] for f in ('distinct_setups','distinct_ready_ever','fills_after_activation','distinct_setups_with_budget_rejection')}
            for k,v in result['accounts'].items()}),flush=True)
        if not args.follow:break
        time.sleep(args.poll_seconds)


if __name__=='__main__':main()
