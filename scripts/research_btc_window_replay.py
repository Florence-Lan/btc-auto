"""Compare a fixed 3h BTC candidate against the frozen 60-day 1h control.

GET-free, order-free retrospective diagnostic. Uses the previous audited replay
adapter and frozen first-seen inputs; never replaces selected configuration.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from research_btc_window import WindowResearchAccount, candidate_profile

ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, value): p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,default=ROOT/'data/validation/current_main_60d_20261115')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'data/research/btc_window3h_20261115')
    args=parser.parse_args(); baseline=args.baseline_dir.resolve(); out=args.output_dir.resolve()
    out.relative_to(ROOT/'data/research')
    if out.exists(): raise FileExistsError('Use a new directory; completed evidence is immutable')
    declaration=read(baseline/'declaration.json')
    for name,digest in declaration['source_sha256'].items():
        if sha(ROOT/name)!=digest: raise ValueError('Baseline source changed: '+name)
    for name,digest in declaration['input_sha256'].items():
        if sha(ROOT/name)!=digest: raise ValueError('Baseline config changed: '+name)
    for name,digest in read(baseline/'artifact_manifest.json').items():
        if sha(baseline/name)!=digest: raise ValueError('Baseline artifact changed: '+name)
    out.mkdir(parents=True)
    shutil.copytree(baseline/'inputs',out/'inputs')
    shutil.copy2(baseline/'replay_btc.py',out/'audited_adapter.py')
    # Load at its original path to retain its documented root resolution.
    spec=importlib.util.spec_from_file_location('audited_btc_adapter',baseline/'replay_btc.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    candidate=candidate_profile(adapter.PROFILE)
    adapter.PROFILE=candidate;adapter.OUT=out;adapter.BudgetSimulationAccount=WindowResearchAccount
    profile_path=out/'inputs/window3h_profile.json';save(profile_path,candidate)
    # Cache only identical pure gate queries across execution-cost arms.
    # The source bytes and qualification are identical; return copies to prevent
    # a caller's state mutation from changing a later arm's admission result.
    adapter._window_gate_cache={}
    text=inspect.getsource(adapter.replay)
    old='    gate.decision_at=fast\n'
    assert text.count(old)==1
    text=text.replace(old,'''    def memoized_gate(report, timestamp, side):
        signature=json.dumps({k:report.get(k) for k in ('strategy_qualification',
            'event_overlay','multifactor_overlay','macro_overlay')},sort_keys=True)
        key=(timestamp,side,signature)
        if key not in _window_gate_cache:
            _window_gate_cache[key]=fast(report,timestamp,side)
        return deepcopy(_window_gate_cache[key])
    gate.decision_at=memoized_gate
''')
    exec(compile(text,str(out/'audited_adapter.py')+':memoized','exec'),adapter.__dict__)
    adapter.engine.replay=adapter.replay
    source=inspect.getsource(adapter.engine.run_selected_strategy)
    strict='raise ValueError("No first-seen public context at the requested start; missing history cannot be backfilled")'
    assert source.count(strict)==1
    scope=dict(adapter.engine.__dict__)
    exec(compile(source.replace(strict,'pass # per-entry coverage still blocks absent history'),
                 str(Path(__file__))+':conditional_window','exec'),scope)
    run=scope['run_selected_strategy']
    design={'mode':'OFFLINE_RESEARCH','places_orders':False,'production_changed':False,
        'window':{k:declaration[k] for k in ('start_utc','end_utc_exclusive','days')},
        'baseline_dir':str(baseline),'baseline_profile':read(baseline/'inputs'/Path(adapter.PLAN['accounts'][0]['strategy_path']).name),
        'candidate_profile':candidate,'only_policy_change':'initial_entry_age_3600_to_10800_in_both_timing_and_structure',
        'historical_parameter_search':False,'independent_unseen_validation':False,
        'automatic_strategy_promotion':False,'promotion_decision':'pending',
        'source_sha256':{p.name:sha(p) for p in (ROOT/'scripts').glob('*.py')},
        'limitations':['Same proxy limitations as the audited 60-day replay.',
            'Missing first-seen context blocks new entries; precomputed rejected-entry alternatives are not regenerated.',
            'No historical LLM decisions or real depth; do not call this a complete strategy backtest.']}
    save(out/'design.json',design);results={}
    for cost in (1,2):
        parameters=SimpleNamespace(profile=profile_path,
            market_snapshot=out/'inputs/BTC_market_snapshot.json.gz',
            factor_snapshot=out/'inputs/multifactor_latest.json.gz',
            event_snapshot=out/'inputs/public_context_latest.json',
            funding_snapshot=out/'inputs/BTC_funding_snapshot.json',
            start_utc=declaration['start_utc'],end_utc=declaration['end_utc_exclusive'],
            initial_equity=1000,cost_multiplier=cost,output=out/f'candidate_cost{cost}.json')
        report=run(parameters)
        baseline_report=read(baseline/f'BTC_current_v3_cost{cost}.json')
        results[f'cost{cost}']={'baseline':baseline_report['summary'],'candidate':report['summary'],
            'candidate_pullback_status_counts':report['pullback_status_counts'],
            'candidate_pullback_reason_counts':report['pullback_reason_counts'],
            'net_pnl_delta':report['summary']['net_pnl']-baseline_report['summary']['net_pnl']}
        save(out/'comparison.json',results)
        print('COMPLETE',cost,json.dumps(results[f'cost{cost}']),flush=True)
    design['promotion_decision']='not_promoted_insufficient_independent_evidence'
    save(out/'design.json',design)
    for name,digest in declaration['source_sha256'].items():
        assert sha(ROOT/name)==digest
    save(out/'manifest.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})


if __name__=='__main__': main()
