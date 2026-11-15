"""Fixed, offline MU profit-lock activation comparison; never promote rules.

Only lower the existing executable-return activation from 8% to 4%. Preserve
the existing cost-aware lock, net100 admission, stops, risk and execution model.
This is development on known data, not independent validation.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def candidate_config(config):
    if config['trail_activation_underlying_return']!=.08:
        raise ValueError('Expected unchanged MU 8% profit activation')
    candidate=deepcopy(config);candidate['trail_activation_underlying_return']=.04
    return candidate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,default=ROOT/'data/validation/current_main_60d_20261115')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'data/research/mu_profit_lock4_20261115')
    args=parser.parse_args();base=args.baseline_dir.resolve();out=args.output_dir.resolve()
    out.relative_to(ROOT/'data/research')
    if out.exists():raise FileExistsError('Use a new evidence directory')
    declaration=read(base/'declaration.json')
    for kind in ('source_sha256','input_sha256'):
        for name,digest in declaration[kind].items():
            if sha(ROOT/name)!=digest:raise ValueError('Baseline changed: '+name)
    for name,digest in read(base/'artifact_manifest.json').items():
        if sha(base/name)!=digest:raise ValueError('Baseline artifact changed: '+name)
    out.mkdir(parents=True);shutil.copytree(base/'inputs',out/'inputs')
    shutil.copy2(base/'replay_stocks.py',out/'audited_stock_adapter.py')
    spec=importlib.util.spec_from_file_location('audited_stock_adapter',base/'replay_stocks.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    adapter.OUT=out
    original=adapter.paper.stock_config
    baseline_config=original(adapter.PLAN,'MUUSDT');candidate=candidate_config(baseline_config)
    def selected(plan,symbol):
        if symbol!='MUUSDT':raise ValueError('This experiment only supports MU')
        return candidate_config(original(plan,symbol))
    adapter.paper.stock_config=selected
    design={'mode':'OFFLINE_RESEARCH','places_orders':False,'production_changed':False,
        'baseline_config':baseline_config,'candidate_config':candidate,
        'only_change':'trail_activation_underlying_return .08 to .04',
        'original_stops_risk_targets_and_protection_preserved':True,
        'independent_unseen_validation':False,'automatic_strategy_promotion':False,
        'prior_research_note':'Earlier MU profit protection was rejected under older rules; this rerun uses the current pullback entry and execution rules.',
        'window':{k:declaration[k] for k in ('start_utc','end_utc_exclusive','days')},
        'promotion_decision':'pending'}
    save(out/'design.json',design);results={}
    try:
        for cost in (1,2):
            candidate_report=adapter.run('MUUSDT',cost)
            baseline_report=read(base/f'runs_v2/MUUSDT_cost{cost}/result.json')
            results[f'cost{cost}']={'baseline':baseline_report['summary'],
                'candidate':candidate_report['summary'],
                'net_pnl_delta':candidate_report['summary']['net_pnl']-baseline_report['summary']['net_pnl']}
            save(out/'comparison.json',results)
        design['promotion_decision']='not_promoted_known_sample_only_requires_new_forward_evidence'
        save(out/'design.json',design)
    finally:adapter.paper.stock_config=original
    for kind in ('source_sha256','input_sha256'):
        for name,digest in declaration[kind].items():assert sha(ROOT/name)==digest
    save(out/'manifest.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})


if __name__=='__main__':main()
