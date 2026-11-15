from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from research_mu_profit_protection import candidate_config


def test_only_activation_changes_without_mutating_risk_stop_target_or_lock():
    config={'trail_activation_underlying_return':.08,'trail_locked_underlying_return':.03,
        'risk':{'max':25},'target':100,'stop_atr':2}
    candidate=candidate_config(config)
    assert candidate=={**config,'trail_activation_underlying_return':.04}
    candidate['risk']['max']=100
    assert config['risk']['max']==25 and config['trail_activation_underlying_return']==.08
    with pytest.raises(ValueError):candidate_config({'trail_activation_underlying_return':.04})
