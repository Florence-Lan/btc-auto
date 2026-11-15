"""Offline-only fixed 3h control; production validators and selected rules stay intact.

No networking, file writes or global monkeypatches. Rebind the original pure
functions into independent namespaces so both pullback and budget validation use
the same research policy. This class refuses persistent accounts.
"""
from copy import deepcopy
from types import FunctionType, SimpleNamespace

import btc_pullback_entry as pullback
import main_btc_profit_budget as planning
from main_btc_budget_runtime import BudgetSimulationAccount
from trading_execution import SimulationAccount

WINDOW_SECONDS = 10800


def rebound(function, replacements):
    clone = FunctionType(function.__code__, {**function.__globals__, **replacements},
                         function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def namespace(module, replacements):
    scope = {**vars(module), **replacements}
    for name, value in vars(module).items():
        if isinstance(value, FunctionType) and value.__module__ == module.__name__ and name not in replacements:
            scope[name] = FunctionType(value.__code__, scope, value.__name__,
                                       value.__defaults__, value.__closure__)
            scope[name].__kwdefaults__ = value.__kwdefaults__
    return SimpleNamespace(**scope)


def research_policy(value):
    if value.get('max_initial_entry_age_seconds') != WINDOW_SECONDS:
        raise ValueError('Research policy must use the fixed 3h window')
    baseline = deepcopy(value)
    baseline['max_initial_entry_age_seconds'] = 3600
    result = pullback.validate_policy(baseline)
    result['max_initial_entry_age_seconds'] = WINDOW_SECONDS
    return result


RESEARCH_PULLBACK = namespace(pullback, {'validate_policy': research_policy})
RESEARCH_PLANNING = namespace(planning, {'pullback': RESEARCH_PULLBACK})


class WindowResearchAccount(BudgetSimulationAccount):
    """Same execution/accounting, with the fixed research window in both gates."""
    def __init__(self, *args, **kwargs):
        if args or kwargs.get('persist') is not False:
            raise ValueError('Window research requires persist=False and no account path')
        super().__init__(**kwargs)

    _pullback_decision = rebound(SimulationAccount._pullback_decision,
                                {'btc_pullback_entry': RESEARCH_PULLBACK})
    _fill_to = rebound(BudgetSimulationAccount._fill_to, {'planning': RESEARCH_PLANNING})
    _profit_decision = rebound(BudgetSimulationAccount._profit_decision,
                              {'planning': RESEARCH_PLANNING})


def candidate_profile(profile):
    copied = deepcopy(profile)
    if (profile['btc_pullback_entry_policy']['max_initial_entry_age_seconds'] != 3600
            or profile['entry_timing_policy']['max_initial_entry_age_seconds'] != 3600):
        raise ValueError('Expected the unchanged selected 1h baseline')
    copied['candidate_id'] = profile['candidate_id'] + '_research_window3h_20261115'
    for key in ('btc_pullback_entry_policy', 'entry_timing_policy'):
        copied[key]['max_initial_entry_age_seconds'] = WINDOW_SECONDS
    return copied
