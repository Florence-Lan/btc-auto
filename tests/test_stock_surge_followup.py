"""Stress entries must still fit the setup, and case periods cannot select candidates."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_stock_surge_followup as follow


def test_delayed_fill_needs_original_support_and_quote_cap():
    step = follow.FIVE
    market = SimpleNamespace(
        five={2*step: True, 3*step: True},
        five_values={step: (100, 102, 100, 101, 1),
                     2*step: (102, 103, 102, 103, 1),
                     3*step: (103, 104, 103, 104, 1)},
        entry_allowed_at=lambda at: True,
    )
    intent = {'at': step, 'atr': 2, 'low': 100, 'level': 101, 'max_quote': 102}
    delayed = follow.delayed_intents(market, {step: intent}, 4*step)
    assert delayed[2*step]['signal_ms'] == step
    assert delayed[2*step]['low'] == intent['low']
    assert follow.delayed_intents(market, {step: {**intent, 'max_quote': 101.5}}, 4*step) == {}
    assert follow.delayed_intents(market, {step: intent}, 2*step) == {}


def test_qualification_uses_neither_case_window():
    arms = follow.CONTROLS + follow.ARMS
    sample = {'n': 8, 'net_usdt': 15, 'early': 3, 'max_drawdown_pct': 7}
    base = {'n': 6, 'net_usdt': 10, 'early': 1, 'max_drawdown_pct': 4}
    frames = {w: {'arms': {a: {'cases': {c: (base if a == arms[0] else sample)
                                       for c in follow.CASES}} for a in arms}}
              for w in ('validation', 'later_history')}
    frames['unseen_nov24_26'] = None
    frames['nov23_case'] = None
    assert all(row['eligible'] for row in follow.qualify(frames).values())
