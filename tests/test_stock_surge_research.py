"""Check the replay's timing, execution ordering and opportunity accounting."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_stock_surge_entries as study


def test_early_coverage_cannot_count_an_entry_at_or_after_the_surge_close():
    move = {'origin_ms': 60_000, 'cross_ms': 1_260_000, 'base': 100}
    late = [(1_260_000, 101), (1_320_000, 100)]
    assert study.coverage([move], late)['early'] == 0
    early = [(660_000, 103), (960_000, 102)]
    result = study.coverage([move], early + late)
    assert result['early'] == 1
    assert result['matches'][0]['lead_min'] == 5


def test_intrabar_stop_precedes_target_and_a_gap_gets_the_worse_fill(monkeypatch):
    bar = study.FIVE
    quote = {'entry': 100, 'stop': 95, 'qty': 2, 'fee': 0, 'slip': 0,
             'net_target_per_unit': 10, 'planned_risk': 10}
    monkeypatch.setattr(study, 'execution_terms', lambda *args: (quote, ()))
    market = SimpleNamespace(
        rule={'cooldown_signal_bars': 3},
        five={bar: [bar, 100, 101, 99, 100, 100],
              2*bar: [2*bar, 93, 115, 92, 113, 100]},
        funding=[], funding_times=[],
    )
    result = study.simulate(market, {bar: {}}, bar, 3*bar, 1, 'common_2r')
    assert result['n'] == 1
    assert result['deals'][0]['reason'] == 'stop'
    assert result['deals'][0]['exit_fill'] == 93
    assert result['net_usdt'] == -14


def test_signal_cannot_cross_on_volume_without_a_price_break():
    rows = [[100, 101, 99, 100, 10] for _ in range(51)]
    rows[-1] = [100, 101, 99, 100, 50]
    ctx = {'atr': 2, 'high20': 107}
    assert study.remaining_arm_levels(rows, ctx, 3*study.FIVE, sector_up=3) == {}
    rows[-1] = [100, 103, 100, 102, 50]
    result = study.remaining_arm_levels(rows, ctx, 3*study.FIVE, sector_up=3)
    assert 'five_minute_squeeze' in result
    assert 'fifteen_minute_sector_impulse' in result
    assert 'five_minute_hold' not in result


def test_rebound_cannot_buy_after_gap_or_reissue_the_same_crossing():
    rows = [[100, 100.5, 99.5, 100, 10] for _ in range(49)]
    rows += [[100.3, 100.8, 100.2, 100.7, 12], [100.7, 101.3, 100.6, 101.25, 25]]
    at = 51 * study.FIVE
    candidate = study.rebound_intent(rows, at=at, opening=101.3, atr=2)
    assert candidate['level'] == 101
    assert study.rebound_intent(rows, at=at, opening=103, atr=2) is None
    rows[-2][3] = 101.1
    assert study.rebound_intent(rows, at=at, opening=101.3, atr=2) is None
