"""A quote trigger needs uninterrupted observations and a distinct later book to fill."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import research_surge_quote_signal as research
import research_surge_probe as probe


def test_rising_lows_uses_two_traded_minutes_in_each_completed_window():
    minute = 60_000
    at = 10*minute
    bars = SimpleNamespace(values={
        i*minute: (100.,104.,98. if i < 5 else 99.,100. if i < 5 else 101.,1.)
        for i in range(10)})
    bars.values[at] = (94.,94.,90.,91.,100.)
    assert probe.rising_lows(bars,at)
    for i in range(6,10):
        bars.values[i*minute] = (91.,91.,91.,91.,0.)
    assert not probe.rising_lows(bars,at)
    bars.values[9*minute] = (99.,99.,99.,99.,1.)
    assert not probe.rising_lows(bars,at)


def test_breakout_watch_only_uses_closed_bars_and_needs_a_confirming_mark(monkeypatch):
    minute = 60_000
    at = 20*minute
    market = SimpleNamespace(entry_allowed_at=lambda t: True,
                             hourly_context=lambda t: {'active': True, 'atr': 2.},
                             continuous_five=lambda t, n: True,
                             rule={'adverse_slippage_fraction_assumption': 0.})
    bars = SimpleNamespace(values={t: (100.,101.,99.,100.,1.) for t in range(0,at,minute)})
    intent = probe.breakout_watch(market,bars,at,at+1)[at]
    bars.values[at] = (110.,130.,100.,125.,1000.)
    assert probe.breakout_watch(market,bars,at,at+1)[at] == intent
    assert intent['level'] == 101. and intent['max_quote'] <= 101.*1.006
    engine = research.common.book
    monkeypatch.setattr(engine.audit, 'execution', lambda *a, **k: {'status':'risk_budget'})
    row = {'book':{'T':at, 'asks':[[101.,1]], 'bids':[[100.9,1]]},
           'mark':{'time':at,'markPrice':100.9}}
    def status():
        return engine.entry(market,at+1,row,1000,intent,2,'fixed100')['status']
    assert status() == 'awaiting_breakout_confirmation'
    row['mark']['markPrice'] = 101.
    row['book']['T'] = at-1
    assert status() == 'awaiting_breakout_confirmation'
    row['book']['T'] = at
    assert status() == 'risk_budget'


def test_price_acceleration_and_imbalance_need_distinct_recent_observations():
    samples = [research.Quote(t,t,t,price,price,.0005,.62)
               for t,price in ((1_000,100.),(35_000,100.1),(66_000,100.4),(98_000,100.6))]
    intent, confirmed = research.detect(samples, 1., .001)
    assert intent['direction'] == 1 and intent['trigger_book_time'] == 98_000 and confirmed

    samples[-1] = replace(samples[-1], bid_share=.45)
    intent, confirmed = research.detect(samples, 1., .001)
    assert intent is not None and not confirmed

    gap = [samples[0], replace(samples[1], at=70_000), replace(samples[2], at=89_000), samples[-1]]
    assert research.detect(gap, 1., .001) == (None, False)


def test_quote_signal_cannot_fill_from_the_book_used_to_create_it(monkeypatch):
    engine = research.common.book
    market = SimpleNamespace(rule={'adverse_slippage_fraction_assumption': 0.})
    monkeypatch.setattr(engine.audit, 'execution', lambda *args, **kwargs: {
        'status':'book_simulatable','price':100.,
    })
    intent = {'at':10_000,'trigger_book_time':9_990,'trigger_book_id':4,
              'level':99.,'max_quote':101.}

    def result(at, book_time, identity):
        row = {'book':{'T':book_time,'lastUpdateId':identity,'bids':[[99.,1]],'asks':[[100.,1]]}}
        return engine.entry(market,at,row,1000,intent,1,'fixed100')['status']

    assert result(10_000,9_990,4) == 'waiting_for_new_book'
    assert result(10_001,10_000,4) == 'waiting_for_new_book'
    assert result(10_001,9_980,5) == 'waiting_for_new_book'
    assert result(10_001,10_000,5) == 'book_simulatable'
