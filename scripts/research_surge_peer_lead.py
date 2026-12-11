"""Use a closed three-minute move in another stock contract to enter a lagging contract."""
from __future__ import annotations

import research_surge_latency as common

M = common.minute.MINUTE
SOURCE = 'peer_lead'
ARMS = ('peer_long', 'peer_short', 'peer_both', 'two_peers')


def recent_move(bars, at):
    rows = [bars.values.get(t) for t in range(at-4*M, at, M)]
    if any(r is None for r in rows) or rows[0][4] <= 0 or rows[-1][4] <= 0:
        return None
    traded = [r for r in rows[1:] if r[4] > 0]
    if len(traded) < 2:
        return None
    close = traded[-1][3]
    return close/rows[0][3]-1, close, min(r[2] for r in traded), max(r[1] for r in traded)


def generate(markets, bars, left, right):
    result = {s:{arm:{} for arm in ARMS} for s in markets}
    last = {}
    for at in range(left, right, M):
        observed = {s: recent_move(bars[s], at) for s,m in markets.items() if m.entry_allowed_at(at)}
        leaders = {s:v[0] for s,v in observed.items() if v and abs(v[0]) >= .01}
        if not leaders:
            continue
        for s, own in observed.items():
            if not own or s in leaders:
                continue
            others = [r for peer,r in leaders.items() if peer != s]
            if not others or min(others)*max(others) < 0:
                continue
            side = 1 if others[0] > 0 else -1
            change, close, low, high = own
            if not -.0035 <= side*change <= .005:
                continue
            m = markets[s]
            ctx = m.hourly_context(at//common.study.HOUR*common.study.HOUR)
            if not ctx or not ctx['active'] or m.continuous_five(at//common.study.FIVE*common.study.FIVE,26) is None:
                continue
            atr = ctx['atr']
            signal = common.dual.candidate(at, side, side*close-min(.20*atr,.0025*close),
                                           side*close+min(.35*atr,.005*close),
                                           low if side == 1 else -high, atr)
            signal.update(source=SOURCE, signal_close=close, funding_reserve=True, probe_fraction=.25,
                          leaders=sorted(leaders))
            for arm in (('peer_long' if side == 1 else 'peer_short'), 'peer_both', 'two_peers'):
                if arm == 'two_peers' and len(others) < 2:
                    continue
                key = (s, arm, side)
                if at-last.get(key,0) >= 10*M:
                    result[s][arm][at] = signal
                    last[key] = at
    return result
