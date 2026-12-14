"""Standalone BTCUSDT perpetual channel strategy. Only closed bars generate signals."""
from dataclasses import dataclass
from math import floor, isfinite


FIVE = 300_000
SIX_HOURS = 72 * FIVE
DAY = 4 * SIX_HOURS
ATR_BARS = 28
RISK = .0125
FEE = .00045
SLIP = .0002


@dataclass(frozen=True)
class Signal:
    boundary: int
    side: int
    stop_distance: float
    long_exit: float
    short_exit: float
    risk_scale: float = 1.


def signal(history, days, regime='scaled'):
    """Rows are (open time, open, high, low, close) for completed six-hour bars."""
    lookback = days * 4
    if len(history) < max(lookback, ATR_BARS) + 1:
        return None
    recent = history[-lookback-1:-1]
    last = history[-1]
    side = 0
    if last[4] > max(row[2] for row in recent):
        side = 1
    elif last[4] < min(row[3] for row in recent):
        side = -1
    scale = 1.
    if regime != 'unfiltered':
        if len(history) <= 360:
            return None
        if side * (last[4] - history[-361][4]) <= 0:
            scale = .5 if regime == 'scaled' else 0.
    ranges = [max(row[2], prev[4]) - min(row[3], prev[4])
              for prev, row in zip(history[-ATR_BARS-1:-1], history[-ATR_BARS:])]
    trail = history[-lookback//2:]
    return Signal(last[0]+SIX_HOURS, side, 3 * sum(ranges)/ATR_BARS,
                  min(row[3] for row in trail), max(row[2] for row in trail), scale)


def schedule(rows, days, regime='scaled', warmup=()):
    """Wait one five-minute interval after close before using the signal or trail."""
    if regime not in ('scaled', 'aligned', 'unfiltered'):
        raise ValueError('Unknown channel rule')
    completed = list(warmup)
    decisions = {}
    for i in range(0, len(rows)-71, 72):
        group = rows[i:i+72]
        if group[0][0] % SIX_HOURS or group[-1][0] - group[0][0] != SIX_HOURS - FIVE:
            raise ValueError('Misaligned or incomplete six-hour interval')
        completed.append((group[0][0], group[0][1], max(r[2] for r in group),
                          min(r[3] for r in group), group[-1][4]))
        current = signal(completed, days, regime)
        if current:
            decisions[current.boundary + FIVE] = current
    return decisions


def open_position(decision, at, price, cash, fee, slip):
    side = decision.side
    if not side or at != decision.boundary + FIVE or decision.stop_distance <= 0:
        return None
    entry = price * (1 + side*slip)
    stop = round(entry - side*decision.stop_distance, 1)
    if stop <= 0 or side*(price-stop) <= 0:
        return None
    stop_fill = stop * (1 - side*slip)
    unit_loss = side*(entry-stop_fill) + fee*(entry+stop_fill)
    # BTC quantities in 0.001 lots. Limit gross exposure to account equity.
    qty = floor(1000 * min(cash*RISK*decision.risk_scale/unit_loss, cash/(entry*(1+fee)))) / 1000
    if qty <= 0 or qty*entry < 50:
        return None
    return dict(side=side, entry_ms=at, entry=entry, qty=qty, initial_stop=stop,
                stop=stop, entry_fee=qty*entry*fee, funding=0., risk_scale=decision.risk_scale)


def replay(rows, funding, decisions, start, end, cost=1, *, settle_end=True):
    """Apply funding to carried inventory before actions at each settlement boundary."""
    if not rows or not rows[0][0] <= start < end <= rows[-1][0]+FIVE or start % FIVE or end % FIVE:
        raise ValueError('Invalid replay window')
    cash = high_water = 1000.
    dd = 0.
    fee, slip = cost*FEE, cost*SLIP
    position = None
    trades = []
    next_entry = start
    for at, opening, high, low, close in rows:
        if at < start:
            continue
        if at >= end:
            break
        if position and at in funding:
            rate, mark = funding[at]
            payment = -position['side'] * position['qty'] * (mark or opening) * rate
            position['funding'] += payment
            cash += payment
        decision = decisions.get(at)
        if decision and decision.boundary >= start:
            if position:
                if position['side'] == 1:
                    position['stop'] = max(position['stop'], decision.long_exit)
                else:
                    position['stop'] = min(position['stop'], decision.short_exit)
            elif at >= next_entry:
                position = open_position(decision, at, opening, cash, fee, slip)
                if position:
                    cash -= position['entry_fee']
        if position:
            side, stop, qty = position['side'], position['stop'], position['qty']
            hit = low <= stop if side == 1 else high >= stop
            if hit or (settle_end and at+FIVE == end):
                quote = close
                if hit:
                    quote = min(opening, stop) if side == 1 else max(opening, stop)
                fill = quote * (1 - side*slip)
                exit_fee = qty * fill * fee
                gross = side * qty * (fill - position['entry'])
                cash += gross - exit_fee
                trades.append({**position, 'exit_bar_ms': at, 'exit': fill, 'exit_fee': exit_fee,
                               'reason': 'stop' if hit else 'window_end',
                               'net': gross-exit_fee-position['entry_fee']+position['funding']})
                position = None
                next_entry = at+FIVE+SIX_HOURS
        equity = cash
        if position:
            equity += position['side']*position['qty']*(close-position['entry'])
        high_water = max(high_water, equity)
        dd = max(dd, 100 * (1-equity/high_water))
    if settle_end and (position or abs(sum(t['net'] for t in trades) - (cash-1000)) > 1e-6):
        raise ValueError('Ledger mismatch')
    return {'equity': equity, 'net': equity-1000, 'return_pct': (equity-1000)/10,
            'drawdown_pct': dd, 'count': len(trades), 'wins': sum(t['net'] > 0 for t in trades),
            'long_net': sum(t['net'] for t in trades if t['side'] == 1),
            'short_net': sum(t['net'] for t in trades if t['side'] == -1),
            'fees': sum(t['entry_fee'] + t['exit_fee'] for t in trades) + (position or {}).get('entry_fee', 0.),
            'funding': sum(t['funding'] for t in trades) + (position or {}).get('funding', 0.),
            'open_position': position, 'trades': trades}


def validate_bars(rows, step):
    if not rows or rows[0][0] % SIX_HOURS:
        raise ValueError('Expected six-hour aligned history')
    for index, (at, opening, high, low, close) in enumerate(rows):
        if (at != rows[0][0] + index*step or not all(isfinite(p) and p > 0 for p in (opening,high,low,close))
                or low > min(opening,close) or high < max(opening,close)):
            raise ValueError(f'Invalid closed candle at {at}')


def validate_history(rows, funding):
    validate_bars(rows, FIVE)
    for rate, mark in funding.values():
        if not isfinite(rate) or (mark is not None and (not isfinite(mark) or mark <= 0)):
            raise ValueError('Invalid funding rate or mark')
    for at in range(rows[0][0], rows[-1][0]+FIVE, FIVE):
        if at % 28_800_000 == 0 and at not in funding:
            raise ValueError(f'Missing settlement at {at}')
