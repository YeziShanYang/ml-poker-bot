"""A tight prior on preflop 4-bets, blended into the range model's read (live bot only).

The range model learned from self-play and loose rule bots, where 4-bets are often
light: after a 4-bet it put about 7% on aces or kings and 77% on hands outside
QQ+/AK/pairs. When an opponent has made the third or later raise of a preflop
betting round (a 4-bet or more) in a hand that started at least `MIN_DEPTH_BB` deep,
their read on every street of that hand becomes

    range = w * prior + (1 - w) * model,   w = N0 / (N0 + 4-bet chances seen for them)

with the prior QQ+/AK plus a uniform bluff share (`BLUFF_4BET`), and a smaller bluff
share for a 5-bet or more. As the match shows how an opponent plays facing 3-bets,
the model's read (which conditions on their history) takes over. Short-stacked
4-bets are left to the model: all-in ranges at 10-30 big blinds are much wider.
"""

import numpy as np

from . import cards as C

N0 = 15.0
MIN_DEPTH_BB = 40.0
BLUFF_4BET = 0.15
BLUFF_5BET = 0.05

_RANKS = C.COMBOS // 4
_HI, _LO = _RANKS.max(1), _RANKS.min(1)
VALUE = ((_HI == _LO) & (_HI >= 10)) | ((_HI == 12) & (_LO == 11))  # QQ+ and AK (34 combos)


def raise_level(o, seat):
    """The highest preflop raise number `seat` made this hand (1 for an open, 3 for a 4-bet), 0 for none."""
    k, best = 0, 0
    for p in o.history:
        if p[5] != 0:
            break
        if p[2] == "raise":
            k += 1
            if p[0] == seat:
                best = k
    return best


def prior(level, dead):
    """The prior over combos for a raise at `level` (3: 4-bet, 4+: 5-bet or more), dead cards removed."""
    live = ~C.blocked_mask(list(dead))
    bluff = BLUFF_4BET if level == 3 else BLUFF_5BET
    value = VALUE & live
    out = bluff * live / live.sum()
    if value.any():
        out = out + (1 - bluff) * value / value.sum()
    else:
        out = live / live.sum()
    return out


def depth_bb(o, seat):
    """Effective stack between us and `seat` when the hand began, in big blinds."""
    return min(o.start_stacks[o.seat], o.start_stacks[seat]) / max(1, o.bb)


def blend(o, seat, p, chances):
    """The read of `seat` with the prior mixed in when it applies; returns (range, weight)."""
    level = raise_level(o, seat)
    if level < 3 or depth_bb(o, seat) < MIN_DEPTH_BB:
        return p, 0.0
    w = N0 / (N0 + max(0.0, float(chances)))
    q = prior(level, list(o.hole) + list(o.board))
    out = w * q + (1 - w) * p
    return out / out.sum(), w
