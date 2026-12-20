# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A tight prior on preflop 4-bets, blended into the range model's read (live bot only).

The range model learned from self-play and loose rule bots, where 4-bets are often
light: after a 4-bet it put about 7% on aces or kings and 77% on hands outside
QQ+/AK/pairs. When an opponent has made the third or later raise of a preflop
betting round (a 4-bet or more) in a hand that started at least `MIN_DEPTH_BB` deep,
their read on every street of that hand becomes

    range = w * prior + (1 - w) * model

with the prior QQ+/AK plus a uniform bluff share (`BLUFF_4BET`), and a smaller bluff
share for a 5-bet or more. w is the posterior chance that the opponent 4-bets only
for value, from how often they 4-bet when facing a 3-bet earlier in the match: a
value-only player raises about 10% of those chances and a light one about 40%, with
0.8 prior odds on value-only. An opponent who keeps 4-betting moves to the model's
read within two or three 4-bets; one who keeps declining stays near the prior.
(A weight of 15 / (15 + chances), which ignores what they did in those chances,
cost 3.8 ± 2.1 points of heads-up match wins against the maniac; this weight cost
1.8 ± 2.0.) Short-stacked 4-bets are left to the model: all-in ranges at 10-30 big
blinds are much wider.
"""

import math

import numpy as np

from . import cards as C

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


TIGHT_PRIOR = 0.8  # prior chance that an opponent 4-bets only for value
TIGHT_RATE = 0.10  # how often a value-only 4-bettor raises when facing a 3-bet
LIGHT_RATE = 0.40  # how often a light 4-bettor does


def weight(chances, fourbets):
    """Posterior chance that the opponent 4-bets only for value, from their 4-bets in `chances`."""
    fourbets = min(max(0.0, float(fourbets)), max(0.0, float(chances)))
    logit = (math.log(TIGHT_PRIOR / (1 - TIGHT_PRIOR)) + fourbets * math.log(TIGHT_RATE / LIGHT_RATE)
             + (chances - fourbets) * math.log((1 - TIGHT_RATE) / (1 - LIGHT_RATE)))
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))


def blend(o, seat, p, chances, fourbets):
    """The read of `seat` with the prior mixed in when it applies; returns (range, weight)."""
    level = raise_level(o, seat)
    if level < 3 or depth_bb(o, seat) < MIN_DEPTH_BB:
        return p, 0.0
    w = weight(chances, fourbets)
    q = prior(level, list(o.hole) + list(o.board))
    out = w * q + (1 - w) * p
    return out / out.sum(), w
