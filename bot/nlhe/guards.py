# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Decision-layer guards on the policy's choice, applied by the live bot when
`bot.GUARDS` is on (off by default).

Training uses the action set in `nlhe.actions` unchanged; these guards adjust a chosen
action afterwards.

- Commitment (`commit_raise`): a raise size that would leave less than half of the
  effective stack we had when the street began is played as all-in. Clamping to the
  minimum raise can otherwise turn the policy's small raise into most of the stack
  (raising to 7,680 of 9,900 against a 3,890 open, then folding to the shove).
- Price (`price_call`): a fold is played as a call when no further betting can follow
  the call (we or the one opponent left would be all in) and our equity against the
  opponent's read range beats the price, to_call / (pot we can win after calling), by
  more than `PRICE_MARGIN`. Only in large pots, so ordinary decisions stay fast.
"""

import numpy as np

from .actions import ALLIN, CALL, SIZE_ACTIONS, raise_total
from .obs import opponents_in_hand
from .reads import equity_vs_ranges

COMMIT_SHARE = 0.5   # a raise leaving less than this share of the street's effective stack goes all in
PRICE_MARGIN = 0.03  # call when equity exceeds the price by more than this
PRICE_MIN_POT_BB = 15.0
PRICE_MIN_CALL_BB = 10.0
PRICE_SAMPLES = 2000


def _effective_cap(o):
    """The largest raise-to total any active opponent can match, capped by our own stack."""
    me = o.seat
    mine = o.stacks[me] + o.bets[me]
    best = max((o.stacks[s] + o.bets[s] for s in opponents_in_hand(o)), default=0)
    return min(mine, best)


def commit_raise(o, action):
    """ALLIN in place of a raise size that leaves too little of the effective stack behind, else `action`."""
    if action not in SIZE_ACTIONS or "raise" not in o.valid:
        return action
    total = raise_total(o, action)
    cap = _effective_cap(o)
    if cap <= 0:
        return action
    behind = cap - total
    return ALLIN if behind < COMMIT_SHARE * cap else action


def call_price(o):
    """to_call / (the pot we can win once we call): the equity a call needs to break even."""
    me = o.seat
    ours = o.contrib[me] + o.to_call
    pot = sum(min(c, ours) for s, c in enumerate(o.contrib) if s != me) + ours
    return o.to_call / max(1, pot)


def price_call(o, opp_range, rng):
    """(CALL or None, details): CALL when folding is clearly wrong on price, None when the check does not apply."""
    if "call" not in o.valid or o.to_call <= 0:
        return None, None
    opps = opponents_in_hand(o)
    if len(opps) != 1:
        return None, None
    opp, me = opps[0], o.seat
    bb = max(1, o.bb)
    if o.pot < PRICE_MIN_POT_BB * bb and o.to_call < PRICE_MIN_CALL_BB * bb:
        return None, None
    # After the call nobody can bet again: we are all in, or the opponent is.
    if not (o.to_call >= o.stacks[me] or o.stacks[opp] == 0):
        return None, None
    if opp_range is None:
        from . import cards as C
        opp_range = (~C.blocked_mask(list(o.hole) + list(o.board))).astype(np.float64)
    price = call_price(o)
    eq = equity_vs_ranges(o.hole, o.board, [opp_range], rng, PRICE_SAMPLES)
    info = {"price": price, "equity": eq}
    return (CALL if eq - PRICE_MARGIN > price else None), info

