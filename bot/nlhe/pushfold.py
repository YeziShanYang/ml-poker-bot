# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up jam-or-fold play at short stacks, from a precomputed equilibrium.

`training/build_pushfold.py` solves the game in which the small blind (the button)
moves all in or folds and the big blind calls or folds, for effective stacks of 1
to 30 big blinds. `PushFold.decide` applies that solution in the two spots the game
covers (both by default, or those named in `spots`), when the effective stack at
the start of the hand is at most `max_bb`:

- we are the button, first to act: all in with the table's probability, else fold;
- we are the big blind facing the button's first raise, and calling would put one
  of us all in: call with the table's probability, else fold.

It returns None everywhere else (and with antes, which the table does not model),
leaving the decision to the policy. Probabilities are interpolated linearly between
the table's depths.
"""

import numpy as np

from . import cards as C
from .actions import ALLIN, CALL, FOLD, legal_mask
from .obs import position_kind


class PushFold:
    def __init__(self, path, max_bb, spots=("jam", "call")):
        data = np.load(path)
        self.spots = tuple(spots)
        self.depths = data["depths"].astype(np.float64)
        self.jam = data["jam"].astype(np.float64)
        self.call = data["call"].astype(np.float64)
        self.max_bb = float(max_bb)
        self.last = None  # (spot, depth in bb, probability) of the most recent table decision

    def probability(self, table, depth, hand_class):
        d = float(np.clip(depth, self.depths[0], self.depths[-1]))
        i = int(np.clip(np.searchsorted(self.depths, d) - 1, 0, len(self.depths) - 2))
        t = (d - self.depths[i]) / (self.depths[i + 1] - self.depths[i])
        return float((1 - t) * table[i, hand_class] + t * table[i + 1, hand_class])

    def spot(self, o, ante=0):
        """('jam' or 'call', effective depth in bb) when the table applies to `o`, else None."""
        if ante or o.street != 0 or len(o.live) != 2 or len(o.active) != 2 or self.max_bb <= 0:
            return None
        me = o.seat
        opp = [s for s in o.live if s != me][0]
        depth = min(o.start_stacks[me], o.start_stacks[opp]) / o.bb
        if depth > self.max_bb or depth < self.depths[0]:
            return None
        acted = [p for p in o.history if p[2] not in ("post_small_blind", "post_big_blind", "post_ante")]
        if position_kind(o, me) == 0 and not acted:
            return ("jam", depth) if "jam" in self.spots else None
        if (position_kind(o, me) == 2 and len(acted) == 1 and acted[0][0] == opp and acted[0][2] == "raise"
                and (o.stacks[opp] == 0 or o.to_call >= o.stacks[me])):
            return ("call", depth) if "call" in self.spots else None
        return None

    def decide(self, o, rng, ante=0):
        """An abstract action (FOLD, CALL or ALLIN) from the table, or None."""
        found = self.spot(o, ante)
        if found is None:
            return None
        kind, depth = found
        cls = C.hand_class(o.hole[0], o.hole[1])
        p = self.probability(self.jam if kind == "jam" else self.call, depth, cls)
        self.last = (kind, depth, p)
        mask = legal_mask(o)
        if rng.random() >= p:
            return FOLD if mask[FOLD] else CALL
        if kind == "jam" and mask[ALLIN]:
            return ALLIN
        return CALL
