# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The opponent's range in a hand dealt heads-up, by Bayes over a copy of the opponent.

The copy network (`nlhe.copy_model`) gives, for any hole the opponent could hold, the chance of
each action class at each of their decisions. Multiplying the chances of the classes they
actually chose gives their range under that model. A known opponent plays their own vector in
the network; anyone else plays the population vector, a model of a typical recorded bot.

Raise sizes inside a class carry no information about the hole under the copy (it draws a
recorded size for the class), so only the class enters the likelihood.
"""

import copy

import numpy as np

from . import cards as C
from . import evaluator as E
from .copy_model import features, label, legal
from .hand_probs import blocked_by, equity_vs_random

FLOOR = 1e-3
EQUITY_SAMPLES = 256  # the copies' own Monte Carlo deals


def copy_probs(model, bot_index, o, holes, start_bb, hand_number, rng, samples=EQUITY_SAMPLES):
    """(N, classes) the copy's action-class probabilities at decision `o` for each hole."""
    holes = np.asarray(holes, dtype=np.int64)
    board = list(o.board)
    n = len(holes)
    if board:
        eq = equity_vs_random(holes, board, None, rng, samples)
        values = E.combo_values(board)
        mine = E.evaluate(np.concatenate([holes, np.broadcast_to(np.array(board), (n, len(board)))], axis=1))
        live = (values >= 0)[None] & ~blocked_by(holes)
        count = live.sum(axis=1)
        pct = (((values[None] < mine[:, None]) & live).sum(axis=1)
               + 0.5 * ((values[None] == mine[:, None]) & live).sum(axis=1)) / count
    nums, classes, hists = [], [], []
    for j, h in enumerate(holes):
        oh = copy.copy(o)
        oh.hole = (int(h[0]), int(h[1]))
        num, cls, hist = features(oh, start_bb, hand_number, float(eq[j]) if board else 0.0, model.pre_eq,
                                  strength=(float(pct[j]), int(mine[j])) if board else None)
        nums.append(num)
        classes.append(cls)
        hists.append(hist)
    logits = model.logits(np.stack(nums), classes, np.stack(hists), [bot_index] * n)
    z = np.where(legal(o)[None], logits, -np.inf)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


class CopyRange:
    """The opponent's range in the current hand under a copy; `update` reads their new actions."""

    def __init__(self, model, seed=None, samples=EQUITY_SAMPLES):
        self.model = model
        self.samples = samples
        self.rng = np.random.default_rng(seed)
        self.key = None
        self.w = np.ones(C.N_COMBOS)
        self.done = set()  # history indices already scored

    def reset(self, key):
        if key != self.key:
            self.key = key
            self.w = np.ones(C.N_COMBOS)
            self.done = set()

    def update(self, o, opp, bot_index, small_blind, ante, start_bb, hand_number):
        """Multiply in each of `opp`'s voluntary actions in `o.history` not yet scored."""
        from chipzen import GameState  # noqa: F401 - replay_views builds SDK states
        from .obs import observe
        from .ranges import replay_views
        views = [v for v in replay_views(o, small_blind, ante) if v[1] == opp and v[0] not in self.done]
        if not views:
            return
        blocked = C.blocked_mask(list(o.board) + list(o.hole))
        rows = np.flatnonzero(~blocked & (self.w > 0))
        holes = C.COMBOS[rows]
        for i, _, gs, entry in views:
            view = observe(gs, o.bb)
            c = label(view, entry["action"], int(entry["amount"]))
            p = copy_probs(self.model, bot_index, view, holes, start_bb, hand_number, self.rng, self.samples)
            self.w[rows] *= np.maximum(p[:, c], FLOOR)
            self.done.add(i)

    def weights(self, board, hole):
        return np.where(C.blocked_mask(list(board) + list(hole)), 0.0, self.w)
