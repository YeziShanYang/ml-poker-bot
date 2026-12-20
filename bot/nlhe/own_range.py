# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Our own range in a hand dealt heads-up, by Bayes over our own decision pipeline.

We know how we decide, so after each of our decisions the chance that we would have sent the same
action holding any other hole is `hand_probs` (the policy with all of its inputs, including the
read, for every candidate hole, averaged over the two card orders) or, when a river re-solve
chose the action, the solved strategy's column. The product over the hand's decisions is our
range as an opponent who knew our strategy would see it, which is what a re-solve needs for our
side. (`ranges.RangeEstimator` scores the transformer without its read inputs and in one card
order, so it describes a different strategy.)

The work runs right after each decision, inside that decision's time budget: combos with
negligible weight are skipped, and combos not scored before the deadline keep their weight, so
a slow machine gets a wider range rather than a late action.
"""

import time

import numpy as np

from . import cards as C
from .hand_probs import behavior, hand_probs

FLOOR = 1e-3   # keeps Monte Carlo noise in recomputed features from ruling out a hand
SKIP = 1e-3    # combos below this share of the largest weight are not rescored
CHUNK = 192


def sent_key(kind, amount):
    return (kind, int(amount)) if kind == "raise" else (("check", 0) if kind in ("check", "call") else (kind, 0))


def action_groups(o, n_actions):
    """{(kind, amount): [abstract actions that send it]} over the legal abstract actions."""
    from .actions import to_chipzen
    from .features import legal_mask
    mask = legal_mask(o)
    out = {}
    for a in range(min(n_actions, len(mask))):
        if not mask[a]:
            continue
        kind, amount = to_chipzen(o, a)
        if kind == "raise":
            amount = max(min(o.min_raise, o.max_raise), min(o.max_raise, int(amount)))
        out.setdefault(sent_key(kind, amount), []).append(a)
    return out


class OwnRange:
    def __init__(self, samples=128, prune=0.03, seed=None):
        self.samples = samples
        self.prune = prune
        self.rng = np.random.default_rng(seed)
        self.key = None
        self.w = np.ones(C.N_COMBOS)
        self.pending = []
        self.complete = True  # every scored decision covered every live combo
        self.seconds = 0.0

    def reset(self, key):
        if key != self.key:
            self.key = key
            self.w = np.ones(C.N_COMBOS)
            self.pending = []
            self.complete = True

    def add_policy(self, policy, o, sent, opponent=None, seats=None, range_model=None, memory=None,
                   calib_weights=None, fourbets=None):
        """Queue `observe_policy` for a decision the policy made (arguments as there)."""
        self.pending.append(("policy", (policy, o, sent, opponent, seats, range_model, memory, calib_weights,
                                        fourbets)))

    def add_strategy(self, column):
        self.pending.append(("strategy", column))

    def flush(self, deadline=None):
        """Apply queued updates in order. An update not started by `deadline` stays queued; one cut
        short by it leaves its unscored combos as they were."""
        while self.pending:
            if deadline is not None and time.perf_counter() > deadline:
                return False
            kind, args = self.pending.pop(0)
            if kind == "strategy":
                self.observe_strategy(args)
            else:
                self.observe_policy(*args, rng=self.rng, deadline=deadline)
        return True

    def observe_policy(self, policy, o, sent, opponent=None, seats=None, range_model=None, memory=None,
                       calib_weights=None, fourbets=None, rng=None, deadline=None):
        """Multiply in each combo's probability of sending `sent` ((kind, amount)) at decision `o`."""
        t0 = time.perf_counter()
        acts = action_groups(o, int(policy.model.n_actions)).get(sent_key(*sent))
        if not acts:
            return
        w = np.where(C.blocked_mask(list(o.board)), 0.0, self.w)
        rows = np.flatnonzero(w > SKIP * w.max())
        like = np.ones(C.N_COMBOS)
        rng = np.random.default_rng() if rng is None else rng
        step = len(rows) if not o.board else CHUNK  # preflop scores one hole per class, so one pass
        for start in range(0, len(rows), step):
            if deadline is not None and start and time.perf_counter() > deadline:
                self.complete = False
                break
            part = rows[start:start + step]
            p = hand_probs(policy, o, C.COMBOS[part], opponent, seats, range_model, memory, calib_weights,
                           fourbets, rng, self.samples)
            like[part] = np.maximum(behavior(p, self.prune)[:, acts].sum(axis=1), FLOOR)
        self.w = self.w * like
        self.seconds += time.perf_counter() - t0

    def observe_strategy(self, column):
        """Multiply in a solved strategy's probabilities (per combo) of the action we took."""
        self.w = self.w * np.maximum(np.asarray(column, dtype=float), FLOOR)

    def weights(self, board, hole=None):
        """Our range on `board` (1,326 weights); our actual hole kept positive."""
        w = np.where(C.blocked_mask(list(board)), 0.0, self.w)
        if hole is not None:
            k = C.COMBO_INDEX[hole[0], hole[1]]
            w[k] = max(w[k], 1e-6 * max(w.max(), 1e-12))
        return w
