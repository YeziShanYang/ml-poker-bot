# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Per-opponent calibration of range reads from the hands they show down.

The range model reads every opponent the same way: it learned what betting means for
the players it trained against. Some opponents bet with anything (a maniac) or call
with anything (a station), so for them a confident read is wrong. This keeps, for
each opponent, a posterior over how far to trust the model:

    hypotheses  p_k(h) proportional to p_model(h) ** t_k,  t = 1 (as predicted),
                0.5 (flattened halfway), 0 (uniform over unblocked combos)

Every read made of an opponent during a hand is stored. When the opponent's cards
are shown, each hypothesis is scored by the log-probability it gave the actual combo,
averaged over that hand's reads, and added to the opponent's running total. The read
used for decisions is the posterior-weighted mixture of the three.

Only hands that reach showdown are scored, so the evidence over-represents hands
strong enough to show down or bluffs that were called. That bias affects how fast the
weights move, not which way: a model that keeps putting little mass on revealed hands
loses weight either way.
"""

import math

import numpy as np

TEMPERATURES = (1.0, 0.5, 0.0)
PRIOR = (0.6, 0.25, 0.15)


def tempered(p, t):
    live = p > 0
    if t == 0.0:
        q = live.astype(float)
    else:
        q = np.zeros_like(p)
        q[live] = np.exp(t * np.log(p[live]))
    return q / q.sum()


class ReadCalibrator:
    def __init__(self):
        self.loglik = {}   # opponent seat -> running log-likelihood per hypothesis
        self.shown = {}    # opponent seat -> number of scored showdowns
        self.pending = {}  # opponent seat -> raw reads made this hand

    def new_hand(self):
        self.pending = {}

    def weights(self, seat):
        ll = self.loglik.get(seat)
        logw = np.log(PRIOR) + (ll if ll is not None else 0.0)
        w = np.exp(logw - logw.max())
        return w / w.sum()

    def adjust(self, seat, raw):
        """Record a raw read of `seat` and return the calibrated one."""
        self.pending.setdefault(seat, []).append(raw)
        w = self.weights(seat)
        if w[0] > 0.999:
            return raw
        return sum(wk * tempered(raw, t) for wk, t in zip(w, TEMPERATURES))

    def showdown(self, seat, combo):
        """Score this hand's reads of `seat` against the combo they showed."""
        reads = self.pending.pop(seat, [])
        if not reads:
            return
        scores = np.zeros(len(TEMPERATURES))
        for raw in reads:
            for k, t in enumerate(TEMPERATURES):
                scores[k] += math.log(max(tempered(raw, t)[combo], 1e-12))
        self.loglik[seat] = self.loglik.get(seat, np.zeros(len(TEMPERATURES))) + scores / len(reads)
        self.shown[seat] = self.shown.get(seat, 0) + 1
