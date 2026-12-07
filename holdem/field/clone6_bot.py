"""Bots copied from recorded Chipzen 6-max play (trained by `training/chipzen_clone6.py`).

The heads-up copies (`field/clone_bot.py`) read one opponent. These read the whole table:
how many players are left, our position among them, who is still in the hand and acts after
us, the callers and raisers so far, and every seat's stack (ours, the largest and smallest
other, our rank and share of the table's chips). The hand-strength inputs are the heads-up
copies' ones, plus equity against as many random hands as there are opponents in the hand.
The network, its ten action classes and the raise-size sampling are the heads-up copies'
(`nlhe.copy_model.CloneModel` loads either), so only the inputs differ. Hands dealt to two
players use the same inputs with a table of two, so one network can also be fitted on
heads-up decisions.
"""

import math

import numpy as np

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.copy_model import (BLINDS, EQUITY_SAMPLES, KIND_COL, N_CLASSES, POPULATION, legal, masked_probs,
                             pair_kind, raise_fraction, straight_outs, strength_percentile)
from nlhe.features import board_texture, flush_draw
from nlhe.obs import effective_behind, observe

from field.clone_bot import SimCloneBot

N_NUM6 = 72
EQ_COL6 = 6     # equity against one random hand (filled in batches when building rows)
EQM_COL6 = 52   # equity against one random hand per opponent still in the hand
HIST6, HIST_F6 = 16, 13
MAX_SEATS = 6


def act_order(o, seat):
    """Index of `seat` in this street's acting order among the live seats (0 acts first)."""
    k = len(o.live)
    p = o.position.get(seat, 0)
    if o.street == 0:
        return p if k == 2 else (p - 3) % k
    return (p - 1) % k


def features6(o, start_bb, hand_number, equity, equity_multi, pre_eq, strength=None):
    """(numeric features, starting-hand class, betting history) for the player to act in `o`.

    `equity`: against one random hand on this board, `equity_multi` against one per opponent
    still in the hand (both ignored preflop, where `pre_eq` gives them by class: tables.npz
    preflop_equity, columns = opponents - 1); `strength`: `strength_percentile` of the holding
    when already known."""
    v = np.zeros(N_NUM6, dtype=np.float32)
    hole, board = list(o.hole), list(o.board)
    me = o.seat
    cls = C.hand_class(*hole)
    opps = [s for s in o.active if s != me]
    n_opp = max(1, len(opps))
    v[o.street] = 1
    v[4] = o.position.get(me, -1) == 0
    pe = float(pre_eq[cls, 0])
    v[5] = pe
    if board:
        pct, value = strength if strength is not None else strength_percentile(hole, board)
        v[EQ_COL6] = equity
        v[7] = pct
        v[8 + E.category(value)] = 1  # 9 categories: 8..16
        v[EQM_COL6] = equity_multi
    else:
        v[EQ_COL6] = v[7] = pe
        v[EQM_COL6] = float(pre_eq[cls, min(n_opp, pre_eq.shape[1]) - 1])
    v[17:22] = pair_kind(hole, board)
    r = sorted((c >> 2 for c in hole), reverse=True)
    v[22], v[23] = r[0] / 12, r[1] / 12
    v[24] = (hole[0] & 3) == (hole[1] & 3)
    v[25] = r[0] == r[1]
    v[26] = flush_draw(hole, board)
    outs = straight_outs(hole, board)
    v[27], v[28] = outs >= 2, outs == 1
    v[29:33] = board_texture(board)
    bb = max(1, o.bb)
    stack_me = o.stacks[me]
    eff = min(stack_me, effective_behind(o)) if opps else stack_me
    v[33] = math.log1p(o.pot / bb) / 5
    v[34] = math.log1p(o.to_call / bb) / 5
    v[35] = o.to_call / max(1, o.pot + o.to_call)
    v[36] = min(5.0, o.to_call / max(1, o.pot - o.to_call)) / 2
    v[37] = math.log1p(eff / bb) / 5
    v[38] = math.log1p(eff / max(1, o.pot)) / 3
    v[39] = math.log2(bb / max(1, start_bb or bb)) / 5
    v[40] = math.log1p(hand_number) / 5
    v[41] = o.raises_street / 4
    v[42] = o.raises_hand / 6
    pre_raiser = -1
    calls_street = limps = 0
    for p in o.history:
        if p[5] == 0 and p[2] == "raise":
            pre_raiser = p[0]
        if p[5] == o.street and p[2] == "call":
            calls_street += 1
        if p[5] == 0 and p[2] == "call" and pre_raiser < 0:
            limps += 1
    v[43] = pre_raiser == me
    v[44] = pre_raiser >= 0 and pre_raiser != me and pre_raiser in o.active
    v[45] = o.street_aggressor >= 0 and o.street_aggressor != me
    v[46] = me not in o.acted_street
    v[47] = o.to_call == 0
    v[48] = o.to_call >= stack_me
    if "raise" in o.valid:
        v[49] = 1
        v[50] = min(10.0, max(0.0, raise_fraction(o, o.min_raise))) / 5
        v[51] = math.log1p(max(0.0, raise_fraction(o, o.max_raise))) / 3
    # the table (EQM_COL6 = 52 above)
    k = len(o.live)
    v[53 + min(MAX_SEATS, max(2, k)) - 2] = 1          # 53..57: players left 2..6
    v[58] = len(o.active) / MAX_SEATS
    mine = act_order(o, me)
    v[59] = sum(1 for s in opps if o.stacks[s] > 0 and act_order(o, s) > mine) / (MAX_SEATS - 1)
    v[60] = o.position.get(me, 0) / max(1, k - 1)
    v[61] = k > 2 and o.position.get(me) == 1
    v[62] = o.position.get(me) == (1 if k == 2 else 2)
    v[63] = calls_street / (MAX_SEATS - 1)
    v[64] = limps / (MAX_SEATS - 1)
    start = o.start_stacks
    others = [start[s] for s in o.live if s != me] or [start[me]]
    v[65] = start[me] / max(1, sum(start[s] for s in o.live))
    v[66] = math.log1p(stack_me / bb) / 5
    v[67] = math.log1p(max(others) / bb) / 5
    v[68] = math.log1p(min(others) / bb) / 5
    v[69] = sum(1 for x in others if x > start[me]) / max(1, len(others))
    v[70] = sum(1 for s in opps if start[s] <= start[me]) / n_opp
    v[71] = len(o.folded) / (MAX_SEATS - 1)
    hist = np.zeros((HIST6, HIST_F6), dtype=np.float32)
    rows, paid = [], {}
    idx = {s: i for i, s in enumerate(o.live)}
    for s, _code, kind, _amount, added, street, pot_before, _t in o.history:
        paid[s] = paid.get(s, 0) + added
        if kind in BLINDS:
            continue
        row = np.zeros(HIST_F6, dtype=np.float32)
        row[0] = s == me
        row[1 + street] = 1
        row[5 + KIND_COL[kind]] = 1
        if kind == "raise":
            row[9] = math.log1p(added / max(1, pot_before))
            row[10] = 0 <= s < len(o.start_stacks) and paid[s] >= o.start_stacks[s]
        if s in idx and me in idx:
            row[11] = ((idx[s] - idx[me]) % k) / max(1, k - 1)
        row[12] = o.position.get(s, 0) / max(1, k - 1)
        rows.append(row)
    rows = rows[-HIST6:]
    if rows:
        hist[HIST6 - len(rows):] = rows
    return v, cls, hist


class CloneBot6(SimCloneBot):
    """Plays as the copied 6-max bot `key` (the population when the model has no vector for it).
    Like `SimCloneBot`, the Monte Carlo equity inputs come from a stream fixed by the seed, the
    cards and the number of opponents, so repeated calls on one state agree."""

    def __init__(self, model, key=None, seed=0):
        super().__init__(model, key, seed)
        self.pre_table = model.pre_table

    def _inputs6(self, o, n_opp):
        key = (tuple(o.hole), tuple(o.board), n_opp)
        hit = self._cache.get(key)
        if hit is None:
            if len(self._cache) > 64:
                self._cache.clear()
            if o.board:
                rng = np.random.default_rng([self._eq_seed, n_opp, *map(int, o.hole), *map(int, o.board)])
                eq = E.equity_vs_random(o.hole, o.board, 1, EQUITY_SAMPLES, rng)
                eqm = eq if n_opp == 1 else E.equity_vs_random(o.hole, o.board, n_opp, EQUITY_SAMPLES, rng)
                sp = strength_percentile(list(o.hole), list(o.board))
            else:
                eq = eqm = 0.0
                sp = None
            hit = self._cache[key] = (eq, eqm, sp)
        return hit

    def decide(self, state):
        o = observe(state, 0)
        n_opp = max(1, sum(1 for s in o.active if s != o.seat))
        eq, eqm, sp = self._inputs6(o, n_opp)
        num, cls, hist = features6(o, self.start_bb or o.bb, self.hand_number, eq, eqm, self.pre_table, strength=sp)
        logits = self.model.logits(num[None], [cls], hist[None], [self.bot])[0]
        p = masked_probs(logits, legal(o))
        return self.action(o, int(self.rng.choice(N_CLASSES, p=p)))


def load_model(path, tables):
    """A 6-max copy network: `nlhe.copy_model.CloneModel` with the preflop equity table for
    every opponent count."""
    from nlhe.copy_model import CloneModel
    model = CloneModel(path, tables)
    model.pre_table = np.load(tables)["preflop_equity"]
    return model


__all__ = ["CloneBot6", "EQM_COL6", "EQ_COL6", "HIST6", "HIST_F6", "N_NUM6", "POPULATION", "act_order",
           "features6", "load_model"]
