# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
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

Two inputs read the opponents rather than the cards alone:

- each opponent's tendencies so far in the match, from `nlhe.opponents.Tracker` fed every
  completed hand's public action history, as the bot's own tracker is: the mean over the
  opponents still in the hand and the row of the main opponent (the one who bet or raised last,
  else the preflop raiser, else the largest stack);
- equity against a likely range for each opponent still in the hand (`opponent_weights`,
  `range_equity`): a share of the starting hands ranked by preflop equity, set by what the
  opponent did before the flop and its tracked rates (an opener's preflop raise rate, a
  re-raiser's raise rate times its re-raise rate, a caller's or a player yet to act its VPIP,
  any two cards for a big blind that checked), then narrowed by each bet or call it made
  after the flop toward the holdings that rank high on the board.

Training rows (`training/chipzen_clone6.py`) and the playing copy compute both the same way.
Copy files fitted before these inputs read the first 72 numeric features only.
"""

import math

import numpy as np

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.copy_model import (BLINDS, EQUITY_SAMPLES, KIND_COL, N_CLASSES, POPULATION, legal, masked_probs,
                             pair_kind, raise_fraction, straight_outs, strength_percentile)
from nlhe.features import board_texture, flush_draw
from nlhe.obs import effective_behind, observe
from nlhe.opponents import N_FEATURES as N_RATES
from nlhe.opponents import Tracker

from field.clone_bot import SimCloneBot

N_NUM6 = 85
N_NUM6_V1 = 72  # inputs of copy files fitted before the tracker and range inputs
EQ_COL6 = 6     # equity against one random hand (filled in batches when building rows)
EQM_COL6 = 52   # equity against one random hand per opponent still in the hand
RATES_COL6 = 72  # mean tracked rates of the opponents in the hand, then the main opponent's
REQ_COL6 = 84   # equity against the opponents' likely ranges
HIST6, HIST_F6 = 16, 13
MAX_SEATS = 6
RANGE_SAMPLES = 128
RANGE_EDGE = 0.03   # softness of the preflop range's cut, in shares of hands
BET_FLOOR, BET_EDGE = 0.15, 0.08    # a postflop bet or raise: weight of holdings far below the cut, softness
CALL_FLOOR, CALL_CUT, CALL_EDGE = 0.3, 0.3, 0.1  # a postflop call


def act_order(o, seat):
    """Index of `seat` in this street's acting order among the live seats (0 acts first)."""
    k = len(o.live)
    p = o.position.get(seat, 0)
    if o.street == 0:
        return p if k == 2 else (p - 3) % k
    return (p - 1) % k


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def preflop_rank(pre_eq_col):
    """Per combo: the share of the 1,326 combos ranked above it by preflop equity against one
    random hand (ties half), so the top x of hands is `preflop_rank < x`."""
    e = np.asarray(pre_eq_col, dtype=np.float64)[C.COMBO_CLASS]
    srt = np.sort(e)
    above = len(e) - np.searchsorted(srt, e, side="right")
    ties = np.searchsorted(srt, e, side="right") - np.searchsorted(srt, e, side="left")
    return (above + 0.5 * (ties - 1)) / len(e)


def board_rank(board):
    """Per combo: the share of the live combos it beats on `board` as the cards stand (ties
    half; the `strength_percentile` scale); combos that use a board card get 0."""
    values = E.combo_values(board)
    live = values >= 0
    srt = np.sort(values[live])
    lo = np.searchsorted(srt, values, side="left")
    hi = np.searchsorted(srt, values, side="right")
    pct = (lo + 0.5 * (hi - lo - 1)) / max(1, len(srt) - 1)
    return np.where(live, pct, 0.0)


def main_opponent(o, opps):
    """The opponent who bet or raised last on this street, else the preflop raiser, else the
    largest stack still in the hand."""
    if not opps:
        return None
    if o.street_aggressor in opps:
        return o.street_aggressor
    pre_raiser = -1
    for p in o.history:
        if p[5] == 0 and p[2] == "raise":
            pre_raiser = p[0]
    if pre_raiser in opps:
        return pre_raiser
    return max(opps, key=lambda s: (o.start_stacks[s], -s))


def opponent_weights(o, seat, rates, pre_rank, brank=None):
    """Weights over the 1,326 combos for `seat`'s likely holding in `o`, from its actions so far
    in the hand and its tracked `rates` (`Tracker.rates`: VPIP, PFR, re-raise, aggression, fold
    to a bet, confidence). `brank`: `board_rank` of the current board (after the flop)."""
    vpip, pfr, reraise, aggr = (float(x) for x in rates[:4])
    raises, k, called, checked = 0, 0, False, False
    post = []
    for s, _code, kind, _amount, _added, street, _pot, _t in o.history:
        if kind in BLINDS:
            continue
        if street == 0:
            if kind == "raise":
                raises += 1
                if s == seat:
                    k = raises
            elif s == seat:
                called |= kind == "call"
                checked |= kind == "check"
        elif s == seat and kind in ("raise", "call"):
            post.append(kind)
    if k:
        share = pfr * reraise ** (k - 1)
    elif called:
        share = vpip
    elif checked:
        share = 1.0
    else:
        share = vpip
    share = min(1.0, max(0.02, share))
    w = _sigmoid((share - pre_rank) / RANGE_EDGE)
    if brank is not None:
        for kind in post:
            if kind == "raise":
                w = w * (BET_FLOOR + (1 - BET_FLOOR) * _sigmoid((brank - (1 - aggr)) / BET_EDGE))
            else:
                w = w * (CALL_FLOOR + (1 - CALL_FLOOR) * _sigmoid((brank - CALL_CUT) / CALL_EDGE))
    return w


def range_equity(hole, board, weights, samples, rng):
    """Monte Carlo share of the pot `hole` wins against one holding per opponent drawn from its
    `weights` (over the 1,326 combos), on runouts of `board`. Ties split. Deals in which two
    opponents' holdings share a card are dropped."""
    hole = [int(c) for c in hole]
    board = [int(c) for c in board]
    dead = hole + board
    blocked = C.blocked_mask(dead)
    draws = []
    for w in weights:
        p = np.where(blocked, 0.0, np.asarray(w, dtype=np.float64))
        if p.sum() <= 0:
            p = (~blocked).astype(np.float64)
        cdf = np.cumsum(p)
        idx = np.minimum(np.searchsorted(cdf, rng.random(samples) * cdf[-1], side="right"), len(cdf) - 1)
        draws.append(C.COMBOS[idx].astype(np.int64))
    opp = np.concatenate(draws, axis=1)
    if len(weights) > 1:
        srt = np.sort(opp, axis=1)
        opp = opp[(np.diff(srt, axis=1) != 0).all(axis=1)]
    n = len(opp)
    if n == 0:
        return E.equity_vs_random(hole, board, len(weights), samples, rng)
    missing = 5 - len(board)
    dead_arr = np.asarray(dead, dtype=np.int64)
    run = rng.integers(0, 52, size=(n, missing))
    for _ in range(64):
        bad = np.isin(run, dead_arr) | (run[:, :, None] == opp[:, None, :]).any(axis=2)
        for j in range(1, missing):
            bad[:, j] |= (run[:, :j] == run[:, j:j + 1]).any(axis=1)
        if not bad.any():
            break
        run[bad] = rng.integers(0, 52, size=int(bad.sum()))
    full = np.concatenate([np.broadcast_to(np.asarray(board, dtype=np.int64), (n, len(board))), run], axis=1)
    mine = E.evaluate(np.concatenate([np.broadcast_to(np.asarray(hole, dtype=np.int64), (n, 2)), full], axis=1))
    best = np.full(n, -1, dtype=np.int64)
    n_best = np.zeros(n, dtype=np.int64)
    for j in range(len(weights)):
        theirs = E.evaluate(np.concatenate([opp[:, 2 * j:2 * j + 2], full], axis=1))
        better = theirs > best
        n_best = np.where(better, 1, np.where(theirs == best, n_best + 1, n_best))
        best = np.maximum(best, theirs)
    share = np.where(mine > best, 1.0, np.where(mine == best, 1.0 / (n_best + 1), 0.0))
    return float(share.mean())


def opponent_inputs(o, tracker, pre_rank, rng, samples=RANGE_SAMPLES):
    """(mean tracked rates of the opponents in the hand, the main opponent's rates, equity
    against their likely ranges) for the player to act in `o`."""
    me = o.seat
    opps = [s for s in o.active if s != me]
    rates = {s: tracker.rates(s) for s in opps}
    mean = np.mean([rates[s] for s in opps], axis=0) if opps else tracker.rates(-1)
    main = main_opponent(o, opps)
    main_rates = rates[main] if main is not None else tracker.rates(-1)
    if not opps:
        return mean, main_rates, 1.0
    brank = board_rank(list(o.board)) if o.board else None
    weights = [opponent_weights(o, s, rates[s], pre_rank, brank) for s in opps]
    return mean, main_rates, range_equity(list(o.hole), list(o.board), weights, samples, rng)


def features6(o, start_bb, hand_number, equity, equity_multi, pre_eq, strength=None, opponents=None):
    """(numeric features, starting-hand class, betting history) for the player to act in `o`.

    `equity`: against one random hand on this board, `equity_multi` against one per opponent
    still in the hand (both ignored preflop, where `pre_eq` gives them by class: tables.npz
    preflop_equity, columns = opponents - 1); `strength`: `strength_percentile` of the holding
    when already known; `opponents`: `opponent_inputs` (no-history rates and the multi-way
    equity when not given)."""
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
    if opponents is None:
        prior = Tracker().rates(-1)
        opponents = (prior, prior, v[EQM_COL6])
    v[RATES_COL6:RATES_COL6 + N_RATES] = opponents[0]
    v[RATES_COL6 + N_RATES:RATES_COL6 + 2 * N_RATES] = opponents[1]
    v[REQ_COL6] = opponents[2]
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
        self.pre_rank = model.pre_rank
        self.n_num = int(model.p["num_mean"].shape[0])
        self.tracker = Tracker()

    def on_match_start(self, match_info):
        super().on_match_start(match_info)
        self.tracker = Tracker()

    def on_round_result(self, message):
        self.tracker.update((message.get("result") or {}).get("action_history") or [])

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

    def inputs(self, o):
        """(numeric features cut to the model's width, starting-hand class, betting history)
        for the decision `o`."""
        n_opp = max(1, sum(1 for s in o.active if s != o.seat))
        eq, eqm, sp = self._inputs6(o, n_opp)
        opponents = None
        if self.n_num > N_NUM6_V1:
            rng = np.random.default_rng([self._eq_seed, 17, len(o.history), *map(int, o.hole), *map(int, o.board)])
            opponents = opponent_inputs(o, self.tracker, self.pre_rank, rng)
        num, cls, hist = features6(o, self.start_bb or o.bb, self.hand_number, eq, eqm, self.pre_table, strength=sp,
                                   opponents=opponents)
        return num[:self.n_num], cls, hist

    def decide(self, state):
        o = observe(state, 0)
        num, cls, hist = self.inputs(o)
        logits = self.model.logits(num[None], [cls], hist[None], [self.bot])[0]
        p = masked_probs(logits, legal(o))
        return self.action(o, int(self.rng.choice(N_CLASSES, p=p)))


def load_model(path, tables):
    """A 6-max copy network: `nlhe.copy_model.CloneModel` with the preflop equity table for
    every opponent count."""
    from nlhe.copy_model import CloneModel
    model = CloneModel(path, tables)
    model.pre_table = np.load(tables)["preflop_equity"]
    model.pre_rank = preflop_rank(model.pre_table[:, 0])
    return model


__all__ = ["CloneBot6", "EQM_COL6", "EQ_COL6", "HIST6", "HIST_F6", "N_NUM6", "N_NUM6_V1", "POPULATION", "RATES_COL6",
           "REQ_COL6", "act_order", "board_rank", "features6", "load_model", "main_opponent", "opponent_inputs",
           "opponent_weights", "preflop_rank", "range_equity"]
