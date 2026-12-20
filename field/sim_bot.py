# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Simulation-search bot: Monte Carlo rollouts over a belief about each opponent's hand.

At each decision the bot scores fold, check/call and several raise sizes by playing the
rest of the hand many times in a vectorized NumPy simulation, then picks the best.

Belief. Every opponent starts uniform over the 1,326 hole-card combos. Each action they
take multiplies a combo's weight by the probability that a player holding that combo
would take that action under the opponent model (below), so ranges narrow as the hand
goes on.

Opponent model. A player's strength is the weighted percentile of their combo inside
their own current range (so a range that already narrowed is judged against itself).
Facing a decision, the bottom F of the range folds, the top R raises and the middle
calls, with soft edges. F and R are the opponent's observed fold, call and raise
frequencies in that kind of spot (preflop unraised, preflop raised, postflop unopened,
postflop facing a bet), shrunk toward priors, and the fold share grows with the price
of the bet. The same model drives the belief update and the rollouts, so the stats the
bot records across the match change both.

Rollouts. Runout boards are sampled; the opponents' hole cards are drawn from the belief
(avoiding the board and each other); every street is played with the model above for the
opponents and a relative-strength rule for the bot's own later actions; showdowns use the
exact evaluator with side pots. All candidate actions share the same sampled cards and
random numbers.
"""

import os

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.obs import STREETS, observe

# Equity against one random hand for each of the 169 starting-hand classes (Monte Carlo).
PRE_EQ = [0.504, 0.533, 0.571, 0.601, 0.635, 0.664, 0.691, 0.722, 0.75, 0.769, 0.8, 0.821, 0.847, 0.364, 0.371, 0.382, 0.386, 0.394, 0.42, 0.375, 0.392, 0.409, 0.433, 0.381, 0.4, 0.422, 0.438, 0.452, 0.403, 0.409, 0.424, 0.444, 0.459, 0.48, 0.419, 0.428, 0.44, 0.456, 0.478, 0.482, 0.502, 0.448, 0.453, 0.466, 0.475, 0.489, 0.502, 0.521, 0.539, 0.478, 0.485, 0.49, 0.499, 0.509, 0.528, 0.541, 0.558, 0.572, 0.497, 0.513, 0.52, 0.525, 0.536, 0.541, 0.564, 0.578, 0.596, 0.597, 0.534, 0.544, 0.548, 0.558, 0.567, 0.577, 0.582, 0.603, 0.623, 0.625, 0.635, 0.568, 0.579, 0.591, 0.6, 0.602, 0.615, 0.619, 0.628, 0.645, 0.657, 0.661, 0.667, 0.322, 0.334, 0.349, 0.342, 0.366, 0.381, 0.341, 0.357, 0.383, 0.405, 0.343, 0.367, 0.384, 0.404, 0.428, 0.367, 0.37, 0.397, 0.409, 0.436, 0.451, 0.388, 0.4, 0.409, 0.421, 0.446, 0.461, 0.476, 0.422, 0.43, 0.429, 0.44, 0.46, 0.477, 0.497, 0.513, 0.449, 0.456, 0.466, 0.466, 0.482, 0.494, 0.516, 0.531, 0.547, 0.469, 0.478, 0.487, 0.499, 0.51, 0.515, 0.538, 0.55, 0.573, 0.584, 0.503, 0.512, 0.521, 0.536, 0.548, 0.554, 0.562, 0.582, 0.598, 0.609, 0.612, 0.547, 0.561, 0.565, 0.571, 0.577, 0.589, 0.601, 0.61, 0.628, 0.633, 0.644, 0.652]

COMBO_CLASS = C.COMBO_CLASS
PRE_SCORE = np.array(PRE_EQ, dtype=np.float64)[COMBO_CLASS]
CARD_IN_COMBO = C.CARD_IN_COMBO
COMBOS = C.COMBOS.astype(np.int64)
K = C.N_COMBOS

# Tunables.
WIDTH = 0.12          # softness of the strength thresholds
NOISE = 0.2           # share of the opponent model that is just its base rates
PRIOR_N = 8.0         # pseudo-observations behind each prior
BUCKET_N = 4.0        # pseudo-observations behind a size bucket's prior
N_SIMS = 320
N_BOARDS = 32
POT_FRACTIONS = (0.5, 0.75, 1.25)
MAX_RAISES = 4
HERO_MODE = "abs"       # how the bot plays its own later streets in rollouts: "rel" (strength vs the opponent's range) or "abs" (the generic model)
LCB_LOSING = 3.0   # risk aversion while the match is going against the bot
LCB_WINNING = 0.8  # and while it is ahead (exploit more)
HAND_SD_BB = 8.0   # rough per-hand standard deviation in big blinds, to judge how the match is going
# Actions are chosen by mean EV minus a multiple of its standard error (curbs the winner's curse).
KEYS = ("pu", "pb", "pr", "qu", "qf")     # preflop unraised, BB option, preflop raised, postflop unopened, facing a bet
PRIORS = {
    True: {"pu": (0.30, 0.10, 0.60), "pb": (0.0, 0.82, 0.18), "pr": (0.45, 0.40, 0.15),
           "qu": (0.0, 0.55, 0.45), "qf": (0.38, 0.50, 0.12)},
    False: {"pu": (0.72, 0.08, 0.20), "pb": (0.0, 0.90, 0.10), "pr": (0.60, 0.28, 0.12),
            "qu": (0.0, 0.58, 0.42), "qf": (0.40, 0.48, 0.12)},
}
E_REF = {"pr": 0.30, "qf": 0.28}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Ranking:
    """Tie-aware weighted percentiles within each row of a score matrix (R, K).

    Entry j of a row gets (weight strictly below + half the weight tied with it) / total, so
    combos the model cannot tell apart share one percentile. The sort is done once; any
    number of weight vectors can then be applied."""

    def __init__(self, score):
        R, n = score.shape
        self.R, self.n = R, n
        order = np.argsort(score, axis=1, kind="stable")
        ss = np.take_along_axis(score, order, 1)
        idx = np.arange(n)
        new = np.ones((R, n), dtype=bool)
        new[:, 1:] = ss[:, 1:] != ss[:, :-1]
        last = np.ones((R, n), dtype=bool)
        last[:, :-1] = new[:, 1:]
        self.order = order.astype(np.int32)
        self.start = np.maximum.accumulate(np.where(new, idx, 0), axis=1).astype(np.int32)
        self.end = np.minimum.accumulate(np.where(last, idx, n - 1)[:, ::-1], axis=1)[:, ::-1].astype(np.int32)
        self.inv = np.empty((R, n), dtype=np.int32)
        np.put_along_axis(self.inv, order, np.broadcast_to(idx, (R, n)).astype(np.int32), 1)

    def subset(self, rows):
        sub = object.__new__(Ranking)
        sub.R, sub.n = len(rows), self.n
        sub.order, sub.start, sub.end, sub.inv = (a[rows] for a in (self.order, self.start, self.end, self.inv))
        return sub

    def _cum(self, weight):
        ws = np.take_along_axis(np.broadcast_to(weight, (self.R, self.n)), self.order, 1)
        cum = np.cumsum(ws, axis=1)
        return ws, cum

    def full(self, weight):
        ws, cum = self._cum(weight)
        lo = np.take_along_axis(cum - ws, self.start, 1)
        hi = np.take_along_axis(cum, self.end, 1)
        out = np.empty((self.R, self.n))
        np.put_along_axis(out, self.order, (lo + hi) / 2.0 / np.maximum(cum[:, -1:], 1e-12), 1)
        return out

    def at(self, weight, rows, combos):
        """Percentiles of `combos[i]` in row `rows[i]`."""
        ws, cum = self._cum(weight)
        pos = self.inv[rows, combos]
        lo = cum[rows, self.start[rows, pos]] - ws[rows, self.start[rows, pos]]
        hi = cum[rows, self.end[rows, pos]]
        return (lo + hi) / 2.0 / np.maximum(cum[rows, -1], 1e-12)


def wcdf(score, weight):
    return Ranking(score).full(weight)


def act_probs(q, base):
    """(fold, call, raise) probabilities for strength percentile q (array); base: (..., 3) rates."""
    pf0, pc0, pr0 = base[..., 0], base[..., 1], base[..., 2]
    pf = np.where(pf0 > 1e-6, _sig((pf0 - q) / WIDTH), 0.0)
    pr = _sig((q - (1.0 - pr0)) / WIDTH)
    pc = np.maximum(1.0 - pf - pr, 0.0)
    tot = np.maximum(pf + pc + pr, 1e-9)
    pf, pc, pr = pf / tot, pc / tot, pr / tot
    s = pf0 + pc0 + pr0
    mix = 1.0 - NOISE
    return mix * pf + NOISE * pf0 / s, mix * pc + NOISE * pc0 / s, mix * pr + NOISE * pr0 / s


_POOL = {}


def board_pool(size=192):
    """Random full boards with the per-street hand values and rankings, built once.

    Preflop decisions reuse them: every runout there is just a random board, so only the
    cards of the bot's hand have to be avoided."""
    if not _POOL:
        rng = np.random.default_rng(20240607)
        boards = np.argsort(rng.random((size, 52)), axis=1)[:, :5].astype(np.int64)
        _POOL["boards"] = boards
        _POOL["has"] = np.zeros((size, 52), dtype=bool)
        np.put_along_axis(_POOL["has"], boards, True, 1)
        for st, L in ((1, 3), (2, 4), (3, 5)):
            vals, _ = SimBot._values(boards, L)
            _POOL[st] = (vals.astype(np.float32), Ranking(vals.astype(np.float32)))
    return _POOL


E_EDGES = (0.28, 0.40, 0.55)       # price-of-the-bet buckets for situations that face a bet
E_MID = (0.20, 0.34, 0.47, 0.75)
NB = 4


def bucket(key, e):
    if key in (2, 4):
        return int(e >= E_EDGES[0]) + int(e >= E_EDGES[1]) + int(e >= E_EDGES[2])
    return 0


class Tracker:
    """Per-seat counts of fold / call-or-check / raise by situation and bet-size bucket."""

    def __init__(self):
        self.counts = {}

    def add(self, seat, key, b, act):
        self.counts.setdefault((seat, key), np.zeros((NB, 3)))[b, act] += 1.0

    def rates(self, seat, hu):
        """(keys, buckets, 3) rates: the pooled rate for the situation (shrunk to the prior),
        then each size bucket shrunk toward that pooled rate scaled for the price of the bet."""
        out = np.zeros((len(KEYS), NB, 3))
        for i, key in enumerate(KEYS):
            prior = np.array(PRIORS[hu][key])
            c = self.counts.get((seat, i))
            tot = np.zeros(3) if c is None else c.sum(0)
            pooled = (prior * PRIOR_N + tot) / (PRIOR_N + tot.sum())
            for b in range(NB):
                if i in (2, 4):
                    ref = E_REF["pr" if i == 2 else "qf"]
                    f = min(pooled[0] * float(np.clip((E_MID[b] / ref) ** 0.5, 0.6, 1.5)), 0.9)
                    r = pooled[2]
                    base = np.array([f, max(1.0 - f - r, 0.02), r])
                    base /= base.sum()
                else:
                    base = pooled
                if c is None:
                    out[i, b] = base
                else:
                    out[i, b] = (base * BUCKET_N + c[b]) / (BUCKET_N + c[b].sum())
        return out


def replay(history, n, bb):
    """Opponent-visible decisions in a hand: dicts with seat, key, act, street, e, pot, facing."""
    bets = [0] * n
    cur = bb
    street = 0
    pot = 0
    raises = 0
    events = []
    for h in history:
        s = int(h.get("seat", -1))
        kind = h.get("action", "")
        amt = int(h.get("amount", 0))
        ph = STREETS.get(h.get("phase", "preflop"), 0)
        if ph != street:
            street = ph
            bets = [0] * n
            cur = 0
            raises = 0
        if not 0 <= s < n:
            continue
        if kind in ("post_small_blind", "post_big_blind"):
            bets[s] += amt
            pot += amt
            continue
        if kind == "post_ante":
            pot += amt
            continue
        if kind not in ("fold", "check", "call", "raise"):
            continue
        facing = max(0, cur - bets[s])
        if street == 0:
            key = 1 if facing == 0 else (2 if cur > bb else 0)
        else:
            key = 3 if facing == 0 else 4
        act = {"fold": 0, "check": 1, "call": 1, "raise": 2}[kind]
        e = facing / (pot + facing) if facing else 0.0
        events.append({"seat": s, "key": key, "act": act, "street": street, "facing": facing,
                       "pot": pot, "e": e, "bucket": bucket(key, e)})
        if kind == "call":
            bets[s] += amt
            pot += amt
        elif kind == "raise":
            pot += max(0, amt - bets[s])
            bets[s] = amt
            cur = max(cur, amt)
            raises += 1
    return events


class SimBot(Bot):
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        board_pool()
        self.bb = 0
        self.tracker = Tracker()
        self.hand_key = None
        self.cache = {}
        self.seat = 0
        self.n_seats = 2
        self.n_sims = N_SIMS
        self.trace = None
        self.net = 0.0
        self.nhands = 0
        self.hand_start = None
        self._raw_history = []

    # ------------------------------------------------------------------ hooks
    def on_match_start(self, match_info):
        self.bb = int((match_info.get("game_config") or {}).get("big_blind", 0))
        self.tracker = Tracker()
        self.net, self.nhands, self.hand_start = 0.0, 0, None

    def on_round_result(self, message):
        try:
            res = message.get("result") or {}
            if self.hand_start is not None and res.get("stacks"):
                self.net += (res["stacks"][self.seat] - self.hand_start) / max(self.bb, 1)
                self.nhands += 1
            self.hand_start = None
            hist = res.get("action_history") or []
            bb = self.bb or 1
            n = max([int(h.get("seat", 0)) for h in hist] + [self.n_seats - 1]) + 1
            for ev in replay(hist, n, bb):
                if ev["seat"] != self.seat:
                    self.tracker.add(ev["seat"], ev["key"], ev["bucket"], ev["act"])
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------- decision
    def decide(self, state):
        try:
            return self._decide(state)
        except Exception:  # noqa: BLE001 - never crash
            if os.environ.get("SIMBOT_DEBUG"):
                raise
            valid = state.valid_actions
            return Action.check() if "check" in valid else Action.fold()

    def _decide(self, state):
        o = observe(state, self.bb)
        self._raw_history = state.action_history or []
        self.seat = o.seat
        self.n_seats = o.n_seats
        key = (state.hand_number, tuple(o.hole))
        if key != self.hand_key:
            self.hand_key = key
            self.cache = {}
            self.hand_start = o.start_stacks[o.seat]
        valid = o.valid
        opps = [s for s in o.active if s != o.seat]
        if not opps:
            return Action.check() if "check" in valid else Action.fold()
        to_call = o.to_call
        if "raise" not in valid and not to_call:
            return Action.check()
        weights = self._beliefs(o, opps)
        cands = self._candidates(o)
        if len(cands) == 1:
            return self._to_action(o, cands[0])
        ev = self._simulate(o, opps, weights, cands)
        if self.trace is not None:
            self.trace.append((state, cands, [e[0] for e in ev]))
        pick = self._choose(o, ev)
        return self._to_action(o, cands[pick])

    # ------------------------------------------------------------- candidates
    def _candidates(self, o):
        valid = o.valid
        to_call = o.to_call
        cands = []
        if to_call > 0:
            if "fold" in valid:
                cands.append(("fold", 0))
            if "call" in valid:
                cands.append(("call", 0))
        elif "check" in valid:
            cands.append(("check", 0))
        if "raise" in valid:
            lo, hi = o.min_raise, o.max_raise
            base = o.pot + to_call
            seen = set()
            for f in POT_FRACTIONS:
                t = int(round(o.current_bet + f * base))
                t = max(lo, min(hi, t))
                if t >= 0.65 * hi:
                    t = hi
                seen.add(t)
            seen.add(hi)
            for t in sorted(seen):
                if t >= lo:
                    cands.append(("raise", t))
        if not cands:
            cands.append(("check", 0) if "check" in valid else ("fold", 0))
        return cands

    def _to_action(self, o, cand):
        kind, amount = cand
        valid = o.valid
        if kind == "raise" and "raise" in valid:
            return Action.raise_to(int(max(o.min_raise, min(o.max_raise, amount))))
        if kind == "call" and "call" in valid:
            return Action.call()
        if kind == "fold" and "fold" in valid:
            return Action.fold()
        if "check" in valid:
            return Action.check()
        return Action.call() if "call" in valid else Action.fold()

    def _choose(self, o, ev):
        mean = np.array([e[0] for e in ev])
        se = np.array([e[1] for e in ev])
        z = self.net / (HAND_SD_BB * np.sqrt(max(self.nhands, 1)))
        w = 1.0 / (1.0 + np.exp(-2.0 * z))
        lcb = LCB_LOSING + (LCB_WINNING - LCB_LOSING) * w
        return int(np.argmax(mean - lcb * se))

    # ---------------------------------------------------------------- beliefs
    def _strength(self, board, hole):
        """Per-combo strength score for a board of 0, 3, 4 or 5 cards (higher is better).

        Flop and turn scores average the percentile over sampled completions, so draws count."""
        L = len(board)
        if L == 0:
            return PRE_SCORE
        ck = ("s", tuple(board))
        if ck in self.cache:
            return self.cache[ck]
        if L == 5:
            sc = E.combo_values(board).astype(np.float64)
        else:
            dead = set(board) | set(hole)
            avail = np.array([c for c in range(52) if c not in dead])
            R = 14
            pick = np.argsort(self.rng.random((R, len(avail))), axis=1)[:, :5 - L]
            boards = np.concatenate([np.broadcast_to(np.array(board), (R, L)), avail[pick]], axis=1)
            vals, blk = self._values(boards)
            q = wcdf(vals.astype(np.float64), (~blk).astype(np.float64))
            ok = ~blk
            sc = (q * ok).sum(0) / np.maximum(ok.sum(0), 1)
            sc[blocked_known(board)] = -1.0
        self.cache[ck] = sc
        return sc

    @staticmethod
    def _values(boards, length=5):
        """Hand values (R, K) of every combo on each board's first `length` cards, plus blocked mask."""
        R = len(boards)
        hands = np.concatenate([np.broadcast_to(COMBOS, (R, K, 2)),
                                np.broadcast_to(boards[:, None, :length], (R, K, length))], axis=2)
        vals = E.evaluate(hands)
        blk = CARD_IN_COMBO[boards].any(axis=1)
        vals = np.where(blk, -1, vals)
        return vals, blk

    def _beliefs(self, o, opps):
        hu = len(o.live) == 2
        rates = {s: self.tracker.rates(s, hu) for s in opps}
        dead = C.blocked_mask(list(o.hole) + list(o.board))
        w = {s: (~dead).astype(np.float64) for s in opps}
        board_full = [int(c) for c in o.board]
        hole = [int(c) for c in o.hole]
        for ev in replay(self._raw_history, o.n_seats, o.bb):
            s = ev["seat"]
            if s not in w:
                continue
            st = ev["street"]
            n_board = (0, 3, 4, 5)[st]
            sc = self._strength(board_full[:n_board], hole)
            ws = w[s]
            q = wcdf(sc[None, :], ws[None, :])[0]
            pf, pc, pr = act_probs(q, rates[s][ev["key"], ev["bucket"]])
            lik = (pf, pc, pr)[ev["act"]]
            nw = ws * lik
            if nw.sum() > 1e-9:
                w[s] = nw / nw.sum() * len(nw)
        return w

    # --------------------------------------------------------------- simulate
    def _simulate(self, o, opps, weights, cands):
        rng = self.rng
        P = o.n_seats
        hero = o.seat
        bb = o.bb
        s0 = o.street
        known = np.array([int(c) for c in o.board], dtype=np.int64)
        k = len(known)
        hole = [int(c) for c in o.hole]
        hidx = int(C.COMBO_INDEX[hole[0], hole[1]])
        B = 1 if k == 5 else N_BOARDS
        M = max(1, self.n_sims // B)
        N = B * M
        sel = None
        if k == 5:
            boards = known[None, :]
        elif k == 0:
            pool = board_pool()
            ok = np.nonzero(~pool["has"][:, hole].any(axis=1))[0]
            sel = rng.choice(ok, size=B, replace=False)
            boards = pool["boards"][sel]
        else:
            dead = set(known.tolist()) | set(hole)
            avail = np.array([c for c in range(52) if c not in dead], dtype=np.int64)
            pick = np.argsort(rng.random((B, len(avail))), axis=1)[:, :5 - k]
            boards = np.concatenate([np.broadcast_to(known, (B, k)), avail[pick]], axis=1)
        blk_board = CARD_IN_COMBO[boards].any(axis=1)
        bidx = np.repeat(np.arange(B), M)
        future = [st for st in (1, 2, 3) if st > s0]
        sc = {}
        ranks = {}
        if sel is not None:
            for st in future:
                sc[st] = pool[st][0][sel]
                ranks[st] = pool[st][1].subset(sel)
        else:
            for st in future:
                vals, _ = self._values(boards, (0, 3, 4, 5)[st])
                sc[st] = vals.astype(np.float32)
                ranks[st] = Ranking(sc[st])
        sc_root = self._strength(list(known), hole)
        wmask = {j: weights[j][None, :] * (~blk_board) for j in opps}
        norm = {j: wmask[j] / np.maximum(wmask[j].sum(1, keepdims=True), 1e-12) for j in opps}
        wbar = sum(norm[j] for j in opps) / len(opps)
        wbar_root = sum(weights[j] / max(weights[j].sum(), 1e-12) for j in opps) / len(opps)
        Qroot = np.zeros((P, N))
        Qs = {st: np.zeros((P, N)) for st in future}
        rank_root = Ranking(sc_root[None, :])
        zero = np.zeros(N, dtype=np.int64)
        hidx_n = np.full(N, hidx, dtype=np.int64)
        if HERO_MODE == "abs":
            Qroot[hero] = rank_root.at((~C.blocked_mask(list(known))).astype(np.float64)[None, :], zero, hidx_n)
        else:
            Qroot[hero] = rank_root.at(wbar_root[None, :], zero, hidx_n)
        for st in future:
            Qs[st][hero] = ranks[st].at((~blk_board).astype(np.float64) if HERO_MODE == "abs" else wbar, bidx, hidx_n)
        cmb = np.zeros((P, N), dtype=np.int64)
        cmb[hero] = hidx
        taken = blk_board[bidx]
        for j in opps:
            W = weights[j][None, :] * (~taken)
            cum = np.cumsum(W, axis=1)
            tot = cum[:, -1]
            u = rng.random(N) * tot
            idx = np.minimum((cum <= u[:, None]).sum(1), K - 1)
            idx = np.where(tot <= 1e-12, np.argmax(~taken, axis=1), idx)
            cmb[j] = idx
            taken = taken | CARD_IN_COMBO[COMBOS[idx, 0]] | CARD_IN_COMBO[COMBOS[idx, 1]]
            Qroot[j] = rank_root.at(weights[j][None, :], zero, idx)
            for st in future:
                Qs[st][j] = ranks[st].at(wmask[j], bidx, idx)
        vals_r = sc[3] if 3 in future else sc_root[None, :]
        vb = bidx if vals_r.shape[0] > 1 else np.zeros(N, dtype=np.int64)
        V = np.stack([vals_r[vb, cmb[p]] if (p in opps or p == hero) else np.full(N, -1.0) for p in range(P)])
        hu = len(o.live) == 2
        tabs = {j: self.tracker.rates(j, hu) for j in opps}
        tabs[hero] = Tracker().rates(-1, hu)
        U = rng.random((4, P * 8, N))
        order_root = [s for s in [(hero + 1 + i) % P for i in range(P)] if s in o.active]
        order_post = [s for s in [(o.dealer + 1 + i) % P for i in range(P)] if s in o.active]
        evs = []
        for cand in cands:
            if cand[0] == "fold":
                evs.append((0.0, 0.0))
                continue
            r = _Rollout(o, N, tabs, hero, U, V, len(opps) == 1, B)
            r.root(cand)
            r.run_street(order_root, Qroot, s0)
            for st in future:
                r.new_street()
                r.run_street(order_post, Qs[st], st)
            evs.append(r.payoff())
        return evs


class _Rollout:
    """Vectorized play-out of the rest of one hand across N sampled worlds (arrays are (P, N))."""

    def __init__(self, o, N, tabs, hero, U, V, rb_opp, B):
        self.B = B
        self.rb_opp = rb_opp
        self.acc = np.zeros(N)
        self.wgt = np.ones(N)
        self.P = P = o.n_seats
        self.N = N
        self.bb = o.bb
        self.hero = hero
        self.tabs = tabs
        self.U = U
        self.V = V
        self.stack = np.repeat(np.array(o.stacks, dtype=np.float64)[:, None], N, 1)
        self.bet = np.repeat(np.array(o.bets, dtype=np.float64)[:, None], N, 1)
        self.contrib = np.repeat(np.array(o.contrib, dtype=np.float64)[:, None], N, 1)
        self.contrib0 = float(o.contrib[hero])
        self.in_hand = np.repeat(np.array([s in o.active for s in range(P)])[:, None], N, 1)
        self.acted = np.repeat(np.array([s in o.acted_street for s in range(P)])[:, None], N, 1)
        self.cur = np.full(N, float(o.current_bet))
        self.nraise = np.full(N, float(o.raises_street))
        self.li = np.full(N, float(max(o.bb, o.min_raise - o.current_bet)))
        self.pot = np.full(N, float(o.pot))
        self.street = o.street

    def new_street(self):
        self.bet[:] = 0.0
        self.cur[:] = 0.0
        self.nraise[:] = 0.0
        self.li[:] = self.bb
        self.acted[:] = False
        self.street += 1

    def apply(self, p, fold, call, rz, tgt):
        facing = np.maximum(self.cur - self.bet[p], 0.0)
        add = np.where(rz, tgt - self.bet[p], np.where(call, np.minimum(facing, self.stack[p]), 0.0))
        self.stack[p] -= add
        self.bet[p] += add
        self.contrib[p] += add
        self.pot += add
        inc = tgt - self.cur
        self.li = np.where(rz & (inc >= self.li), inc, self.li)
        self.cur = np.where(rz, tgt, self.cur)
        self.nraise = self.nraise + rz
        self.acted &= ~rz[None, :]
        self.acted[p] |= fold | call | rz
        self.in_hand[p] &= ~fold

    def root(self, cand):
        kind, amt = cand
        p = self.hero
        T = np.ones(self.N, dtype=bool)
        F = np.zeros(self.N, dtype=bool)
        if kind == "fold":
            self.apply(p, T, F, F, self.cur)
        elif kind == "raise":
            tgt = np.full(self.N, float(min(amt, (self.bet[p] + self.stack[p])[0])))
            self.apply(p, F, F, T, tgt)
        elif kind == "call":
            self.apply(p, F, T, F, self.cur)
        else:
            self.acted[p] = True

    def hero_probs(self, q, facing, e):
        pr = np.where(facing > 0, _sig((q - 0.88) / 0.05) * 0.5, _sig((q - 0.65) / 0.06) * 0.7 + 0.06 * (q < 0.3))
        pf = np.where(facing > 0, _sig((e + 0.05 - q) / 0.05), 0.0)
        pf = np.minimum(pf, 1.0 - pr)
        return pf, 1.0 - pf - pr, pr

    def step(self, p, q, u):
        stack, bet = self.stack, self.bet
        nb = self.in_hand & (stack > 0)
        facing = np.maximum(self.cur - bet[p], 0.0)
        others = nb.sum(0) - nb[p]
        need = self.in_hand[p] & (stack[p] > 0) & ((facing > 0) | (~self.acted[p] & (others > 0)))
        need &= self.in_hand.sum(0) > 1
        if not need.any():
            return False
        pot = self.pot
        e = np.where(facing > 0, facing / (pot + facing), 0.0)
        if p == self.hero and HERO_MODE == "rel":
            pf, pc, pr = self.hero_probs(q, facing, e)
        else:
            if self.street == 0:
                kidx = np.where(facing == 0, 1, np.where(self.cur > self.bb, 2, 0))
            else:
                kidx = np.where(facing == 0, 3, 4)
            bk = (e >= E_EDGES[0]).astype(np.int64) + (e >= E_EDGES[1]) + (e >= E_EDGES[2])
            bk = np.where((kidx == 2) | (kidx == 4), bk, 0)
            pf, pc, pr = act_probs(q, self.tabs[p][kidx, bk])
        if p == self.hero or self.rb_opp:
            # Fold branches have known payoffs, so take their expectation instead of sampling them.
            pfm = np.where(need, pf, 0.0)
            mine = self.contrib[self.hero] - self.contrib0
            val = -mine if p == self.hero else pot - mine
            self.acc += self.wgt * pfm * val
            self.wgt = self.wgt * (1.0 - pfm)
            act = np.where(u > 1.0 - pr / np.maximum(pc + pr, 1e-9), 2, 1)
        else:
            act = np.where(u < pf, 0, np.where(u > 1.0 - pr, 2, 1))
        can_raise = (self.nraise < MAX_RAISES) & (stack[p] > facing)
        act = np.where((act == 2) & ~can_raise, 1, act)
        allin = bet[p] + stack[p]
        cur = self.cur
        if self.street == 0:
            tgt = np.where(cur <= self.bb, 2.5 * self.bb, 3.0 * cur)
        else:
            tgt = np.where(facing == 0, 0.66 * pot, cur + 0.8 * (pot + facing))
        tgt = np.maximum(tgt, cur + self.li)
        tgt = np.where(tgt >= 0.65 * allin, allin, tgt)
        tgt = np.minimum(tgt, allin)
        self.apply(p, need & (act == 0), need & (act == 1), need & (act == 2), tgt)
        return True

    def run_street(self, order, Q, st):
        n = len(order)
        quiet = 0
        for t in range(self.P * 8):
            p = order[t % n]
            quiet = 0 if self.step(p, Q[p], self.U[st, t]) else quiet + 1
            if quiet >= n:
                break

    def payoff(self):
        contrib, in_hand, V = self.contrib, self.in_hand, self.V
        levels = np.sort(contrib, axis=0)
        prev = np.zeros(self.N)
        win = np.zeros(self.N)
        for j in range(self.P):
            lv = levels[j]
            amount = (np.minimum(contrib, lv) - np.minimum(contrib, prev)).sum(0)
            elig = in_hand & (contrib >= lv)
            elig = np.where(elig.any(0), elig, in_hand)
            v = np.where(elig, V, -2.0)
            winners = elig & (V == v.max(0))
            win += np.where(winners[self.hero], amount / np.maximum(winners.sum(0), 1), 0.0)
            prev = lv
        x = self.acc + self.wgt * (win - (contrib[self.hero] - self.contrib0))
        g = x.reshape(self.B, -1).mean(1)   # sims on one runout share its cards, so the board is the unit
        return float(x.mean()), float(g.std() / np.sqrt(self.B))


def blocked_known(board):
    return C.blocked_mask(list(board))


def make(seed=0):
    return SimBot(seed=seed)
