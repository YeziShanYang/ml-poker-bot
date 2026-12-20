# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""MCCFR blueprint trainer for heads-up no-limit hold'em at a fixed stack depth.

The abstract game
  cards    preflop: the 169 hand classes. Flop and turn: k-means buckets of
           (E[HS], spread of HS) over the next card, where HS is the hand's
           percentile among all hole-card combos on the board. River: 40 buckets
           of HS percentile, finer near the top.
  actions  fold, check/call, a few pot-fraction raises per street and all-in, with
           a cap on raises per street (see FRACS). Postflop the information set
           is (street pot bin, action path within the street, bucket): the pot at
           the start of a street is rounded to a geometric grid, so equal pots
           reached by different paths share a subtree (imperfect recall of the
           earlier action path).
the algorithm
  Chance-sampling CFR over batches of deals, vectorized with NumPy: each iteration
  samples a batch of full deals (both hands and the whole board), walks the
  whole action tree once bottom-up for values and once top-down for reach, and
  adds per-bucket regrets. Discounted CFR weighting (alpha 1.5, beta 0, gamma 2).
  Worker processes each handle a batch per iteration; their regret deltas are
  summed.
stack depth
  Both players start with --stack big blinds (default 100). The pot grid runs up to
  twice the stack, so a tree at another depth has its own street roots. The 100 bb
  blueprint is written to cfr_data/blueprint.npz, any other depth to
  cfr_data/blueprint_s<bb>.npz (blueprint_s020.npz at 20 bb), with a checkpoint and a
  card pool of its own under the scratch directory unless --ckpt and --pool name them.
  The pool depends only on the cards and the bucket count, so depths can share one
  that is already built.

    python field/cfr_train.py --hours 1.5 --workers 2
    python field/cfr_train.py --resume   # continue from the checkpoint
    python field/cfr_train.py --stack 20 --hours 0.5 --workers 4
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOLDEM = HERE.parent
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402

DATA = HERE / "cfr_data"
SCRATCH = Path("/private/tmp/claude-501/cfr_bot")
STACK = 100.0
AMAX = 6
N_COMBOS = C.N_COMBOS
K_FLOP, K_TURN, K_RIVER = 80, 80, 80
NB = (169, K_FLOP, K_TURN, K_RIVER)


def configure(k):
    """Set the number of buckets per postflop street (module-wide)."""
    global K_FLOP, K_TURN, K_RIVER, NB, RIVER_EDGES
    K_FLOP = K_TURN = K_RIVER = int(k)
    NB = (169, K_FLOP, K_TURN, K_RIVER)
    RIVER_EDGES = 1.0 - (1.0 - np.arange(1, K_RIVER) / K_RIVER) ** 1.5

# raise sizes as fractions of (pot + to_call), indexed by street then raise count so far
FRACS = (
    ((0.5, 0.75, 1.5), (0.6, 1.0, 2.0), (0.5, 0.8), ()),
    ((0.33, 0.66, 1.25), (0.75,), ()),
    ((0.33, 0.66, 1.25), (0.75,), ()),
    ((0.33, 0.66, 1.25), (0.75,), ()),
)
MAX_RAISES = (4, 3, 3, 3)
SNAP = 0.7  # a raise to at least this share of the stack behind becomes all-in

def make_grid(stack):
    """Street-start pot bins for a tree at `stack` big blinds: geometric steps of 12% from
    2 bb up to 96% of the largest pot, then the largest pot (both stacks in)."""
    top = 2.0 * stack
    return np.array([2.0 * 1.12 ** i for i in range(200) if 2.0 * 1.12 ** i < 0.96 * top] + [top])


GRID = make_grid(STACK)


def bin_pot(pot, grid=None):
    g = GRID if grid is None else grid
    return int(np.argmin(np.abs(np.log(max(pot, 1e-6) / g))))


def pot_from_spr(spr, stack=STACK):
    """Pot at `stack` bb with the same stack-to-pot ratio: (stack - p/2)/p = spr."""
    return stack * 2 / (2 * max(spr, 0.0) + 1.0)


def depth_tag(stack):
    """File-name tag of a depth: 's020' for 20 big blinds."""
    return f"s{int(round(stack)):03d}"


# ------------------------------------------------------------------ card features
def pct_all(board):
    """HS percentile (beat plus half the ties, over all valid combos) for each of
    the 1,326 combos on `board`; -1 for combos that use a board card."""
    v = E.combo_values(board)
    valid = v >= 0
    sv = np.sort(v[valid])
    lo = np.searchsorted(sv, v, "left")
    hi = np.searchsorted(sv, v, "right")
    pct = (lo + hi) / (2.0 * len(sv))
    pct[~valid] = -1.0
    return pct


def next_card_features(board):
    """(E[HS], E[HS^2]) over the next card for all combos; entries are NaN for blocked."""
    s = np.zeros(N_COMBOS)
    q = np.zeros(N_COMBOS)
    n = np.zeros(N_COMBOS)
    for c in range(52):
        if c in board:
            continue
        p = pct_all(list(board) + [c])
        ok = p >= 0
        s[ok] += p[ok]
        q[ok] += p[ok] ** 2
        n[ok] += 1
    n = np.maximum(n, 1)
    return s / n, q / n


def feat2(m, q):
    sd = np.sqrt(np.maximum(q - m * m, 0.0))
    return np.stack([m, 3.0 * sd], axis=-1)


RIVER_EDGES = 1.0 - (1.0 - np.arange(1, K_RIVER) / K_RIVER) ** 1.5


def river_bucket(pct):
    return np.searchsorted(RIVER_EDGES, pct, side="right").clip(0, K_RIVER - 1)


class Buckets:
    """Nearest-centroid buckets for flop and turn, edges for the river."""

    def __init__(self, flop_c, turn_c):
        self.c = (None, np.asarray(flop_c, np.float64), np.asarray(turn_c, np.float64))

    def assign(self, street, m, q):
        f = feat2(m, q)
        c = self.c[street]
        d = ((f[..., None, :] - c) ** 2).sum(-1)
        return d.argmin(-1)

    def save(self, path):
        np.savez(path, flop=self.c[1], turn=self.c[2])

    @staticmethod
    def load(path):
        z = np.load(path)
        return Buckets(z["flop"], z["turn"])


def kmeans(x, k, iters, rng):
    # k-means++ seeding on a subsample, then Lloyd iterations.
    idx = [int(rng.integers(len(x)))]
    d = ((x - x[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        j = int(rng.choice(len(x), p=d / d.sum()))
        idx.append(j)
        d = np.minimum(d, ((x - x[j]) ** 2).sum(1))
    cen = x[idx].copy()
    for _ in range(iters):
        a = ((x[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                cen[j] = x[m].mean(0)
    return cen


def build_pool(path, flops=3000, turns=4, rivers=3, seed=1, log=print, bucket_path=None):
    """Boards with bucket tables over all 1,326 combos for each street."""
    rng = np.random.default_rng(seed)
    fl = np.zeros((flops, 3), np.int16)
    tu = np.zeros((flops, turns), np.int16)
    rv = np.zeros((flops, turns, rivers), np.int16)
    ftab = np.zeros((flops, N_COMBOS), np.uint8)
    ttab = np.zeros((flops, turns, N_COMBOS), np.uint8)
    rtab = np.zeros((flops, turns, rivers, N_COMBOS), np.uint8)
    buckets = None
    pts_f, pts_t = [], []
    t0 = time.time()
    fit_n = 300

    def one(i):
        flop = [int(c) for c in rng.choice(52, 3, replace=False)]
        fl[i] = flop
        rest = [c for c in range(52) if c not in flop]
        tcs = rng.choice(rest, turns, replace=False)
        m, q = next_card_features(flop)
        raw = {"flop": (m, q), "turn": []}
        for j, tc in enumerate(tcs):
            tu[i, j] = tc
            board4 = flop + [int(tc)]
            rest2 = [c for c in rest if c != tc]
            rcs = rng.choice(rest2, rivers, replace=False)
            rv[i, j] = rcs
            s = np.zeros(N_COMBOS); qq = np.zeros(N_COMBOS); n = np.zeros(N_COMBOS)
            rp = {}
            for c in rest2:
                p = pct_all(board4 + [c])
                ok = p >= 0
                s[ok] += p[ok]; qq[ok] += p[ok] ** 2; n[ok] += 1
                if c in rcs:
                    rp[int(c)] = p
            n = np.maximum(n, 1)
            raw["turn"].append((s / n, qq / n, rp))
        return raw

    store = {}
    for i in range(flops):
        store[i] = one(i)
        if i + 1 == fit_n or (i + 1 == flops and buckets is None):
            xs_f, xs_t = [], []
            for k in range(i + 1):
                m, q = store[k]["flop"]
                ok = np.isfinite(m) & (np.arange(N_COMBOS) % 3 == 0)
                xs_f.append(feat2(m, q)[ok])
                for (tm, tq, _) in store[k]["turn"]:
                    xs_t.append(feat2(tm, tq)[ok])
            xs_f = np.concatenate(xs_f); xs_t = np.concatenate(xs_t)
            sel = lambda x: x[rng.choice(len(x), min(len(x), 60000), replace=False)]
            buckets = Buckets(kmeans(sel(xs_f), K_FLOP, 25, rng), kmeans(sel(xs_t), K_TURN, 25, rng))
            log(f"fitted buckets on {i + 1} flops ({time.time() - t0:.0f}s)")
            for k in range(i + 1):
                _fill(k, store.pop(k), buckets, ftab, ttab, rtab)
        elif buckets is not None:
            _fill(i, store.pop(i), buckets, ftab, ttab, rtab)
        if (i + 1) % 250 == 0:
            log(f"pool {i + 1}/{flops} ({time.time() - t0:.0f}s)")
    np.savez(path, fl=fl, tu=tu, rv=rv, ftab=ftab, ttab=ttab, rtab=rtab)
    buckets.save(bucket_path or (DATA / "buckets.npz"))
    return buckets


def _fill(i, raw, buckets, ftab, ttab, rtab):
    m, q = raw["flop"]
    ok = np.isfinite(m)
    b = np.zeros(N_COMBOS, np.uint8)
    b[:] = buckets.assign(1, m, q)
    ftab[i] = b
    for j, (tm, tq, rp) in enumerate(raw["turn"]):
        ttab[i, j] = buckets.assign(2, tm, tq)
        for r, (c, p) in enumerate(rp.items()):
            rtab[i, j, r] = river_bucket(np.maximum(p, 0))


class Pool:
    def __init__(self, path):
        z = np.load(path)
        self.fl, self.tu, self.rv = z["fl"], z["tu"], z["rv"]
        self.ftab, self.ttab, self.rtab = z["ftab"], z["ttab"], z["rtab"]
        self.F, self.T, self.R = self.rv.shape


def sample_deals(pool, n, rng):
    f = rng.integers(0, pool.F, n)
    t = rng.integers(0, pool.T, n)
    r = rng.integers(0, pool.R, n)
    board = np.concatenate([pool.fl[f], pool.tu[f, t][:, None], pool.rv[f, t, r][:, None]], 1).astype(np.int64)
    combos = C.COMBOS.astype(np.int64)
    c0 = np.zeros(n, np.int64)
    c1 = np.zeros(n, np.int64)
    todo = np.arange(n)
    while len(todo):
        a = rng.integers(0, N_COMBOS, len(todo))
        b = rng.integers(0, N_COMBOS, len(todo))
        ha, hb = combos[a], combos[b]
        bd = board[todo]
        bad = np.zeros(len(todo), bool)
        for x in (ha, hb):
            for j in range(2):
                bad |= (x[:, j:j + 1] == bd).any(1)
        bad |= (ha[:, :1] == hb).any(1) | (ha[:, 1:] == hb).any(1)
        good = ~bad
        c0[todo[good]] = a[good]
        c1[todo[good]] = b[good]
        todo = todo[bad]
    hands0 = np.concatenate([combos[c0], board], 1)
    hands1 = np.concatenate([combos[c1], board], 1)
    v0, v1 = E.evaluate(hands0), E.evaluate(hands1)
    outcome = np.sign(v0 - v1).astype(np.float32)
    ar = np.arange(n)
    b = [
        (C.COMBO_CLASS[c0].astype(np.int64), C.COMBO_CLASS[c1].astype(np.int64)),
        (pool.ftab[f, c0].astype(np.int64), pool.ftab[f, c1].astype(np.int64)),
        (pool.ttab[f, t, c0].astype(np.int64), pool.ttab[f, t, c1].astype(np.int64)),
        (pool.rtab[f, t, r, c0].astype(np.int64), pool.rtab[f, t, r, c1].astype(np.int64)),
    ]
    return b, outcome


# ------------------------------------------------------------------ action tree
class Tree:
    """The abstract betting tree. Player 0 is the button (small blind), player 1 the
    big blind. Kinds: 0/1 a decision by that player, 2 fold, 3 showdown, 4 street end."""

    def __init__(self, stack=STACK):
        self.S = float(stack)
        self.grid = make_grid(self.S)
        self.kind, self.street, self.children, self.const, self.link = [], [], [], [], []
        self.labels, self.fracs = [], []
        self.roots = {}
        self.root = self.expand(0, 0.0, stack, (0.5, 1.0), 0, 0, 1.0, 0)
        self._finish()

    def bin_pot(self, pot):
        """Index of the street-start pot bin nearest to `pot` (in log terms)."""
        return bin_pot(pot, self.grid)

    def new(self, kind, street, const=0.0, link=-1):
        self.kind.append(kind); self.street.append(street); self.children.append([])
        self.const.append(const); self.link.append(link); self.labels.append([]); self.fracs.append([])
        return len(self.kind) - 1

    def end_street(self, street, sunk, contrib):
        """Leaf for a street that ends with both players in for `contrib` each."""
        if street == 3:
            return self.new(3, street, const=sunk + contrib)
        pot = 2 * (sunk + contrib)
        nxt = self.bin_pot(pot)
        if self.grid[nxt] >= 2 * self.S - 0.1:
            return self.new(3, street, const=self.S)
        key = (street + 1, nxt)
        if key not in self.roots:
            self.roots[key] = -1  # placeholder against re-entry
            s2 = self.grid[nxt] / 2
            self.roots[key] = self.expand(street + 1, s2, self.S - s2, (0.0, 0.0), 1, 0, 1.0, 0)
        return self.new(4, street, link=self.roots[key])

    def expand(self, street, sunk, behind, b, actor, k, last_inc, nacts):
        node = self.new(actor, street)
        cur = max(b)
        me = b[actor]
        to_call = cur - me
        left = behind - me
        pot_now = 2 * sunk + b[0] + b[1]
        kids, labs, fr = [], [], []
        if to_call > 1e-9:
            kids.append(self.new(2, street, const=-(sunk + b[0]) if actor == 0 else (sunk + b[1])))
            labs.append("F"); fr.append(0.0)
        if to_call >= left - 1e-9 and to_call > 1e-9:
            kids.append(self.new(3, street, const=sunk + behind))
        elif (to_call > 1e-9 and (street > 0 or k > 0)) or (to_call <= 1e-9 and nacts >= 1):
            kids.append(self.end_street(street, sunk, cur))
        else:
            nb = list(b); nb[actor] = cur
            kids.append(self.expand(street, sunk, behind, tuple(nb), 1 - actor, k, last_inc, nacts + 1))
        labs.append("C"); fr.append(0.0)
        if k < MAX_RAISES[street] and left > to_call + 1e-9:
            fracs = FRACS[street][k] if k < len(FRACS[street]) else ()
            amts = []
            for f in fracs:
                amt = cur + f * (pot_now + to_call)
                amt = max(amt, cur + max(last_inc, 1.0))
                amt = behind if amt >= SNAP * behind else round(amt, 2)
                amts.append(amt)
            amts.append(behind)
            for amt in sorted(set(amts)):
                nb = list(b); nb[actor] = amt
                kids.append(self.expand(street, sunk, behind, tuple(nb), 1 - actor, k + 1, amt - cur, nacts + 1))
                labs.append("A" if amt >= behind - 1e-9 else "R")
                fr.append((amt - cur) / (pot_now + to_call))
        self.children[node] = kids
        self.labels[node] = labs
        self.fracs[node] = fr
        return node

    def _finish(self):
        n = len(self.kind)
        self.n = n
        self.nact = np.array([len(c) for c in self.children])
        self.base = np.zeros(n, np.int64)
        off = 0
        for i in range(n):
            if self.kind[i] < 2:
                self.base[i] = off
                off += NB[self.street[i]]
        self.n_info = off
        self.by_street = [[i for i in range(n) if self.street[i] == s] for s in range(4)]


# ------------------------------------------------------------------ CFR passes
def strategy_blocks(tree, reg):
    """Regret-matching strategy for every decision node: dict node -> [nb, na]."""
    sig = {}
    for i in range(tree.n):
        if tree.kind[i] < 2:
            nb, na = NB[tree.street[i]], tree.nact[i]
            r = np.maximum(reg[tree.base[i]:tree.base[i] + nb, :na], 0.0)
            tot = r.sum(1, keepdims=True)
            sig[i] = np.where(tot > 0, r / np.maximum(tot, 1e-30), 1.0 / na).astype(np.float32)
    return sig


def forward(tree, sig, buckets, outcome):
    V = [None] * tree.n
    for s in (3, 2, 1, 0):
        for i in reversed(tree.by_street[s]):
            k = tree.kind[i]
            if k == 2:
                V[i] = tree.const[i]
            elif k == 3:
                V[i] = tree.const[i] * outcome
            elif k == 4:
                V[i] = V[tree.link[i]]
            else:
                sg = sig[i][buckets[s][k]]
                acc = None
                for a, c in enumerate(tree.children[i]):
                    t = sg[:, a] * V[c]
                    acc = t if acc is None else acc + t
                V[i] = acc
    return V


def backward(tree, sig, V, buckets, nd, weight):
    """Regret and strategy-sum deltas for one batch. Returns (dreg, dsum)."""
    dreg = np.zeros((tree.n_info, AMAX))
    dsum = np.zeros((tree.n_info, AMAX))
    R = [[None, None] for _ in range(tree.n)]
    ones = np.ones(nd, np.float32)
    R[tree.root] = [ones, ones]
    for s in range(4):
        for i in tree.by_street[s]:
            k = tree.kind[i]
            r0, r1 = R[i]
            if r0 is None:
                continue
            if k == 4:
                j = tree.link[i]
                if R[j][0] is None:
                    R[j] = [r0.copy(), r1.copy()]
                else:
                    R[j][0] += r0; R[j][1] += r1
                R[i] = None
                continue
            if k >= 2:
                R[i] = None
                continue
            nb, na = NB[s], tree.nact[i]
            base = tree.base[i]
            bk = buckets[s][k]
            rown = r0 if k == 0 else r1
            ropp = r1 if k == 0 else r0
            sg = sig[i]
            sgd = sg[bk]
            w_b = np.bincount(bk, weights=rown, minlength=nb)
            dsum[base:base + nb, :na] += weight * w_b[:, None] * sg
            if ropp.any():
                Vi = V[i]
                sign = 1.0 if k == 0 else -1.0
                for a, c in enumerate(tree.children[i]):
                    ua = (V[c] - Vi) * sign
                    dreg[base:base + nb, a] += np.bincount(bk, weights=ropp * ua, minlength=nb)
            for a, c in enumerate(tree.children[i]):
                p = sgd[:, a]
                if k == 0:
                    R[c] = [r0 * p, r1]
                else:
                    R[c] = [r0, r1 * p]
            R[i] = None
    return dreg, dsum


def iterate(tree, reg, pool, rng, nd, weight=1.0):
    buckets, outcome = sample_deals(pool, nd, rng)
    sig = strategy_blocks(tree, reg)
    V = forward(tree, sig, buckets, outcome)
    dreg, dsum = backward(tree, sig, V, buckets, nd, weight)
    return dreg / nd, dsum / nd, float(np.mean(V[tree.root]))


def average_strategy(tree, ssum):
    sig = {}
    for i in range(tree.n):
        if tree.kind[i] < 2:
            nb, na = NB[tree.street[i]], tree.nact[i]
            s = ssum[tree.base[i]:tree.base[i] + nb, :na]
            tot = s.sum(1, keepdims=True)
            sig[i] = np.where(tot > 0, s / np.maximum(tot, 1e-30), 1.0 / na).astype(np.float32)
    return sig


def best_response_value(tree, sig, pool, rng, nd, player):
    """Exploitation of `sig` by a best-responding `player`, estimated on fresh deals:
    the best response is chosen on one sample and valued on another."""
    b1, o1 = sample_deals(pool, nd, rng)
    b2, o2 = sample_deals(pool, nd, rng)
    # opponent reach under sig, top-down (the opponent's own probabilities only)
    opp = 1 - player
    reach = [None] * tree.n
    reach[tree.root] = np.ones(nd, np.float32)
    ropp = {}
    for s in range(4):
        for i in tree.by_street[s]:
            r = reach[i]
            if r is None:
                continue
            k = tree.kind[i]
            if k == 4:
                j = tree.link[i]
                reach[j] = r.copy() if reach[j] is None else reach[j] + r
            elif k < 2:
                ropp[i] = r
                for a, c in enumerate(tree.children[i]):
                    reach[c] = r * sig[i][b1[s][k]][:, a] if k == opp else r
            reach[i] = None
    # bottom-up on sample 1 choosing the best action per bucket
    def values(bk, outcome, choose):
        V = [None] * tree.n
        for s in (3, 2, 1, 0):
            for i in reversed(tree.by_street[s]):
                k = tree.kind[i]
                if k == 2:
                    V[i] = tree.const[i]
                elif k == 3:
                    V[i] = tree.const[i] * outcome
                elif k == 4:
                    V[i] = V[tree.link[i]]
                elif k == opp:
                    sg = sig[i][bk[s][k]]
                    V[i] = sum(sg[:, a] * V[c] for a, c in enumerate(tree.children[i]))
                else:
                    sign = 1.0 if player == 0 else -1.0
                    if choose is None:  # choose on this sample
                        nb = NB[s]
                        score = np.stack([np.bincount(bk[s][k], weights=ropp[i] * sign * (np.asarray(V[c]) + np.zeros(len(bk[s][k]))), minlength=nb)
                                          for c in tree.children[i]], 1)
                        best[i] = score.argmax(1)
                    ch = best[i][bk[s][k]]
                    vs = np.stack([np.asarray(V[c]) + np.zeros(len(ch)) for c in tree.children[i]], 1)
                    V[i] = vs[np.arange(len(ch)), ch]
        return V
    best = {}
    V1 = values(b1, o1, None)
    v_in = float(np.mean(V1[tree.root]))
    del V1
    V2 = values(b2, o2, best)
    v = float(np.mean(V2[tree.root]))
    sgn = 1.0 if player == 0 else -1.0
    return sgn * v, sgn * v_in


def exploitability(tree, sig, pool, rng, nd=20000):
    """Best-response gain of the two players, averaged, in mbb per hand: (held-out, in-sample).
    The best response is picked on one sample of deals. Valued on a fresh sample it
    underestimates the true exploitability (noisy buckets deep in the tree pick poor
    actions); valued on the same sample it overestimates, so the truth lies between."""
    e = [best_response_value(tree, sig, pool, rng, nd, p) for p in (0, 1)]
    return 1000.0 * (e[0][0] + e[1][0]) / 2.0, 1000.0 * (e[0][1] + e[1][1]) / 2.0


# ------------------------------------------------------------------ driver
_W = {}


def _init_worker(pool_path, k=80, stack=STACK):
    configure(k)
    _W["pool"] = Pool(pool_path)
    _W["tree"] = Tree(stack=stack)


def _work(args):
    reg, seed, nd, weight = args
    rng = np.random.default_rng(seed)
    return iterate(_W["tree"], reg, _W["pool"], rng, nd, weight)


def save_blueprint(tree, ssum, t, path, bk=None):
    sig = average_strategy(tree, ssum)
    table = np.zeros((tree.n_info, AMAX), np.float16)
    seen = np.zeros(tree.n_info, bool)
    for i, s in sig.items():
        nb, na = s.shape
        table[tree.base[i]:tree.base[i] + nb, :na] = s
        seen[tree.base[i]:tree.base[i] + nb] = ssum[tree.base[i]:tree.base[i] + nb, :na].sum(1) > 0
    extra = {} if bk is None else {"flop": bk.c[1], "turn": bk.c[2]}
    np.savez_compressed(path, table=table, seen=seen, iters=t, n_nodes=tree.n, n_info=tree.n_info,
                        k=K_FLOP, stack=tree.S, **extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hours", type=float, default=1.5)
    ap.add_argument("--iters", type=int, default=0, help="stop after this many iterations (0: use --hours)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048, help="deals per worker per iteration")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stack", type=float, default=STACK, help="stack depth in big blinds")
    ap.add_argument("--scratch", default=str(SCRATCH), help="directory for the default pool and checkpoint")
    ap.add_argument("--pool", default=None, help="card pool (default: <scratch>/pool.npz, pool_s<bb>.npz off 100 bb)")
    ap.add_argument("--pool-flops", type=int, default=3000)
    ap.add_argument("--ckpt", default=None, help="checkpoint (default: <scratch>/ckpt.npz, ckpt_s<bb>.npz off 100 bb)")
    ap.add_argument("--out", default=None,
                    help="blueprint (default: cfr_data/blueprint.npz, blueprint_s<bb>.npz off 100 bb)")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--buckets", type=int, default=80, help="buckets per postflop street")
    args = ap.parse_args()
    configure(args.buckets)
    scratch = Path(args.scratch)
    main_depth = abs(args.stack - STACK) < 1e-9
    suffix = "" if main_depth else "_" + depth_tag(args.stack)
    args.pool = args.pool or str(scratch / f"pool{suffix}.npz")
    args.ckpt = args.ckpt or str(scratch / f"ckpt{suffix}.npz")
    args.out = args.out or str(DATA / f"blueprint{suffix}.npz")
    for d in (Path(args.pool).parent, Path(args.ckpt).parent, Path(args.out).parent):
        d.mkdir(parents=True, exist_ok=True)
    bpath = Path(args.pool).with_suffix(".buckets.npz")
    if not Path(args.pool).exists():
        print("building card pool", flush=True)
        build_pool(args.pool, flops=args.pool_flops, bucket_path=bpath)
    pool = Pool(args.pool)
    bk = Buckets.load(bpath) if bpath.exists() else Buckets.load(DATA / "buckets.npz")
    tree = Tree(stack=args.stack)
    print(f"tree at {tree.S:g} bb: {tree.n} nodes, {tree.n_info} infosets", flush=True)
    reg = np.zeros((tree.n_info, AMAX)); ssum = np.zeros((tree.n_info, AMAX)); t = 0
    if args.resume and Path(args.ckpt).exists():
        z = np.load(args.ckpt)
        if z["reg"].shape != reg.shape or ("stack" in z.files and abs(float(z["stack"]) - tree.S) > 1e-9):
            raise SystemExit(f"checkpoint {args.ckpt} is for another tree or stack depth")
        reg, ssum, t = z["reg"], z["ssum"], int(z["t"])
        print(f"resumed at iteration {t}", flush=True)
    rng = np.random.default_rng(args.seed + 17 * t)
    pool_mp = None
    if args.workers > 1:
        import multiprocessing as mp
        pool_mp = mp.get_context("spawn").Pool(args.workers, _init_worker, (args.pool, args.buckets, args.stack))
    t_start = time.time()
    t_end = t_start + args.hours * 3600
    stop_at = t + args.iters if args.iters else None
    prev = None
    while True:
        if stop_at is not None and t >= stop_at:
            break
        if stop_at is None and time.time() > t_end:
            break
        t += 1
        a, g = 1.5, 2.0
        pos = t ** a / (t ** a + 1.0)
        reg = np.where(reg > 0, reg * pos, reg * 0.5)
        ssum *= ((t - 1) / t) ** g
        seeds = [int(rng.integers(1 << 62)) for _ in range(args.workers)]
        if pool_mp is not None:
            res = pool_mp.map(_work, [(reg, s, args.batch, 1.0) for s in seeds])
        else:
            res = [_work_local(tree, reg, pool, s, args.batch) for s in seeds]
        dreg = sum(r[0] for r in res); dsum = sum(r[1] for r in res)
        reg += dreg / len(res); ssum += dsum / len(res)
        if t % 10 == 0:
            el = time.time() - t_start
            print(f"iter {t} {el:.0f}s  root value {np.mean([r[2] for r in res]):+.3f}", flush=True)
        if args.eval_every and t % args.eval_every == 0:
            sig = average_strategy(tree, ssum)
            lo, hi = exploitability(tree, sig, pool, np.random.default_rng(999))
            print(f"  exploitability, mbb/hand: held-out BR {lo:.0f}, in-sample BR {hi:.0f}", flush=True)
            if prev is not None:
                w = ssum.sum(1, keepdims=True)
                d = np.abs(sig_flat(tree, sig) - prev).sum(1)
                print(f"  strategy change since last eval (reach-weighted L1) {float((d * w[:, 0]).sum() / w.sum()):.4f}", flush=True)
            prev = sig_flat(tree, sig)
        if t % args.save_every == 0:
            np.savez(args.ckpt, reg=reg, ssum=ssum, t=t, stack=tree.S)
            save_blueprint(tree, ssum, t, args.out, bk)
    np.savez(args.ckpt, reg=reg, ssum=ssum, t=t, stack=tree.S)
    save_blueprint(tree, ssum, t, args.out, bk)
    print(f"done: {t} iterations", flush=True)


def sig_flat(tree, sig):
    out = np.zeros((tree.n_info, AMAX))
    for i, s in sig.items():
        out[tree.base[i]:tree.base[i] + s.shape[0], :s.shape[1]] = s
    return out


def _work_local(tree, reg, pool, seed, nd):
    return iterate(tree, reg, pool, np.random.default_rng(seed), nd)


if __name__ == "__main__":
    main()
