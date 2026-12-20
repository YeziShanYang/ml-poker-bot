# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up river subgame solver: vectorized Discounted CFR over all 1,326 combos.

`solve_river` takes both players' range weights on a five-card board, the betting
state at the current decision and a bet abstraction, builds the remaining river
betting tree, and runs Discounted CFR (DCFR, alpha=1.5, beta=0, gamma=2, with
alternating updates) on it. It returns the root actor's average strategy for every
combo, per-combo expected values for both players and an exploitability estimate.
With full ranges (1,081 live combos) and the default abstraction, an iteration takes
about 1.2 ms on an Apple M4, so the default 300 iterations take about 0.35 s and
reach roughly 0.1% of the pot in exploitability; `time_limit_s` (default 0.4 s)
stops earlier on slower machines.

Optional opponent modeling (`exploit_player`, `opponent_bias`, `exploit_weight`)
follows the restricted Nash response of Johanson, Zinkevich and Bowling (2007): half
the budget solves the game normally, then the opponent is forced to play a fixed,
biased copy of their equilibrium strategy with probability `exploit_weight` at each
of their decisions while the hero keeps learning. See `solve_river`.

Betting tree. At each decision the actor may fold (only when facing a bet),
check or call, bet or raise to `current bet + fraction * (pot after calling)` for
each fraction in `bet_fractions`, or go all-in. A size below the legal minimum
raise is clamped up to it, a size at or above the all-in becomes the all-in, and
duplicates are dropped. Raising stops once `max_raises` bets and raises have been
made this street or either player is all-in. Raise sizes are rounded to whole
multiples of `chip`. The all-in is the effective stack (the shorter of the two);
its descriptor reports a legal amount to submit, which can be the minimum raise
when the opponent's remaining stack is smaller than a full raise.

Payoffs are chips relative to the start of the solve: money already in the pot is
sunk, a player who folds loses only what they added during the solve, and the
winner takes the whole pot. Ties split. The two players' payoffs always sum to
the starting pot.

Card removal is exact. Combos are sorted by hand strength once per board. For an
opponent reach vector, the reach on compatible opponent hands that a combo beats
is a prefix sum over the sorted order, minus the prefix sums restricted to each of
the combo's two cards (the opponent combos that share a card), plus the combo
itself, which the inclusion-exclusion subtracts twice. That is O(n) per terminal
instead of an n x n matrix product. Every terminal of the tree is evaluated in one
batch, and the tree is processed one depth level at a time (in heads-up play every
decision at a given depth belongs to the same player), so an iteration costs a few
dozen NumPy calls rather than one per node.

Limitations:
- Unsafe re-solve. The solve starts from the actual current decision with the
  given ranges taken as fixed, and has no safety gadget (no option for the
  opponent to take the value they had before this subgame). If the ranges are
  wrong, or if earlier actions came from a different strategy, the result can be
  exploitable in ways the reported exploitability, measured inside this subgame
  only, does not show.
- The bet abstraction (a few pot fractions plus all-in, a raise cap) limits both
  players. Exploitability is measured inside the same abstraction.
- Opponent modeling mixes the model in at each of the opponent's decisions, not
  once at the root as in the original paper. The two coincide when the opponent
  has one decision left and are close on the river.
- Combos with zero weight in both ranges are dropped from the solve. Their
  strategy rows are a uniform placeholder and their EVs are zero, so the caller
  should give its own hand positive weight in its own range.
"""

import time

import numpy as np

from .cards import COMBOS, N_COMBOS

__all__ = [
    "FOLD", "CHECK", "CALL", "RAISE",
    "build_tree", "solve_river", "exploitability",
    "RiverSolver", "RiverSolution",
    "matchup_sums", "terminal_values",
]

FOLD = "fold"
CHECK = "check"
CALL = "call"
RAISE = "raise"

DECISION = 0
FOLD_NODE = 1
SHOWDOWN = 2

_TINY = {np.dtype(np.float64): 1e-300, np.dtype(np.float32): 1e-37}


# --------------------------------------------------------------------------- tree


def _num(x):
    """Return an int when the chip amount is integral, so descriptors read cleanly."""
    x = float(x)
    return int(x) if x == int(x) else x


def build_tree(actor, pot, bets, stacks, raises_so_far=0, opponent_checked=False,
               bet_fractions=(0.5, 1.0), max_raises=3, min_raise_increment=None,
               chip=1.0):
    """Build the remaining river betting tree in breadth-first order.

    Returns a list of node dicts. Every node has `kind` (DECISION, FOLD_NODE or
    SHOWDOWN), `level` (depth below the root), `parent`, `bets` and `stacks` (per
    player, chips this street and behind) and `added` (chips each player has put in
    since the root, net of any refunded uncalled bet). Decision nodes also have
    `actor`, `actions` (descriptors), `children` (node indices, one per action),
    `facing` (chips to call), `min_raise_to` and `all_in_to` (the actor's legal
    minimum raise-to and full all-in amount). Fold nodes have `folder`.

    Breadth-first order puts the children of the level-L decision nodes, in action
    order, exactly at the contiguous node range of level L + 1, which the solver
    relies on.
    """
    a = int(actor)
    if a not in (0, 1):
        raise ValueError("actor must be 0 or 1")
    pot = float(pot)
    b_root = (float(bets[0]), float(bets[1]))
    s_root = (float(stacks[0]), float(stacks[1]))
    if pot <= 0:
        raise ValueError("pot must be positive")
    if min(b_root) < 0 or min(s_root) < 0:
        raise ValueError("bets and stacks must be non-negative")
    fracs = tuple(float(f) for f in bet_fractions)
    if any(f <= 0 for f in fracs):
        raise ValueError("bet fractions must be positive")
    to_call = b_root[1 - a] - b_root[a]
    if to_call < 0:
        raise ValueError("the actor cannot have more chips in this street than the opponent")
    unit = float(chip) if chip else 0.0
    if min_raise_increment is None:
        min_inc = max(to_call, unit if unit > 0 else 1.0)
    else:
        min_inc = max(float(min_raise_increment), unit if unit > 0 else 1e-9)
    max_raises = int(max_raises)

    root = {
        "kind": DECISION, "level": 0, "parent": -1, "actor": a,
        "bets": b_root, "stacks": s_root, "added": (0.0, 0.0),
        "raises": int(raises_so_far), "checked": bool(opponent_checked),
        "min_inc": min_inc,
    }
    nodes = [root]
    i = 0
    while i < len(nodes):
        node = nodes[i]
        if node["kind"] == DECISION:
            _expand(nodes, i, pot, b_root, fracs, max_raises, unit)
        i += 1
    return nodes


def _expand(nodes, index, pot0, b_root, fracs, max_raises, unit):
    node = nodes[index]
    a = node["actor"]
    o = 1 - a
    bets = node["bets"]
    stacks = node["stacks"]
    level = node["level"] + 1
    to_call = bets[o] - bets[a]
    pot_now = pot0 + (bets[0] - b_root[0]) + (bets[1] - b_root[1])
    actions = []
    children = []

    def added(b):
        return (b[0] - b_root[0], b[1] - b_root[1])

    def push(child):
        child["level"] = level
        child["parent"] = index
        nodes.append(child)
        children.append(len(nodes) - 1)

    if to_call > 0:
        actions.append((FOLD, 0))
        push({"kind": FOLD_NODE, "folder": a, "bets": bets, "stacks": stacks,
              "added": added(bets)})
        paid = min(to_call, stacks[a])
        b2 = list(bets)
        s2 = list(stacks)
        b2[a] += paid
        s2[a] -= paid
        if b2[a] < b2[o]:  # call all-in for less: the uncalled excess goes back
            s2[o] += b2[o] - b2[a]
            b2[o] = b2[a]
        actions.append((CALL, _num(paid)))
        push({"kind": SHOWDOWN, "bets": tuple(b2), "stacks": tuple(s2),
              "added": added(b2)})
    else:
        actions.append((CHECK, 0))
        if node["checked"]:
            push({"kind": SHOWDOWN, "bets": bets, "stacks": stacks, "added": added(bets)})
        else:
            push({"kind": DECISION, "actor": o, "bets": bets, "stacks": stacks,
                  "added": added(bets), "raises": node["raises"], "checked": True,
                  "min_inc": node["min_inc"]})

    all_in_to = bets[a] + stacks[a]
    min_to = bets[o] + node["min_inc"]
    node["facing"] = to_call
    node["all_in_to"] = all_in_to
    node["min_raise_to"] = min(min_to, all_in_to)
    if node["raises"] < max_raises and stacks[a] > to_call and stacks[o] > 0:
        cap = min(all_in_to, bets[o] + stacks[o])  # effective all-in
        after_call = pot_now + to_call
        targets = {cap}
        for f in fracs:
            x = bets[o] + f * after_call
            if unit > 0:
                x = round(x / unit) * unit
            x = max(x, min_to)
            targets.add(cap if x >= cap else x)
        for x in sorted(targets):
            # The tree raises to at most the opponent's stack. If that is short of a
            # full raise, the legal amount to submit is the minimum raise (or the
            # actor's own all-in), and the excess comes back uncalled.
            legal = x if x < cap else max(cap, min(min_to, all_in_to))
            b2 = list(bets)
            s2 = list(stacks)
            s2[a] -= x - bets[a]
            b2[a] = x
            actions.append((RAISE, _num(legal)))
            push({"kind": DECISION, "actor": o, "bets": tuple(b2), "stacks": tuple(s2),
                  "added": added(b2), "raises": node["raises"] + 1, "checked": False,
                  "min_inc": max(node["min_inc"], x - bets[o])})
    node["actions"] = actions
    node["children"] = children


def _terminal_coeffs(node, p, pot0):
    """(a, b) with value_p(h) = a * compat(h) + b * equity(h) at a terminal node.

    compat(h) is the opponent reach on combos compatible with h, and equity(h) the
    part of it that h beats plus half the part it ties. With d_p, d_o the chips each
    player added during the solve: winning is worth pot0 + d_o, losing -d_p, and a
    tie (pot0 + d_o - d_p) / 2, which combine to -d_p * compat + (pot0 + d_o + d_p)
    * equity. A fold is -d_p for the folder and pot0 + d_folder for the other.
    """
    d_p = node["added"][p]
    d_o = node["added"][1 - p]
    if node["kind"] == SHOWDOWN:
        return -d_p, pot0 + d_o + d_p
    if node["folder"] == p:
        return -d_p, 0.0
    return pot0 + d_o, 0.0


# --------------------------------------------------------------------- card removal


class _CardRemoval(object):
    """Exact compatible-mass and equity sums over combos sorted by strength.

    Reach batches come in combo-major layout, shape (width, T): row h is combo h in
    ascending strength order, rows n..width-1 are zero padding, and each column is
    one opponent reach vector. `width` is a multiple of `block`, larger than n.

    For combo h with cards c1, c2, inclusion-exclusion over shared cards gives
      compat(h) = total - mass(c1) - mass(c2) + r(h)
      equity(h) = mid(h) - mid_c1(h) - mid_c2(h) + r(h) / 2
    where mid(h) sums r(j) over all j weaker than h plus half of those tied with h,
    and mid_c(h) does the same over the combos holding card c (h itself is tied with
    itself in all three sums, hence the r(h) / 2 term). 2 * mid(h) is the sum of the
    exclusive prefix sums at the start and end of h's tie group in the sorted order
    (computed blockwise with a small triangular matmul), and 2 * mid_c comes from a
    tie-aware triangular matrix applied to each card's sorted list of 46 or fewer
    combos.
    """

    def __init__(self, sorted_strengths, cards, width, dtype, block=32):
        s = np.asarray(sorted_strengths, dtype=np.int64)
        n = len(s)
        if width % block or width <= n:
            raise ValueError("width must be a multiple of block and larger than n")
        self.n = n
        self.width = width
        self.block = block
        self.dtype = np.dtype(dtype)
        lo = np.searchsorted(s, s, side="left")
        hi = np.searchsorted(s, s, side="right")
        self.group_idx = np.concatenate([lo, hi]).astype(np.intp)
        # strictly lower triangle: (tri @ x)[j] = sum of x[i] for i < j within a block
        self.tri = np.tril(np.ones((block, block), dtype=dtype), -1)

        used = np.unique(cards)
        card_pos = np.full(52, -1, dtype=np.intp)
        card_pos[used] = np.arange(len(used))
        c = card_pos[cards]  # (n, 2) positions of each combo's cards in `used`
        m = len(used)
        member = np.zeros((n, m), dtype=dtype)
        member[np.arange(n), c[:, 0]] = 1
        member[np.arange(n), c[:, 1]] = 1
        self.member = member
        self.member_t = np.ascontiguousarray(member.T)

        lists = [np.nonzero((c[:, 0] == j) | (c[:, 1] == j))[0] for j in range(m)]
        k = max(len(x) for x in lists)
        card_lists = np.full((m, k), n, dtype=np.intp)  # padding points at a zero row
        mid = np.zeros((m, k, k), dtype=dtype)
        card_idx = np.zeros((2, n), dtype=np.intp)
        for j, lst in enumerate(lists):
            size = len(lst)
            card_lists[j, :size] = lst
            ls = s[lst]
            # mid[j][target, source]: 2 if source is weaker, 1 if tied (twice mid_c)
            mid[j, :size, :size] = 2.0 * (ls[None, :] < ls[:, None]) + (ls[None, :] == ls[:, None])
            slot = np.where(c[lst, 0] == j, 0, 1)
            card_idx[slot, lst] = j * k + np.arange(size)
        self.card_lists = card_lists
        self.card_mid = mid
        self.card_idx = card_idx.reshape(-1)
        self.m = m
        self.k = k

    def compat(self, reach):
        """(n, T) opponent mass on combos sharing no card with each combo."""
        r = reach[:self.n]
        return r.sum(axis=0) - self.member @ (self.member_t @ r) + r

    def equity(self, reach):
        """(n, T) compatible opponent mass each combo beats, plus half of what it ties."""
        n, t, bs = self.n, reach.shape[1], self.block
        nb = self.width // bs
        blocks = reach.reshape(nb, bs, t)
        prefix = np.matmul(self.tri, blocks)  # exclusive prefix within each block
        totals = blocks.sum(axis=1)
        offsets = np.cumsum(totals, axis=0)
        offsets -= totals
        prefix += offsets[:, None, :]
        prefix = prefix.reshape(self.width, t)
        g = prefix[self.group_idx]  # prefix at each combo's tie group start and end
        per_card = np.matmul(self.card_mid, reach[self.card_lists])  # (m, k, T)
        cc = per_card.reshape(self.m * self.k, t)[self.card_idx]
        out = g[:n] + g[n:]
        out -= cc[:n]
        out -= cc[n:]
        out += reach[:n]
        out *= 0.5
        return out


def _live_order(strengths, mask):
    idx = np.nonzero(mask)[0]
    return idx[np.argsort(strengths[idx], kind="stable")]


def _width(n, block=32):
    return (n // block + 1) * block


def matchup_sums(strengths, opp_range):
    """Exact card-removal sums for every combo against an opponent range.

    Returns (compat, equity), each (1326,): the opponent weight on combos that share
    no card with combo h, and the part of it that h beats plus half the part it
    ties. Board-blocked combos (strength -1) get zeros.
    """
    strengths = np.asarray(strengths, dtype=np.int64)
    order = _live_order(strengths, strengths >= 0)
    width = _width(len(order))
    cr = _CardRemoval(strengths[order], COMBOS[order].astype(np.intp), width, np.float64)
    reach = np.zeros((width, 1))
    reach[:len(order), 0] = np.asarray(opp_range, dtype=np.float64)[order]
    compat = np.zeros(N_COMBOS)
    equity = np.zeros(N_COMBOS)
    compat[order] = cr.compat(reach)[:, 0]
    equity[order] = cr.equity(reach)[:, 0]
    return compat, equity


def terminal_values(strengths, opp_range, pot, added, outcome):
    """Counterfactual chip values (1326,) for one player at a single terminal.

    `added` is (chips this player added during the solve, chips the opponent added);
    `outcome` is "showdown", "fold" (this player folded) or "opp_fold". Uses the same
    formula as the solver's batched terminal evaluation.
    """
    if outcome == "showdown":
        node = {"kind": SHOWDOWN, "added": (added[0], added[1])}
    elif outcome in ("fold", "opp_fold"):
        node = {"kind": FOLD_NODE, "added": (added[0], added[1]),
                "folder": 0 if outcome == "fold" else 1}
    else:
        raise ValueError("unknown outcome")
    a, b = _terminal_coeffs(node, 0, float(pot))
    compat, equity = matchup_sums(strengths, opp_range)
    return a * compat + b * equity


# --------------------------------------------------------------------------- solver


def _action_class(descriptor):
    kind = descriptor[0]
    if kind == FOLD:
        return "fold"
    if kind == RAISE:
        return "aggressive"
    return "passive"


class _Level(object):
    """Decision nodes at one depth; in heads-up play they all share one actor.

    Their edges (actions) are numbered in node order, and edge e leads to node
    lo + e. `sel` is the (nodes, edges) 0/1 matrix that sums edges per node, which
    is much faster than np.add.reduceat along axis 0.
    """

    def __init__(self, actor, dec, counts, lo, dtype):
        self.actor = actor
        self.dec = np.asarray(dec, dtype=np.intp)
        self.counts = np.asarray(counts, dtype=np.intp)
        n_dec = len(dec)
        n_edges = int(self.counts.sum())
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]]).astype(np.intp)
        self.rep = np.repeat(np.arange(n_dec), self.counts)
        self.dec_rep = self.dec[self.rep]
        self.lo = lo
        self.hi = lo + n_edges
        self.uniform = (1.0 / self.counts)[self.rep]
        self.sel = np.zeros((n_dec, n_edges), dtype=dtype)
        self.sel[self.rep, np.arange(n_edges)] = 1
        # children per node padded by repeating the last one, for per-node maxima
        width = int(self.counts.max())
        cols = np.minimum(np.arange(width)[None, :], self.counts[:, None] - 1)
        self.pad = lo + self.starts[:, None] + cols


class RiverSolver(object):
    """DCFR state for one river subgame. Most callers want `solve_river`."""

    def __init__(self, strengths, ranges, actor, pot, bets, stacks, raises_so_far=0,
                 opponent_checked=False, bet_fractions=(0.5, 1.0), max_raises=3,
                 min_raise_increment=None, chip=1.0, dtype=np.float32,
                 alpha=1.5, beta=0.0, gamma=2.0):
        self.dtype = np.dtype(dtype)
        self.tiny = _TINY.get(self.dtype, 1e-30)
        self.pot = float(pot)
        self.actor = int(actor)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.nodes = build_tree(actor, pot, bets, stacks, raises_so_far, opponent_checked,
                                bet_fractions, max_raises, min_raise_increment, chip)
        self._setup_combos(strengths, ranges)
        self._setup_levels()
        self.iterations = 0
        self.elapsed_s = 0.0
        # Restricted Nash response state (see `restrict`): level index -> fixed model.
        self.model = {}
        self.model_weight = 0.0
        self.model_player = None

    # ---- setup

    def _setup_combos(self, strengths, ranges):
        strengths = np.asarray(strengths, dtype=np.int64)
        ranges = np.asarray(ranges, dtype=np.float64)
        if strengths.shape != (N_COMBOS,) or ranges.shape != (2, N_COMBOS):
            raise ValueError("strengths must be (1326,) and ranges (2, 1326)")
        if np.any(ranges < 0) or not np.all(np.isfinite(ranges)):
            raise ValueError("ranges must be finite and non-negative")
        live = strengths >= 0
        r = np.where(live, ranges, 0.0)
        order = _live_order(strengths, live & ((r[0] > 0) | (r[1] > 0)))
        if len(order) == 0:
            raise ValueError("both ranges are empty")
        self.order = order
        self.n = n = len(order)
        self.width = _width(n)
        self.cr = _CardRemoval(strengths[order], COMBOS[order].astype(np.intp),
                               self.width, self.dtype)
        self.ranges = np.zeros((2, self.width), dtype=self.dtype)
        self.ranges[:, :n] = r[:, order]
        cols = np.ascontiguousarray(self.ranges[::-1].T)  # column p holds player 1-p
        self.root_compat = self.cr.compat(cols).T.astype(np.float64)  # (2, n)
        self.joint_mass = float(np.dot(self.ranges[0, :n].astype(np.float64),
                                       self.root_compat[0]))
        if self.joint_mass <= 0:
            raise ValueError("no compatible pair of hands between the two ranges")

    def _setup_levels(self):
        nodes = self.nodes
        n_nodes = len(nodes)
        depth = max(nd["level"] for nd in nodes)
        by_level = [[] for _ in range(depth + 1)]
        for i, nd in enumerate(nodes):
            by_level[nd["level"]].append(i)
        self.levels = []
        for lv in range(depth):
            dec = [i for i in by_level[lv] if nodes[i]["kind"] == DECISION]
            if not dec:
                break
            kids = [c for i in dec for c in nodes[i]["children"]]
            lo = by_level[lv + 1][0]
            if kids != list(range(lo, lo + len(kids))) or len(kids) != len(by_level[lv + 1]):
                raise AssertionError("tree is not in breadth-first child order")
            actor = nodes[dec[0]]["actor"]
            if any(nodes[i]["actor"] != actor for i in dec):
                raise AssertionError("mixed actors at one depth")
            counts = [len(nodes[i]["children"]) for i in dec]
            self.levels.append(_Level(actor, dec, counts, lo, self.dtype))
        self.levels_of = [[li for li, lev in enumerate(self.levels) if lev.actor == p]
                          for p in (0, 1)]
        self.level_of_node = {}
        for li, lev in enumerate(self.levels):
            for k, node_id in enumerate(lev.dec):
                self.level_of_node[int(node_id)] = (li, int(lev.starts[k]), int(lev.counts[k]))

        show = [i for i, nd in enumerate(nodes) if nd["kind"] == SHOWDOWN]
        folds = [i for i, nd in enumerate(nodes) if nd["kind"] == FOLD_NODE]
        self.n_show = len(show)
        self.term_ids = np.asarray(show + folds, dtype=np.intp)
        self.coef = []
        for p in (0, 1):
            ab = np.array([_terminal_coeffs(nodes[i], p, self.pot) for i in self.term_ids],
                          dtype=self.dtype).reshape(-1, 2)
            self.coef.append((ab[:, 0].copy(), ab[:self.n_show, 1].copy()))

        w = self.width
        dt = self.dtype
        self.values = np.zeros((n_nodes, w), dtype=dt)
        self.reach = np.zeros((2, n_nodes, w), dtype=dt)
        self.regret = []
        self.strat_sum = []
        self.sigma = []
        for lev in self.levels:
            e = lev.hi - lev.lo
            self.regret.append(np.zeros((e, w), dtype=dt))
            self.strat_sum.append(np.zeros((e, w), dtype=dt))
            self.sigma.append(np.repeat(lev.uniform[:, None], w, axis=1).astype(dt))
        self.play = list(self.sigma)  # strategies actually played (differs under `restrict`)
        for p in (0, 1):
            self._forward(p, self.play, self.reach[p])

    # ---- passes

    def _forward(self, p, sigmas, reach):
        """Fill reach[node] with player p's reach (range times p's action probabilities)."""
        reach[0] = self.ranges[p]
        for lev, sig in zip(self.levels, sigmas):
            out = reach[lev.lo:lev.hi]
            if lev.actor == p:
                np.multiply(reach[lev.dec_rep], sig, out=out)
            else:
                out[...] = reach[lev.dec_rep]

    def _terminal(self, p, opp_reach):
        """Write player p's counterfactual values at every terminal into self.values."""
        n = self.n
        a, b = self.coef[p]
        r = np.ascontiguousarray(opp_reach[self.term_ids].T)  # (width, T), showdowns first
        val = self.cr.compat(r)
        val *= a
        if self.n_show:
            val[:, :self.n_show] += self.cr.equity(r[:, :self.n_show]) * b
        self.values[self.term_ids, :n] = val.T

    def _backward(self, p, mode, sigmas):
        """Counterfactual values of player p at every decision node (terminals first).

        At p's nodes `mode` "sigma" mixes children by sigmas and "max" takes the best
        action per combo. At the opponent's nodes children are summed: the opponent's
        strategy is already in the reach used at the terminals.
        """
        v = self.values
        for li in range(len(self.levels) - 1, -1, -1):
            lev = self.levels[li]
            child = v[lev.lo:lev.hi]
            if lev.actor != p:
                v[lev.dec] = lev.sel @ child
            elif mode == "max":
                v[lev.dec] = v[lev.pad].max(axis=1)
            else:
                v[lev.dec] = lev.sel @ (child * sigmas[li])
        return v

    def _match(self, acc, lev):
        """Normalize non-negative per-action weights per node (in place); uniform if all zero."""
        pos = np.maximum(acc, self.tiny, out=acc)
        pos /= (lev.sel @ pos)[lev.rep]
        return pos

    def _iterate(self, t):
        cast = self.dtype.type
        pw = cast(t ** self.alpha / (t ** self.alpha + 1.0))
        nw = cast(t ** self.beta / (t ** self.beta + 1.0))
        w = cast(float(t) ** self.gamma)
        pm = cast(self.model_weight)
        for p in (0, 1):
            self._terminal(p, self.reach[1 - p])
            v = self._backward(p, "sigma", self.play)
            own = self.reach[p]
            for li in self.levels_of[p]:
                lev = self.levels[li]
                child = v[lev.lo:lev.hi]
                reg = self.regret[li]
                sig = self.sigma[li]
                model = self.model.get(li)
                if model is None:
                    self.strat_sum[li] += w * own[lev.lo:lev.hi]
                    reg += child
                    reg -= v[lev.dec_rep]
                else:
                    # The free part's regret is measured against its own expected
                    # value, not the mixed one that is passed up the tree.
                    self.strat_sum[li] += (w * own[lev.dec_rep]) * sig
                    reg += child
                    reg -= (lev.sel @ (child * sig))[lev.rep]
                reg *= np.where(reg > 0, pw, nw)
                sig = self._match(reg.copy(), lev)
                self.sigma[li] = sig
                self.play[li] = sig if model is None else (1 - pm) * sig + pm * model
            self._forward(p, self.play, own)

    def run(self, iterations, time_limit_s=None, start_time=None, reserve_iters=1.2):
        """Run up to `iterations` more DCFR iterations, stopping before the deadline.

        The deadline is `start_time + time_limit_s` (start_time defaults to now). The
        loop stops when the next iteration plus `reserve_iters` more (room for the
        final evaluation) would pass it. Returns the number of iterations run.
        """
        t0 = time.perf_counter()
        start = t0 if start_time is None else start_time
        deadline = None if time_limit_s is None else start + float(time_limit_s)
        done = 0
        while done < iterations:
            if deadline is not None and done > 0:
                per = (time.perf_counter() - t0) / done
                if time.perf_counter() + per * (1.0 + reserve_iters) > deadline:
                    break
            self.iterations += 1
            self._iterate(self.iterations)
            done += 1
        self.elapsed_s += time.perf_counter() - t0
        return done

    # ---- restricted Nash response

    def restrict(self, player, bias, weight):
        """Fix a model of `player` and mix it into their play from now on.

        The model is the player's current average strategy tilted by `bias` (logit
        offsets keyed "fold", "passive", "aggressive") and renormalized per combo.
        Afterwards `player` plays (1 - weight) * (regret-matched strategy) + weight *
        model at every one of their decisions, for traversal and for the other
        player's counterfactual values. Strategy sums restart for both players, so
        the averages cover only the restricted phase.
        """
        player = int(player)
        weight = float(weight)
        if player not in (0, 1) or not 0.0 <= weight <= 1.0:
            raise ValueError("player must be 0 or 1 and weight in [0, 1]")
        bias = dict(bias or {})
        unknown = set(bias) - {"fold", "passive", "aggressive"}
        if unknown:
            raise ValueError("unknown bias keys: %s" % sorted(unknown))
        avg = self.average_sigmas()
        self.model = {}
        for li in self.levels_of[player]:
            lev = self.levels[li]
            classes = [_action_class(act) for node_id in lev.dec
                       for act in self.nodes[int(node_id)]["actions"]]
            tilt = np.exp(np.array([bias.get(c, 0.0) for c in classes], dtype=np.float64))
            model = avg[li] * tilt.astype(self.dtype)[:, None]
            self.model[li] = self._match(model, lev)
        self.model_weight = weight
        self.model_player = player
        pm = self.dtype.type(weight)
        for li, model in self.model.items():
            self.play[li] = (1 - pm) * self.sigma[li] + pm * model
        for s in self.strat_sum:
            s[...] = 0
        self._forward(player, self.play, self.reach[player])

    # ---- results

    def average_sigmas(self):
        """Average strategy per level; a restricted player's is mixed with the model."""
        out = []
        pm = self.dtype.type(self.model_weight)
        for li, (s, lev) in enumerate(zip(self.strat_sum, self.levels)):
            avg = self._match(s.copy(), lev)
            model = self.model.get(li)
            out.append(avg if model is None else (1 - pm) * avg + pm * model)
        return out

    def node_strategy(self, node_id, sigmas=None):
        """Average strategy (n_actions, 1326) at a decision node; uniform off-range."""
        li, start, count = self.level_of_node[int(node_id)]
        if sigmas is None:
            sigmas = self.average_sigmas()
        out = np.full((count, N_COMBOS), 1.0 / count)
        out[:, self.order] = sigmas[li][start:start + count, :self.n]
        return out

    def evaluate(self, sigmas=None):
        """EVs and best-response values for a strategy profile (default: the averages)."""
        if sigmas is None:
            sigmas = self.average_sigmas()
        reach = np.zeros_like(self.reach)
        for p in (0, 1):
            self._forward(p, sigmas, reach[p])
        n = self.n
        cfv = np.zeros((2, n))
        ev = np.zeros(2)
        br = np.zeros(2)
        for p in (0, 1):
            rp = self.ranges[p, :n].astype(np.float64)
            self._terminal(p, reach[1 - p])
            v = self._backward(p, "sigma", sigmas)
            cfv[p] = v[0, :n]
            ev[p] = float(np.dot(rp, cfv[p])) / self.joint_mass
            v = self._backward(p, "max", sigmas)
            br[p] = float(np.dot(rp, v[0, :n].astype(np.float64))) / self.joint_mass
        nash_conv = float(br.sum() - self.pot)
        per_combo = np.zeros((2, N_COMBOS))
        safe = np.where(self.root_compat > 0, self.root_compat, 1.0)
        per_combo[:, self.order] = np.where(self.root_compat > 0, cfv / safe, 0.0)
        return {
            "ev": ev,
            "br_value": br,
            "combo_ev": per_combo,
            "nash_conv": nash_conv,
            "exploitability": 0.5 * nash_conv,
            "exploitability_frac": 0.5 * nash_conv / self.pot,
        }


class RiverSolution(object):
    """Result of `solve_river`.

    Attributes:
      actions: list of descriptors for the root actor: ("fold", 0), ("check", 0),
        ("call", chips_added) or ("raise", raise_to_total_this_street). Opening bets
        are also "raise".
      strategy: (n_actions, 1326) root actor's average strategy; columns sum to 1.
      actor: who acts at the root.
      ev: (2, 1326) chips each combo expects from here (relative to the start of the
        solve, so the pot counts as winnable), against the opponent's range net of
        card removal, with both players on their average strategies. Zero for combos
        outside both ranges or with no compatible opponent hand.
      value: (2,) range-average EV of each player; sums to the pot.
      br_value: (2,) each player's best-response value against the other's average.
      exploitability: chips, (br_value.sum() - pot) / 2, for the returned profile.
      exploitability_frac: exploitability / pot.
      iterations, elapsed_s, pot.
      solver: the RiverSolver, for `strategy_after` and further iterations.

    With opponent modeling (`exploit_player` set), the profile is the hero's
    phase-2 average against the model-mixed opponent, and these are also set
    (otherwise None):
      exploit_player, hero, exploit_weight, opponent_bias.
      hero_ev_vs_model: hero's range EV against the model-mixed opponent.
      hero_ev_vs_best_response: hero's range EV against an opponent best-responding
        to the hero's strategy (its worst case), pot - br_value[exploit_player].
      hero_equilibrium_ev: hero's EV in the phase-1 (equilibrium) profile.
      hero_exploitability: hero_equilibrium_ev - hero_ev_vs_best_response, chips;
        what the exploitation can cost in the worst case. Accurate to about the
        phase-1 exploitability.
      hero_exploitability_frac: the same divided by the pot.
      equilibrium_exploitability_frac: phase-1 profile exploitability / pot.
      phase1_iterations: iterations run before the model was fixed.
    """

    def __init__(self, solver, report, sigmas):
        self.solver = solver
        self._sigmas = sigmas
        root = solver.nodes[0]
        self.actor = root["actor"]
        self.actions = list(root["actions"])
        self.strategy = solver.node_strategy(0, sigmas)
        self.ev = report["combo_ev"]
        self.value = report["ev"]
        self.br_value = report["br_value"]
        self.exploitability = report["exploitability"]
        self.exploitability_frac = report["exploitability_frac"]
        self.iterations = solver.iterations
        self.elapsed_s = solver.elapsed_s
        self.pot = solver.pot
        self.exploit_player = None
        self.hero = None
        self.exploit_weight = None
        self.opponent_bias = None
        self.hero_ev_vs_model = None
        self.hero_ev_vs_best_response = None
        self.hero_equilibrium_ev = None
        self.hero_exploitability = None
        self.hero_exploitability_frac = None
        self.equilibrium_exploitability_frac = None
        self.phase1_iterations = None

    def node_after(self, path):
        """Node index reached from the root by a sequence of action indices."""
        node = 0
        for k in path:
            node = self.solver.nodes[node]["children"][int(k)]
        return node

    def strategy_after(self, path):
        """(actor, actions, strategy) at the decision reached by `path` (action indices)."""
        node = self.node_after(path)
        nd = self.solver.nodes[node]
        if nd["kind"] != DECISION:
            raise ValueError("path ends at a terminal")
        return nd["actor"], list(nd["actions"]), self.solver.node_strategy(node, self._sigmas)


def solve_river(strengths, ranges, actor, pot, bets, stacks, raises_so_far=0,
                bet_fractions=(0.5, 1.0), max_raises=3, min_raise_increment=None,
                opponent_checked=False, iterations=300, time_limit_s=0.4, chip=1.0,
                exploit_player=None, opponent_bias=None, exploit_weight=0.0,
                dtype=np.float32):
    """Solve the rest of the river from the current decision; returns a RiverSolution.

    strengths: int64 (1326,) from `evaluator.combo_values(board)`.
    ranges: (2, 1326) non-negative reach weights for players 0 and 1 (unnormalized
      is fine; board-blocked combos are ignored).
    actor: 0 or 1, the player to act now.
    pot: chips in the middle, including bets made on this street.
    bets: (2,) chips each player has put in on this street.
    stacks: (2,) chips each player has behind.
    raises_so_far: bets plus raises already made this street.
    bet_fractions: raise-to = current bet + fraction * (pot after calling).
    max_raises: cap on bets plus raises this street.
    min_raise_increment: minimum raise increment in chips (the last raise size, at
      least one big blind). Defaults to max(chips to call, 1).
    opponent_checked: True when the bets are level and the opponent has already
      checked this street, so a check ends the betting.
    iterations, time_limit_s: stop at whichever comes first; the time limit covers
      the whole call, including tree building and the final evaluation.
    chip: raise sizes are rounded to multiples of this (None for no rounding).
    exploit_player, opponent_bias, exploit_weight: optional opponent modeling in the
      style of a restricted Nash response. With exploit_player set and
      exploit_weight p > 0, the first half of the budget solves the game normally;
      the opponent's average strategy, tilted by `opponent_bias` (logit offsets for
      "fold", "passive" = check/call, "aggressive" = bet/raise), becomes a fixed
      model m. The second half continues CFR with the opponent playing
      (1 - p) * (their regret-matched strategy) + p * m at each of their decisions,
      and the hero's strategy is averaged over that half only. The mixture is per
      decision rather than once at the root as in the original RNR paper; on the
      river, where the opponent has few decisions left, the two are close. With
      p == 0 the result equals the plain solve.
    dtype: float32 (default) is faster and accurate enough; float64 is available.
    """
    t0 = time.perf_counter()
    solver = RiverSolver(strengths, ranges, actor, pot, bets, stacks, raises_so_far,
                         opponent_checked, bet_fractions, max_raises, min_raise_increment,
                         chip, dtype)
    weight = float(exploit_weight or 0.0)
    if exploit_player is not None and int(exploit_player) not in (0, 1):
        raise ValueError("exploit_player must be 0, 1 or None")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("exploit_weight must be in [0, 1]")
    restricted = exploit_player is not None and weight > 0
    phase1 = None
    phase1_iterations = None
    if restricted:
        half_time = None if time_limit_s is None else 0.5 * float(time_limit_s)
        solver.run((int(iterations) + 1) // 2, half_time, start_time=t0, reserve_iters=1.0)
        phase1_iterations = solver.iterations
        phase1 = solver.evaluate()
        solver.restrict(exploit_player, opponent_bias, weight)
        solver.run(int(iterations) - phase1_iterations, time_limit_s, start_time=t0)
    else:
        solver.run(iterations, time_limit_s, start_time=t0)
    sigmas = solver.average_sigmas()
    report = solver.evaluate(sigmas)
    solver.elapsed_s = time.perf_counter() - t0
    result = RiverSolution(solver, report, sigmas)
    if exploit_player is not None:
        opp = int(exploit_player)
        hero = 1 - opp
        eq = phase1 if phase1 is not None else report
        result.exploit_player = opp
        result.hero = hero
        result.exploit_weight = weight
        result.opponent_bias = dict(opponent_bias or {})
        result.hero_ev_vs_model = float(report["ev"][hero])
        result.hero_ev_vs_best_response = float(solver.pot - report["br_value"][opp])
        result.hero_equilibrium_ev = float(eq["ev"][hero])
        result.hero_exploitability = result.hero_equilibrium_ev - result.hero_ev_vs_best_response
        result.hero_exploitability_frac = result.hero_exploitability / solver.pot
        result.equilibrium_exploitability_frac = float(eq["exploitability_frac"])
        result.phase1_iterations = solver.iterations if phase1_iterations is None else phase1_iterations
    return result


def exploitability(solution):
    """Best-response values and exploitability for a RiverSolution or RiverSolver.

    Uses the solver's current average strategies (a restricted player's mixed with
    its model). Returns a dict: `br_value` (2,), `ev` (2,), `combo_ev` (2, 1326),
    `nash_conv` (br_value.sum() - pot, chips), `exploitability` (half of that,
    chips) and `exploitability_frac` (exploitability / pot).
    """
    solver = solution.solver if isinstance(solution, RiverSolution) else solution
    return solver.evaluate()
