# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Safe heads-up river re-solve: never more exploitable than the policy, whatever the opponent's range.

The plain re-solve (`river_solver.solve_river`) needs the opponent's range, and the range
model's read is too far off for it to help. A safe re-solve instead takes, for every combo the
opponent could hold, the value that combo can get against our blueprint (the heads-up policy's
own strategy for the rest of the river) by best-responding to it, and only accepts strategies
that give no combo more than that. Every opponent range then gets no more against the
re-solved strategy than against the policy, so the re-solve cannot be worse in the worst case.

Steps (`safe_resolve`):
1. The tree: the rest of the river from our decision with the policy's raise sizes
   (`nlhe.actions.FRACTIONS`) and all-in, so the policy's strategy is defined on it.
2. The blueprint: the policy's probabilities (`hand_probs`, the distribution it samples from)
   for every combo of our range at every one of our decision nodes the policy can reach.
   Raise sizes above the tree's raise cap fold into call.
3. Alternative values: each opponent combo's best-response value against the blueprint,
   given our range (our range by Bayes over our own pipeline, `nlhe.own_range`).
4. The gadget, then DCFR on the river tree:
   - "maxmargin" (Moravcik et al. 2016): the opponent picks which combo to enter with,
     scored by how much more than its alternative value it gets; we maximise the smallest
     margin, so every combo's margin rises when the blueprint leaves room. Needs no
     opponent weights at all.
   - "resolve" (the CFR-D re-solving gadget, Burch et al. 2014): each opponent combo chooses
     between its alternative value and entering. `weights` (any positive weights, e.g.
     uniform, or the read mixed with uniform) only decide which of the safe strategies is
     found; safety holds for any positive weights.
5. The safety check: the re-solved strategy's best-response value for every opponent combo,
   against the alternative values (margins >= 0 up to convergence).

Units: values are chips relative to the start of the solve, counterfactual in our range
(divide by the compatible part of our range for a per-combo expectation).
"""

import copy
import time

import numpy as np

from . import cards as C
from .actions import FRACTIONS
from .river_solver import DECISION, RAISE, RiverSolver

GADGETS = ("maxmargin", "resolve")
REACH_SKIP = 1e-6  # our combos below this share of the largest reach at a node get no blueprint row


class SafeRiverSolver(RiverSolver):
    """DCFR on the river tree with a re-solving gadget at the root for the opponent (player 1).

    Player 0 is us, acting at the root with range `ours`. `blueprint` maps each of our level
    indices to its (edges, width) strategy array in the solver's combo order. `alt` holds the
    opponent's alternative values (width,), counterfactual in our range."""

    def __init__(self, strengths, ours, pot, bets, stacks, raises_so_far=0, opponent_checked=False,
                 fractions=FRACTIONS, max_raises=3, min_raise_increment=None, chip=1.0, dtype=np.float64):
        live = np.asarray(strengths) >= 0
        ranges = np.stack([np.where(live, ours, 0.0), live.astype(float)])
        super().__init__(strengths, ranges, 0, pot, bets, stacks, raises_so_far, opponent_checked, fractions,
                         max_raises, min_raise_increment, chip, dtype)
        self.gadget = None

    # ---- blueprint and best responses

    def hero_levels(self):
        return self.levels_of[0]

    def full_sigmas(self, hero):
        """A strategy list over all levels: `hero` ({level: array}) at ours, uniform at the opponent's."""
        out = []
        for li, lev in enumerate(self.levels):
            if lev.actor == 0:
                out.append(hero[li])
            else:
                out.append(np.repeat(lev.uniform[:, None], self.width, axis=1).astype(self.dtype))
        return out

    def best_response_values(self, hero):
        """(n,) each opponent combo's best-response value against our strategy `hero` ({level: array})."""
        sig = self.full_sigmas(hero)
        reach = np.zeros_like(self.reach[0])
        self._forward(0, sig, reach)
        self._terminal(1, reach)
        v = self._backward(1, "max", sig)
        return v[0, :self.n].astype(np.float64).copy()

    def per_combo(self, values):
        """Counterfactual values (n,) as chips per opponent combo (divided by our compatible mass)."""
        mass = self.root_compat[1]
        return np.where(mass > 0, values / np.where(mass > 0, mass, 1.0), 0.0)

    # ---- the gadget

    def set_gadget(self, kind, alt, weights=None):
        if kind not in GADGETS:
            raise ValueError(f"gadget must be one of {GADGETS}")
        n = self.n
        self.gadget = kind
        self.alt = np.asarray(alt, dtype=np.float64)[:n]
        if kind == "maxmargin":
            self.g_regret = np.zeros(n)
            self.g_reach = np.full(n, 1.0 / n)
        else:
            w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)[:n]
            if np.any(w <= 0):
                raise ValueError("re-solve gadget weights must be positive for every combo")
            self.g_weights = w / w.sum()
            self.g_follow = np.zeros(n)
            self.g_stop = np.zeros(n)
            self.g_reach = 0.5 * self.g_weights
        self._set_opponent_root()

    def _set_opponent_root(self):
        self.ranges[1, :self.n] = self.g_reach
        self.ranges[1, self.n:] = 0
        self._forward(1, self.play, self.reach[1])

    def _gadget_update(self, root_values, pw, nw):
        u = root_values[:self.n].astype(np.float64)
        if self.gadget == "maxmargin":
            gain = u - self.alt
            reg = self.g_regret
            reg += gain - float(np.dot(self.g_reach, gain))
            reg *= np.where(reg > 0, pw, nw)
            pos = np.maximum(reg, 0.0)
            total = pos.sum()
            self.g_reach = pos / total if total > 0 else np.full(self.n, 1.0 / self.n)
        else:
            f = self.g_reach / self.g_weights
            ev = f * u + (1 - f) * self.alt
            self.g_follow += u - ev
            self.g_stop += self.alt - ev
            self.g_follow *= np.where(self.g_follow > 0, pw, nw)
            self.g_stop *= np.where(self.g_stop > 0, pw, nw)
            a, b = np.maximum(self.g_follow, 0.0), np.maximum(self.g_stop, 0.0)
            f = np.where(a + b > 0, a / np.where(a + b > 0, a + b, 1.0), 0.5)
            self.g_reach = self.g_weights * f

    def _iterate(self, t):
        if self.gadget is None:
            return super()._iterate(t)
        cast = self.dtype.type
        pw = cast(t ** self.alpha / (t ** self.alpha + 1.0))
        nw = cast(t ** self.beta / (t ** self.beta + 1.0))
        w = cast(float(t) ** self.gamma)
        for p in (0, 1):
            self._terminal(p, self.reach[1 - p])
            v = self._backward(p, "sigma", self.play)
            own = self.reach[p]
            for li in self.levels_of[p]:
                lev = self.levels[li]
                reg = self.regret[li]
                self.strat_sum[li] += w * own[lev.lo:lev.hi]
                reg += v[lev.lo:lev.hi]
                reg -= v[lev.dec_rep]
                reg *= np.where(reg > 0, pw, nw)
                self.sigma[li] = self._match(reg.copy(), lev)
                self.play[li] = self.sigma[li]
            if p == 0:
                self._forward(0, self.play, own)
            else:
                self._gadget_update(v[0], float(pw), float(nw))
                self._set_opponent_root()

    def hero_average(self):
        avg = self.average_sigmas()
        return {li: avg[li] for li in self.levels_of[0]}


# ------------------------------------------------------------------------------- tree and blueprint

def tree_args(o):
    """solve_river-style arguments for our decision `o` (we are player 0 and act at the root)."""
    opp = [s for s in o.active if s != o.seat][0]
    increment = o.min_raise - o.current_bet if o.current_bet > 0 else o.bb
    level = o.bets[o.seat] == o.bets[opp]
    return dict(pot=o.pot, bets=(o.bets[o.seat], o.bets[opp]), stacks=(o.stacks[o.seat], o.stacks[opp]),
                raises_so_far=o.raises_street, opponent_checked=level and opp in o.acted_street,
                min_raise_increment=max(1, increment))


def node_paths(solver):
    """{decision node id: [(player, action descriptor), ...] from the root}."""
    paths = {0: []}
    for i, nd in enumerate(solver.nodes):
        if nd["kind"] != DECISION:
            continue
        for act, child in zip(nd["actions"], nd["children"]):
            paths[child] = paths[i] + [(nd["actor"], act)]
    return paths


def edge_map(solver, node_id, o, n_actions):
    """For each abstract policy action, the tree edge (index into the node's actions) it plays, or -1."""
    from .actions import to_chipzen
    from .features import legal_mask
    nd = solver.nodes[node_id]
    actor = nd["actor"]
    kinds = [a[0] for a in nd["actions"]]
    raise_edges = [(k, solver.nodes[c]["bets"][actor]) for k, (a, c) in
                   enumerate(zip(nd["actions"], nd["children"])) if a[0] == RAISE]
    passive = next(k for k, kind in enumerate(kinds) if kind in ("check", "call"))
    fold = next((k for k, kind in enumerate(kinds) if kind == "fold"), passive)
    cap = max((x for _, x in raise_edges), default=None)
    mask = legal_mask(o)
    out = np.full(n_actions, -1)
    for a in range(min(n_actions, len(mask))):
        if not mask[a]:
            continue
        kind, amount = to_chipzen(o, a)
        if kind == "fold":
            out[a] = fold
        elif kind in ("check", "call") or not raise_edges:
            out[a] = passive
        else:
            amount = min(int(amount), o.max_raise)
            target = cap if amount >= cap else amount
            k = min(raise_edges, key=lambda e: abs(np.log(max(1.0, e[1])) - np.log(max(1.0, target))))[0]
            out[a] = k
    return out


def blueprint(solver, hand, hero_seat, bb, probs_fn, n_actions):
    """({our level: (edges, width) strategy}, number of nodes scored): the policy's strategy at our
    decision nodes, from `probs_fn(view, holes) -> (N, n_actions)` (the distribution it samples from).

    `hand` is the engine at the root decision. Nodes the policy cannot reach get uniform rows, and so
    do our combos with negligible reach at a node (they do not affect any value)."""
    from .obs import observe
    from chipzen import GameState
    order = solver.order
    n = solver.n
    paths = node_paths(solver)
    reach_of = {0: solver.ranges[0, :n].astype(np.float64)}
    hero = {}
    scored = 0
    opp_seat = next(s for s in hand.live if s != hero_seat)
    for li, lev in enumerate(solver.levels):
        if lev.actor == 0:
            arr = np.repeat(lev.uniform[:, None], solver.width, axis=1).astype(solver.dtype)
        for k, node_id in enumerate(lev.dec):
            node_id = int(node_id)
            nd = solver.nodes[node_id]
            reach = reach_of.get(node_id)
            if reach is None:
                continue
            if lev.actor == 1:
                for child in nd["children"]:
                    reach_of[child] = reach
                continue
            start, count = int(lev.starts[k]), int(lev.counts[k])
            live = reach > REACH_SKIP * max(reach.max(), 1e-300)
            if not live.any():
                continue
            h = copy.deepcopy(hand)
            for player, (kind, amount) in paths[node_id]:
                h.act(hero_seat if player == 0 else opp_seat, kind, amount)
            gs = GameState.from_turn_request(h.request(hero_seat), your_seat=hero_seat, dealer_seat=h.dealer)
            o = observe(gs, bb)
            p = probs_fn(o, C.COMBOS[order[live]])
            edges = edge_map(solver, node_id, o, p.shape[1])
            strat = np.zeros((count, int(live.sum())))
            for a in range(p.shape[1]):
                if edges[a] >= 0:
                    strat[edges[a]] += p[:, a]
            total = strat.sum(axis=0)
            strat = np.where(total > 0, strat / np.where(total > 0, total, 1.0), 1.0 / count)
            arr[start:start + count, np.flatnonzero(live)] = strat
            scored += 1
            for e, child in enumerate(nd["children"]):
                r = np.zeros(n)
                r[live] = reach[live] * strat[e]
                if r.max() > 0:
                    reach_of[child] = r
        if lev.actor == 0:
            hero[li] = arr
    return hero, scored


class SafeResolve:
    """Blueprint and alternative values at one river decision, then any number of gadget solves.

    `o` is our decision, `hand` the engine there (`ranges.replay_hand`), `ours` our range (1,326
    weights), `probs_fn(view, holes)` the policy's sampled distribution for many holes at one of our
    decisions (`nlhe.hand_probs`), `n_actions` its width."""

    def __init__(self, o, hand, ours, probs_fn, n_actions, max_raises=3, fractions=FRACTIONS,
                 dtype=np.float64):
        from . import evaluator as E
        t0 = time.perf_counter()
        self.o = o
        self.args = dict(fractions=fractions, max_raises=max_raises, dtype=dtype, **tree_args(o))
        self.strengths = E.combo_values(list(o.board))
        self.ours = np.where(self.strengths >= 0, np.asarray(ours, dtype=np.float64), 0.0)
        base = SafeRiverSolver(self.strengths, self.ours, **self.args)
        self.base = base
        self.blueprint, self.nodes_scored = blueprint(base, hand, o.seat, o.bb, probs_fn, n_actions)
        self.alt = base.best_response_values(self.blueprint)
        self.seconds = {"blueprint": time.perf_counter() - t0}

    def run(self, gadget="maxmargin", weights=None, iterations=400, time_limit_s=None):
        """Solve with `gadget`; returns root actions, our root strategy (actions x 1326), per-combo
        margins in chips (alternative minus re-solved best-response value; `covered` marks combos
        with some compatible part of our range) and the solve time."""
        t0 = time.perf_counter()
        solver = SafeRiverSolver(self.strengths, self.ours, **self.args)
        w = None if weights is None else np.asarray(weights, dtype=np.float64)[solver.order]
        solver.set_gadget(gadget, self.alt, w)
        solver.run(iterations, time_limit_s, start_time=t0)
        avg = solver.hero_average()
        cbv = solver.best_response_values(avg)
        margin = np.zeros(C.N_COMBOS)
        margin[solver.order] = solver.per_combo(self.alt) - solver.per_combo(cbv)
        covered = np.zeros(C.N_COMBOS, dtype=bool)
        covered[solver.order] = solver.root_compat[1] > 0
        return {
            "actions": list(solver.nodes[0]["actions"]), "strategy": solver.node_strategy(0, solver.full_sigmas(avg)),
            "margin": margin, "covered": covered, "solver": solver, "seconds": time.perf_counter() - t0,
            "iterations": solver.iterations,
        }

    def blueprint_root(self):
        return self.base.node_strategy(0, self.base.full_sigmas(self.blueprint))


def safe_resolve(o, hand, ours, probs_fn, n_actions, gadget="maxmargin", weights=None, iterations=400,
                 max_raises=3, fractions=FRACTIONS):
    """One safe re-solve at our river decision (see `SafeResolve`)."""
    sr = SafeResolve(o, hand, ours, probs_fn, n_actions, max_raises, fractions)
    out = sr.run(gadget, weights, iterations)
    out["nodes_scored"] = sr.nodes_scored
    out["seconds"] = {"blueprint": sr.seconds["blueprint"], "solve": out["seconds"],
                      "total": sr.seconds["blueprint"] + out["seconds"]}
    return out
