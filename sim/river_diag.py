# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up river re-solve diagnostic: range error against solving error.

Our heads-up bot (policy, range model, reads at the given equity deals; solver, all-in veto
and push/fold off) plays freezeouts on Chipzen's blind levels against a copy of itself or a
copy of a recorded bot (`--opponent clone:<key>`). Both strategies are known, so at every one
of our river decisions with two players in the hand the script computes:

- Exact ranges: Bayes over each player's own decision process at each of their earlier
  decisions (ours and a self-play opponent's through `nlhe.hand_probs`, both card orders, the
  distribution `Policy.choose` samples from; a copy's through its network, by action class).
- Estimates: ours from `ranges.RangeEstimator` (the transformer without its read inputs, as
  the earlier re-solve did); the opponent's from the range model's read at this decision
  ("read") or from `RangeEstimator` over our policy with their tendency tilt ("bayes").
- Root strategies for the hand actually held: the policy's, and `river_solver.solve_river`'s
  with several range sources and bet abstractions (`VARIANTS`).
- The value of each candidate first action for that hand, in big blinds: the opponent holds a
  combo from their exact range and plays their own strategy (exactly, over every combo); we
  continue with the policy after the first action. A strategy's value at the spot is its
  mixture over those, so differences between strategies are paired by spot and free of card
  luck. This scores the first action only (later decisions are the policy's for everyone).

    python sim/river_diag.py --models DIR --matches 40 --workers 9 --out spots.jsonl
    python sim/river_diag.py --models DIR --opponent clone:<key> --clone-model FILE ...
    python sim/river_diag.py --report spots.jsonl
"""

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PRUNE = 0.03
POLICY_FRACTIONS = (0.33, 0.75, 1.25, 2.0)
OLD_FRACTIONS = (0.5, 1.0)
# name: (our range, their range, bet fractions)
VARIANTS = {
    "old": ("estimate", "read", OLD_FRACTIONS),
    "exact_old_sizes": ("exact", "exact", OLD_FRACTIONS),
    "exact": ("exact", "exact", POLICY_FRACTIONS),
    "ours_exact_read": ("exact", "read", POLICY_FRACTIONS),
    "ours_exact_read_old_sizes": ("exact", "read", OLD_FRACTIONS),
    "ours_exact_bayes": ("exact", "bayes", POLICY_FRACTIONS),
    "ours_exact_pop": ("exact", "pop", POLICY_FRACTIONS),  # copy opponents only
    "ours_estimate_exact": ("estimate", "exact", POLICY_FRACTIONS),
}
# safe re-solves (nlhe.safe_resolve): name -> (gadget, root weights)
SAFE_VARIANTS = {
    "safe_maxmargin": ("maxmargin", None),
    "safe_resolve": ("resolve", None),         # uniform weights over the opponent's combos
    "safe_resolve_read": ("resolve", "read"),  # half the read, half uniform: safe, leaning toward the read
}
LIKE_FLOOR = 1e-3  # keeps Monte Carlo noise in recomputed features from ruling out the hand actually held
BRANCH_MIN = 0.003  # opponent branches below this share of the range-weighted probability are dropped
CLONE_EQUITY_SAMPLES = 256  # the copies' own Monte Carlo deals (field.clone_bot.EQUITY_SAMPLES)


def make_bot(models, seed, equity_samples):
    from bot import TransformerBot
    return TransformerBot(models=models, seed=seed, solver=False, summary=False, query=False, raise_prior=True,
                          equity_samples=equity_samples, seeded_features=True, tournament=False,
                          tournament_table=False, pushfold_bb=0)


class Recorder:
    """Every decision's hole-independent context, snapshotted when the bot evaluates its policy."""

    def __init__(self, bot):
        self.bot = bot
        self.hand = 0
        self.rows = []
        real_eval = bot.policy.evaluate
        real_start = bot.on_round_start

        def evaluate(o, opponent=None, reader=None, seats=None):
            out = real_eval(o, opponent, reader, seats=seats)
            opp = [s for s in o.live if s != o.seat]
            if len(opp) == 1:
                t = opp[0]
                self.rows.append({
                    "hand": self.hand, "o": o, "opponent": None if opponent is None else np.array(opponent),
                    "seats": copy.deepcopy(seats), "target": t,
                    "memory": tuple(x.copy() for x in bot.memory.tokens(t)),
                    "calib": bot.calibrator.weights(t).copy(),
                    "fourbets": tuple(bot.tracker.fourbets(t)) if bot.raise_prior else None,
                    "probs": out[0], "read": None if not out[3] else out[3].get(t),
                    "tracker": copy.deepcopy(bot.tracker) if o.street == 3 else None,
                })
            return out

        def on_round_start(message):
            self.hand += 1
            return real_start(message)

        bot.policy.evaluate = evaluate
        bot.on_round_start = on_round_start


class CloneRecorder:
    """Each decision of a copy (`field.clone_bot.CloneBot`) with what its features need."""

    def __init__(self, bot):
        from nlhe.obs import observe
        self.hand = 0
        self.rows = []
        real_decide = bot.decide
        real_start = bot.on_round_start

        def decide(state):
            o = observe(state, 0)
            self.rows.append({"hand": self.hand, "o": o, "start_bb": bot.start_bb or o.bb,
                              "hand_number": bot.hand_number})
            return real_decide(state)

        def on_round_start(message):
            self.hand += 1
            return real_start(message)

        bot.decide = decide
        bot.on_round_start = on_round_start


def legal(o, kind, amount):
    if kind == "raise" and "raise" in o.valid:
        return "raise", int(max(min(o.min_raise, o.max_raise), min(o.max_raise, int(amount))))
    if kind in ("check", "call"):
        return ("check", 0) if "check" in o.valid else ("call", 0)
    if kind == "fold" and "fold" in o.valid:
        return "fold", 0
    return ("check", 0) if "check" in o.valid else ("fold", 0)


def action_groups(o, n_actions):
    """{(kind, amount): [abstract actions that send it]} over the legal abstract actions."""
    from nlhe.actions import to_chipzen
    from nlhe.features import legal_mask
    mask = legal_mask(o)
    groups = {}
    for a in range(min(n_actions, len(mask))):
        if mask[a]:
            groups.setdefault(legal(o, *to_chipzen(o, a)), []).append(a)
    return groups


def sent(entry):
    kind, amount = entry["action"], int(entry["amount"])
    return (kind, amount) if kind == "raise" else (kind, 0)


class PolicyStrategy:
    """A transformer bot's strategy for any hole, from its recorded decision contexts."""

    def __init__(self, bot):
        self.bot = bot

    def probs(self, row, o, holes, rng, samples, both_orders=True):
        from nlhe.hand_probs import behavior, hand_probs
        p = hand_probs(self.bot.policy, o, holes, row["opponent"], row["seats"], self.bot.range_model,
                       row["memory"], row["calib"], row["fourbets"], rng, samples, both_orders=both_orders)
        return behavior(p, PRUNE)

    def groups(self, row, o):
        return action_groups(o, len(row["probs"]))

    def likelihood(self, row, taken, holes, rng, samples):
        acts = self.groups(row, row["o"]).get(taken)
        if not acts:
            return None
        return self.probs(row, row["o"], holes, rng, samples)[:, acts].sum(axis=1)


class CloneStrategy:
    """A copy's strategy for any hole: its network's action classes, sizes drawn as the copy draws them."""

    def __init__(self, bot, seed):
        self.bot = bot
        self.model = bot.model
        self.seed = seed

    def probs(self, row, o, holes, rng, samples, both_orders=True):
        from nlhe.opp_range import copy_probs
        return copy_probs(self.model, self.bot.bot, o, holes, row["start_bb"], row["hand_number"], rng,
                          CLONE_EQUITY_SAMPLES)

    def groups(self, row, o):
        """{(kind, amount): [classes]}; a raise class sends one size drawn as the copy would draw it."""
        from field.clone_bot import N_CLASSES, legal as legal_classes
        mask = legal_classes(o)
        rng = np.random.default_rng([self.seed, len(o.history), o.pot])
        helper = copy.copy(self.bot)
        helper.rng = rng
        out = {}
        for c in range(N_CLASSES):
            if mask[c]:
                a = helper.action(o, c)
                out.setdefault(legal(o, a.action, a.amount), []).append(c)
        return out

    def likelihood(self, row, taken, holes, rng, samples):
        from field.clone_bot import label
        o = row["o"]
        c = label(o, taken[0], taken[1])
        return self.probs(row, o, holes, rng, samples)[:, c]


def exact_range(strategy, rows, history, board, rng, samples):
    """Bayes weights over the 1,326 combos for the player whose decisions are `rows`, given the
    actions they actually took (history entries) and the final board."""
    from nlhe import cards as C
    live = ~C.blocked_mask(list(board))
    holes = C.COMBOS[live].astype(np.int64)
    w = np.ones(len(holes))
    for row in rows:
        like = strategy.likelihood(row, sent(history[len(row["o"].history)]), holes, rng, samples)
        if like is not None:
            w *= np.maximum(like, LIKE_FLOOR)
    out = np.zeros(C.N_COMBOS)
    out[live] = w
    return out


def estimated_ranges(bot, o, tracker, sb):
    """RangeEstimator's ranges for both seats (ours untilted, theirs tilted by their tendencies)."""
    from nlhe.ranges import RangeEstimator
    est = RangeEstimator(bot.policy)
    opp = [s for s in o.active if s != o.seat][0]
    w = est.ranges(o, tracker, sb, 0, [o.seat, opp])
    return w[o.seat], w[opp]


def normalized(w, blocked):
    w = np.where(blocked, 0.0, w)
    return w / w.sum() if w.sum() > 0 else w


def rebuild(rec, upto, sb):
    """The engine at history index `upto` of a recorded hand."""
    from nlhe.engine import Hand
    n = len(rec["start"])
    deck = [None] * (2 * n)
    for s, cs in rec["hole"].items():
        deck[2 * int(s)], deck[2 * int(s) + 1] = cs
    used = {c for c in deck if c is not None} | set(rec["full_board"])
    rest = [c for c in range(52) if c not in used]
    deck = [c if c is not None else rest.pop() for c in deck] + list(rec["full_board"]) + rest
    hand = Hand(rec["start"], rec["dealer"], sb, rec["bb"], 0, deck, rec["n"])
    for e in rec["history"][:upto]:
        if e["action"].startswith("post_"):
            continue
        hand.act(e["seat"], e["action"], e["amount"])
    return hand


def view_of(hand, seat, bb):
    from chipzen import GameState
    from nlhe.obs import observe
    gs = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
    return observe(gs, bb)


def payoff(hand, hero, opp, hero_hole, opp_holes, board):
    """Our result in chips (relative to the start of the hand) for each opponent combo at a finished hand."""
    from nlhe import evaluator as E
    c_h, c_o = hand.contrib[hero], hand.contrib[opp]
    if opp in hand.folded:
        return np.full(len(opp_holes), float(c_o))
    if hero in hand.folded:
        return np.full(len(opp_holes), -float(c_h))
    matched = float(min(c_h, c_o))
    mine = E.evaluate_one(list(hero_hole) + list(board))
    theirs = E.evaluate(np.concatenate([opp_holes, np.broadcast_to(np.array(board), (len(opp_holes), 5))], axis=1))
    return np.where(mine > theirs, matched, np.where(mine < theirs, -matched, 0.0))


class Walker:
    """Values of first actions at a river spot: the opponent plays their strategy over their exact
    range, we continue with the policy."""

    def __init__(self, hero_strategy, hero_row, opp_strategy, opp_row, hero, opp, hero_hole, opp_holes, opp_w,
                 board, bb, rng, samples, tree=None):
        self.hs, self.hr, self.os, self.orow = hero_strategy, hero_row, opp_strategy, opp_row
        self.hero, self.opp, self.hero_hole = hero, opp, tuple(hero_hole)
        self.opp_holes, self.opp_w, self.board, self.bb = opp_holes, opp_w, board, bb
        self.rng, self.samples = rng, samples
        self.nodes = 0
        # tree = (solver, full sigmas): we continue with that re-solved strategy wherever the betting is
        # on its tree (an opponent raise off the tree maps to the nearest size), else with the policy
        self.tree = tree
        self._strat = {}

    def tree_child(self, node, o, act):
        """The re-solve tree node an action at tree node `node` leads to, or None."""
        if self.tree is None or node is None:
            return None
        nd = self.tree[0].nodes[node]
        if nd.get("kind") != 0:  # not a decision
            return None
        keys = [legal(o, kind, amount) for kind, amount in nd["actions"]]
        if act in keys:
            return nd["children"][keys.index(act)]
        if act[0] != "raise":
            return None
        raises = [(k, a) for k, a in enumerate(keys) if a[0] == "raise"]
        if not raises:
            return None
        k = min(raises, key=lambda e: abs(np.log(max(1, e[1][1])) - np.log(max(1, act[1]))))[0]
        return nd["children"][k]

    def child(self, hand, seat, action):
        h = copy.deepcopy(hand)
        h.act(seat, action[0], action[1])
        return h

    def value(self, hand, reach, node=None):
        """(len(opp_holes),) our chips per opponent combo from this state; `reach` is the opponent's
        probability of reaching it per combo (for pruning only); `node` the re-solve tree node here."""
        if hand.done:
            return payoff(hand, self.hero, self.opp, self.hero_hole, self.opp_holes, self.board)
        seat = hand.actor
        o = view_of(hand, seat, self.bb)
        self.nodes += 1
        out = np.zeros(len(self.opp_holes))
        if seat == self.opp:
            p = self.os.probs(self.orow, o, self.opp_holes, self.rng, self.samples)
            mass = (self.opp_w * reach).sum()
            for act, classes in self.os.groups(self.orow, o).items():
                pc = p[:, classes].sum(axis=1)
                if (self.opp_w * reach * pc).sum() < BRANCH_MIN * mass:
                    continue
                out += pc * self.value(self.child(hand, seat, act), reach * pc, self.tree_child(node, o, act))
            return out
        o.hole = self.hero_hole
        if node is not None and self.tree is not None and self.tree[0].nodes[node].get("kind") == 0:
            if node not in self._strat:
                from nlhe import cards as C
                col = self.tree[0].node_strategy(node, self.tree[1])[:, C.COMBO_INDEX[self.hero_hole]]
                col = np.where(col >= PRUNE, col, 0.0)
                self._strat[node] = col / col.sum()
            nd = self.tree[0].nodes[node]
            for (kind, amount), child, pc in zip(nd["actions"], nd["children"], self._strat[node]):
                if pc > 0:
                    act = legal(o, kind, amount)
                    out += pc * self.value(self.child(hand, seat, act), reach, child)
            return out
        p = self.hs.probs(self.hr, o, np.array([self.hero_hole]), self.rng, self.samples, both_orders=False)[0]
        for act, classes in self.hs.groups(self.hr, o).items():
            pc = p[classes].sum()
            if pc > 0:
                out += pc * self.value(self.child(hand, seat, act), reach)
        return out

    def q(self, hand, action):
        o = view_of(hand, self.hero, self.bb)
        v = self.value(self.child(hand, self.hero, action), np.ones(len(self.opp_holes)),
                       self.tree_child(0 if self.tree is not None else None, o, action))
        return float((self.opp_w * v).sum() / self.opp_w.sum()) / self.bb


def solve(o, mine, theirs, fractions):
    from nlhe import evaluator as E
    from nlhe.river_solver import solve_river
    opp = [s for s in o.active if s != o.seat][0]
    increment = o.min_raise - o.current_bet if o.current_bet > 0 else o.bb
    level = o.bets[o.seat] == o.bets[opp]
    return solve_river(E.combo_values(list(o.board)), np.stack([mine, theirs]), actor=0, pot=o.pot,
                       bets=(o.bets[o.seat], o.bets[opp]), stacks=(o.stacks[o.seat], o.stacks[opp]),
                       raises_so_far=o.raises_street, bet_fractions=fractions, min_raise_increment=max(1, increment),
                       opponent_checked=level and opp in o.acted_street, iterations=300, time_limit_s=None)


def root_strategy(sol, o, combo):
    probs = np.asarray(sol.strategy[:, combo], dtype=float)
    p = np.where(probs >= PRUNE, probs, 0.0)
    p = p / p.sum() if p.sum() > 0 else probs / probs.sum()
    out = {}
    for k, (kind, amount) in enumerate(sol.actions):
        if p[k] > 0:
            key = legal(o, kind, amount)
            out[key] = out.get(key, 0.0) + float(p[k])
    return out, float(sol.exploitability_frac)


def spot_result(seed, rec, hero_rows, opp_rows, hero_bot, strategies, hero, sb, samples, opts=None):
    from nlhe import cards as C
    from nlhe.hand_probs import behavior
    row = hero_rows[-1]
    o = row["o"]
    rng = np.random.default_rng([seed, rec["n"], len(o.history)])
    opp = 1 - hero
    history = rec["history"]
    board = rec["full_board"]
    hero_hole = tuple(int(c) for c in o.hole)
    if row["read"] is None:
        return None
    t0 = time.perf_counter()
    est_ours, bayes_theirs = estimated_ranges(hero_bot, o, row["tracker"], sb)
    src = {
        ("ours", "exact"): exact_range(strategies[hero], hero_rows[:-1], history, board, rng, samples),
        ("theirs", "exact"): exact_range(strategies[opp], opp_rows, history, board, rng, samples),
        ("ours", "estimate"): est_ours,
        ("theirs", "read"): np.asarray(row["read"]),
        ("theirs", "bayes"): bayes_theirs,
    }
    if "pop" in strategies:  # Bayes over the copies' population vector: a model of an unknown recorded bot
        src["theirs", "pop"] = exact_range(strategies["pop"], opp_rows, history, board, rng, samples)
    t_ranges = time.perf_counter() - t0
    board_block = C.blocked_mask(list(board))
    hero_block = board_block | C.blocked_mask(list(hero_hole))
    opp_hole = tuple(int(c) for c in rec["hole"][opp])
    true_ours = C.COMBO_INDEX[hero_hole[0], hero_hole[1]]
    true_theirs = C.COMBO_INDEX[opp_hole[0], opp_hole[1]]
    ex_o = normalized(src["ours", "exact"], board_block)
    ex_t = normalized(src["theirs", "exact"], hero_block)
    stats = {"tv_ours": {}, "tv_theirs": {}, "ll_ours": {}, "ll_theirs": {}}
    for (side, name), w in src.items():
        n = normalized(w, board_block if side == "ours" else hero_block)
        stats[f"ll_{side}"][name] = float(math.log(max(n[true_ours if side == "ours" else true_theirs], 1e-12)))
        if name != "exact":
            stats[f"tv_{side}"][name] = float(np.abs((ex_o if side == "ours" else ex_t) - n).sum() / 2)
    b = behavior(np.asarray(row["probs"]), PRUNE)
    pol = {}
    for act, abstract in action_groups(o, len(row["probs"])).items():
        pc = float(b[abstract].sum())
        if pc > 0:
            pol[act] = pol.get(act, 0.0) + pc
    plays = {"policy": pol}
    exploit = {}
    opts = opts or {}
    t1 = time.perf_counter()
    for name, (ours, theirs, fractions) in VARIANTS.items():
        if ("theirs", theirs) not in src or (opts.get("variants") and name not in opts["variants"]):
            continue
        mine = np.where(board_block, 0.0, src["ours", ours])
        if mine[true_ours] <= 0:
            mine[true_ours] = 1e-6 * max(mine.max(), 1e-12)
        sol = solve(o, mine, np.where(hero_block, 0.0, src["theirs", theirs]), fractions)
        plays[name], exploit[name] = root_strategy(sol, o, true_ours)
    t_solve = time.perf_counter() - t1
    hand = rebuild(rec, len(o.history), sb)
    safety, safe_seconds, safe_trees = {}, {}, {}
    if opts.get("safe"):
        from nlhe.safe_resolve import SafeResolve
        sr = SafeResolve(o, hand, src["ours", "exact"],
                         lambda view, holes: strategies[hero].probs(row, view, holes, rng, samples),
                         len(row["probs"]))
        safe_seconds["blueprint"] = sr.seconds["blueprint"]
        safe_seconds["nodes"] = len(sr.base.nodes)
        safe_seconds["scored"] = sr.nodes_scored
        live_opp = ~board_block
        for name in opts["safe"]:
            gadget, weight = SAFE_VARIANTS[name]
            w = None
            if weight == "read":
                rd = normalized(src["theirs", "read"], hero_block)
                w = 0.5 * rd + 0.5 * live_opp / live_opp.sum()
            out = sr.run(gadget, w, opts.get("safe_iterations", 400))
            safe_seconds[name] = out["seconds"]
            plays[name], _ = root_strategy(_Root(out), o, true_ours)
            safe_trees[name] = (out["solver"], out["solver"].full_sigmas(out["solver"].hero_average()))
            ok = out["covered"] & ~hero_block
            m = out["margin"][ok] / rec["bb"]
            wt = ex_t[ok] / max(ex_t[ok].sum(), 1e-300)
            safety[name] = {"min": float(m.min()), "true": float(np.dot(wt, m)), "uniform": float(m.mean()),
                            "min_pot": float(m.min() * rec["bb"] / o.pot)}
    live = ~hero_block
    opp_holes = C.COMBOS[live].astype(np.int64)
    walker = Walker(strategies[hero], row, strategies[opp], opp_rows[-1], hero, opp, hero_hole, opp_holes,
                    src["theirs", "exact"][live], board, rec["bb"], rng, samples)
    actions = sorted({a for s in plays.values() for a in s})
    t2 = time.perf_counter()
    q = {a: walker.q(hand, a) for a in actions}
    t_walk = time.perf_counter() - t2
    ev = {name: sum(p * q[a] for a, p in s.items()) for name, s in plays.items()}
    for name in opts.get("safe_full", []):  # the re-solve also plays our later river decisions
        if name in safe_trees:
            full = Walker(strategies[hero], row, strategies[opp], opp_rows[-1], hero, opp, hero_hole, opp_holes,
                          src["theirs", "exact"][live], board, rec["bb"], rng, samples, tree=safe_trees[name])
            ev[name + "_full"] = sum(p * full.q(hand, a) for a, p in plays[name].items())
    return {
        "seed": seed, "hand": rec["n"], "idx": len(o.history), "hero": hero, "bb": rec["bb"],
        "pot_bb": o.pot / rec["bb"], "eff_bb": min(o.stacks[hero], o.stacks[opp]) / rec["bb"],
        "facing": o.to_call > 0, "q": {f"{k}:{v}": x for (k, v), x in q.items()},
        "strategies": {n: {f"{k}:{v}": x for (k, v), x in s.items()} for n, s in plays.items()},
        "ev": ev, "exploitability": exploit, "ranges": stats, "nodes": walker.nodes,
        "seconds": {"ranges": t_ranges, "solve": t_solve, "walk": t_walk}, "safety": safety,
        "safe_seconds": safe_seconds,
    }


class _Root:
    """A safe re-solve's root, shaped like a RiverSolution for `root_strategy`."""

    def __init__(self, out):
        self.strategy = out["strategy"]
        self.actions = out["actions"]
        self.exploitability_frac = float("nan")


def run_match(job):
    models, opponent, clone_model, seed, play_samples, samples, max_spots = job[:7]
    opts = job[7] if len(job) > 7 else {}
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, blinds_at, play_match
    hero_bot = make_bot(models, seed, play_samples)
    hero = seed % 2  # alternate seats across matches
    heroes = (hero,)
    if opponent == "self":
        opp_bot = make_bot(models, seed + 1, play_samples)
        if opts.get("both_seats"):  # both bots are heroes; the seed's bot sits in seat 0
            hero, heroes = 0, (0, 1)
        recorders = {hero: Recorder(hero_bot), 1 - hero: Recorder(opp_bot)}
        strategies = {hero: PolicyStrategy(hero_bot), 1 - hero: PolicyStrategy(opp_bot)}
    else:
        import os
        if clone_model:
            os.environ["CLONE_MODEL"] = clone_model
        from field.styles import make
        opp_bot = make(opponent, seed=seed + 1)
        recorders = {hero: Recorder(hero_bot), 1 - hero: CloneRecorder(opp_bot)}
        from field.clone_bot import POPULATION, CloneBot
        strategies = {hero: PolicyStrategy(hero_bot), 1 - hero: CloneStrategy(opp_bot, seed),
                      "pop": CloneStrategy(CloneBot(opp_bot.model, POPULATION, seed=seed), seed)}
    bots = [hero_bot, opp_bot] if hero == 0 else [opp_bot, hero_bot]
    m = play_match(bots, seed=seed, starting_stack=1000, small_blind=5, big_blind=10, max_hands=1000,
                   record=True, escalate_every=CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
    out = []
    for rec in m["hand_records"]:
        if len(rec["hole"]) != 2:
            continue
        sb, _ = blinds_at(rec["n"], 5, 10, CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
        rec["hole"] = {int(s): v for s, v in rec["hole"].items()}
        rows = {s: [r for r in recorders[s].rows if r["hand"] == rec["n"]] for s in (0, 1)}
        for h in heroes:
            for k, row in enumerate(rows[h]):
                o = row["o"]
                if o.street != 3 or len(o.active) != 2:
                    continue
                before = len(o.history)
                opp_rows = [r for r in rows[1 - h] if len(r["o"].history) < before]
                if not opp_rows:
                    continue
                me = recorders[h].bot
                try:
                    res = spot_result(seed, rec, rows[h][:k + 1], opp_rows, me, strategies, h, sb, samples, opts)
                except Exception as exc:  # noqa: BLE001 - one bad spot should not end the run
                    res = {"seed": seed, "hand": rec["n"], "error": repr(exc)}
                if res is not None:
                    res["opponent"] = opponent
                    out.append(res)
                if max_spots and len(out) >= max_spots:
                    return out
    return out


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"{len(rows)} spots from {len({(r.get('opponent'), r['seed']) for r in rows})} matches; {len(errors)} errors")
    if errors:
        print("first error:", errors[0]["error"])
    if not rows:
        return
    names = [n for n in rows[0]["ev"] if all(n in r["ev"] for r in rows)]

    def mean_se(x):
        x = np.asarray(x, dtype=float)
        return x.mean(), x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")

    print("\nValue of the first river action against the opponent's exact range and strategy, minus the"
          " policy's own action (big blinds per spot, 95% interval):")
    for subset, label in ((rows, "all"), ([r for r in rows if not r["facing"]], "first to act or checked to"),
                          ([r for r in rows if r["facing"]], "facing a bet")):
        if len(subset) < 2:
            continue
        print(f"  {label} ({len(subset)} spots, mean pot {np.mean([r['pot_bb'] for r in subset]):.1f} bb)")
        for n in names:
            if n == "policy":
                continue
            m, se = mean_se([r["ev"][n] - r["ev"]["policy"] for r in subset])
            if n not in subset[0]["strategies"]:  # a re-solve valued with its own later decisions
                print(f"    {n:28s} {m:+7.3f} ± {1.96 * se:.3f}   (the re-solve also plays our later river decisions)")
                continue
            changed = np.mean([max(abs(r["strategies"][n].get(k, 0) - r["strategies"]["policy"].get(k, 0))
                                   for k in set(r["strategies"][n]) | set(r["strategies"]["policy"])) > 0.25
                               for r in subset])
            print(f"    {n:28s} {m:+7.3f} ± {1.96 * se:.3f}   (action differs by >25% in {changed:.0%} of spots)")
    print("\nRanges: the true hand's mean log-probability (higher is better), and total variation from exact:")
    for side in ("ours", "theirs"):
        lls = {k: [r["ranges"][f"ll_{side}"][k] for r in rows if k in r["ranges"][f"ll_{side}"]]
               for k in rows[0]["ranges"][f"ll_{side}"]}
        tvs = {k: [r["ranges"][f"tv_{side}"][k] for r in rows if k in r["ranges"][f"tv_{side}"]]
               for k in (rows[0]["ranges"][f"tv_{side}"] if isinstance(rows[0]["ranges"][f"tv_{side}"], dict) else {})}
        print(f"  {side}: " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in lls.items())
              + ("; TV " + ", ".join(f"{k} {np.mean(v):.2f} (above 0.5: {np.mean(np.array(v) > 0.5):.0%})"
                                     for k, v in tvs.items()) if tvs else ""))
    safe = [n for n in (rows[0].get("safety") or {})]
    if safe:
        print("\nSafe re-solves against a best responder: margin = blueprint (policy) best-response value minus the"
              " re-solve's, per opponent combo, bb (positive: less exploitable; 95% intervals over spots):")
        for n in safe:
            sub = [r["safety"][n] for r in rows if n in (r.get("safety") or {})]
            for key, label in (("true", "weighted by the opponent's true range"), ("uniform", "uniform over combos")):
                m, se = mean_se([s[key] for s in sub])
                print(f"    {n:20s} {label:38s} {m:+7.3f} ± {1.96 * se:.3f}")
            mins = np.array([s["min_pot"] for s in sub])
            print(f"    {n:20s} smallest margin per spot: mean {np.mean([s['min'] for s in sub]):+.3f} bb, below"
                  f" -1% of the pot in {np.mean(mins < -0.01):.0%} of spots (worst {mins.min():+.3f} pots)")
        ss = [r["safe_seconds"] for r in rows if r.get("safe_seconds")]
        print("  seconds per spot: blueprint %.1f (%.0f tree nodes, %.0f of ours scored); " % (
            np.mean([s["blueprint"] for s in ss]), np.mean([s["nodes"] for s in ss]), np.mean([s["scored"] for s in ss]))
              + ", ".join(f"{n} {np.mean([s[n] for s in ss]):.1f}" for n in safe))
    sec = {k: round(float(np.mean([r["seconds"][k] for r in rows])), 1) for k in rows[0]["seconds"]}
    print(f"\nseconds per spot: {sec}; walk nodes {np.mean([r['nodes'] for r in rows]):.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="flat model folder: policy.npz, range.npz, tables.npz (heads-up policy)")
    ap.add_argument("--opponent", default="self", help="'self' or clone:<key> (one or more, comma-separated)")
    ap.add_argument("--clone-model", default=None, help="copy network for clone: opponents (default $CLONE_MODEL)")
    ap.add_argument("--matches", type=int, default=20, help="per opponent")
    ap.add_argument("--seed", type=int, default=5100)
    ap.add_argument("--equity-samples", type=int, default=2000, help="our bots' equity deals")
    ap.add_argument("--range-samples", type=int, default=500,
                    help="deals behind recomputed flop and turn equity features (river: exact)")
    ap.add_argument("--max-spots", type=int, default=0, help="per match (0: all)")
    ap.add_argument("--seeds", default=None, help="comma-separated match seeds (default: from --seed and --matches)")
    ap.add_argument("--variants", default=None, help="comma-separated VARIANTS to solve (default: all)")
    ap.add_argument("--safe", default="", help="comma-separated SAFE_VARIANTS to run (default: none)")
    ap.add_argument("--safe-iterations", type=int, default=400)
    ap.add_argument("--safe-full", default="",
                    help="SAFE_VARIANTS also valued with the re-solve playing our later river decisions")
    ap.add_argument("--both-seats", action="store_true",
                    help="self-play: score both bots' river decisions (the seed's bot in seat 0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.report:
        report(args.report)
        return
    opts = {"variants": args.variants.split(",") if args.variants else None,
            "safe": [s for s in args.safe.split(",") if s], "safe_iterations": args.safe_iterations,
            "safe_full": [s for s in args.safe_full.split(",") if s],
            "both_seats": args.both_seats}
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else \
        [args.seed + 101 * i for i in range(args.matches)]
    jobs = [(args.models, opp, args.clone_model, sd, args.equity_samples, args.range_samples, args.max_spots, opts)
            for sd in seeds for opp in args.opponent.split(",")]
    out = Path(args.out)
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as f:
        for res in pool.imap_unordered(run_match, jobs):
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{time.strftime('%H:%M:%S')} match done: {len(res)} spots", flush=True)
    report(out)


if __name__ == "__main__":
    main()
