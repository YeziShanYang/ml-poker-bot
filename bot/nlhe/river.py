# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up river play from a re-solve: ranges from the betting, CFR over the rest.

`RiverPlayer.decide` runs on our river decisions when exactly two players are in
the hand:

1. Both ranges come from `ranges.RangeEstimator` (Bayes over the transformer's
   action probabilities; the opponent's tilted by their match tendencies).
2. `river_solver.solve_river` solves the remaining river betting from the current
   decision. The opponent is modelled as a restricted Nash response: with weight
   p they play their equilibrium strategy tilted by the same tendency offsets,
   otherwise they play soundly. p grows with the number of hands observed
   (`EXPLOIT_MAX * confidence`), so early in a match the solve is close to an
   equilibrium of the subgame and later it leans toward the counter-strategy.
3. We play the solved strategy's row for our actual hand, sampling its mixed
   action (actions under 3% dropped).

`warm` fills the range cache on earlier streets so most of the river budget is
left for solving. Any failure returns None and the caller keeps the policy's
action. What the result is: an approximate equilibrium (or restricted response)
of an abstracted river subgame given model-derived ranges, without a safety
gadget; see the limitations in `river_solver`.
"""

import time

import numpy as np

from . import cards as C
from . import evaluator as E
from .ranges import RangeEstimator, tendency_bias
from .river_solver import solve_river

EXPLOIT_MAX = 0.85  # a restricted Nash response barely moves below ~0.6 (toy game); p = max * confidence
PRUNE = 0.03
SOLVE_SHARE = 0.45  # share of the remaining budget reserved for the solve
BET_FRACTIONS = (0.5, 1.0)


def _hand_key(o):
    return (tuple(o.start_stacks), o.dealer, o.hole, tuple(o.board[:3]))


def _sampled_share(strategy, k):
    """Per combo, the chance action k is played once actions under PRUNE are dropped, as for our hand."""
    p = np.where(strategy >= PRUNE, strategy, 0.0)
    total = p.sum(axis=0)
    p = np.where(total > 0, p / np.where(total > 0, total, 1.0), strategy)
    return p[k]


class RiverPlayer:
    def __init__(self, policy):
        self.policy = policy
        self.ranges = RangeEstimator(policy)
        self.opponent_from_model = False  # set when a range model supplies the opponent's range
        # Fixed-work mode (for reproducible evaluation): ignore the clock, score every
        # past decision and run exactly this many solver iterations.
        self.fixed_iterations = None
        self.last = None  # diagnostics from the most recent solve

    def warm(self, o, tracker, small_blind, ante, deadline):
        """Score the betting so far on the flop or turn, within `deadline`."""
        if len(o.active) != 2:
            return
        self.ranges.reset(_hand_key(o))
        opp = [s for s in o.active if s != o.seat][0]
        seats = [o.seat] if self.opponent_from_model else [opp, o.seat]
        if self.fixed_iterations:
            deadline = None
        self.ranges.ranges(o, tracker, small_blind, ante, seats, deadline=deadline)

    def decide(self, o, tracker, small_blind, ante, deadline, opponent_range=None, own=None, fractions=None,
               exploit=True):
        """`opponent_range` (1,326 probabilities, e.g. from the range model) replaces the
        Bayes estimate of the opponent's range when given. `own` (1,326 weights, from
        `nlhe.own_range`) replaces the estimate of ours. `fractions` replaces BET_FRACTIONS,
        and exploit=False solves without the tendency tilt."""
        if len(o.active) != 2 or len(o.board) != 5:
            return None
        me = o.seat
        opp = [s for s in o.active if s != me][0]
        self.ranges.reset(_hand_key(o))
        now = time.perf_counter()
        range_deadline = None if self.fixed_iterations else now + (deadline - now) * (1 - SOLVE_SHARE)
        seats = ([] if own is not None else [me]) + ([] if opponent_range is not None else [opp])
        weights = self.ranges.ranges(o, tracker, small_blind, ante, seats, deadline=range_deadline) if seats else {}
        mine = own if own is not None else weights[me]
        theirs = opponent_range if opponent_range is not None else weights[opp]
        combo = C.COMBO_INDEX[o.hole[0], o.hole[1]]
        if mine[combo] <= 0 or theirs.sum() <= 0:
            return None
        rates_them = tracker.rates(opp)
        fold_bias, aggressive_bias = tendency_bias(rates_them, tracker.rates(me), 3)
        exploit = EXPLOIT_MAX * float(rates_them[-1]) if exploit else 0.0
        increment = o.min_raise - o.current_bet if o.current_bet > 0 else o.bb
        level = o.bets[me] == o.bets[opp]
        remaining = deadline - time.perf_counter()
        if remaining < 0.05 and not self.fixed_iterations:
            return None
        solution = solve_river(
            E.combo_values(list(o.board)),
            np.stack([mine, theirs]),
            actor=0,
            pot=o.pot,
            bets=(o.bets[me], o.bets[opp]),
            stacks=(o.stacks[me], o.stacks[opp]),
            raises_so_far=o.raises_street,
            bet_fractions=BET_FRACTIONS if fractions is None else tuple(fractions),
            min_raise_increment=max(1, increment),
            opponent_checked=level and opp in o.acted_street,
            iterations=self.fixed_iterations or 300,
            time_limit_s=None if self.fixed_iterations else max(0.05, remaining * 0.9),
            exploit_player=1 if exploit > 0.01 else None,
            opponent_bias={"fold": fold_bias, "passive": 0.0, "aggressive": aggressive_bias},
            exploit_weight=exploit if exploit > 0.01 else 0.0,
        )
        probs = np.asarray(solution.strategy[:, combo], dtype=float)
        p = np.where(probs >= PRUNE, probs, 0.0)
        p = p / p.sum() if p.sum() > 0 else probs / probs.sum()
        k = int(self.policy.rng.choice(len(p), p=p))
        kind, amount = solution.actions[k]
        self.last = {
            "iterations": solution.iterations, "seconds": solution.elapsed_s,
            "exploitability_frac": solution.exploitability_frac, "exploit_weight": exploit,
            "bias": (fold_bias, aggressive_bias), "action": (kind, amount),
            "column": _sampled_share(np.asarray(solution.strategy, dtype=float), k),
        }
        if kind == "raise":
            return "raise", int(amount)
        return kind, 0
