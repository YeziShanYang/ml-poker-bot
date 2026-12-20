# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Preflop expected-value planner against one or two opponents, at 13-50 big blinds.

For each plan (call, a normal raise, all in) it predicts how opponents respond with the
fitted models, then scores every outcome in tournament prize points:

1. **Who calls.** `jam_call_model.json` is a logistic regression for P(call) given the price
   (cost / stack, pot odds), stack depth and players left. A player who already raised or
   called holds a narrower range, so by Bayes' rule on nested ranges their conditional
   continue rate is P(call) / P(in range so far), capped at 1.
2. **All-fold rate for opens.** `open_fold_model.json` predicts P(everyone folds) to our
   open from our hand, stacks and table; it is capped by the Wilson lower bound of its
   held-out calibration bin, so an over-confident fold prediction cannot justify a raise.
3. **Re-jams over a single open** use the population fold-out rate measured by stack depth
   and position (`responses.rejam_fold_rate`), and rescale each caller's hazard to match it.
4. **Showdown value.** Our equity against each caller's range comes from the precomputed
   bucket-equity matrix; side pots are settled exactly in both win and loss orders.

The plan with the highest expected prize equity wins, if it beats folding.
"""

import itertools
import math

from poker_agent_sdk import Action

from .. import memory
from ..payouts import prize_equity
from ..table import big_blind, effective_stack_bb, opponents_in_hand, pays_beyond_third
from .opening import OPEN_SIZE_BB
from .responses import call_probability, open_fold_probability, rejam_fold_rate
from .strength import equity_vs_top, percentile


def _ledger(state):
    """Chips paid this hand, current street bets, and who raised or called (in order)."""
    size = max(s.seat for s in state.seats) + 1
    stack = [0] * size
    paid = [0] * size
    for s in state.seats:
        stack[s.seat] = s.stack
    street_bets = [0] * size
    raise_levels = {}
    callers_seen = set()
    raise_count = 0
    for e in state.history:
        if e.seat is None:
            continue
        if e.kind in ("ante", "blind", "call", "raise"):
            cost = max(0, e.amount - street_bets[e.seat]) if e.kind == "raise" else e.amount
            paid[e.seat] += cost
            if e.kind != "ante":
                street_bets[e.seat] += cost
        if e.kind == "raise":
            raise_count += 1
            raise_levels[e.seat] = raise_count
        elif e.kind == "call":
            callers_seen.add(e.seat)
    return stack, paid, street_bets, raise_levels, callers_seen, raise_count


def _range_priors(stats, opponents, raise_levels, callers_seen, bb):
    """Top fraction of hands each opponent can still hold, given their action this hand."""
    priors = []
    for s in opponents:
        vpip, pfr, _ = memory.tendencies(stats, s.seat)
        if s.seat in raise_levels:
            level = raise_levels[s.seat]
            r = pfr * (1.2 if level == 1 else .35 if level == 2 else .2)
            if s.status == "all_in":
                r = max(r, min(.5, .12 + 1.6 / max(1., (s.stack + s.bet) / bb)))
            r = max(.025, min(.7, r))
        elif s.seat in callers_seen:
            r = max(.025, min(1., vpip - pfr))
        else:
            r = 1.
        priors.append(r)
    return priors


def choose(state, stats, hero, normal):
    legal = state.can("raise")
    if legal is None or pays_beyond_third(state):
        return normal
    opponents = opponents_in_hand(state)
    if not 1 <= len(opponents) <= 2:
        return normal
    bb = big_blind(state)
    effective = effective_stack_bb(hero, opponents, bb)
    facing_raise = any(e.kind == "raise" for e in state.history)
    if not 13 < effective <= (50 if facing_raise else 30):
        return normal

    h = state.seat
    stack, paid, street_bets, raise_levels, callers_seen, raise_count = _ledger(state)
    priors = _range_priors(stats, opponents, raise_levels, callers_seen, bb)
    initial = [a + b for a, b in zip(stack, paid)]
    payouts = state.config.payouts

    # Folding is worth our prize equity once some opponent takes the pot.
    fold_values = []
    for s in opponents:
        settled = stack[:]
        settled[s.seat] += state.pot
        fold_values.append(prize_equity(settled, h, payouts, initial))
    folded = max(fold_values)
    p = percentile(state.cards)

    # Candidate plans: the normal raise size, all in, and calling if the baseline called.
    if normal.kind == "raise":
        ordinary = normal.amount
    elif raise_count:
        ordinary = max(legal.min_amount, 3 * max(street_bets))
    else:
        ordinary = int(max(OPEN_SIZE_BB * bb, hero.bet + state.to_call + bb))
    ordinary = max(legal.min_amount, min(legal.max_amount, ordinary))
    plans = [("raise", ordinary), ("raise", legal.max_amount)]
    if normal.kind == "call" and state.can("call"):
        plans.insert(0, ("call", hero.bet + min(state.to_call, hero.stack)))
    plans = list(dict.fromkeys(plans))

    best = normal
    best_value = folded
    for kind, target in plans:
        added = target - hero.bet
        costs = []
        calls = []
        equities = []
        for i, s in enumerate(opponents):
            cost = min(max(0, target - s.bet), s.stack)
            costs.append(cost)
            if s.status == "all_in" or cost == 0:
                calls.append(1.)
                equities.append(equity_vs_top(p, priors[i]))
                continue
            q = call_probability(state, s, cost, added, bb)
            calls.append(min(1., q / priors[i]))
            equities.append(equity_vs_top(p, min(q, priors[i])))

        if (kind == "raise" and target == legal.max_amount and raise_count == 1
                and not callers_seen and all(s.status == "active" for s in opponents)):
            opener = next((s for s in opponents if s.seat in raise_levels), None)
            if opener is not None and opener.bet <= .30 * (opener.stack + opener.bet):
                # Re-jam over one open: match the measured fold-out rate for this depth and
                # position, keeping each opponent's relative call hazard from the model.
                old_calls = [max(.01, min(.95, q)) for q in calls]
                old_fold = math.prod(1 - q for q in old_calls)
                target_fold = rejam_fold_rate(state, effective, opponents, opener.seat)
                scale = math.log(target_fold) / math.log(old_fold)
                calls = [1 - (1 - q) ** scale for q in old_calls]
                equities = [equity_vs_top(p, max(.01, r * q)) for r, q in zip(priors, calls)]

        # Probability of each subset of opponents calling (bit i set = opponent i calls).
        probabilities = []
        for subset in range(1 << len(opponents)):
            probability = 1.
            for i, q in enumerate(calls):
                probability *= q if subset & (1 << i) else 1 - q
            probabilities.append(probability)
        if kind == "raise" and target != legal.max_amount and not raise_count and not callers_seen:
            # An open: replace P(all fold) with the open-fold model, rescaling the rest.
            all_fold = open_fold_probability(state, hero, opponents, added, bb)
            old = probabilities[0]
            probabilities = [all_fold] + [q * (1 - all_fold) / max(1e-12, 1 - old) for q in probabilities[1:]]

        value = 0.
        for subset, probability in enumerate(probabilities):
            if not probability:
                continue
            callers = [i for i in range(len(opponents)) if subset & (1 << i)]
            if not callers:
                won = stack[:]
                won[h] += state.pot
                value += probability * prize_equity(won, h, payouts, initial)
                continue
            value += probability * _showdown_value(
                h, opponents, callers, costs, equities, stack, paid, added, payouts, initial)
        if value > best_value:
            best_value = value
            best = Action.call() if kind == "call" else Action.raise_to(target)
    return best


def _showdown_value(h, opponents, callers, costs, equities, stack, paid, added, payouts, initial):
    """Prize equity when `callers` call: exact side pots, a conservative joint win chance."""
    funded = paid[:]
    funded[h] += added
    remaining = stack[:]
    remaining[h] -= added
    for i in callers:
        s = opponents[i].seat
        funded[s] += costs[i]
        remaining[s] -= costs[i]
    levels = sorted({v for v in funded if v > 0})

    def settlement(priority):
        """Award each side-pot layer to the first eligible seat in `priority` order."""
        final = remaining[:]
        previous = 0
        for level in levels:
            amount = (level - previous) * sum(v >= level for v in funded)
            previous = level
            winner = next((s for s in priority if funded[s] >= level), None)
            if winner is not None:
                final[winner] += amount
        return prize_equity(final, h, payouts, initial)

    ids = [opponents[i].seat for i in callers]
    win = settlement([h] + ids)
    lose = min(settlement(list(order) + [h]) for order in itertools.permutations(ids))
    # Bonferroni lower bound on beating every caller, instead of multiplying equities.
    q = max(0., sum(equities[i] for i in callers) - len(callers) + 1)
    return q * win + (1 - q) * lose
