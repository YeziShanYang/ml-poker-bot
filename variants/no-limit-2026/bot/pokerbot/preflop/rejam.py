# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Re-jams over a single open at full tables, and a cap on very deep all-ins.

Real-field data showed all-ins over a single open at 15-50 BB fold everyone out 74-78% of
the time and win 1.5-2.8 BB each, while deeper re-jams lost. `full_table_rejam` takes that
line when the expected prize equity beats folding, and `cap_deep_jam` turns any planned
all-in deeper than 50 BB into a normal-sized raise.
"""

import math

from poker_agent_sdk import Action

from .. import memory
from ..actions import check_or_fold
from ..payouts import prize_equity
from ..table import big_blind, effective_stack_bb, opponents_in_hand, pays_beyond_third
from .opening import OPEN_SIZE_BB
from .responses import call_probability, rejam_fold_rate
from .strength import equity_vs_top, percentile

DEEP_JAM_CAP_BB = 50


def full_table_rejam(state, stats, hero, normal):
    """All in over one open with 3-7 opponents, when it beats the baseline's call or fold."""
    legal = state.can("raise")
    if legal is None or normal.kind not in ("fold", "call") or pays_beyond_third(state):
        return normal
    opponents = opponents_in_hand(state)
    if not 3 <= len(opponents) <= 7 or any(s.status == "all_in" for s in opponents):
        return normal
    raises = [e for e in state.history if e.kind == "raise"]
    if len(raises) != 1 or any(e.kind == "call" for e in state.history):
        return normal
    opener = next((s for s in opponents if s.seat == raises[0].seat), None)
    if opener is None or opener.bet > .30 * (opener.stack + opener.bet):
        return normal
    bb = big_blind(state)
    effective = effective_stack_bb(hero, opponents, bb)
    if not 15 <= effective <= 50:
        return normal
    added = legal.max_amount - hero.bet
    if added != hero.stack:
        return normal
    strength = percentile(state.cards)
    _, opener_pfr, _ = memory.tendencies(stats, opener.seat)
    opening_range = max(.025, min(.30, opener_pfr * 1.2))
    # A high population fold rate does not justify jamming every hand: only hands that
    # would be inside the opener's own opening range.
    if strength < 1 - opening_range:
        return normal

    size = max(s.seat for s in state.seats) + 1
    stacks = [0] * size
    paid = [0] * size
    bets = [0] * size
    for s in state.seats:
        stacks[s.seat] = s.stack
    for e in state.history:
        if e.seat is not None and e.kind in ("ante", "blind", "call", "raise"):
            cost = max(0, e.amount - bets[e.seat]) if e.kind == "raise" else e.amount
            paid[e.seat] += cost
            if e.kind != "ante":
                bets[e.seat] += cost
    if sum(paid) != state.pot:
        return normal
    initial = [s + p for s, p in zip(stacks, paid)]
    h = hero.seat
    payouts = state.config.payouts

    calls = []
    priors = []
    costs = []
    sticky = False  # a known loose-passive caller at the table
    for s in opponents:
        vpip, pfr, _ = memory.tendencies(stats, s.seat)
        prior = max(.025, min(.7, pfr * 1.2)) if s.seat == opener.seat else 1.
        cost = min(s.stack, max(0, legal.max_amount - s.bet))
        q = call_probability(state, s, cost, added, bb)
        calls.append(max(.01, min(.95, q / prior)))
        priors.append(prior)
        costs.append(cost)
        row = stats.get("s", {}).get(str(s.seat), [])
        if len(row) == 5 and row[0] >= 8 and vpip > .5 and vpip - pfr > .3:
            sticky = True

    # The model supplies each player's relative call hazard; the measured rate for this
    # depth and position sets the overall fold-out. Scaling hazards (rather than only
    # replacing P(all fold)) also tightens each caller's conditional range.
    modeled = math.prod(1 - q for q in calls)
    observed = rejam_fold_rate(state, effective, opponents, opener.seat)
    foldout = min(modeled, observed) if sticky else observed
    scale = math.log(foldout) / math.log(modeled)
    calls = [1 - (1 - q) ** scale for q in calls]
    singles = [foldout * q / (1 - q) for q in calls]  # P(exactly this one player calls)
    # Two or more callers are scored as zero prize equity (a conservative bound), so skip
    # the jam when they are likely.
    if 1 - foldout - sum(singles) > .15:
        return normal

    memo = {}  # equal stack configurations have equal prize equity; this decision only

    def prize(outcome):
        key = (outcome[h], tuple(sorted(v for i, v in enumerate(outcome) if i != h)))
        if key not in memo:
            memo[key] = prize_equity(outcome, h, payouts, initial)
        return memo[key]

    folded = []
    for s in opponents:
        outcome = stacks[:]
        outcome[s.seat] += state.pot
        folded.append(prize(outcome))
    fold_value = max(folded)
    won = stacks[:]
    won[h] += state.pot
    jam_value = foldout * prize(won)
    for i, s in enumerate(opponents):
        funded = paid[:]
        funded[h] += added
        funded[s.seat] += costs[i]
        remaining = stacks[:]
        remaining[h] -= added
        remaining[s.seat] -= costs[i]
        win = remaining[:]
        lose = remaining[:]
        previous = 0
        for level in sorted({v for v in funded if v > 0}):
            amount = (level - previous) * sum(v >= level for v in funded)
            previous = level
            hero_eligible = funded[h] >= level
            opp_eligible = funded[s.seat] >= level
            if not hero_eligible and not opp_eligible:
                return normal
            win[h if hero_eligible else s.seat] += amount
            lose[s.seat if opp_eligible else h] += amount
        q = equity_vs_top(strength, max(.01, priors[i] * calls[i]))
        jam_value += singles[i] * (q * prize(win) + (1 - q) * prize(lose))
    return Action.raise_to(legal.max_amount) if jam_value > fold_value else normal


def cap_deep_jam(state, hero, action):
    """Replace an all-in deeper than 50 BB with a 3x raise (or a 3.75 BB open)."""
    legal = state.can("raise")
    if action.kind != "raise" or legal is None or action.amount != legal.max_amount:
        return action
    opponents = opponents_in_hand(state)
    if not opponents:
        return action
    bb = big_blind(state)
    if min(hero.stack + hero.bet, max(s.stack + s.bet for s in opponents)) <= DEEP_JAM_CAP_BB * bb:
        return action
    raises = [e for e in state.history if e.kind == "raise"]
    target = int(min(DEEP_JAM_CAP_BB * bb, 3 * raises[-1].amount if raises else OPEN_SIZE_BB * bb))
    if target >= legal.min_amount:
        return Action.raise_to(target)
    return Action.call() if state.can("call") else check_or_fold(state)
