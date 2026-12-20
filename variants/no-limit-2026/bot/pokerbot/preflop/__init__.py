# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Preflop: a rule-based proposal, refined by model-based expected-value planners.

Each step receives the action proposed so far and may replace it:

1. `baseline`      range-vs-range opens, re-raises and ICM all-in calls
2. `opening`       position-first open ranges and open-jams in unopened pots
3. open sizing     first-in raises go to 3.75 BB plus 1 BB per limper
4. `jam_planner`   call / raise / all-in by expected prize equity (1-2 opponents)
5. `rejam`         all in over a single open at a full table (3-7 opponents)
6. raise-or-fold   no flat calls of a raise unless the raiser is all in
7. `rejam`         cap all-ins deeper than 50 BB
"""

from poker_agent_sdk import Action

from ..actions import safe_default
from ..table import seat_map
from . import baseline, jam_planner, opening, rejam


def decide(state, stats):
    seats = seat_map(state)
    hero = seats.get(state.seat)
    if hero is None:
        return safe_default(state)
    action = baseline.decide(state, stats, hero, seats)
    opened = opening.decide(state, hero)
    if opened is not None:
        action = opened
    action = _size_first_raise(state, action)
    action = jam_planner.choose(state, stats, hero, action)
    action = rejam.full_table_rejam(state, stats, hero, action)
    action = _raise_or_fold(state, seats, action)
    return rejam.cap_deep_jam(state, hero, action)


def _size_first_raise(state, action):
    """Open to at least 3.75 BB, plus 1 BB for each limper."""
    if action.kind != "raise" or any(e.kind == "raise" for e in state.history):
        return action
    legal = state.can("raise")
    limpers = sum(e.kind == "call" for e in state.history)
    target = int((opening.OPEN_SIZE_BB + limpers) * state.blinds.big_blind)
    return Action.raise_to(min(legal.max_amount, max(action.amount, target)))


def _raise_or_fold(state, seats, action):
    """Fold instead of flat-calling a raise; calling opens went with lower scores in the real field."""
    if action.kind == "call" and state.can("raise"):
        raises = [e for e in state.history if e.kind == "raise"]
        last = seats.get(raises[-1].seat) if raises else None
        if last is None or last.status != "all_in":
            return safe_default(state)
    return action
