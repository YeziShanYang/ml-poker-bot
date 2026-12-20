# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Rule baseline for postflop betting: bet by tier, call by pot odds, c-bet some air.

A phase-swap experiment (`sim/experiments/make_hybrid.py`) found this tight-aggressive
postflop scored +1.4 points per table over the original baseline's, and combined with the
range-based preflop it scored +6.2 to +7.1. The model-based modules in this package
override it in the spots where they apply.
"""

import random

from ..actions import call_or_check, check_or_fold, raise_to
from ..table import max_bet, opponents_in_hand, pot_odds, preflop_aggressor, street_raises
from .hand_class import analyze

JAM_FRACTION = 0.85  # postflop raises within 85% of the stack go all in

CBET_FRACTION = 0.6
VALUE_FRACTION = 0.66
DRAW_BET_FRACTION = 0.5
CBET_AIR_FREQUENCY = 0.45
MONSTER_RAISE_MULTIPLE = 2.8
CALL_ODDS = {4: 0.42, 3: 0.33, 2: 0.24, 1: 0.12}  # max pot odds to call, by tier
DRAW_CALL_ODDS = 0.3
GUTSHOT_CALL_ODDS = 0.12


def bet_pot_fraction(state, fraction):
    """Bet (or raise to) the current bet plus `fraction` of the pot after calling."""
    return raise_to(state, max_bet(state) + fraction * (state.pot + state.to_call), JAM_FRACTION)


def decide(state, info=None):
    if info is None:
        info = analyze(state.cards, state.board)
    tier = info["tier"]
    strong_draw = info["fd"] or info["oesd"]
    flop = len(state.board) == 3
    river = len(state.board) == 5
    opponents = len(opponents_in_hand(state))
    aggressor = preflop_aggressor(state) == state.seat
    if state.to_call <= 0:
        if tier >= 4:
            return bet_pot_fraction(state, VALUE_FRACTION)
        if tier == 3:
            return bet_pot_fraction(state, CBET_FRACTION)
        if strong_draw and (aggressor or opponents <= 2):
            return bet_pot_fraction(state, DRAW_BET_FRACTION)
        if flop and aggressor and opponents == 1 and random.random() < CBET_AIR_FREQUENCY:
            return bet_pot_fraction(state, 0.5)
        return check_or_fold(state)
    odds = pot_odds(state)
    if tier >= 5:
        if street_raises(state) <= 2:
            return raise_to(state, max_bet(state) * MONSTER_RAISE_MULTIPLE, JAM_FRACTION)
        return call_or_check(state)
    limit = CALL_ODDS.get(tier, 0.0)
    if river and tier <= 2:
        limit *= 0.8
    if odds <= limit:
        return call_or_check(state)
    if not river and strong_draw and odds <= DRAW_CALL_ODDS:
        return call_or_check(state)
    if not river and info["gut"] and odds <= GUTSHOT_CALL_ODDS:
        return call_or_check(state)
    return check_or_fold(state)
