# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Position-first opening ranges for unopened pots, with open-jams at 13-30 big blinds.

Hand-history analysis of the real field showed the strongest entries raised or folded
(almost never limped), opened 20-30% of hands, and that 4 BB opens earned about twice
what 2.5 BB opens did. This replaces the baseline's open decision with that shape.
"""

from ..actions import check_or_fold, jam, raise_to
from ..table import betting_orders, big_blind, effective_stack_bb, opponents_in_hand
from .baseline import JAM_FRACTION
from .strength import percentile

OPEN_SIZE_BB = 3.75


def open_range(state, order):
    """Fraction of hands to open from this seat. `order` starts at the small blind."""
    n = len(order)
    if n == 2:
        return .60 if state.seat == state.button else .25
    if n == 3:
        return .45 if state.seat == order[-1] else .30
    if state.seat == order[-1]:  # button
        return .40
    if state.seat == order[0]:  # small blind
        return .25
    if state.seat == order[-2]:  # cutoff
        return .30
    return .18


def decide(state, hero):
    """Open, open-jam or fold when nobody has entered the pot; None otherwise."""
    if any(e.kind in ("call", "raise") for e in state.history):
        return None
    opponents = opponents_in_hand(state)
    if not opponents:
        return None
    bb = big_blind(state)
    effective = effective_stack_bb(hero, opponents, bb)
    if effective <= 13:
        return None  # the baseline's push/fold chart handles short stacks
    _, order = betting_orders(state)
    fraction = open_range(state, order)
    top = 1 - percentile(state.cards)
    if top > fraction:
        return check_or_fold(state)
    # The best opening hands jam instead, a share that grows as stacks get shorter.
    jam_range = fraction * max(.20, (30 - effective) / 30)
    if effective <= 30 and top <= jam_range:
        return jam(state)
    return raise_to(state, max(OPEN_SIZE_BB * bb, hero.bet + state.to_call + bb), JAM_FRACTION)
