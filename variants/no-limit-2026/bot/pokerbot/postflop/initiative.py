# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Bet when a heads-up raised pot is checked to us: the raiser checked, or the flop checked through.

In 2,000 downloaded real tables (267,031 hands, our own entry excluded), heads up with no
exposed pair on board, 0.6-0.8 pot bets in these spots took the pot immediately:
82.4% for flop stabs after the raiser checks (n=836), 86.6% for delayed turn c-bets after
a checked flop (n=344), 80.1% for turn probes (n=261). A pure bluff of 0.75 pot needs 43%.
These are observed population rates, not causal estimates, so the bet is limited to the
measured spots and sizes. Strong hands keep their normal value sizing.
"""

from poker_agent_sdk import Action

BET_FRACTION = .75


def choose(state, hero, opponent, info, exposed_better):
    if state.to_call or len(state.board) not in (3, 4) or opponent.status != "active":
        return None
    if info["tier"] >= 3 or exposed_better:
        return None  # made hands bet for value elsewhere; never bluff into a shown better hand
    if not opponent.shown_cards:
        return None
    if opponent.shown_cards[0][0] in {c[0] for c in state.board}:
        return None  # their exposed card pairs the board
    legal = state.can("raise")
    if legal is None:
        return None
    target = int(BET_FRACTION * state.pot)
    # Stay inside the measured size band: no accidental all-in or tiny-stack caller.
    if not legal.min_amount <= target <= legal.max_amount:
        return None
    if target > .5 * min(hero.stack, opponent.stack):
        return None
    street = 0
    preflop_raiser = None
    flop_checks = set()
    flop_bet = False
    current_bet = False
    for event in state.history:
        if event.kind == "board":
            street += 1
            current_bet = False
        elif event.kind == "raise":
            current_bet = True
            if street == 0:
                preflop_raiser = event.seat
            elif street == 1:
                flop_bet = True
        elif street == 1 and event.kind == "check":
            flop_checks.add(event.seat)
    if preflop_raiser is None or current_bet:
        return None
    if len(state.board) == 3:
        # Flop: the preflop raiser checked to us.
        if preflop_raiser != opponent.seat or opponent.seat not in flop_checks or flop_bet:
            return None
    elif flop_bet or not {hero.seat, opponent.seat} <= flop_checks:
        return None  # turn: only after the flop checked through
    return Action.raise_to(target)
