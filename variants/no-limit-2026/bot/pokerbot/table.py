# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Reading the table: seats, positions, the betting so far on this hand."""


def seat_map(state):
    return {s.seat: s for s in state.seats}


def hero(state):
    for s in state.seats:
        if s.seat == state.seat:
            return s
    return None


def opponents_in_hand(state):
    """Opponents who have not folded or busted (including those already all in)."""
    return [s for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in")]


def big_blind(state):
    return max(1, state.blinds.big_blind)


def effective_stack_bb(hero_seat, opponents, bb):
    """Chips at risk between us and the deepest opponent, in big blinds."""
    return min(hero_seat.stack + hero_seat.bet, max(s.stack + s.bet for s in opponents)) / bb


def betting_orders(state):
    """(preflop acting order, order starting left of the button) over live seats."""
    alive = sorted(s.seat for s in state.seats if s.status != "busted")
    button = state.button
    if button in alive:
        i = alive.index(button)
    else:
        i = next((k for k, s in enumerate(alive) if s > button), 0) - 1
    from_button = alive[i + 1:] + alive[:i + 1]  # SB, BB, ..., BTN
    if len(alive) == 2:
        preflop = [from_button[-1], from_button[0]]
    else:
        preflop = from_button[2:] + from_button[:2]
    return preflop, from_button


def preflop_events(state):
    out = []
    for e in state.history:
        if e.kind == "board":
            break
        out.append(e)
    return out


def preflop_aggressor(state):
    """Seat that made the last preflop raise, or None for a limped pot."""
    last = None
    for e in preflop_events(state):
        if e.kind == "raise":
            last = e.seat
    return last


def street_raises(state):
    """Bets and raises on the current street so far."""
    count = 0
    for e in state.history:
        if e.kind == "board":
            count = 0
        elif e.kind == "raise":
            count += 1
    return count


def max_bet(state):
    return max((s.bet for s in state.seats), default=0)


def pot_odds(state):
    if state.to_call <= 0:
        return 0.0
    return state.to_call / float(state.pot + state.to_call)


def pays_beyond_third(state):
    """True when the table pays more than three places (the planners model at most three)."""
    return any(state.config.payouts[3:])
