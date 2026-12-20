# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Range-based preflop baseline: open, re-raise, call or fold by equity against ranges.

Every hand is a percentile (see `strength.percentile`). Opening ranges narrow with the
number of players still to act and widen against tight players behind; short stacks
switch to push/fold. Facing a raise, the raiser's range is the top fraction of hands
implied by their observed raise rate, and all-in calls use tournament (ICM) equity.
"""

from poker_agent_sdk import Action

from .. import memory, payouts
from ..actions import call_or_check, check_or_fold, jam, raise_to
from ..table import betting_orders
from .strength import equity_vs_top, percentile

JAM_FRACTION = 0.75  # raises within 75% of the stack go all in

# Opening range (top fraction of hands) by number of active players still to act.
OPEN_RANGE = {0: 1.0, 1: 0.42, 2: 0.32, 3: 0.25, 4: 0.20, 5: 0.16, 6: 0.13, 7: 0.11, 8: 0.10, 9: 0.09}


def decide(state, stats, me, seats):
    bb = max(1, state.blinds.big_blind)
    p = percentile(state.cards)
    top = 1.0 - p  # our hand is in the top `top` fraction of hands
    total = me.stack + me.bet
    in_hand = [s for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in")]
    if not in_hand:
        return call_or_check(state)
    deepest = max(s.stack + s.bet for s in in_hand)
    effective = min(total, deepest) / bb
    order, _ = betting_orders(state)
    raises = []
    calls = 0  # preflop calls so far (limps, when nobody has raised)
    for e in state.history:
        if e.kind == "board":
            break
        if e.kind == "raise":
            raises.append(e)
        elif e.kind == "call":
            calls += 1
    my_index = order.index(state.seat) if state.seat in order else 0
    behind = [s for s in order[my_index + 1:] if seats.get(s) is not None and seats[s].status == "active"]
    to_call = state.to_call

    if not raises:
        return _unopened(state, stats, me, bb, top, effective, behind, calls, to_call)
    return _facing_raise(state, stats, me, seats, bb, p, top, effective, behind, raises, calls, in_hand, to_call)


def _unopened(state, stats, me, bb, top, effective, behind, limpers, to_call):
    players_behind = len(behind)
    open_range = OPEN_RANGE.get(players_behind, 0.09)
    if behind:
        # Open wider when the players behind rarely enter pots, tighter when they often do.
        average_vpip = sum(memory.tendencies(stats, s)[0] for s in behind) / players_behind
        open_range *= max(0.7, min(1.4, 1.0 + (0.30 - average_vpip) * 1.5))
    if limpers:
        open_range *= 0.6
    if effective <= 13:
        # Short stack: push or fold, wider as the stack shrinks.
        shove_range = min(0.85, open_range * (1.0 + (13 - effective) / 8.0))
        if limpers:
            shove_range *= 0.8
        if top <= shove_range:
            return jam(state)
        if state.can("check"):
            return Action.check()
        return Action.fold()
    if top <= open_range:
        size = (2.2 if effective <= 25 else 2.5) * bb + limpers * bb
        if state.can("check") and not limpers:
            size = 3 * bb
        return raise_to(state, max(size, me.bet + to_call + bb), JAM_FRACTION)
    if state.can("check"):
        return Action.check()
    # Complete the small blind cheaply with a reasonable hand.
    if players_behind <= 1 and to_call <= bb / 2 and top <= 0.6 and effective > 13:
        return Action.call()
    return Action.fold()


def _facing_raise(state, stats, me, seats, bb, p, top, effective, behind, raises, calls, in_hand, to_call):
    last = raises[-1]
    raiser_seat = last.seat
    raiser = seats.get(raiser_seat)
    _, pfr, _ = memory.tendencies(stats, raiser_seat)
    raise_count = len(raises)
    # The raiser's range: their raise rate, narrower for a re-raise or a third raise.
    if raise_count == 1:
        raiser_range = pfr * 1.2
    elif raise_count == 2:
        raiser_range = pfr * 0.35
    else:
        raiser_range = pfr * 0.2
    raiser_stack_bb = ((raiser.stack + raiser.bet) / bb) if raiser else 50
    raiser_all_in = raiser is not None and (raiser.status == "all_in" or raiser.stack == 0)
    if raiser_all_in:
        # Short all-ins are wide: widen the range as the shover's stack shrinks.
        raiser_range = max(raiser_range, min(0.5, 0.12 + 1.6 / max(1.0, raiser_stack_bb)))
    raiser_range = max(0.025, min(0.7, raiser_range))
    equity = equity_vs_top(p, raiser_range)
    callers = len([s for s in in_hand if s.seat != raiser_seat and s.bet >= last.amount])
    if callers:
        equity *= equity_vs_top(p, min(0.7, raiser_range * 1.8)) ** min(callers, 3) * 1.1
    still_to_act = len([x for x in behind if x != raiser_seat])
    if still_to_act:
        equity *= 0.97 ** still_to_act
    stack = me.stack
    big = to_call >= 0.4 * stack or raiser_all_in or (stack - to_call) / bb < 8
    if big:
        try:
            need = payouts.all_in_call_threshold(state, me, raiser_seat, to_call)
        except Exception:  # noqa: BLE001
            need = to_call / max(1, state.pot + to_call)
        if equity >= need + 0.02:
            if not raiser_all_in and state.can("raise"):
                return jam(state)
            return Action.call()
        return check_or_fold(state)
    need = to_call / max(1, state.pot + to_call)
    # Re-raise for value with the top of the raiser's range.
    if top <= raiser_range * 0.3 and state.can("raise"):
        if effective <= 25 or raise_count >= 2:
            return jam(state)
        multiple = 3.0 if raise_count == 1 else 2.3
        return raise_to(state, last.amount * multiple + calls * bb, JAM_FRACTION)
    if equity >= need + 0.06 and to_call <= 0.25 * stack:
        return Action.call()
    return check_or_fold(state)
