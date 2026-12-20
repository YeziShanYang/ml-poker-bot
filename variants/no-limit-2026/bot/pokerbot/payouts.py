# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Tournament value of chip stacks.

Tables pay places (50/30/20 points by default), so a chip won is worth less than a chip
lost. Decisions compare outcomes in expected prize points, not chips, using the
Malmuth-Harville model: a player finishes first with probability proportional to their
stack, and the remaining places are filled the same way among the rest.
"""

import poker_agent_sdk


def icm_equity(stacks, hero, payouts):
    """Exact Malmuth-Harville prize equity of seat `hero` (recursive up to four places)."""
    if stacks[hero] <= 0:
        return 0.0
    live = [i for i, s in enumerate(stacks) if s > 0]
    places = min(len(payouts), len(live))
    if places > 4:
        return poker_agent_sdk.icm(stacks, payouts)[hero]
    hero_stack = stacks[hero]

    def finish(remaining, excluded, place, probability):
        value = probability * hero_stack / remaining * payouts[place]
        if place + 1 < places:
            for j in live:
                if j == hero or j in excluded:
                    continue
                sj = stacks[j]
                value += finish(remaining - sj, excluded + (j,), place + 1, probability * sj / remaining)
        return value

    return finish(float(sum(stacks[i] for i in live)), (), 0, 1.0)


def all_in_call_threshold(state, me, villain_seat, to_call):
    """Equity needed to call an all-in, from the prize equity of fold / win / lose."""
    payouts = state.config.payouts
    seats = state.seats
    n = max(s.seat for s in seats) + 1
    base = [0] * n
    for s in seats:
        base[s.seat] = s.stack
    stack = me.stack
    call = min(to_call, stack)
    refund = max(0, to_call - stack)
    pot = state.pot
    contested = pot - refund
    h = state.seat
    alive = sum(1 for s in seats if s.stack > 0 or s.status == "all_in")
    fold = list(base)
    fold[villain_seat] += pot
    win = list(base)
    win[h] = stack + contested
    win[villain_seat] += refund
    lose = list(base)
    lose[h] = stack - call
    lose[villain_seat] += refund + contested + call
    e_fold = icm_equity(fold, h, payouts)
    e_win = icm_equity(win, h, payouts)
    if lose[h] <= 0:
        e_lose = payouts[alive - 1] if 0 < alive <= len(payouts) else 0.0
    else:
        e_lose = icm_equity(lose, h, payouts)
    if e_win - e_lose <= 1e-9:
        return 1.0
    return (e_fold - e_lose) / (e_win - e_lose)


def bubble_risk(state, hero):
    """A cost per chip risked near the money, from payouts and stack sizes (not exact ICM).

    It is zero until the table is one elimination from being paid, and grows when a
    shorter stack could bust first.
    """
    payouts = tuple(state.config.payouts)
    alive = [s for s in state.seats if s.status != "busted"]
    paid = sum(p > 0 for p in payouts)
    if paid < 2 or len(alive) > paid + 1 or len(alive) <= 2:
        return 0.0
    top = max(payouts, default=1)
    floor = payouts[min(len(alive) - 2, len(payouts) - 1)] if payouts else 0
    shorter = any(0 < s.stack + s.bet < (hero.stack + hero.bet) * 0.55
                  for s in alive if s.seat != state.seat)
    return min(0.10, 0.025 + 0.09 * floor / max(1, top)) * (1.0 if shorter else 0.4)


def prize_equity(stacks, h, payouts, initial):
    """Fast closed-form prize equity for up to three paid places.

    A busted hero is paid for the place it busts in: survivors, plus anyone who busted
    on the same hand starting with at least as many chips, finish above it.
    """
    if stacks[h] <= 0:
        survivors = sum(s > 0 for s in stacks)
        above = sum(
            i != h and initial[i] >= initial[h] and stacks[i] <= 0 and initial[i] > 0
            for i in range(len(stacks))
        )
        place = survivors + above
        return payouts[place] if place < len(payouts) else 0.
    total = sum(stacks)
    hero_stack = stacks[h]
    paid = tuple(payouts) + (0, 0, 0)
    first = hero_stack / total
    others = [s for i, s in enumerate(stacks) if i != h and s > 0]
    weights = [a / (total - a) for a in others]
    third = 0.
    if paid[2]:
        for i, a in enumerate(others):
            for j in range(i):
                b = others[j]
                third += (weights[i] * b + weights[j] * a) / (total - a - b)
    return first * (paid[0] + paid[1] * sum(weights) + paid[2] * third)
