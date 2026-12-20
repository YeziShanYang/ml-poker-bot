# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Building legal actions. Every action the bot returns is made by one of these helpers."""

from poker_agent_sdk import Action


def safe_default(state):
    """Check, else fold, else call: what the platform would do after a failed decision."""
    if state.phase == "select":
        return Action("select", cards=(2, 0))
    for kind in ("check", "fold", "call"):
        if state.can(kind):
            return Action(kind)
    first = state.legal_actions[0]
    return Action(first.kind, first.min_amount)


def check_or_fold(state):
    if state.can("check"):
        return Action.check()
    return Action.fold()


def call_or_check(state):
    if state.can("call"):
        return Action.call()
    if state.can("check"):
        return Action.check()
    return Action.fold()


def jam(state):
    legal = state.can("raise")
    if legal:
        return Action.raise_to(legal.max_amount)
    return call_or_check(state)


def raise_to(state, total, jam_fraction):
    """Raise to `total` chips for this betting round, clamped to the legal range.

    A raise within `jam_fraction` of the whole stack becomes an all-in, since the
    leftover chips would be committed anyway. Falls back to calling when raising is
    not legal.
    """
    legal = state.can("raise")
    if legal is None:
        return call_or_check(state)
    total = max(legal.min_amount, min(legal.max_amount, int(total)))
    if total >= jam_fraction * legal.max_amount:
        total = legal.max_amount
    return Action.raise_to(total)


def legalize(state, action):
    """Final guard: replace an illegal action, and clamp a raise into its legal range."""
    legal = state.can(action.kind)
    if legal is None:
        return safe_default(state)
    if action.kind == "raise":
        return Action.raise_to(max(legal.min_amount, min(legal.max_amount, action.amount)))
    return action
