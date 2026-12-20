# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Field bot: random.

Picks uniformly among the legal action kinds; a raise goes to a uniformly random legal total.
The flop selection (discard and reveal) is random too.
"""

import random

import poker_agent_sdk
from poker_agent_sdk import Action, GameState

RNG = random.Random()


def safe_fallback(state):
    if state.phase == "select":
        return Action("select", cards=(2, 0))
    if state.can("check"):
        return Action.check()
    if state.can("fold"):
        return Action.fold()
    first = state.legal_actions[0]
    return Action(first.kind, first.min_amount)


def decide(state):
    if state.phase == "select":
        discard, reveal = RNG.sample(range(len(state.cards)), 2)
        return Action("select", cards=(discard, reveal))
    choices = [a for a in state.legal_actions if a.kind in ("fold", "check", "call", "raise")]
    if not choices:
        return safe_fallback(state)
    pick = RNG.choice(choices)
    if pick.kind == "raise":
        return Action.raise_to(RNG.randint(pick.min_amount, pick.max_amount))
    return Action(pick.kind)


class Agent(poker_agent_sdk.Agent):
    def act(self, state: GameState, memory: bytes) -> tuple[Action, bytes]:
        try:
            return decide(state), b""
        except Exception:
            return safe_fallback(state), b""
