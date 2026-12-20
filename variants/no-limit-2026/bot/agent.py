# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Entry point loaded by the platform: `Agent.act(state, memory) -> (Action, memory)`.

The platform calls `act` on our turn and allows 1 ms per decision (a 100 ms time bank
covers overruns). Any copy of the bot may answer any table's turn, so the only state kept
between decisions is the returned `memory` bytes. Upload this folder as a zip with
`agent.py` at its root; it imports the `pokerbot` package and `models/` next to it.
"""

import gc

import poker_agent_sdk

from pokerbot import memory, postflop, preflop, selection
from pokerbot.actions import legalize, safe_default
from pokerbot.selection import made_hand_strength


def _warm_up():
    """Run the hot paths once at import, then keep the garbage collector out of decisions.

    Every per-decision object is acyclic, so reference counting frees it; disabling the
    cyclic collector (after freezing the lookup tables) removes pauses that could push
    a decision past 1 ms.
    """
    made_hand_strength(("Qd", "Jd"), ("Ad", "Kd", "7c"))
    made_hand_strength(("As", "Ah"), ("Ad", "7s", "9h", "2c", "3d"))
    gc.collect()
    gc.freeze()
    gc.disable()


_warm_up()


class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory_bytes):
        out = memory_bytes
        try:
            stats = memory.update(state, memory_bytes)
            out = memory.encode(stats, state.config.memory_bytes)
            if state.phase == "select":
                action = selection.choose(state)
            elif state.phase != "betting":
                action = safe_default(state)
            elif not state.board:
                action = preflop.decide(state, stats)
            else:
                action = postflop.decide(state)
            return legalize(state, action), out
        except Exception:  # noqa: BLE001 - never lose a decision to a bug: check or fold.
            return safe_default(state), out
