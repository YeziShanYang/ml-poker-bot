# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Field bot: imitates a rival whose Monte Carlo bot always times out.

The platform's fallback then checks when it can, otherwise folds, and makes the default
selection (discard the third card, expose the first). This bot plays that fallback
directly and instantly.
"""

import poker_agent_sdk
from poker_agent_sdk import Action

PREFLOP_CALL_PROB = 0.0  # The fallback never calls.


class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory):
        try:
            if state.phase == "select":
                return Action("select", cards=(2, 0)), b""
            if state.phase != "betting":
                first = state.legal_actions[0]
                return Action(first.kind, first.min_amount), b""
            if state.can("check"):
                return Action.check(), b""
            return Action.fold(), b""
        except Exception:
            return Action.fold(), b""
