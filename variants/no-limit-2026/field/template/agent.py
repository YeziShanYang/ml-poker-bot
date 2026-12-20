"""Field bot: the starter template's placeholder strategy.

Stands in for entries that never replaced the kit's template: check when possible, otherwise
fold, and take the first legal action (the default selection) in any other phase.
"""

import poker_agent_sdk
from poker_agent_sdk import Action


class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory):
        if state.phase != "betting":
            first = state.legal_actions[0]
            return Action(first.kind, first.min_amount), memory
        if state.can("check"):
            return Action.check(), memory
        return Action.fold(), memory
