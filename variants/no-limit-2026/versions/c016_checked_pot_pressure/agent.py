# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""c016: checked-pot initiative with position-aware pressure and current-card defense."""
import gc
import json
import poker_agent_sdk
from poker_agent_sdk import Action
import rival_pre as pre
import tag_post as post
import base_select as base
import open_pressure
import opening_strategy
import post_strategy
import multi_pressure
import river_ranges
import rejam_model

# Read-only card conversion cache, completed before decisions are timed.
for c in base.DECK:
    post.card(c)
gc.collect()
gc.freeze()
gc.disable()

class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory):
        out = memory
        try:
            stats = pre.update_stats(state, memory)
            out = json.dumps(stats, separators=(",", ":")).encode()
            if len(out) > min(16000, state.config.memory_bytes):
                out = b""
            if state.phase == "select":
                action = base._select(state)
            elif state.phase != "betting":
                action = base._safe(state)
            elif not state.board:
                seats = pre.seat_map(state)
                hero = seats.get(state.seat)
                action = pre.preflop(state, stats, hero, seats) if hero else base._safe(state)
                if hero is not None:
                    opening = opening_strategy.opening(state, hero)
                    if opening is not None:
                        action = opening
                    if action.kind == 'raise' and not any(e.kind == 'raise' for e in state.history):
                        legal_raise = state.can('raise')
                        limpers = sum(e.kind == 'call' for e in state.history)
                        target = int((3.75 + limpers) * state.blinds.big_blind)
                        action = Action.raise_to(min(legal_raise.max_amount, max(action.amount, target)))
                    action = open_pressure.choose(state, stats, hero, seats, action)
                    action = multi_pressure.choose(state, stats, hero, action)
                    if action.kind == "call" and state.can("raise"):
                        raises = [e for e in state.history if e.kind == "raise"]
                        last = seats.get(raises[-1].seat) if raises else None
                        if last is None or last.status != "all_in":
                            action = base._safe(state)
                    action = rejam_model.cap_deep_jam(state, hero, action)
            else:
                opponents = [s for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in")]
                if (len(state.board) == 5 and len(opponents) == 1 and opponents[0].shown_cards
                        and base._rank(tuple(state.board) + tuple(opponents[0].shown_cards))
                        > base._rank(tuple(state.board) + tuple(state.cards))):
                    action = base._safe(state)
                else:
                    action = post_strategy.decide(state)
                    action = river_ranges.decide(state, action)
            legal = state.can(action.kind)
            if legal is None:
                action = base._safe(state)
            elif action.kind == "raise":
                action = Action.raise_to(max(legal.min_amount, min(legal.max_amount, action.amount)))
            return action, out
        except Exception:
            return base._safe(state), out
