# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A no-limit tournament bot for three-card hold'em with a flop discard and reveal.

`agent.Agent.act` routes each decision by phase:

    memory.update            opponent tendencies from the events since our last turn
    phase == "select"   ->   selection.choose       discard one card, expose one
    preflop betting     ->   preflop.decide         rule baseline + model-based EV planners
    postflop betting    ->   postflop.decide        rules + Monte Carlo + river enumeration
    actions.legalize         clamp to the legal action set

Fitted models and precomputed tables load once from `bot/models/` (see `learned`).
"""
