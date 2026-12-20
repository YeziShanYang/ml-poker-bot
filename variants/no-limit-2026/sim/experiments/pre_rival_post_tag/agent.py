# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Decomposition bot: preflop from field/rival, select from c002, postflop betting from
field/tag. All three see every turn; rival owns the table memory. Not a candidate."""

import importlib.util
from pathlib import Path

import poker_agent_sdk

ROOT = Path(__file__).resolve().parents[3]


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load("candidates/c002_final_baseline/agent.py", "prpt_base")
PRE = _load("field/rival/agent.py", "prpt_pre")
POST = _load("field/tag/agent.py", "prpt_post")


class Agent(poker_agent_sdk.Agent):
    def __init__(self):
        self.base, self.pre, self.post = BASE.Agent(), PRE.Agent(), POST.Agent()

    def act(self, state, memory):
        pre_action, pre_memory = self.pre.act(state, memory)
        base_action, _ = self.base.act(state, b"")
        post_action, _ = self.post.act(state, b"")
        if state.phase == "select":
            return base_action, pre_memory
        if state.board:
            return post_action, pre_memory
        return pre_action, pre_memory
