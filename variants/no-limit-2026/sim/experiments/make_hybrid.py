# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Write a decomposition bot: each phase's action comes from a chosen source bot.

Both the base and the donor are called on every turn, so each keeps a consistent view of
the table's events; the donor owns the table memory. Not a submission candidate.

  python sim/experiments/make_hybrid.py NAME BASE_REL DONOR_REL --pre base|donor --select base|donor --post base|donor
"""

import sys
from pathlib import Path

TEMPLATE = '''"""Decomposition bot {name}: preflop={pre}, select={select}, postflop={post}.
base={base}, donor={donor}. Not a candidate."""

import importlib.util
from pathlib import Path

import poker_agent_sdk

ROOT = Path(__file__).resolve().parents[3]
CHOICE = {{"pre": "{pre}", "select": "{select}", "post": "{post}"}}


def _load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load("{base}", "{name}_base")
DONOR = _load("{donor}", "{name}_donor")


class Agent(poker_agent_sdk.Agent):
    def __init__(self):
        self.base = BASE.Agent()
        self.donor = DONOR.Agent()

    def act(self, state, memory):
        donor_action, donor_memory = self.donor.act(state, memory)
        base_action, _ = self.base.act(state, b"")
        if state.phase == "select":
            phase = "select"
        elif state.board:
            phase = "post"
        else:
            phase = "pre"
        action = donor_action if CHOICE[phase] == "donor" else base_action
        return action, donor_memory
'''


def main():
    name, base, donor = sys.argv[1:4]
    opts = dict(zip(sys.argv[4::2], sys.argv[5::2]))
    folder = Path(__file__).resolve().parent / name
    folder.mkdir(exist_ok=True)
    (folder / "agent.py").write_text(TEMPLATE.format(
        name=name, base=base, donor=donor,
        pre=opts.get("--pre", "base"), select=opts.get("--select", "base"), post=opts.get("--post", "base")))


main()
