# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Check that the refactored bot makes exactly the decisions of the submitted c016.

Plays seeded sit-and-gos with a "dual" hero: at every decision the archived submission
(`versions/c016_checked_pot_pressure`) and the refactored bot (`bot/`) receive the same
state and memory, with the same random state, and their actions and memory bytes are
compared. The table continues with the submission's action, so play follows exactly the
path the submitted bot would take.

The value engine stops sampling after a wall-clock budget, which makes its result depend
on machine speed; both copies run with a frozen clock here so every sample is drawn.

Usage: python tests/check_equivalence.py [--tables N] [--seed S] [--workers W] [--field BOT x7]
"""

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "sim"))

from harness import InProcessBot, bot_rngs, load_bot  # noqa: E402
from poker_engine.play import play_table  # noqa: E402
from poker_engine.seating import seat_iteration  # noqa: E402
from poker_engine.table import SitAndGo, TableRules  # noqa: E402
from poker_engine.variant import DEFAULT_VARIANT, installed_variants, load_variant  # noqa: E402

SUBMITTED = REPO / "versions" / "c016_checked_pot_pressure"
REFACTORED = REPO / "bot"
FIELD = ["rival", "tag", "lag", "maniac", "calling_station", "nit", "push_fold"]


class FrozenClock:
    @staticmethod
    def perf_counter():
        return 0.0


class Dual:
    """Hero that runs both bots on every state and records any disagreement."""

    def __init__(self):
        self.submitted_module, self.submitted = load_bot(SUBMITTED)
        self.refactored_module, self.refactored = load_bot(REFACTORED)
        self.submitted_module.post_strategy.value_engine.time = FrozenClock
        self.refactored_module.postflop.value_engine.time = FrozenClock
        self.decisions = Counter()
        self.mismatches = []
        self._count_overrides()

    def _count_overrides(self):
        """Count decisions in which each model-based step changed the proposed action."""
        package = self.refactored_module
        targets = [
            (package.preflop.jam_planner, "choose", 3),
            (package.preflop.rejam, "full_table_rejam", 3),
            (package.preflop.rejam, "cap_deep_jam", 2),
            (package.postflop.river, "decide", 1),
        ]
        for module, name, index in targets:
            original = getattr(module, name)

            def wrapped(*args, _original=original, _index=index, _label=f"{module.__name__}.{name}"):
                result = _original(*args)
                if result != args[_index]:
                    self.decisions[_label + " changed the action"] += 1
                return result

            setattr(module, name, wrapped)
        for module, name in ((package.postflop.value_engine, "choose"), (package.postflop.initiative, "choose")):
            original = getattr(module, name)

            def wrapped(*args, _original=original, _label=f"{module.__name__}.{name}", **kwargs):
                result = _original(*args, **kwargs)
                if result is not None:
                    self.decisions[_label + " returned a plan"] += 1
                return result

            setattr(module, name, wrapped)

    def act(self, state, memory):
        saved = random.getstate()
        expected = self.submitted.act(state, memory)
        after = random.getstate()
        random.setstate(saved)
        actual = self.refactored.act(state, memory)
        if random.getstate() != after:
            self.mismatches.append({"table": state.config.table_id, "issue": "random stream diverged"})
            random.setstate(after)
        self.decisions["total"] += 1
        self.decisions[f"phase {state.phase} street {len(state.board)}"] += 1
        if expected != actual:
            self.mismatches.append({
                "table": state.config.table_id, "phase": state.phase, "board": list(state.board),
                "cards": list(state.cards), "expected": repr(expected[0]), "actual": repr(actual[0]),
                "memory_equal": expected[1] == actual[1],
            })
        return expected


def play(args):
    seed, numbers, field = args
    sys.setrecursionlimit(10_000)
    dual = Dual()
    bots = {"hero": InProcessBot(dual, False, [random._inst])}
    for name in field:
        module, agent = load_bot(REPO / "field" / name)
        bots[name] = InProcessBot(agent, False, bot_rngs(module))
    installed = installed_variants()
    rules = TableRules(variant=installed[0] if len(installed) == 1 else DEFAULT_VARIANT, players=8, hand_cap=250)
    variant = load_variant(rules.variant)
    labels = ["hero"] + field

    async def run():
        for number in numbers:
            seating = seat_iteration(labels, seed=seed, iteration=number, table_size=8)[0]
            table = SitAndGo(rules=rules, variant=variant, table_id=f"eq-{number}", seed=f"{seed}:{number}")
            await play_table(table, [bots[s.entry] for s in seating])

    asyncio.run(run())
    return dict(dual.decisions), dual.mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=int, default=64)
    parser.add_argument("--seed", default="equivalence")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--field", nargs=7, default=FIELD, help="Seven distinct bot folders under field/.")
    args = parser.parse_args()
    workers = max(1, min(args.workers, args.tables))
    chunks = [(args.seed, list(range(args.tables))[i::workers], args.field) for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(play, chunks))
    decisions = Counter()
    mismatches = []
    for counts, found in results:
        decisions.update(counts)
        mismatches.extend(found)
    print(json.dumps({"tables": args.tables, "decisions": dict(sorted(decisions.items())),
                      "mismatches": len(mismatches), "first_mismatches": mismatches[:10]}, indent=1))
    raise SystemExit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
