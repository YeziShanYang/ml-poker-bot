# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Isolated decision-latency test for one bot, in a single process.

Plays real tables (kit engine) with the hero against a field, all in-process, and times the
hero's whole guest-side path for each decision: decoding the wire state, `act`, and checking
the reply. Run it on the build machine with no simulations running: the platform's limit is
1 ms per decision measured from its side, so anything near 0.5 ms here is a risk.

Usage:
  python sim/latency.py --hero DIR --field DIR [DIR ...] [--tables N] [--seed S] [--out FILE]
"""

import argparse
import asyncio
import gc
import json
import sys
import time
from pathlib import Path

from poker_agent_protocol.game import action_from_dict, state_from_dict, state_to_dict
from poker_agent_protocol.runner import BotError, Reply
from poker_agent_sdk.guest import reply
from poker_engine.play import play_table
from poker_engine.seating import seat_iteration
from poker_engine.table import SitAndGo, TableRules
from poker_engine.variant import installed_variants, load_variant

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import InProcessBot, load_agent  # noqa: E402


class TimedHero:
    """Times decode + act + reply check, by phase and by hand number."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.samples: list[tuple[int, str, int, int]] = []  # (ns, phase, hand, memory bytes)
        self.errors = 0

    async def act(self, state, memory: bytes) -> Reply:
        payload = json.dumps(state_to_dict(state), separators=(",", ":"))
        started = time.perf_counter_ns()
        try:
            wire = state_from_dict(json.loads(payload))
            action, new_memory = reply(self.agent.act(wire, memory))
            action = action_from_dict(action)
        except Exception:  # noqa: BLE001
            self.errors += 1
            raise BotError("hero failed") from None
        elapsed = time.perf_counter_ns() - started
        self.samples.append((elapsed, state.phase, state.hand_number, len(new_memory)))
        return Reply(action, new_memory[: state.config.memory_bytes], 0.0)


def stats(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    values = sorted(values)
    n = len(values)

    def q(p: float) -> float:
        return round(values[min(n - 1, int(p * n))] / 1000, 1)

    return {
        "n": n,
        "median_us": q(0.5),
        "p99_us": q(0.99),
        "p999_us": q(0.999),
        "max_us": round(values[-1] / 1000, 1),
        "over_500us": sum(v > 500_000 for v in values),
        "over_1ms": sum(v > 1_000_000 for v in values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="latency")
    parser.add_argument("--hero", required=True)
    parser.add_argument("--field", nargs="+", required=True)
    parser.add_argument("--tables", type=int, default=60)
    parser.add_argument("--seed", default="latency")
    parser.add_argument("--out")
    args = parser.parse_args()
    bots_dirs = [str(Path(args.hero).resolve())] + [str(Path(b).resolve()) for b in args.field]
    started = time.perf_counter()
    hero_agent = load_agent(Path(bots_dirs[0]))
    import_ms = (time.perf_counter() - started) * 1000
    hero = TimedHero(hero_agent)
    others = {d: InProcessBot(load_agent(Path(d)), False) for d in set(bots_dirs[1:])}
    variant_name = installed_variants()[0]
    rules = TableRules(variant=variant_name, players=len(bots_dirs))
    variant = load_variant(variant_name)
    labels = [f"{Path(b).name}#{i}" for i, b in enumerate(bots_dirs)]
    hands = 0

    async def run() -> None:
        nonlocal hands
        for number in range(args.tables):
            seating = seat_iteration(labels, seed=args.seed, iteration=number, table_size=len(labels))[0]
            table = SitAndGo(rules=rules, variant=variant, table_id=f"lat-{number}", seed=f"{args.seed}:{number}")
            seats = []
            for seat in seating:
                index = labels.index(seat.entry)
                seats.append(hero if index == 0 else others[bots_dirs[index]])
            result = await play_table(table, seats)
            hands += result.hands_played

    gc_was = gc.isenabled()
    asyncio.run(run())
    samples = hero.samples
    report = {
        "hero": bots_dirs[0],
        "tables": args.tables,
        "hands": hands,
        "import_ms": round(import_ms, 1),
        "gc_enabled_in_harness": gc_was,
        "errors": hero.errors,
        "all": stats([s[0] for s in samples]),
        "select": stats([s[0] for s in samples if s[1] == "select"]),
        "betting": stats([s[0] for s in samples if s[1] != "select"]),
        "hand_150_plus": stats([s[0] for s in samples if s[2] >= 150]),
        "max_memory_bytes": max((s[3] for s in samples), default=0),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
