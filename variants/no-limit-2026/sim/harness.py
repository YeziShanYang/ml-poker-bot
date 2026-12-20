# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Harness: seeded eight-seat sit-and-gos on the kit's real engine, scored in points.

It plays tables exactly as `poker-agent play` does (same seating, table seeds, rules,
`play_table`, scoring), but calls each bot in-process instead of through a subprocess, and
records every table so two runs on the same seed can be compared table by table.

Each request still goes through the wire format: the state is encoded with `state_to_dict`,
sent through JSON and decoded with `state_from_dict`; the reply is checked with the guest's
own `reply` and `action_from_dict`; memory is cut to the table's limit. An exception or an
invalid reply is a failed decision, as on the platform.

Timing is not enforced by default: parallel workers contend for cores, so wall-clock time
here is not a fair latency test. Use `sim/latency.py` on an idle machine for that. Pass
`--enforce-time` to charge slow decisions to the time bank as the platform does.

Usage:
  python sim/harness.py run --hero DIR --field DIR [DIR ...] --tables N --seed S \
      [--workers W] [--payouts fixed|random] [--paid K] [--out FILE]
  python sim/harness.py compare BASELINE.json CANDIDATE.json
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from poker_agent_protocol.game import action_from_dict, state_from_dict, state_to_dict
from poker_agent_protocol.runner import BotError, BotTimeout, Reply
from poker_agent_sdk.guest import reply
from poker_engine.play import play_table
from poker_engine.scoring import table_places, table_points
from poker_engine.seating import seat_iteration
from poker_engine.table import SitAndGo, TableRules
from poker_engine.variant import DEFAULT_VARIANT, installed_variants, load_variant

REPO = Path(__file__).resolve().parent.parent
LATENCY_BINS = 5001  # 1 µs bins up to 5 ms; the last bin holds everything slower.
GRACE_MS = 2.0  # The local host's delivery allowance (process.BotPool.grace_ms).


def load_agent(bot_dir: Path):
    """The Agent of BOT_DIR/agent.py (see `load_bot`)."""
    return load_bot(bot_dir)[1]


def bot_rngs(module) -> list[random.Random]:
    """Every random stream a bot can draw from: the shared `random` module stream plus any
    `random.Random` held in its module globals or in modules it loaded from the repo."""
    found: list[random.Random] = [random._inst]
    seen: set[int] = set()

    def scan(mod, depth: int) -> None:
        if id(mod) in seen or depth > 2:
            return
        seen.add(id(mod))
        for value in vars(mod).values():
            if isinstance(value, random.Random) and all(value is not r for r in found):
                found.append(value)
            elif isinstance(value, types.ModuleType):
                path = getattr(value, "__file__", None) or ""
                if path.startswith(str(REPO)):
                    scan(value, depth + 1)

    scan(module, 0)
    return found


def load_bot(bot_dir: Path):
    """Import BOT_DIR/agent.py under a unique module name; return (module, Agent()).

    Helper modules the bot imports from its own folder are removed from `sys.modules`
    afterwards, so two bots with a same-named helper do not share it."""
    bot_dir = bot_dir.resolve()
    name = "bot_" + hashlib.sha1(str(bot_dir).encode()).hexdigest()[:12]
    before = set(sys.modules)
    sys.path.insert(0, str(bot_dir))
    try:
        spec = importlib.util.spec_from_file_location(name, bot_dir / "agent.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(bot_dir))
    for key in set(sys.modules) - before - {name}:
        path = getattr(sys.modules[key], "__file__", None) or ""
        if path.startswith(str(bot_dir)):
            del sys.modules[key]
    return module, module.Agent()


class InProcessBot:
    """The `Bot` protocol for an Agent living in this process.

    On the platform every bot is its own process with its own random streams. Here all bots
    share one interpreter, so before each call the bot's streams are set to a state private
    to (table, seat), seeded from the table, and saved afterwards. Identical decisions then
    give identical tables, and one bot's draws never shift another's."""

    def __init__(self, agent, enforce_time: bool, rngs: list[random.Random] | None = None) -> None:
        self.agent = agent
        self.enforce_time = enforce_time
        self.rngs = rngs if rngs is not None else [random._inst]
        self.rng_states: dict[tuple[str, int], list] = {}
        self.rng_table = ""
        self.latency = [0] * LATENCY_BINS
        self.errors: list[str] = []

    def _enter(self, state) -> tuple[str, int]:
        key = (state.config.table_id, state.seat)
        if key[0] != self.rng_table:
            self.rng_table, self.rng_states = key[0], {}
        states = self.rng_states.get(key)
        if states is None:
            states = [random.Random(f"{key[0]}:{key[1]}:{i}").getstate() for i in range(len(self.rngs))]
        for rng, saved in zip(self.rngs, states):
            rng.setstate(saved)
        return key

    def _leave(self, key) -> None:
        self.rng_states[key] = [rng.getstate() for rng in self.rngs]

    async def act(self, state, memory: bytes) -> Reply:
        wire = state_from_dict(json.loads(json.dumps(state_to_dict(state), separators=(",", ":"))))
        key = self._enter(state)
        started = time.perf_counter_ns()
        try:
            result = self.agent.act(wire, memory)
        except Exception as error:  # noqa: BLE001 - a bot error is a failed decision.
            self._leave(key)
            self._note(f"act raised {type(error).__name__}: {error}")
            raise BotError(str(error)) from None
        elapsed_us = (time.perf_counter_ns() - started) // 1000
        self._leave(key)
        self.latency[min(elapsed_us, LATENCY_BINS - 1)] += 1
        try:
            action, new_memory = reply(result)
            action = action_from_dict(action)
        except (TypeError, ValueError) as error:
            self._note(f"invalid reply: {error}")
            raise BotError(str(error)) from None
        new_memory = new_memory[: state.config.memory_bytes]
        bank_ms = 0.0
        if self.enforce_time:
            over_ms = elapsed_us / 1000 - state.config.decision_ms - GRACE_MS
            if over_ms > state.time_bank_ms:
                raise BotTimeout("missed its deadline")
            bank_ms = max(0.0, over_ms)
        return Reply(action, new_memory, bank_ms)

    def _note(self, message: str) -> None:
        if len(self.errors) < 20:
            self.errors.append(message)


def make_rules(args) -> TableRules:
    if args.payouts == "random":
        return TableRules(
            variant=args.variant,
            players=len(args.bots),
            hand_cap=args.hand_cap,
            payouts=tuple((1, 100) for _ in range(args.paid)),
            payout_total=100,
        )
    return TableRules(variant=args.variant, players=len(args.bots), hand_cap=args.hand_cap)


_WORKER: dict = {}


def _init_worker(bot_dirs: list[str], enforce_time: bool) -> None:
    sys.setrecursionlimit(10_000)
    bots = {}
    for d in sorted(set(bot_dirs)):
        module, agent = load_bot(Path(d))
        bots[d] = InProcessBot(agent, enforce_time, bot_rngs(module))
    _WORKER["bots"] = bots


def _play_chunk(args, numbers: list[int]) -> dict:
    rules = make_rules(args)
    variant = load_variant(rules.variant)
    bots = _WORKER["bots"]
    labels = [f"{Path(b).name}#{i}" for i, b in enumerate(args.bots)]
    records = []

    async def run() -> None:
        for number in numbers:
            seating = seat_iteration(labels, seed=args.seed, iteration=number, table_size=len(labels))[0]
            table = SitAndGo(
                rules=rules, variant=variant, table_id=f"local-{number}", seed=f"{args.seed}:{number}"
            )
            seats = [bots[args.bots[labels.index(seat.entry)]] for seat in seating]
            result = await play_table(table, seats)
            points = table_points(result, table.payouts)
            places = table_places(result)
            records.append(
                {
                    "table": number,
                    "payouts": list(table.payouts),
                    "hands": result.hands_played,
                    "seats": [
                        {
                            "label": seat.entry,
                            "points": round(points[i], 6),
                            "place": places[i],
                            "failures": result.failures[i],
                            "decisions": result.decisions[i],
                        }
                        for i, seat in enumerate(seating)
                    ],
                }
            )

    asyncio.run(run())
    return {
        "records": records,
        "latency": {d: bot.latency for d, bot in bots.items()},
        "errors": {d: bot.errors for d, bot in bots.items() if bot.errors},
    }


def file_digest(bot_dir: str) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(bot_dir).rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("._"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def quantile(histogram: list[int], q: float) -> int:
    total = sum(histogram)
    if not total:
        return 0
    target, running = q * total, 0
    for value, count in enumerate(histogram):
        running += count
        if running >= target:
            return value
    return len(histogram) - 1


def latency_summary(histogram: list[int]) -> dict:
    total = sum(histogram)
    slowest = max((i for i, c in enumerate(histogram) if c), default=0)
    return {
        "decisions": total,
        "median_us": quantile(histogram, 0.5),
        "p99_us": quantile(histogram, 0.99),
        "p999_us": quantile(histogram, 0.999),
        "max_us": slowest if slowest < LATENCY_BINS - 1 else f">={LATENCY_BINS - 1}",
        "over_500us": sum(histogram[501:]),
        "over_1ms": sum(histogram[1001:]),
    }


def summarize(records: list[dict], label: str) -> dict:
    values = [s["points"] for r in records for s in r["seats"] if s["label"] == label]
    places = Counter(s["place"] for r in records for s in r["seats"] if s["label"] == label)
    failures = sum(s["failures"] for r in records for s in r["seats"] if s["label"] == label)
    decisions = sum(s["decisions"] for r in records for s in r["seats"] if s["label"] == label)
    n = len(values)
    mean = sum(values) / n if n else 0.0
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {
        "tables": n,
        "mean_points": round(mean, 3),
        "se": round(sd / math.sqrt(n), 3) if n else None,
        "places": dict(sorted(places.items())),
        "failed_decisions": failures,
        "decisions": decisions,
    }


def command_run(args) -> None:
    args.bots = [str(Path(args.hero).resolve())] + [str(Path(b).resolve()) for b in args.field]
    if not 2 <= len(args.bots) <= 10:
        raise SystemExit("Give a hero and 1 to 9 field bots.")
    for bot in args.bots:
        if not (Path(bot) / "agent.py").is_file():
            raise SystemExit(f"No agent.py in {bot}")
    workers = max(1, min(args.workers, args.tables))
    numbers = list(range(args.start, args.start + args.tables))
    chunks = [numbers[i::workers] for i in range(workers)]
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(args.bots, args.enforce_time)) as pool:
        parts = list(pool.map(_play_chunk, [args] * workers, chunks))
    elapsed = time.time() - started
    records = sorted((r for p in parts for r in p["records"]), key=lambda r: r["table"])
    latency = {}
    for part in parts:
        for bot, hist in part["latency"].items():
            merged = latency.setdefault(bot, [0] * LATENCY_BINS)
            for i, c in enumerate(hist):
                if c:
                    merged[i] += c
    errors = {}
    for part in parts:
        for bot, messages in part["errors"].items():
            errors.setdefault(bot, []).extend(messages)
    labels = [f"{Path(b).name}#{i}" for i, b in enumerate(args.bots)]
    output = {
        "meta": {
            "hero": args.bots[0],
            "hero_label": labels[0],
            "field": args.bots[1:],
            "digests": {b: file_digest(b) for b in set(args.bots)},
            "seed": args.seed,
            "start": args.start,
            "tables": args.tables,
            "payouts": args.payouts,
            "paid": args.paid if args.payouts == "random" else 3,
            "hand_cap": args.hand_cap,
            "variant": args.variant,
            "enforce_time": args.enforce_time,
            "workers": workers,
            "seconds": round(elapsed, 1),
            "host": os.uname().nodename,
        },
        "summary": {label: summarize(records, label) for label in labels},
        "latency_under_load": {Path(b).name: latency_summary(h) for b, h in latency.items()},
        "errors": errors,
        "records": records,
    }
    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(output))
    hero = output["summary"][labels[0]]
    print(
        json.dumps(
            {
                "hero": labels[0],
                "hero_summary": hero,
                "field": {k: v["mean_points"] for k, v in output["summary"].items() if k != labels[0]},
                "seconds": output["meta"]["seconds"],
                "errors": {Path(k).name: v[:3] for k, v in errors.items()},
                "out": str(out) if out else None,
            },
            indent=1,
        )
    )


def paired(baseline: dict, candidate: dict) -> dict:
    """Hero points table by table on identical seeds; the difference's mean and its SE."""
    for key in ("seed", "start", "tables", "payouts", "paid", "hand_cap", "variant"):
        if baseline["meta"][key] != candidate["meta"][key]:
            raise SystemExit(f"Runs differ in {key}; a paired comparison needs identical setups.")
    if [Path(b).name for b in baseline["meta"]["field"]] != [Path(b).name for b in candidate["meta"]["field"]]:
        raise SystemExit("Runs use different fields.")
    hb = {r["table"]: r["seats"] for r in baseline["records"]}
    hc = {r["table"]: r["seats"] for r in candidate["records"]}
    lb, lc = baseline["meta"]["hero_label"], candidate["meta"]["hero_label"]
    diffs = []
    for table in sorted(set(hb) & set(hc)):
        pb = next(s["points"] for s in hb[table] if s["label"] == lb)
        pc = next(s["points"] for s in hc[table] if s["label"] == lc)
        diffs.append(pc - pb)
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    return {
        "tables": n,
        "baseline_mean": summarize(baseline["records"], lb)["mean_points"],
        "candidate_mean": summarize(candidate["records"], lc)["mean_points"],
        "mean_diff": round(mean, 3),
        "se_diff": round(se, 3),
        "ci95": [round(mean - 1.96 * se, 3), round(mean + 1.96 * se, 3)],
        "z": round(mean / se, 2) if se else None,
        "sd_diff_per_table": round(sd, 3),
    }


def command_compare(args) -> None:
    baseline = json.loads(Path(args.baseline).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    print(json.dumps(paired(baseline, candidate), indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--hero", required=True)
    run.add_argument("--field", nargs="+", required=True)
    run.add_argument("--tables", type=int, default=100)
    run.add_argument("--start", type=int, default=0, help="First table number (for extending a run).")
    run.add_argument("--seed", default="lab")
    run.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    run.add_argument("--payouts", choices=("fixed", "random"), default="fixed")
    run.add_argument("--paid", type=int, default=3, help="Paid places with --payouts random.")
    run.add_argument("--hand-cap", type=int, default=250)
    installed = installed_variants()
    run.add_argument("--variant", default=installed[0] if len(installed) == 1 else DEFAULT_VARIANT)
    run.add_argument("--enforce-time", action="store_true")
    run.add_argument("--out")
    compare = commands.add_parser("compare")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    args = parser.parse_args()
    if args.command == "run":
        command_run(args)
    else:
        command_compare(args)


if __name__ == "__main__":
    main()
