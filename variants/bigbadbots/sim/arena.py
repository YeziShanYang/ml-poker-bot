# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Head-to-head and round-robin evaluation in the arena.

Every seed is played twice with the seats swapped, so both bots see the same
body offers and lots from each seat. Win rates come with Wilson 95% intervals.

    python -m sim.arena b3 rusher zoner turtle --seeds 50 --workers 6
    python -m sim.arena b3 rusher --seeds 100 --rules path/to/B3CFG.txt

Run from ``variants/bigbadbots/``. The first bot named is the one under test: with more
than two names, it plays each of the others, and the others do not play each
other unless ``--round-robin`` is given.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "sim"

from .match import play_match  # noqa: E402
from .rules import load_rule_set  # noqa: E402


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _job(args):
    rules, a, b, seed = args
    first = play_match(rules, (a, b), seed)
    second = play_match(rules, (b, a), seed)
    return a, b, seed, first, second


def summarise(a: str, b: str, games: list[tuple[dict, dict]]) -> dict:
    wins = draws = 0.0
    n = 0
    round_diff = 0
    worst_ms = 0.0
    bodies: dict[str, int] = {}
    errors = 0
    for first, second in games:
        for record, seat_a in ((first, 0), (second, 1)):
            n += 1
            w = record["winner"]
            if w is None:
                draws += 1
                wins += 0.5
            elif w == seat_a:
                wins += 1
            round_diff += record["rounds_won"][seat_a] - record["rounds_won"][1 - seat_a]
            worst_ms = max(worst_ms, record["decide_ms_max"][seat_a])
            body = record["bodies"][seat_a]
            bodies[body] = bodies.get(body, 0) + 1
            # The bot catches its own errors and logs them; its log counts too.
            errors += record["errors"][seat_a] + record["violations"][seat_a] + record["logs"][seat_a].count("B3ERR")
    lo, hi = wilson(wins, n)
    return {
        "a": a,
        "b": b,
        "games": n,
        "win_rate": wins / max(1, n),
        "ci95": [lo, hi],
        "draws": draws,
        "round_diff_per_game": round_diff / max(1, n),
        "worst_decide_ms": worst_ms,
        "errors": errors,
        "bodies": dict(sorted(bodies.items(), key=lambda kv: -kv[1])),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Big Bad Bots arena")
    ap.add_argument("bots", nargs="+", help="aliases (b3, rusher, zoner, turtle, masher, blocker, random, idler) or path.py:Class")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--rules", default=None, help="a real rule set: a B3CFG line, a game_config or a rule_set JSON")
    ap.add_argument("--round-robin", action="store_true")
    ap.add_argument("--json", default=None, help="write the summaries here")
    args = ap.parse_args(argv)

    rules = load_rule_set(args.rules)
    names = args.bots
    pairs = []
    if args.round_robin:
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    else:
        pairs = [(names[0], other) for other in names[1:]] or [(names[0], names[0])]
    jobs = [(rules, a, b, s) for a, b in pairs for s in range(args.first_seed, args.first_seed + args.seeds)]
    results: dict[tuple[str, str], list] = {p: [] for p in pairs}
    if args.workers <= 1:
        outputs = map(_job, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        outputs = pool.map(_job, jobs, chunksize=1)
    for a, b, seed, first, second in outputs:
        results[(a, b)].append((first, second))
    summaries = [summarise(a, b, games) for (a, b), games in results.items()]
    print(f"{'bot':10s} {'vs':10s} {'games':>5s} {'win%':>6s} {'95% CI':>13s} {'rounds +/-':>10s} {'max ms':>7s}  bodies")
    for s in summaries:
        lo, hi = s["ci95"]
        top = ", ".join(f"{k} {v}" for k, v in list(s["bodies"].items())[:3])
        print(
            f"{s['a']:10s} {s['b']:10s} {s['games']:5d} {100 * s['win_rate']:6.1f} "
            f"[{100 * lo:4.1f}, {100 * hi:4.1f}] {s['round_diff_per_game']:10.2f} {s['worst_decide_ms']:7.1f}  {top}"
        )
        if s["errors"]:
            print(f"  {s['a']} logged errors or answered badly {s['errors']} times")
    if args.json:
        Path(args.json).write_text(json.dumps(summaries, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
