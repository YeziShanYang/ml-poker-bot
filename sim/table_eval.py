# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Duplicate evaluation at a multi-seat table.

The bot under test and a fixed lineup of opponents play `--hands` hands at
`--stack-bb` big blinds (stacks reset every hand, the button moves each hand). The
same deck sequence is replayed once per seat with the lineup rotated, so the bot
holds every seat's cards in every position once; its result per deck, averaged over
the rotations, is one unit for the 95% interval. Runs with the same --seed, --hands,
--chunks and lineup play identical decks and can be compared pair by pair.

Lineup names are field bots (`field/styles.py`) or `shipped` (the shipped transformer
configuration, a strong opponent).

    python sim/table_eval.py --lineup shipped,shipped,rival,tag,lag --hands 300
    python sim/table_eval.py --policy new.npz --out new.json
    python sim/table_eval.py --compare new.json shipped.json
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

QUERY = str(HOLDEM / "bot" / "models" / "query.npz")


def _spec(name, args):
    if name == "shipped":
        return {"kind": "transformer", "solver": not args.no_solver, "query_ranges": QUERY,
                "fixed_work": args.fixed_work, "name": "shipped"}
    return {"kind": "field", "name": name}


def run_chunk(job):
    hero, lineup, seed, hands, stack_bb = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_cash
    n = len(lineup) + 1
    makers = [_bot_factory(spec, seed + 1 + i) for i, spec in enumerate(lineup)]
    make_hero = _bot_factory(hero, seed)
    total = np.zeros(hands)
    errors = 0
    ms = []
    for r in range(n):
        others = [m() for m in makers]
        others = others[n - 1 - r:] + others[:n - 1 - r]  # rotate the lineup with the hero
        bots = others[:r] + [make_hero()] + others[r:]
        out = play_cash(bots, seed, hands, stack_bb=stack_bb)
        total += out["results"][:, r]
        errors += out["errors"][r]
        ms += out["decide_ms"][r]
    return {"a": (total / n).tolist(), "errors": errors, "max_ms": float(max(ms) if ms else 0.0)}


def bb100(chips, bb=10):
    x = np.asarray(chips, dtype=float) / bb * 100
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def compare(path_a, path_b):
    a, b = (json.loads(Path(p).read_text()) for p in (path_a, path_b))
    n = min(len(a["per_deck_chips"]), len(b["per_deck_chips"]))
    mean, half = bb100(np.array(a["per_deck_chips"][:n]) - np.array(b["per_deck_chips"][:n]))
    print(f"{mean:+.1f} ± {half:.1f} bb/100 paired difference ({n} decks)")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="policy .npz for the bot under test (default: shipped)")
    ap.add_argument("--lineup", default="shipped,shipped,rival,tag,lag")
    ap.add_argument("--hands", type=int, default=300, help="decks per run (each played once per seat)")
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--stack-bb", type=int, default=100)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--fixed-work", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    hero = {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver,
            "query_ranges": QUERY, "fixed_work": args.fixed_work}
    lineup = [_spec(name, args) for name in args.lineup.split(",")]
    per = args.hands // args.chunks
    jobs = [(hero, lineup, args.seed + 1000 * c, per, args.stack_bb) for c in range(args.chunks)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run_chunk, jobs)
    a = [x for r in results for x in r["a"]]
    mean, half = bb100(a)
    errors = sum(r["errors"] for r in results)
    print(f"{len(lineup) + 1} seats vs {args.lineup}: {mean:+.1f} ± {half:.1f} bb/100 "
          f"({len(a)} decks x {len(lineup) + 1} seats, errors {errors}, "
          f"max {max(r['max_ms'] for r in results):.0f} ms)")
    if args.out:
        Path(args.out).write_text(json.dumps({"hero": hero, "lineup": args.lineup, "seed": args.seed,
                                              "per_deck_chips": a}, indent=1))


if __name__ == "__main__":
    main()
