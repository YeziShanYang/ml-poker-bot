# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up duplicate benchmark between any two bots, one shared yardstick for bot work.

Each opponent gets `--hands` duplicate pairs at 100 big blinds (the same decks twice,
seats swapped; one pair is one unit for the 95% interval). Results are the bot under
test's big blinds per 100 hands, raw and with all-in luck removed (`sim.luck`), plus
its mean and slowest decision time.

Bot names are those `field.styles.make` accepts (rival, sdk_tag, tag, lag, nit, maniac,
station, pushfold, znit, zreg, zstation, pop_<archetype>, x:<module in field/>) and
`v3`, the shipped transformer bot in its cash configuration (no river solver, no
tournament veto, 8,000 equity deals, the 4-bet prior).

    python sim/field_bench.py --bot x:ehs_bot --hands 400 --workers 2
    python sim/field_bench.py --bot pop_reg --opponents rival,v3 --out bench.json

Runs with the same --seed, --hands and --chunks play identical decks.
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

from sim.evaluate import bb100, run_one  # noqa: E402

DEFAULT_OPPONENTS = "rival,v3,sdk_tag,tag,lag,nit,station,maniac"


def spec(name):
    if name == "v3":
        return {"kind": "transformer", "name": "v3", "solver": False, "fixed_work": True, "tournament": None,
                "equity_samples": 8000, "raise_prior": True}
    return {"kind": "field", "name": name}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", required=True)
    ap.add_argument("--opponents", default=DEFAULT_OPPONENTS)
    ap.add_argument("--hands", type=int, default=400, help="duplicate pairs per opponent")
    ap.add_argument("--chunks", type=int, default=4, help="seed chunks per opponent (parallelism)")
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    hero = spec(args.bot)
    per = max(1, args.hands // args.chunks)
    stack = int(args.stack_bb) if float(args.stack_bb).is_integer() else args.stack_bb
    jobs = [(hero, spec(o), args.seed + 1000 * c, per, stack)
            for o in args.opponents.split(",") for c in range(args.chunks)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    merged = {}
    for job, r in zip(jobs, results):
        m = merged.setdefault(job[1]["name"], {"a": [], "adj": [], "errors": 0, "max_ms": 0.0, "ms": []})
        m["a"] += r["a"]
        m["adj"] += r["adjusted"]
        m["errors"] += r["errors"]
        m["max_ms"] = max(m["max_ms"], r["max_ms"])
        m["ms"].append(r["mean_ms"])
    report = {}
    print(f"{args.bot} at {args.stack_bb:g} bb, duplicate pairs, bb/100 for {args.bot}")
    for name, m in merged.items():
        mean, half = bb100(m["a"])
        amean, ahalf = bb100(m["adj"])
        report[name] = {"bb_per_100": round(mean, 1), "ci95": round(half, 1), "bb_per_100_adjusted": round(amean, 1),
                        "ci95_adjusted": round(ahalf, 1), "pairs": len(m["a"]), "per_pair_adjusted": m["adj"],
                        "errors": m["errors"], "mean_ms": round(float(np.mean(m["ms"])), 1),
                        "max_ms": round(m["max_ms"], 1)}
        print(f"  vs {name:>12}: {amean:+8.1f} ± {ahalf:6.1f} luck-adjusted (raw {mean:+8.1f} ± {half:6.1f}), "
              f"{len(m['a'])} pairs, errors {m['errors']}, mean {np.mean(m['ms']):.1f} ms, max {m['max_ms']:.0f} ms",
              flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"bot": args.bot, "seed": args.seed, "hands": args.hands,
                                              "results": report}, indent=1))


if __name__ == "__main__":
    main()
