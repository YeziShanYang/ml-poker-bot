"""Heads-up duplicate evaluation of a bot against the field and the held-out rival.

For each opponent, `--hands` duplicate pairs at 100 big blinds: the same decks are
played twice with the seats swapped, and each pair is one independent unit for the
95% interval. Results are in big blinds per 100 hands for the bot under test.

    python holdem/sim/evaluate.py --policy holdem/bot/models/policy.npz --hands 500
    python holdem/sim/evaluate.py --policy A.npz --baseline B.npz   # paired A vs B
    python holdem/sim/evaluate.py --compare run_a.json run_b.json    # paired difference

Two runs with the same --seed, --hands and --chunks play identical decks, so their
per-pair results can be differenced pair by pair.
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OPPONENTS = ("rival", "sdk_tag", "sdk_call", "sdk_random", "nit", "tag", "lag", "maniac",
             "station", "pushfold")


def _bot_factory(spec, seed):
    from field.styles import make
    if spec["kind"] == "transformer":
        from bot import TransformerBot

        def build():
            # The hand-query model is used only when the spec names one, so a bot given a
            # transformer policy file is that policy alone.
            b = TransformerBot(models=spec.get("models"), seed=seed, solver=spec.get("solver", True),
                               summary=False, query=bool(spec.get("query") or spec.get("query_ranges")),
                               fixed_work=spec.get("fixed_work", False))
            if spec.get("query"):
                from nlhe.policy import QueryPolicy
                from nlhe.ranges import QueryRangeEstimator
                b.policy = QueryPolicy(spec["query"], HOLDEM / "bot" / "models" / "tables.npz", seed=seed)
                if b.river is not None:
                    b.river.policy = b.policy
                    b.river.ranges = QueryRangeEstimator(b.policy, b.policy.model)
            elif spec.get("policy"):
                from nlhe.policy import Policy
                b.policy = Policy(spec["policy"], HOLDEM / "bot" / "models" / "tables.npz", seed=seed)
            if spec.get("query_ranges") and b.river is not None:
                # Transformer policy decides; the hand-query model only supplies our river range.
                from nlhe.query_model import QueryModel
                from nlhe.ranges import QueryRangeEstimator
                b.river.policy = b.policy
                b.river.ranges = QueryRangeEstimator(b.policy, QueryModel(spec["query_ranges"]))
                if b.river is not None:
                    b.river.policy = b.policy
                    b.river.ranges.policy = b.policy  # RiverPlayer and its RangeEstimator
            return b
        return build
    return lambda: make(spec["name"], seed)


def run_one(job):
    hero, opponent, seed, hands, stack_bb = job
    from sim.harness import duplicate_cash
    t = time.time()
    out = duplicate_cash(_bot_factory(hero, seed), _bot_factory(opponent, seed + 1), seed, hands,
                         stack_bb=stack_bb)
    ms = out["decide_ms_a"]
    return {"opponent": opponent.get("name") or opponent.get("policy"), "a": out["a"].tolist(),
            "errors": out["errors_a"], "mean_ms": float(np.mean(ms)) if ms else 0.0,
            "max_ms": float(np.max(ms)) if ms else 0.0, "seconds": time.time() - t}


def bb100(chips, bb=10):
    x = np.asarray(chips, dtype=float) / bb * 100
    se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), 1.96 * se


def compare(path_a, path_b):
    a = json.loads(Path(path_a).read_text())["results"]
    b = json.loads(Path(path_b).read_text())["results"]
    for name in a:
        if name not in b:
            continue
        x, y = np.array(a[name]["per_pair_chips"]), np.array(b[name]["per_pair_chips"])
        n = min(len(x), len(y))
        mean, half = bb100(x[:n] - y[:n])
        print(f"{name:>14}: {mean:+8.1f} ± {half:6.1f} bb/100 paired difference ({n} pairs)")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(HOLDEM / "bot" / "models" / "policy.npz"))
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--fixed-work", action="store_true",
                    help="solver runs a fixed number of iterations with no clock, so runs repeat exactly")
    ap.add_argument("--query-policy", default=None, help="hand-query model .npz as the hero's policy")
    ap.add_argument("--query-ranges", default=None,
                    help="hand-query model .npz used only for the hero's river ranges")
    ap.add_argument("--baseline", default=None, help="evaluate against another policy file instead")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--chunks", type=int, default=2, help="seed chunks per opponent (parallelism)")
    ap.add_argument("--stack-bb", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hero = {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver,
            "query": args.query_policy, "query_ranges": args.query_ranges,
            "fixed_work": args.fixed_work}
    if args.baseline:
        opponents = [{"kind": "transformer", "policy": args.baseline, "solver": not args.no_solver,
                      "name": Path(args.baseline).name, "fixed_work": args.fixed_work}]
    else:
        opponents = [{"kind": "field", "name": n} for n in args.opponents.split(",")]
    per = args.hands // args.chunks
    jobs = [(hero, opp, args.seed + 1000 * c, per, args.stack_bb)
            for opp in opponents for c in range(args.chunks)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run_one, jobs)
    merged = {}
    for r in results:
        m = merged.setdefault(r["opponent"], {"a": [], "errors": 0, "max_ms": 0.0, "ms": []})
        m["a"] += r["a"]
        m["errors"] += r["errors"]
        m["max_ms"] = max(m["max_ms"], r["max_ms"])
        m["ms"].append(r["mean_ms"])
    report = {}
    for name, m in merged.items():
        mean, half = bb100(m["a"])
        report[name] = {"bb_per_100": round(mean, 1), "ci95": round(half, 1), "pairs": len(m["a"]),
                        "per_pair_chips": m["a"],
                        "errors": m["errors"], "mean_ms": round(float(np.mean(m["ms"])), 1),
                        "max_ms": round(m["max_ms"], 1)}
        print(f"{name:>14}: {mean:+8.1f} ± {half:6.1f} bb/100  ({len(m['a'])} pairs, "
              f"errors {m['errors']}, max {m['max_ms']:.0f} ms)", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"policy": args.policy, "solver": not args.no_solver,
                                              "hands": args.hands, "results": report}, indent=2))


if __name__ == "__main__":
    main()
