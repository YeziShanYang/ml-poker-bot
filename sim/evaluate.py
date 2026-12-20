# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up duplicate evaluation of a bot against the field and the held-out rival.

For each opponent, `--hands` duplicate pairs at 100 big blinds (or each depth in
`--stack-bb 10,20,100`): the same decks are played twice with the seats swapped, and
each pair is one independent unit for the 95% interval. Results are in big blinds
per 100 hands for the bot under test, raw and with all-in luck removed (`sim.luck`;
same expectation, less noise).

    python sim/evaluate.py --policy bot/models/policy.npz --hands 500
    python sim/evaluate.py --policy A.npz --baseline B.npz   # paired A vs B
    python sim/evaluate.py --compare run_a.json run_b.json    # paired difference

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


# nlhe.features.EQUITY_SAMPLES. Specs without "equity_samples" use it, drawn from the policy's
# generator as in training; with "equity_samples" the deals are seeded from the decision state.
EQUITY_SAMPLES_TRAINING = 64


def _tournament_args(spec):
    """Bot arguments for the all-in veto from a spec.

    "tournament": a heads-up model path, a veto margin, or off (missing or 0: off, whatever
    the bot's default); "tournament_model": a heads-up model path to use with that margin;
    "tournament_table": a table model path, True for the shipped file, or off;
    "tournament_check": False compares all-ins with folding even when checking is free."""
    value, model = spec.get("tournament"), spec.get("tournament_model")
    out = {"tournament_table": (spec.get("tournament_table") or False) if value else False}
    if "tournament_check" in spec:
        out["tournament_check"] = bool(spec["tournament_check"])
    if not value:
        return dict(out, tournament=False)
    if isinstance(value, str):
        return dict(out, tournament=value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return dict(out, tournament=model or True, tournament_margin=float(value))
    return dict(out, tournament=model or True)


def _bot_factory(spec, seed):
    from field.styles import make
    if spec["kind"] == "v7":
        from v7_bot import V7Bot
        return lambda: V7Bot(models=spec["models"], seed=seed, summary=False,
                             multiway_models=spec.get("fallback"), sixmax_tour=spec.get("sixmax_tour"))
    if spec["kind"] == "transformer":
        from bot import TransformerBot

        def build():
            # The hand-query model is used only when the spec names one, so a bot given a
            # transformer policy file is that policy alone.
            b = TransformerBot(models=spec.get("models"), seed=seed, solver=spec.get("solver", True),
                               summary=False, query=bool(spec.get("query") or spec.get("query_ranges")),
                               fixed_work=spec.get("fixed_work", False),
                               pushfold_bb=spec.get("pushfold") or 0,
                               pushfold_spots=tuple((spec.get("pushfold_spots") or "jam,call").split(",")),
                               guards=bool(spec.get("guards", False)),
                               raise_prior=bool(spec.get("raise_prior", False)),
                               equity_samples=int(spec.get("equity_samples") or EQUITY_SAMPLES_TRAINING),
                               seeded_features=bool(spec.get("equity_samples")),
                               tendency_inputs=spec.get("tendency_inputs", True),
                               hu_models=spec.get("hu_models"),
                               allin_rule=spec.get("allin_rule"),
                               river_ranges=spec.get("river_ranges", "exact"),
                               river_opponent=spec.get("river_opponent", "read"), copies=spec.get("copies"),
                               safe_gadget=spec.get("safe_gadget", "maxmargin"),
                               **_tournament_args(spec))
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
            b.policy.equity_samples = b.equity_samples  # a replaced policy keeps the bot's settings
            b.policy.state_seeded = bool(spec.get("equity_samples"))
            # "allin_rule": None plays each policy's own rule (from its weights), "off" none, "K,B" that rule
            b.set_allin_rule(spec.get("allin_rule"))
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
            "adjusted": out["a_adjusted"].tolist(), "stack_bb": stack_bb,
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
        line = f"{name:>14}: {mean:+8.1f} ± {half:6.1f} bb/100 paired difference ({n} pairs)"
        if "per_pair_adjusted" in a[name] and "per_pair_adjusted" in b[name]:
            xa, ya = np.array(a[name]["per_pair_adjusted"]), np.array(b[name]["per_pair_adjusted"])
            mean, half = bb100(xa[:n] - ya[:n])
            line += f"; luck-adjusted {mean:+8.1f} ± {half:6.1f}"
        print(line)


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
    ap.add_argument("--baseline-query-ranges", default=None,
                    help="hand-query model for the baseline's river ranges (the shipped setting)")
    ap.add_argument("--pushfold", type=float, default=0.0,
                    help="hero uses the jam/fold table at or below this many big blinds (0: off)")
    ap.add_argument("--pushfold-spots", default="jam,call", help="which jam/fold spots the table plays")
    ap.add_argument("--baseline-pushfold", type=float, default=0.0)
    ap.add_argument("--tournament", type=float, default=0.0,
                    help="hero vetoes all-ins that lower its match-win chance by more than this (0: off)")
    ap.add_argument("--equity-samples", type=int, default=0,
                    help="hero's Monte Carlo deals for equity features (0: training's 64)")
    ap.add_argument("--guards", action="store_true", help="hero uses the decision-layer guards (nlhe.guards)")
    ap.add_argument("--raise-prior", action="store_true", help="hero blends the 4-bet prior into reads")
    ap.add_argument("--models", default=None, help="hero's model directory (default: bot/models)")
    ap.add_argument("--allin-rule", default=None,
                    help="hero's all-in rule (nlhe.actions.allin_allowed): K,B, 'on' or 'off' "
                         "(default: whatever each policy file was trained with)")
    ap.add_argument("--baseline-allin-rule", default=None, help="the same for --baseline")
    ap.add_argument("--opponents", default=",".join(OPPONENTS))
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--chunks", type=int, default=2, help="seed chunks per opponent (parallelism)")
    ap.add_argument("--stack-bb", default="100", help="effective stack in big blinds; a comma list runs each")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hero = {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver,
            "query": args.query_policy, "query_ranges": args.query_ranges,
            "fixed_work": args.fixed_work, "pushfold": args.pushfold, "pushfold_spots": args.pushfold_spots,
            "tournament": args.tournament or None, "equity_samples": args.equity_samples or None,
            "guards": args.guards, "raise_prior": args.raise_prior, "models": args.models,
            "allin_rule": args.allin_rule}
    if args.baseline:
        opponents = [{"kind": "transformer", "policy": args.baseline, "solver": not args.no_solver,
                      "name": Path(args.baseline).name, "fixed_work": args.fixed_work,
                      "query_ranges": args.baseline_query_ranges, "pushfold": args.baseline_pushfold,
                      "allin_rule": args.baseline_allin_rule}]
    else:
        opponents = [{"kind": "field", "name": n} for n in args.opponents.split(",")]
    per = args.hands // args.chunks
    depths = [float(d) if "." in d else int(d) for d in str(args.stack_bb).split(",")]
    jobs = [(hero, opp, args.seed + 1000 * c, per, d)
            for d in depths for opp in opponents for c in range(args.chunks)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run_one, jobs)
    merged = {}
    for r in results:
        key = r["opponent"] if len(depths) == 1 else f"{r['opponent']}@{r['stack_bb']}bb"
        m = merged.setdefault(key, {"a": [], "adj": [], "errors": 0, "max_ms": 0.0, "ms": []})
        m["a"] += r["a"]
        m["adj"] += r["adjusted"]
        m["errors"] += r["errors"]
        m["max_ms"] = max(m["max_ms"], r["max_ms"])
        m["ms"].append(r["mean_ms"])
    report = {}
    for name, m in merged.items():
        mean, half = bb100(m["a"])
        amean, ahalf = bb100(m["adj"])
        report[name] = {"bb_per_100": round(mean, 1), "ci95": round(half, 1),
                        "bb_per_100_adjusted": round(amean, 1), "ci95_adjusted": round(ahalf, 1),
                        "pairs": len(m["a"]), "per_pair_chips": m["a"], "per_pair_adjusted": m["adj"],
                        "errors": m["errors"], "mean_ms": round(float(np.mean(m["ms"])), 1),
                        "max_ms": round(m["max_ms"], 1)}
        print(f"{name:>18}: {mean:+8.1f} ± {half:6.1f} bb/100, luck-adjusted {amean:+8.1f} ± {ahalf:6.1f} "
              f"({len(m['a'])} pairs, errors {m['errors']}, max {m['max_ms']:.0f} ms)", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"policy": args.policy, "solver": not args.no_solver,
                                              "hands": args.hands, "allin_rule": args.allin_rule,
                                              "results": report}, indent=2))


if __name__ == "__main__":
    main()
