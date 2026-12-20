# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Freezeout match results: the Chipzen bot-vs-bot format.

Heads-up: `--matches` duplicate pairs of elimination matches against one opponent
(1,000 chips, blinds 5/10, optional blind escalation). Each pair plays the same
deck sequence twice with the seats swapped, so the bot under test receives in one
match the cards its opponent received in the other. Reported per pair:

- win rate, with a 95% interval;
- the luck-adjusted win estimate `won - luck / total chips` (see `sim.luck`): same
  expectation as the win rate, with the noise of all-in runouts removed;
- hands per win (Chipzen seasons rank by wins, then by fewer hands per win);
- how deep the effective stacks were, as a share of all hands played.

With `--table` several opponents share a table and the report is how often the bot
finishes first (no duplicate seating or luck adjustment).

    python sim/matches.py --opponent rival --matches 200
    python sim/matches.py --opponent rival --matches 200 --pushfold 12 --out a.json
    python sim/matches.py --compare a.json b.json
    python sim/matches.py --table rival,tag,lag,station,maniac --matches 100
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

STARTING_STACK = 1000
DEPTH_EDGES = (0, 10, 15, 20, 30, 50, 100, np.inf)


def _hero_spec(args):
    return {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver,
            "query": args.query_policy, "query_ranges": args.query_ranges,
            "fixed_work": args.fixed_work, "pushfold": args.pushfold, "pushfold_spots": args.pushfold_spots,
            "tournament": args.tournament or None, "tournament_model": args.tournament_model,
            "tournament_table": args.tournament_table, "guards": args.guards,
            "raise_prior": args.raise_prior, "equity_samples": args.equity_samples or None, "models": args.models, "hu_models": args.hu_models,
            "allin_rule": args.allin_rule}


def _opponent_spec(name, args):
    if name == "baseline":
        return {"kind": "transformer", "policy": args.baseline, "solver": not args.no_solver,
                "query_ranges": args.baseline_query_ranges, "fixed_work": args.fixed_work,
                "pushfold": args.baseline_pushfold, "name": "baseline", "allin_rule": args.baseline_allin_rule}
    return {"kind": "field", "name": name}


def run_pair(job):
    """One duplicate pair of heads-up freezeouts; hero is seat 0, then seat 1."""
    hero, opponent, seed, max_hands, escalate_every = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_match
    make_hero, make_opp = _bot_factory(hero, seed), _bot_factory(opponent, seed + 1)
    out = []
    for hero_seat in (0, 1):
        bots = [make_hero(), make_opp()] if hero_seat == 0 else [make_opp(), make_hero()]
        m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=max_hands,
                       escalate_every=escalate_every, first_dealer=0)
        stacks = m["stacks"]
        won = float(stacks[hero_seat] > stacks[1 - hero_seat]) + 0.5 * (stacks[0] == stacks[1])
        out.append({"won": won, "luck": m["luck"][hero_seat], "hands": m["hands"],
                    "depths": np.histogram(m["depths"], DEPTH_EDGES)[0].tolist(),
                    "errors": m["errors"][hero_seat],
                    "capped": max_hands is not None and m["hands"] >= max_hands})
    return out


def run_table(job):
    hero, opponents, seed, max_hands, escalate_every = job
    from field.styles import make
    from sim.evaluate import _bot_factory
    from sim.harness import play_match
    others = [make(name, seed + 1 + i) for i, name in enumerate(opponents)]
    n = len(others) + 1
    hero_seat = seed % n
    bots = others[:hero_seat] + [_bot_factory(hero, seed)()] + others[hero_seat:]
    m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, first_dealer=(seed // n) % n,
                   max_hands=max_hands, escalate_every=escalate_every)
    stacks = m["stacks"]
    won = stacks[hero_seat] == max(stacks) and stacks.count(max(stacks)) == 1
    return {"won": bool(won), "hands": m["hands"], "errors": m["errors"][hero_seat],
            "capped": max_hands is not None and m["hands"] >= max_hands,
            "max_ms": float(max(m["decide_ms"][hero_seat] or [0.0]))}


def _interval(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def summarize_pairs(pairs):
    raw = np.array([(a["won"] + b["won"]) / 2 for a, b in pairs])
    adj = np.array([((a["won"] - a["luck"] / (2 * STARTING_STACK))
                     + (b["won"] - b["luck"] / (2 * STARTING_STACK))) / 2 for a, b in pairs])
    games = [g for p in pairs for g in p]
    wins = [g["hands"] for g in games if g["won"] == 1]
    depth = np.sum([g["depths"] for g in games], axis=0)
    return {"raw": raw.tolist(), "adjusted": adj.tolist(), "win": _interval(raw),
            "win_adjusted": _interval(adj), "hands_per_win": float(np.mean(wins)) if wins else None,
            "mean_hands": float(np.mean([g["hands"] for g in games])),
            "depth_share": (depth / max(1, depth.sum())).tolist(),
            "errors": int(sum(g["errors"] for g in games)), "capped": int(sum(g["capped"] for g in games))}


def compare(path_a, path_b):
    a, b = (json.loads(Path(p).read_text()) for p in (path_a, path_b))
    if "table" in a and "table" in b:  # table runs: first-place difference, paired by seed
        won_b = dict(zip(b["seeds"], b["won"]))
        d = [float(w) - float(won_b[sd]) for sd, w in zip(a["seeds"], a["won"]) if sd in won_b]
        mean, half = _interval(np.array(d))
        print(f"first place: {mean:+.3f} ± {half:.3f} difference ({len(d)} matches, paired by seed)")
        return
    n = min(len(a["raw"]), len(b["raw"]))
    for key in ("raw", "adjusted"):
        mean, half = _interval(np.array(a[key][:n]) - np.array(b[key][:n]))
        print(f"{key:>9}: {mean:+.3f} ± {half:.3f} win-rate difference ({n} pairs)")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--query-policy", default=None)
    ap.add_argument("--query-ranges", default=str(HOLDEM / "bot" / "models" / "query.npz"),
                    help="hand-query model for the river solver's ranges (the shipped setting)")
    ap.add_argument("--pushfold", type=float, default=0.0,
                    help="use the jam/fold table at or below this many big blinds (0: off)")
    ap.add_argument("--pushfold-spots", default="jam,call", help="which jam/fold spots the table plays")
    ap.add_argument("--tournament", type=float, default=0.0,
                    help="veto all-ins that lower the match-win chance by more than this (0: off)")
    ap.add_argument("--tournament-model", default=None, help="heads-up tournament model (default: the shipped one)")
    ap.add_argument("--tournament-table", default=None,
                    help="table model for the veto with 3+ players left (default: off)")
    ap.add_argument("--guards", action="store_true",
                    help="decision-layer guards (nlhe.guards: commit to all-in, no folds at a clear price)")
    ap.add_argument("--raise-prior", action="store_true",
                    help="blend a tight prior into reads of deep preflop 4-bets (nlhe.raise_prior)")
    ap.add_argument("--equity-samples", type=int, default=0,
                    help="Monte Carlo deals for the equity features and read (0: training's 64)")
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--fixed-work", action="store_true")
    ap.add_argument("--models", default=None, help="model directory for the bot under test (default: bot/models)")
    ap.add_argument("--hu-models", default=None,
                    help="model directory whose policy plays hands dealt heads-up (default: <models>/hu if present)")
    ap.add_argument("--opponent", default="rival", help="field bot name, or 'baseline' for --baseline")
    ap.add_argument("--baseline", default=None, help="policy .npz for the 'baseline' opponent")
    ap.add_argument("--baseline-query-ranges", default=None)
    ap.add_argument("--baseline-pushfold", type=float, default=0.0)
    ap.add_argument("--table", default=None, help="comma-separated opponents sharing one table")
    ap.add_argument("--matches", type=int, default=200, help="duplicate pairs (heads-up) or matches (table)")
    ap.add_argument("--max-hands", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--escalate-every", type=int, default=None,
                    help="double the blinds every N hands, as Chipzen tournaments escalate them")
    ap.add_argument("--allin-rule", default=None,
                    help="hero's all-in rule (nlhe.actions.allin_allowed): K,B, 'on' or 'off' "
                         "(default: whatever each policy file was trained with)")
    ap.add_argument("--baseline-allin-rule", default=None, help="the same for --baseline")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    hero = _hero_spec(args)
    if args.table:
        opponents = args.table.split(",")
        jobs = [(hero, opponents, args.seed + i, args.max_hands, args.escalate_every)
                for i in range(args.matches)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(run_table, jobs)
        p, half = _interval([r["won"] for r in results])
        hands_per_win = np.mean([r["hands"] for r in results if r["won"]]) if any(r["won"] for r in results) \
            else float("nan")
        print(f"vs {'+'.join(opponents)}: first in {p:.1%} ± {half:.1%} (even share "
              f"{1 / (len(opponents) + 1):.0%}); hands per win {hands_per_win:.0f}; "
              f"capped {sum(r['capped'] for r in results)}; errors {sum(r['errors'] for r in results)}; "
              f"max decision {max(r['max_ms'] for r in results):.0f} ms")
        if args.out:
            Path(args.out).write_text(json.dumps({"hero": hero, "table": opponents, "seed": args.seed,
                                                  "seeds": [j[2] for j in jobs], "won": [r["won"] for r in results],
                                                  "hands": [r["hands"] for r in results],
                                                  "max_ms": max(r["max_ms"] for r in results)}))
        return
    opponent = _opponent_spec(args.opponent, args)
    jobs = [(hero, opponent, args.seed + 7919 * i, args.max_hands, args.escalate_every)
            for i in range(args.matches)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pairs = pool.map(run_pair, jobs)
    s = summarize_pairs(pairs)
    (w, wh), (a, ah) = s["win"], s["win_adjusted"]
    labels = [f"<{DEPTH_EDGES[1]}"] + [f"{lo}-{hi}" for lo, hi in zip(DEPTH_EDGES[1:-2], DEPTH_EDGES[2:-1])] \
        + [f">{DEPTH_EDGES[-2]}"]
    print(f"vs {args.opponent}: won {w:.1%} ± {wh:.1%}, luck-adjusted {a:.1%} ± {ah:.1%} "
          f"({len(pairs)} duplicate pairs); hands per win {s['hands_per_win'] or float('nan'):.0f}, "
          f"mean match {s['mean_hands']:.0f} hands; capped {s['capped']}; errors {s['errors']}")
    print("hands by effective stack (bb): " + ", ".join(f"{lab} {100 * x:.0f}%"
                                                        for lab, x in zip(labels, s["depth_share"])))
    if args.out:
        Path(args.out).write_text(json.dumps({"hero": hero, "opponent": opponent, "seed": args.seed,
                                              "escalate_every": args.escalate_every, **s}, indent=1))


if __name__ == "__main__":
    main()
