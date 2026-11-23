"""Freezeout match results: the Chipzen bot-vs-bot format.

Heads-up: `--matches` elimination matches at 100 big blinds against one opponent,
alternating seats and the first button, each match a fresh pair of bots. Reports
the win rate with a 95% interval and the average hands per win (Chipzen seasons
rank by wins, then by fewer hands per win). With `--table` several opponents share
a table and the report is how often the bot finishes first.

    python holdem/sim/matches.py --opponent rival --matches 200
    python holdem/sim/matches.py --table rival,tag,lag,station,maniac --matches 100
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def run(job):
    policy, solver, opponents, seed, max_hands, escalate_every = job
    from bot import TransformerBot
    from field.styles import make
    from nlhe.policy import Policy
    from sim.harness import play_match

    hero = TransformerBot(seed=seed, solver=solver, summary=False)
    if policy:
        hero.policy = Policy(policy, HOLDEM / "bot" / "models" / "tables.npz", seed=seed)
        if hero.river is not None:
            hero.river.policy = hero.policy
            hero.river.ranges.policy = hero.policy
    others = [make(name, seed + 1 + i) for i, name in enumerate(opponents)]
    n = len(others) + 1
    hero_seat = seed % n
    bots = others[:hero_seat] + [hero] + others[hero_seat:]
    out = play_match(bots, seed=seed, first_dealer=(seed // n) % n, max_hands=max_hands,
                     escalate_every=escalate_every)
    stacks = out["stacks"]
    won = stacks[hero_seat] == max(stacks) and stacks.count(max(stacks)) == 1
    return {"won": bool(won), "hands": out["hands"], "errors": out["errors"][hero_seat],
            "capped": max_hands is not None and out["hands"] >= max_hands}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--opponent", default="rival")
    ap.add_argument("--table", default=None, help="comma-separated opponents sharing one table")
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--max-hands", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--escalate-every", type=int, default=None,
                    help="double the blinds every N hands, as Chipzen tournaments escalate them")
    args = ap.parse_args()
    opponents = args.table.split(",") if args.table else [args.opponent]
    jobs = [(args.policy, not args.no_solver, opponents, args.seed + i, args.max_hands,
             args.escalate_every) for i in range(args.matches)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run, jobs)
    wins = np.array([r["won"] for r in results], dtype=float)
    p = wins.mean()
    half = 1.96 * np.sqrt(p * (1 - p) / len(wins))
    hands_per_win = np.mean([r["hands"] for r in results if r["won"]]) if wins.any() else float("nan")
    fair = 1 / (len(opponents) + 1)
    print(f"vs {'+'.join(opponents)}: won {int(wins.sum())}/{len(wins)} = {p:.1%} ± {half:.1%} "
          f"(even share {fair:.0%}); hands per win {hands_per_win:.0f}; "
          f"capped {sum(r['capped'] for r in results)}; errors {sum(r['errors'] for r in results)}")


if __name__ == "__main__":
    main()
