# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Match-state data for the tournament model: heads-up freezeouts, labeled by who won.

Plays duplicate heads-up freezeouts (1,000 chips, blinds 5/10, fixed solver work)
between the shipped configuration and a mix of opponents: the field bots and earlier
versions of the bot (transformer policies without the solver). The held-out rival
is not used. For every hand, from the shipped bot's seat, it records what the bot
can observe when the hand starts:

- its share of the chips in play and the total chips in big blinds;
- the hand number;
- the opponent's tendency features (`nlhe.opponents.Tracker`, as the bot computes
  them from completed hands);
- its net chips per hand played so far;

and, as the label, whether the bot won the match.

With `--seats N` (3 to 6) it plays table freezeouts instead: the bot and N - 1
opponents drawn from the same mix, the bot's seat and the first dealer varying by
match, recording per hand also the number of players left, with the opponent
features averaged over the live opponents, and as the label whether the bot finished
first. `--solver` and `--tournament` set the bot's configuration (default: river
solver off, tournament veto on at margin 0.02, as shipped).

    python training/build_tournament_data.py --pairs-per-opponent 90
    python training/build_tournament_data.py --seats 6 --matches 2000 --out multi.npz
"""

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STARTING_STACK = 1000
RUNS = HOLDEM / "training" / "runs"
FIELD = ("sdk_tag", "tag", "lag", "nit", "maniac", "station", "pushfold", "sdk_call", "sdk_random")
VERSIONS = {
    "shipped": HOLDEM / "bot" / "models" / "policy.npz",
    "v2_150": RUNS / "v2" / "policy_0150.npz",
    "v4": RUNS / "v4" / "policy_latest.npz",
    **{f"league_r{r}": RUNS / "league" / f"r{r}" / "policy" / "policy_latest.npz" for r in range(1, 6)},
}


def opponent_specs():
    specs = [{"kind": "field", "name": n} for n in FIELD]
    for name, p in VERSIONS.items():
        # v4 is a hand-query policy; the others are policy transformers.
        key = "query" if "cfg_pub_layers" in np.load(p).files else "policy"
        specs.append({"kind": "transformer", key: str(p), "solver": False, "name": name})
    return specs


def match_rows(m, hero):
    """Per-hand features from the bot's seat for one recorded match, and its result."""
    from nlhe.opponents import Tracker
    opp = 1 - hero
    tracker = Tracker()
    rows = []
    for r in m["hand_records"]:
        start = r["start"]
        total = start[0] + start[1]
        n = r["n"]
        net = (start[hero] - STARTING_STACK) / (n - 1) if n > 1 else 0.0
        rows.append([start[hero] / total, total / r["bb"], n, net / r["bb"], *tracker.features([opp])])
        tracker.update(r["history"])
    stacks = m["stacks"]
    won = float(stacks[hero] > stacks[opp]) + 0.5 * (stacks[0] == stacks[1])
    return np.array(rows, dtype=np.float32), won


def table_rows(m, hero):
    """Per-hand features from the bot's seat at a multi-seat table, and whether it finished first."""
    from nlhe.opponents import Tracker
    tracker = Tracker()
    rows = []
    for r in m["hand_records"]:
        start = r["start"]
        total = sum(start)
        n = r["n"]
        live = [s for s, x in enumerate(start) if x > 0]
        opps = [s for s in live if s != hero]
        net = (start[hero] - STARTING_STACK) / (n - 1) if n > 1 else 0.0
        rows.append([start[hero] / total, total / r["bb"], n, net / r["bb"], len(live),
                     *tracker.features(opps)])
        tracker.update(r["history"])
    stacks = m["stacks"]
    top = max(stacks)
    won = float(stacks[hero] == top) / stacks.count(top)
    return np.array(rows, dtype=np.float32), won


def run_table(job):
    hero, opponents, seed, seats = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_match
    rng = np.random.default_rng(seed)
    others = [_bot_factory(opponents[int(i)], seed + 1 + k)() for k, i in
              enumerate(rng.choice(len(opponents), seats - 1))]
    hero_seat = int(rng.integers(seats))
    bots = others[:hero_seat] + [_bot_factory(hero, seed)()] + others[hero_seat:]
    m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=2000,
                   first_dealer=int(rng.integers(seats)), record=True)
    rows, won = table_rows(m, hero_seat)
    return seats, seed, [(rows, won, 0.0)]


def run_pair(job):
    hero, opponent, seed = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_match
    make_hero, make_opp = _bot_factory(hero, seed), _bot_factory(opponent, seed + 1)
    out = []
    for hero_seat in (0, 1):
        bots = [make_hero(), make_opp()] if hero_seat == 0 else [make_opp(), make_hero()]
        m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=1000, first_dealer=0,
                       record=True)
        rows, won = match_rows(m, hero_seat)
        out.append((rows, won, float(m["luck"][hero_seat])))
    return opponent["name"], seed, out


COLUMNS = ("share", "total_bb", "hand", "net_bb_per_hand", "vpip", "pfr", "reraise", "aggression",
           "fold_to_bet", "confidence")
TABLE_COLUMNS = COLUMNS[:4] + ("players_left",) + COLUMNS[4:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-per-opponent", type=int, default=90)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=50000, help="differs from sim/match_risk.py (3100)")
    ap.add_argument("--out", default=str(RUNS / "tournament" / "data.npz"))
    ap.add_argument("--solver", action="store_true", help="the bot plays the river with the solver")
    ap.add_argument("--tournament", type=float, default=0.02, help="veto margin; 0 turns the layer off")
    ap.add_argument("--seats", type=int, default=2, help="3-6 plays table freezeouts")
    ap.add_argument("--matches", type=int, default=1000, help="table matches (with --seats > 2)")
    args = ap.parse_args()
    hero = {"kind": "transformer", "policy": None, "solver": args.solver, "fixed_work": True,
            "query_ranges": str(HOLDEM / "bot" / "models" / "query.npz"), "tournament": args.tournament or None}
    t0 = time.time()
    if args.seats > 2:
        jobs = [(hero, opponent_specs(), args.seed + 7919 * i, int(np.random.default_rng(args.seed + i).integers(3, args.seats + 1)))
                for i in range(args.matches)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(run_table, jobs, chunksize=1)
        names = [f"{n} seats" for n in range(3, 7)]
        results = [(f"{n} seats", seed, out) for n, seed, out in results]
    else:
        jobs = [(hero, spec, args.seed + 7919 * i)
                for i in range(args.pairs_per_opponent) for spec in opponent_specs()]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(run_pair, jobs, chunksize=1)
        names = [s["name"] for s in opponent_specs()]
    feats, match, label, opp, luck = [], [], [], [], []
    k = 0
    for name, seed, pair in results:
        for rows, won, lk in pair:
            feats.append(rows)
            match.append(np.full(len(rows), k, dtype=np.int32))
            label.append(np.full(len(rows), won, dtype=np.float32))
            opp.append(np.full(len(rows), names.index(name), dtype=np.int16))
            luck.append(lk)
            k += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, features=np.concatenate(feats), match=np.concatenate(match),
                        won=np.concatenate(label), opponent=np.concatenate(opp),
                        match_luck=np.array(luck, dtype=np.float32),
                        columns=np.array(TABLE_COLUMNS if args.seats > 2 else COLUMNS),
                        opponents=np.array(names))
    n_hands = sum(len(f) for f in feats)
    print(f"{k} matches ({len(results)} duplicate pairs), {n_hands} hands, "
          f"{time.time() - t0:.0f} s -> {out}")
    for i, name in enumerate(names):
        w = [won for (nm, _, pair) in results if nm == name for _, won, _ in pair]
        if w:
            print(f"  {name:<11} {len(w):>4} matches, bot won {100 * np.mean(w):5.1f}%")


if __name__ == "__main__":
    main()
