# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Where the bot gains and loses chips against one opponent, from duplicate hands.

A heads-up duplicate pair plays the same deck twice with the seats swapped. Where
the two games' action sequences first differ, the two bots chose differently with
the same cards, in the same position, after the same actions. The pair's
luck-adjusted result is credited to that first difference, so grouping pairs by the
spot and the two choices shows which of the bot's choices cost it chips compared
with the opponent's choice in the same spot. Pairs that never differ score zero.

Also printed: both bots' action frequencies in the most common spots, and the bot's
results by how hands ended (not duplicate-paired, so noisier).

Spots are labelled `street position previous-aggressor line`: position is BTN (the
button, which posts the small blind) or BB; the previous aggressor (flop onward) is
whoever made the last raise on the previous street, from the actor's view (me, opp,
none); the line lists this street's earlier actions (X check, C call, R raise),
blinds excluded. Actions are F, X, C, or a raise sized by the pot after calling:
Rs (below 0.6), Rm (0.6 to 1.1), Rl (above 1.1), A (all in).

    python sim/leaks.py --opponent rival --hands 12000 --out leaks.json
    python sim/leaks.py --opponent runs/exploiter/policy_latest.npz --out exploiter.json
    python sim/leaks.py --no-solver --opponent runs/exploiter/policy_latest.npz
    python sim/leaks.py --load leaks.json
"""

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BLINDS = ("post_small_blind", "post_big_blind", "post_ante")
STREETS = ("preflop", "flop", "turn", "river")


def walk(history, dealer, start_stack):
    """Yield (index, spot label, action class) for every voluntary action of a hand."""
    stacks = {}
    bet = defaultdict(int)
    pot = 0
    street = "preflop"
    line = ""
    last_raiser = {}  # street -> seat of its last raise
    for i, e in enumerate(history):
        s = e["seat"]
        stacks.setdefault(s, start_stack)
        if e["phase"] != street:
            street, line = e["phase"], ""
            bet = defaultdict(int)
        if e["action"] in BLINDS:
            bet[s] += e["amount"]
            stacks[s] -= e["amount"]
            pot += e["amount"]
            continue
        current = max(bet.values(), default=0)
        pos = "BTN" if s == dealer else "BB"
        label = f"{street} {pos}"
        if street != "preflop":
            prev = STREETS[STREETS.index(street) - 1]
            r = last_raiser.get(prev)
            label += " " + ("none" if r is None else "me" if r == s else "opp")
        label += " " + (line or "-")
        a = e["action"]
        if a == "fold":
            cls, paid = "F", 0
        elif a == "check":
            cls, paid = "X", 0
        elif a == "call":
            cls, paid = "C", e["amount"]
        else:
            paid = e["amount"] - bet[s]
            call = current - bet[s]
            frac = (paid - call) / max(1, pot + call)
            cls = "A" if paid >= stacks[s] else "Rs" if frac < 0.6 else "Rm" if frac <= 1.1 else "Rl"
            last_raiser[street] = s
        yield i, label, cls
        bet[s] += paid
        stacks[s] -= paid
        pot += paid
        line += cls[0] if cls != "A" else "R"


def first_difference(h1, h2):
    """Index of the first history entry where two games differ, or None."""
    for i, (a, b) in enumerate(zip(h1, h2)):
        if (a["seat"], a["action"], a["amount"]) != (b["seat"], b["action"], b["amount"]):
            return i
    return None if len(h1) == len(h2) else min(len(h1), len(h2))


def run_chunk(job):
    hero, opponent, seed, hands, stack_bb = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_cash
    make_hero, make_opp = _bot_factory(hero, seed), _bot_factory(opponent, seed + 1)
    g1 = play_cash([make_hero(), make_opp()], seed, hands, stack_bb=stack_bb, record=True)
    g2 = play_cash([make_opp(), make_hero()], seed, hands, stack_bb=stack_bb, record=True)
    out = []
    for i in range(hands):
        r1, r2 = g1["hand_records"][i], g2["hand_records"][i]
        out.append({"dealer": r1["dealer"], "hole": r1["hole"], "h1": r1["history"], "h2": r2["history"],
                    "sd1": r1["showdown"], "sd2": r2["showdown"],
                    "g1": int(g1["results"][i, 0]), "g2": int(g2["results"][i, 1]),
                    "luck1": float(g1["luck"][i, 0]), "luck2": float(g2["luck"][i, 1])})
    return out


def _bb100(values, n, bb):
    x = np.zeros(n)
    x[:len(values)] = np.asarray(values, dtype=float) / bb
    return 100 * x.sum() / n, 100 * 1.96 * x.std(ddof=1) * np.sqrt(n) / n


def analyze(pairs, bb=10, start_stack=1000, top=15, min_count=150):
    n = len(pairs)
    adj = [((p["g1"] - p["luck1"]) + (p["g2"] - p["luck2"])) / 2 for p in pairs]
    mean, half = _bb100(adj, n, bb)
    print(f"{n} duplicate pairs: {mean:+.1f} ± {half:.1f} bb/100 luck-adjusted")

    groups = defaultdict(list)
    same = 0
    for p, v in zip(pairs, adj):
        k = first_difference(p["h1"], p["h2"])
        if k is None:
            same += 1
            continue
        steps1 = {i: (label, cls) for i, label, cls in walk(p["h1"], p["dealer"], start_stack)}
        steps2 = {i: (label, cls) for i, label, cls in walk(p["h2"], p["dealer"], start_stack)}
        if k not in steps1 or k not in steps2:
            continue
        label, c1 = steps1[k]
        c2 = steps2[k][1]
        seat = p["h1"][k]["seat"]
        mine, theirs = (c1, c2) if seat == 0 else (c2, c1)  # seat 0 is the bot in game 1, the opponent in game 2
        groups[(label, mine, theirs)].append(v)
    print(f"{same} pairs ({same / n:.0%}) played identically")
    rows = [(key, *_bb100(vals, n, bb), len(vals), np.mean(vals) / bb) for key, vals in groups.items()]
    rows.sort(key=lambda r: r[1])
    header = f"{'spot':<34} {'bot':>4} {'opp':>4} {'bb/100':>15} {'pairs':>6} {'bb/pair':>8}"

    def show(subset):
        print(header)
        for (label, mine, theirs), c, h, cnt, per in subset:
            print(f"{label:<34} {mine:>4} {theirs:>4} {c:+7.1f} ± {h:5.1f} {cnt:>6} {per:+8.2f}")
    print("\nFirst differences that cost the bot the most (bb/100 contribution):")
    show(rows[:top])
    print("\nFirst differences that gained the most:")
    show(rows[::-1][:top])

    freq = defaultdict(lambda: [Counter(), Counter()])  # label -> [bot, opponent]
    for p in pairs:
        for game, hist in ((0, p["h1"]), (1, p["h2"])):
            for i, label, cls in walk(hist, p["dealer"], start_stack):
                seat = hist[i]["seat"]
                who = 0 if (seat == 0) == (game == 0) else 1
                freq[label][who][cls] += 1
    classes = ("F", "X", "C", "Rs", "Rm", "Rl", "A")
    print(f"\nAction frequencies in spots seen at least {min_count} times by each (bot / opponent):")
    print(f"{'spot':<34} {'n bot/opp':>13}  " + "  ".join(f"{c:>9}" for c in classes))
    for label, (mine, theirs) in sorted(freq.items(), key=lambda kv: -sum(kv[1][0].values())):
        nm, nt = sum(mine.values()), sum(theirs.values())
        if min(nm, nt) < min_count:
            continue
        cells = "  ".join(f"{100 * mine[c] / nm:4.0f}/{100 * theirs[c] / nt:<4.0f}" for c in classes)
        print(f"{label:<34} {nm:>6}/{nt:<6}  {cells}")

    ends = defaultdict(list)
    for p in pairs:
        for game, hist, res, luck, sd in ((0, p["h1"], p["g1"], p["luck1"], p["sd1"]),
                                          (1, p["h2"], p["g2"], p["luck2"], p["sd2"])):
            last = hist[-1]
            me = 0 if game == 0 else 1
            how = "showdown" if sd else ("bot folds" if last["seat"] == me else "opp folds")
            ends[(last["phase"], how)].append((res - luck))
    print("\nBot's luck-adjusted result by how the hand ended (per game, not paired):")
    for (street, how), vals in sorted(ends.items(), key=lambda kv: (STREETS.index(kv[0][0]), kv[0][1])):
        c, h = _bb100(vals, 2 * n, bb)
        print(f"  {street:<8} {how:<10} {c:+8.1f} ± {h:5.1f} bb/100  ({len(vals)} games)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=None, help="analyze a saved --out file instead of playing")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--no-solver", action="store_true",
                    help="the bot under test is the policy alone (no river solver or hand-query ranges)")
    ap.add_argument("--opponent", default="rival", help="field bot name, or a policy .npz (played without the solver)")
    ap.add_argument("--hands", type=int, default=12000, help="duplicate pairs")
    ap.add_argument("--session", type=int, default=100, help="hands per session (bots are rebuilt between)")
    ap.add_argument("--stack-bb", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-count", type=int, default=150)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.load:
        pairs = json.loads(Path(args.load).read_text())["pairs"]
    else:
        hero = ({"kind": "transformer", "policy": args.policy, "solver": False} if args.no_solver else
                {"kind": "transformer", "policy": args.policy, "solver": True, "fixed_work": True,
                 "query_ranges": str(HOLDEM / "bot" / "models" / "query.npz")})
        opponent = ({"kind": "transformer", "policy": args.opponent, "solver": False, "name": "policy"}
                    if args.opponent.endswith(".npz") else {"kind": "field", "name": args.opponent})
        jobs = [(hero, opponent, args.seed + 1000 * c, args.session, args.stack_bb)
                for c in range(args.hands // args.session)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            pairs = [p for chunk in pool.map(run_chunk, jobs) for p in chunk]
        if args.out:
            Path(args.out).write_text(json.dumps({"opponent": args.opponent, "policy": args.policy,
                                                  "seed": args.seed, "pairs": pairs}))
    analyze(pairs, start_stack=args.stack_bb * 10, top=args.top, min_count=args.min_count)


if __name__ == "__main__":
    main()
