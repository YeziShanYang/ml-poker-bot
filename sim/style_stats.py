# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up freezeouts with style statistics for both players.

Plays the duplicate freezeout pairs of `sim/match_risk.py` (the same jobs, seeds, bot
seeds and match settings, so its files and these pair up by seed), records every
decision of both players, and summarizes how each plays:

- preflop: VPIP, preflop raise, limps (the button calling unopened), the button's
  open size in big blinds, 3-bets (raises facing one raise) and folds to an open;
- after the flop: the share of decisions that bet or raise, how often hands with at
  least 0.8 equity against a random hand bet or raise on the flop and turn (when not
  facing a big bet), bet sizes (chips beyond the
  call as a share of the pot after calling) in bands, the share of small bets (under
  0.6 pot), and folds to big bets (0.9 pot or more, or all in) and to small ones;
- all-ins per 100 hands, deep ones (40 big blinds or more effective) and overbet ones
  (adding at least 4 times the pot before them);
- strength behind big bets (0.9 pot or more, or all in, after the flop): mean equity
  against a random hand, and the share of them made with less than 0.5 of it; the
  same for small bets and for calls of big bets;
- decision time per action, wall clock and CPU.

The output JSON has match_risk's "results" and "seeds" (so `match_risk.py --load` and
`--compare` read it) plus "style": per player, the counters behind these numbers.
Opponents are named as for match_risk (`x:<module in field/>`), or `style:<name>` for a
style in `field/cfr_styles.py` without its own module (`style:plain` is cfr_bot with the
styled bots' fixed-iteration river search).

    python sim/style_stats.py --opponents x:cfr_grinder,x:cfr_bot --pairs 100 --no-solver \\
        --tournament 0.02 --raise-prior --equity-samples 8000 --workers 4 --seed 27100 --out a.json
    python sim/style_stats.py --load a.json
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BIG, SMALL, DEEP_BB, OVERBET = 0.9, 0.6, 40.0, 4.0
SIZE_BANDS = ((0.4, "<0.4"), (0.7, "0.4-0.7"), (1.1, "0.7-1.1"), (float("inf"), ">=1.1"))


class Spy:
    """Forwards everything to a bot and records each decision (state facts, action, time)."""

    def __init__(self, bot):
        self.__dict__["_bot"] = bot
        self.__dict__["rows"] = []

    def __getattr__(self, name):
        return getattr(self.__dict__["_bot"], name)

    def decide(self, state):
        wall, cpu = time.perf_counter(), time.process_time()
        action = self._bot.decide(state)
        wall, cpu = (time.perf_counter() - wall) * 1000, (time.process_time() - cpu) * 1000
        self.rows.append(decision_row(state, action, wall, cpu))
        return action


def decision_row(state, action, wall_ms, cpu_ms):
    from nlhe.obs import big_blind_from_history, effective_behind, observe
    o = observe(state, big_blind_from_history(state.action_history or [], 1))
    to_call = o.to_call
    pot = max(1, o.pot)
    mine = o.bets[o.seat]
    opp = [s for s in o.active if s != o.seat]
    kind, amount = action.action, int(action.amount or 0)
    added = to_call if kind == "call" else (amount - mine if kind == "raise" else 0)
    allin = kind == "raise" and amount >= o.max_raise
    return {"hand": int(state.hand_number), "street": o.street, "kind": kind,
            "x": (added - to_call) / max(1, pot + to_call) if kind == "raise" else 0.0,
            "added_over_pot": added / pot, "allin": allin, "to_bb": amount / max(1, o.bb),
            "r": to_call / max(1, pot - to_call), "facing": to_call > 0,
            "opp_allin": bool(opp) and o.stacks[opp[0]] == 0,
            "eff_bb": (effective_behind(o) + mine) / max(1, o.bb),
            "unopened_button": o.street == 0 and o.raises_hand == 0 and o.seat == o.dealer,
            "raises_hand": o.raises_hand, "hole": list(o.hole), "board": list(o.board),
            "wall_ms": wall_ms, "cpu_ms": cpu_ms}


def summarize_rows(rows, hands, rng):
    """Counters for one player over one match (`hands` dealt)."""
    c = defaultdict(float)
    c["hands"] += hands
    pre = defaultdict(set)
    from nlhe import evaluator as E
    for r in rows:
        c["decisions"] += 1
        c["cpu_ms"] += r["cpu_ms"]
        c["wall_ms"] += r["wall_ms"]
        c["max_wall_ms"] = max(c["max_wall_ms"], r["wall_ms"])
        c["max_cpu_ms"] = max(c["max_cpu_ms"], r["cpu_ms"])
        k = r["kind"]
        if r["allin"]:
            c["allins"] += 1
            c["deep_allins"] += r["eff_bb"] >= DEEP_BB
            c["overbet_allins"] += r["added_over_pot"] >= OVERBET
        if r["street"] == 0:
            if k in ("call", "raise"):
                pre["vpip"].add(r["hand"])
            if k == "raise":
                pre["pfr"].add(r["hand"])
            if r["unopened_button"]:
                c["button_first"] += 1
                c["limps"] += k == "call"
                if k == "raise" and not r["allin"]:
                    c["opens"] += 1
                    c["open_bb"] += r["to_bb"]
            if r["raises_hand"] == 1 and r["facing"]:
                c["vs_open"] += 1
                c["threebets"] += k == "raise"
                c["vs_open_fold"] += k == "fold"
            if r["facing"] and r["raises_hand"] >= 2:
                c["vs_3bet"] += 1
                c["vs_3bet_fold"] += k == "fold"
            continue
        c["post"] += 1
        if r["street"] in (1, 2) and (not r["facing"] or r["r"] < BIG):
            # strong hands before the river: how often they bet or raise rather than check or call
            if E.equity_vs_random(r["hole"], r["board"], 1, 200, rng) >= 0.8:
                c["strong"] += 1
                c["strong_raise"] += k == "raise"
        if k == "raise":
            c["post_raise"] += 1
            if r["allin"]:
                c["size_allin"] += 1
            else:
                band = next(label for top, label in SIZE_BANDS if r["x"] < top)
                c["size_" + band] += 1
                c["size_sum"] += r["x"]
                c["size_n"] += 1
            big = r["allin"] or r["x"] >= BIG
            small = not r["allin"] and r["x"] < SMALL
            if big or small:
                eq = E.equity_vs_random(r["hole"], r["board"], 1, 300, rng)
                key = "big" if big else "small"
                c[key + "_bets"] += 1
                c[key + "_eq"] += eq
                c[key + "_weak"] += eq < 0.5
        if r["facing"]:
            big_face = r["r"] >= BIG or r["opp_allin"]
            key = "big" if big_face else ("small" if r["r"] < SMALL else "mid")
            c["faced_" + key] += 1
            c["fold_" + key] += k == "fold"
            if big_face and k in ("call", "raise"):
                c["call_big_n"] += 1
                c["call_big_eq"] += E.equity_vs_random(r["hole"], r["board"], 1, 300, rng)
    for key, s in pre.items():
        c[key] += len(s)
    return dict(c)


def merge(a, b):
    out = defaultdict(float, a)
    for k, v in b.items():
        out[k] = max(out[k], v) if k.startswith("max_") else out[k] + v
    return dict(out)


def rates(c):
    """The style numbers from merged counters (percentages unless noted)."""
    c = defaultdict(float, c)
    pct = lambda a, b: 100.0 * c[a] / c[b] if c[b] else float("nan")  # noqa: E731
    mean = lambda a, b: c[a] / c[b] if c[b] else float("nan")  # noqa: E731
    out = {"hands": int(c["hands"]), "vpip": pct("vpip", "hands"), "pfr": pct("pfr", "hands"),
           "limp": pct("limps", "button_first"), "threebet": pct("threebets", "vs_open"),
           "open_bb": mean("open_bb", "opens"), "strong_aggr": pct("strong_raise", "strong"),
           "fold_vs_open": pct("vs_open_fold", "vs_open"), "fold_vs_3bet": pct("vs_3bet_fold", "vs_3bet"),
           "post_aggr": pct("post_raise", "post"), "mean_size": mean("size_sum", "size_n"),
           "small_share": pct("small_bets", "post_raise"),
           "allins_100": 100 * mean("allins", "hands"), "deep_allins_100": 100 * mean("deep_allins", "hands"),
           "overbet_allins_100": 100 * mean("overbet_allins", "hands"),
           "fold_big": pct("fold_big", "faced_big"), "fold_small": pct("fold_small", "faced_small"),
           "big_bets_100": 100 * mean("big_bets", "hands"), "big_eq": mean("big_eq", "big_bets"),
           "big_weak": pct("big_weak", "big_bets"), "small_eq": mean("small_eq", "small_bets"),
           "call_big_eq": mean("call_big_eq", "call_big_n"),
           "cpu_ms": mean("cpu_ms", "decisions"), "wall_ms": mean("wall_ms", "decisions"),
           "max_wall_ms": c["max_wall_ms"], "max_cpu_ms": c["max_cpu_ms"]}
    total = sum(c["size_" + label] for _, label in SIZE_BANDS) + c["size_allin"]
    out["sizes"] = {label: 100.0 * c["size_" + label] / total if total else float("nan")
                    for label in [lb for _, lb in SIZE_BANDS] + ["allin"]}
    out["n"] = {k: int(c[k]) for k in ("faced_big", "big_bets", "small_bets", "call_big_n", "vs_open", "post_raise")}
    return out


def run_pair(job):
    """match_risk.run_pair with both bots recorded."""
    hero, opponent, seed = job
    from sim.evaluate import _bot_factory
    from sim.harness import play_match
    from sim.match_risk import STARTING_STACK, depth_summary, match_summary, track_veto_counts, veto_counts
    make_hero, make_opp = _bot_factory(hero, seed), _bot_factory(opponent, seed + 1)
    if opponent["name"].startswith("style:"):  # any field/cfr_styles.py style, e.g. style:plain
        from field.cfr_styles import make
        make_opp = lambda: make(opponent["name"][6:], seed=seed + 1)  # noqa: E731
    rng = np.random.default_rng(seed)
    out, style = [], {"hero": {}, "opp": {}}
    for hero_seat in (0, 1):
        hero_bot = make_hero()
        marks = track_veto_counts(hero_bot)
        spy_h, spy_o = Spy(hero_bot), Spy(make_opp())
        bots = [spy_h, spy_o] if hero_seat == 0 else [spy_o, spy_h]
        m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=1000, first_dealer=0, record=True)
        out.append(match_summary(m, hero_seat))
        out[-1]["depth"] = depth_summary(m, hero_seat, marks, veto_counts(hero_bot))
        stats = getattr(hero_bot, "stats", {})
        out[-1]["bot_stats"] = {k: stats.get(k, 0) for k in ("decisions", "tournament_checked", "tournament_vetoes",
                                                              "commit_allin", "price_calls", "raise_prior",
                                                              "solver_eligible", "solver_used",
                                                              "solver_skipped_unbalanced", "solver_changed")}
        out[-1]["max_ms"] = float(max(m["decide_ms"][hero_seat] or [0.0]))
        out[-1]["errors"] = list(m["errors"])
        style["hero"] = merge(style["hero"], summarize_rows(spy_h.rows, m["hands"], rng))
        style["opp"] = merge(style["opp"], summarize_rows(spy_o.rows, m["hands"], rng))
    return opponent["name"], out, style


def print_style(style):
    cols = ("hands", "vpip", "pfr", "limp", "threebet", "fold_vs_open", "open_bb", "post_aggr", "strong_aggr", "mean_size", "small_share", "allins_100",
            "deep_allins_100", "overbet_allins_100", "fold_big", "fold_small", "big_bets_100", "big_eq", "big_weak",
            "small_eq", "call_big_eq", "cpu_ms", "wall_ms", "max_wall_ms")
    heads = ("hands", "VPIP", "PFR", "limp", "3bet", "foldOpen", "open bb", "aggr", "strongAgg", "size", "small%", "AI/100", "deepAI", "overAI",
             "foldBig", "foldSm", "big/100", "bigEq", "bigWeak", "smallEq", "callBigEq", "cpu ms", "wall ms", "max ms")
    print(f"{'player':<24}" + "".join(f"{h:>10}" for h in heads))
    for name, c in style.items():
        r = rates(c)
        cells = []
        for k in cols:
            v = r[k]
            cells.append(f"{v:>10d}" if k == "hands" else f"{v:>10.2f}" if k in ("mean_size", "big_eq", "small_eq",
                                                                                   "call_big_eq", "open_bb")
                         else f"{v:>10.1f}")
        print(f"{name:<24}" + "".join(cells))
    print(f"\n{'player':<24}bet sizes after the flop (share of bets and raises)")
    for name, c in style.items():
        r = rates(c)
        print(f"{name:<24}" + "  ".join(f"{k} {v:4.0f}%" for k, v in r["sizes"].items()) + f"   n {r['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=None)
    ap.add_argument("--opponents", required=False, default="x:cfr_bot")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--models", default=None)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--tournament", type=float, default=0.0)
    ap.add_argument("--tournament-model", default=None)
    ap.add_argument("--tournament-table", default=None)
    ap.add_argument("--raise-prior", action="store_true")
    ap.add_argument("--equity-samples", type=int, default=0)
    ap.add_argument("--hero-label", default="v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, required=False, default=27100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.load:
        data = json.loads(Path(args.load).read_text())
    else:
        hero = {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver, "fixed_work": True,
                "query_ranges": None, "tournament": args.tournament or None,
                "tournament_model": args.tournament_model, "tournament_table": args.tournament_table,
                "guards": False, "raise_prior": args.raise_prior,
                "equity_samples": args.equity_samples or None, "models": args.models, "tendency_inputs": True}
        names = args.opponents.split(",")
        # pair i of every opponent before pair i + 1 of any, so a partial file is balanced
        jobs = [(hero, {"kind": "field", "name": name}, args.seed + 7919 * i)
                for i in range(args.pairs) for name in names]
        t0 = time.time()

        def collect(done):
            style = {}
            for name, _, st in done:
                key = f"{args.hero_label} vs {name}"
                style[key] = merge(style.get(key, {}), st["hero"])
                style[name] = merge(style.get(name, {}), st["opp"])
            return {"policy": args.policy, "seed": args.seed, "tournament": args.tournament,
                    "tournament_model": args.tournament_model, "tournament_table": args.tournament_table,
                    "raise_prior": args.raise_prior, "equity_samples": args.equity_samples, "models": args.models,
                    "results": [(name, out) for name, out, _ in done], "seeds": [job[2] for job in jobs[:len(done)]],
                    "style": style, "seconds": time.time() - t0, "complete": len(done) == len(jobs)}

        def save(data):
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(data))

        with mp.get_context("spawn").Pool(args.workers) as pool:
            done = []
            for k, res in enumerate(pool.imap(run_pair, jobs, chunksize=1)):
                done.append(res)
                if (k + 1) % 10 == 0:
                    print(f"{k + 1}/{len(jobs)} pairs, {time.time() - t0:.0f} s", flush=True)
                    save(collect(done))
        data = collect(done)
        save(data)
    from sim.match_risk import report
    report([tuple(r) for r in data["results"]])
    print()
    print_style(data["style"])


if __name__ == "__main__":
    main()
