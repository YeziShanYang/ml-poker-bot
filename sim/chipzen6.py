# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""6-max freezeouts against bots modeled on the Chipzen 6-max field.

The 6-seat runs in `matches.py --table` use the style bots, which call bets by their
equity against random hands and so pay off very large bets that the real Chipzen
6-max bots fold to. This test seats the bot under test with the size-aware bots of
`field/chipzen_field.py` in Chipzen's format: 10,000 chips at 50/100, with the blinds
raised every 20 hands on Chipzen's schedule. For the bot under test it reports

- first place rate and mean finishing place (1 = first), with 95% intervals,
- VPIP, preflop raise rate and limp rate (preflop calls before any raise),
- all-ins and overbet all-ins per 100 hands (an overbet adds at least
  `match_risk.OVERBET` times the pot before it).

It also prints the simulated field's own frequencies, measured the same way
`--field-stats` measures the players in Chipzen replay files, so the bots can be
checked against the real field. A match stops once the bot under test is out.

Lineups `A` and `B` copy two Chipzen 6-max matches. A has four very tight bots and
one loose caller, and B mixes two raise-or-fold regulars with a tight bot and a loose
caller. `C` (three seats: a loose caller and a regular) and `D` (four seats: those two
and a tight bot) test short-handed play. Chipzen 6-max tables are often down to three
or four players early: in match 16a966cd two bots were out on the first hand, and the
bot played 105 of its 106 hands three- or four-handed. Runs with the same seed, match
count and lineup deal identical cards, seats and buttons, so `--compare` pairs two
runs match by match.

    python sim/chipzen6.py --lineup A --matches 300 --out a.json
    python sim/chipzen6.py --lineup B --models runs/x/cand_models --out b.json
    python sim/chipzen6.py --compare b.json a.json
    python sim/chipzen6.py --field-stats replay1.json replay2.json

`--default-tendencies` is a diagnostic. It replaces the policy's per-opponent tendency
inputs (and so its range read's) with their no-history values, to measure how much of
the result they drive. The all-in veto still reads the tracked tendencies.
"""

import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.match_risk import OVERBET  # noqa: E402

MODELS = HOLDEM / "bot" / "models"
STARTING_STACK, SMALL_BLIND, BIG_BLIND = 10_000, 50, 100
LINEUPS = {"A": "znit,znit,znit,znit,zstation", "B": "zstation,zreg,znit,zreg,znit",
           "C": "zstation,zreg", "D": "zstation,zreg,znit"}
BLINDS = ("post_small_blind", "post_big_blind", "post_ante")
COUNTERS = ("hands", "vpip", "pfr", "limp", "vs_raise", "vs_raise_fold", "faced_bet", "fold_bet",
            "faced_allin", "fold_allin", "faced_overbet", "fold_overbet", "allins", "overbet_allins")


# ------------------------------------------------------------------ hand statistics
def hand_counts(events, start, counts, label):
    """Add one hand's frequencies to `counts[label[seat]]`.

    `events` lists (seat, kind, chips added, street) in order, blinds included, and
    `start` maps each seat dealt in to its chips at the start of the hand."""
    contributed = defaultdict(int)
    for s in start:
        counts[label[s]]["hands"] += 1
    seen = defaultdict(set)
    pot, street, bets, current, raises = 0, None, defaultdict(int), 0, 0
    for seat, kind, added, st in events:
        if st != street:
            street, bets, current, raises = st, defaultdict(int), 0, 0
        c = counts[label[seat]]
        to_call = current - bets[seat]
        if kind not in BLINDS:
            if street == "preflop":
                if kind in ("call", "raise"):
                    seen["vpip"].add(seat)
                if kind == "raise":
                    seen["pfr"].add(seat)
                if kind == "call" and raises == 0:
                    seen["limp"].add(seat)
                if raises and kind in ("fold", "call", "raise"):
                    c["vs_raise"] += 1
                    c["vs_raise_fold"] += kind == "fold"
            elif to_call > 0 and kind in ("fold", "call", "raise"):
                leader_allin = any(start[x] - contributed[x] == 0 and bets[x] == current for x in bets if x != seat)
                key = "allin" if leader_allin else "bet"
                c["faced_" + key] += 1
                c["fold_" + key] += kind == "fold"
                if to_call >= OVERBET * max(1, pot - to_call):
                    c["faced_overbet"] += 1
                    c["fold_overbet"] += kind == "fold"
            if kind == "raise" and added >= start[seat] - contributed[seat]:
                c["allins"] += 1
                c["overbet_allins"] += added >= OVERBET * max(1, pot)
        if kind == "raise":
            raises += 1
        bets[seat] += added
        contributed[seat] += added
        current = max(current, bets[seat])
        pot += added
    for key, seats in seen.items():
        for s in seats:
            counts[label[s]][key] += 1


def engine_events(history):
    """Engine history (a raise's amount is the street total) as (seat, kind, added, street)."""
    out, street, bets = [], None, defaultdict(int)
    for e in history:
        if e.get("phase") != street:
            street, bets = e.get("phase"), defaultdict(int)
        seat, kind, amount = e["seat"], e["action"], int(e.get("amount") or 0)
        added = amount - bets[seat] if kind == "raise" else amount
        bets[seat] += added
        out.append((seat, kind, added, street))
    return out


def replay_hands(path):
    """Chipzen replay JSON (an amount is the chips that action added) as
    (events, start stacks, names)."""
    data = json.loads(Path(path).read_text())
    names = {p["seat"]: p["name"] for p in data["metadata"]["players"]}
    for h in data["hands"]:
        start = {s["seat"]: int(s["starting_stack"]) for s in h["starting_stacks"] if s["starting_stack"] > 0}
        events = [(a["seat"], a["action_type"], int(a["amount"] or 0), st["street"])
                  for st in h["streets"] for a in st["actions"]]
        yield events, start, names


def rates(c):
    pct = lambda a, b: 100.0 * c[a] / c[b] if c[b] else float("nan")  # noqa: E731
    return {"hands": c["hands"], "vpip": pct("vpip", "hands"), "pfr": pct("pfr", "hands"),
            "limp": pct("limp", "hands"), "vs_raise_fold": pct("vs_raise_fold", "vs_raise"),
            "fold_bet": pct("fold_bet", "faced_bet"), "fold_allin": pct("fold_allin", "faced_allin"),
            "fold_overbet": pct("fold_overbet", "faced_overbet"),
            "allins_per_100": 100.0 * c["allins"] / max(1, c["hands"]),
            "overbet_allins_per_100": 100.0 * c["overbet_allins"] / max(1, c["hands"]),
            "n": {k: c[k] for k in ("vs_raise", "faced_bet", "faced_allin", "faced_overbet")}}


def stats_table(counts, order=None):
    lines = [f"{'player':<20}{'hands':>6}{'VPIP':>6}{'PFR':>6}{'limp':>6}  {'fold vs raise':<15}"
             f"{'fold to bet':<14}{'fold to all-in':<16}{'fold to overbet':<16}"]
    f = lambda v, n: f"{v:.0f}% ({n})" if n else "-"  # noqa: E731
    for name in order or sorted(counts):
        r = rates(counts[name])
        n = r["n"]
        lines.append(f"{name:<20}{r['hands']:>6}{r['vpip']:>5.0f}%{r['pfr']:>5.0f}%{r['limp']:>5.0f}%  "
                     f"{f(r['vs_raise_fold'], n['vs_raise']):<15}{f(r['fold_bet'], n['faced_bet']):<14}"
                     f"{f(r['fold_allin'], n['faced_allin']):<16}{f(r['fold_overbet'], n['faced_overbet']):<16}")
    return "\n".join(lines)


def field_stats(paths):
    for path in paths:
        counts = defaultdict(lambda: defaultdict(int))
        names = {}
        for events, start, names in replay_hands(path):
            hand_counts(events, start, counts, names)
        print(f"== {Path(path).name}")
        print(stats_table(counts, [names[s] for s in sorted(names)]))


# ------------------------------------------------------------------ matches
def finish_place(records, hero):
    """1 = first. Seats out in the same hand rank by their chips at its start."""
    last = records[-1]
    if last["end"][hero] > 0:
        alive = [s for s, x in enumerate(last["end"]) if x > 0]
        return 1 + sum(1 for s in alive if last["end"][s] > last["end"][hero])
    alive_after = sum(1 for x in last["end"] if x > 0)
    out_together = [s for s, x in enumerate(last["end"]) if x == 0 and last["start"][s] > 0 and s != hero]
    return 1 + alive_after + sum(1 for s in out_together if last["start"][s] > last["start"][hero])


def run_match(job):
    hero_spec, lineup, seed, max_hands, default_tendencies = job
    if default_tendencies:
        hero_spec = dict(hero_spec, tendency_inputs=False)
    from field.styles import make
    from sim.evaluate import _bot_factory
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, play_match
    others = [make(name, seed + 1 + i) for i, name in enumerate(lineup)]
    n = len(others) + 1
    hero = seed % n
    bots = others[:hero] + [_bot_factory(hero_spec, seed)()] + others[hero:]
    labels = lineup[:hero] + ["hero"] + lineup[hero:]
    m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, small_blind=SMALL_BLIND, big_blind=BIG_BLIND,
                   first_dealer=(seed // n) % n, max_hands=max_hands, escalate_every=CHIPZEN_LEVEL_HANDS,
                   levels=CHIPZEN_LEVELS, record=True, until_out=hero)
    counts = defaultdict(lambda: defaultdict(int))
    for r in m["hand_records"]:
        start = {s: x for s, x in enumerate(r["start"]) if x > 0}
        hand_counts(engine_events(r["history"]), start, counts, labels)
    place = finish_place(m["hand_records"], hero)
    return {"seed": seed, "place": place, "won": place == 1, "hands": m["hands"],
            "errors": m["errors"][hero], "max_ms": float(max(m["decide_ms"][hero] or [0.0])),
            "counts": {k: dict(v) for k, v in counts.items()}}


def _interval(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def summarize(results, lineup):
    counts = defaultdict(lambda: defaultdict(int))
    for r in results:
        for name, c in r["counts"].items():
            for k, v in c.items():
                counts[name][k] += v
    first, fh = _interval([r["won"] for r in results])
    place, ph = _interval([r["place"] for r in results])
    hero = rates(counts["hero"])
    lines = [f"lineup {'+'.join(lineup)}: {len(results)} matches",
             f"  first place {first:.1%} ± {fh:.1%} (even share {1 / (len(lineup) + 1):.0%}); "
             f"mean finish {place:.2f} ± {ph:.2f} (1 = first, {len(lineup) + 1} = last)",
             f"  bot under test: VPIP {hero['vpip']:.0f}%, PFR {hero['pfr']:.0f}%, limp {hero['limp']:.0f}%; "
             f"all-ins {hero['allins_per_100']:.1f} per 100 hands, overbet all-ins "
             f"{hero['overbet_allins_per_100']:.2f} per 100 hands ({counts['hero']['hands']} hands)",
             f"  errors {sum(r['errors'] for r in results)}; max decision {max(r['max_ms'] for r in results):.0f} ms",
             "  frequencies at this table (same measures as --field-stats):",
             "    " + stats_table(counts, ["hero"] + sorted(set(lineup))).replace("\n", "\n    ")]
    return "\n".join(lines), {"first": first, "first_half": fh, "place": place, "place_half": ph,
                              "hero": hero, "field": {k: rates(v) for k, v in counts.items()}}


def compare(path_a, path_b):
    a, b = (json.loads(Path(p).read_text()) for p in (path_a, path_b))
    rb = {r["seed"]: r for r in b["results"]}
    pairs = [(r, rb[r["seed"]]) for r in a["results"] if r["seed"] in rb]
    d1, h1 = _interval([float(x["won"]) - float(y["won"]) for x, y in pairs])
    d2, h2 = _interval([x["place"] - y["place"] for x, y in pairs])
    print(f"first place {d1:+.3f} ± {h1:.3f}, mean finish {d2:+.2f} ± {h2:.2f} "
          f"(first file minus second; {len(pairs)} matches paired by seed)")


def hero_spec(args):
    if getattr(args, "v7", None):  # a v7 model folder; formats without a v7 model play --fallback
        tour = json.loads(Path(args.sixmax_tour).read_text()) if args.sixmax_tour else \
            {"equal_stacks": {"advance": 2, "final": True}}  # these lineups are winner-take-all tables
        return {"kind": "v7", "models": args.v7, "fallback": args.fallback, "sixmax_tour": tour}
    return {"kind": "transformer", "policy": args.policy, "solver": False, "fixed_work": True,
            "tournament": args.tournament or None, "tournament_model": args.tournament_model,
            "tournament_table": args.tournament_table, "tournament_check": not getattr(args, "tournament_vs_fold", False),
            "guards": args.guards,
            "raise_prior": not args.no_raise_prior, "equity_samples": args.equity_samples, "models": args.models, "hu_models": args.hu_models,
            "allin_rule": args.allin_rule}


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--field-stats":
        field_stats(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lineup", default="A", help="A, B, C, D, or comma-separated opponent names")
    ap.add_argument("--matches", type=int, default=300)
    ap.add_argument("--max-hands", type=int, default=400)
    ap.add_argument("--models", default=None, help="model directory for the bot under test (default: bot/models)")
    ap.add_argument("--hu-models", default=None,
                    help="model directory whose policy plays hands dealt heads-up (default: <models>/hu if present)")
    ap.add_argument("--policy", default=None, help="policy .npz overriding the one in --models")
    ap.add_argument("--tournament", type=float, default=0.02, help="all-in veto margin (0: off); shipped 0.02")
    ap.add_argument("--tournament-model", default=str(MODELS / "tournament.npz"))
    ap.add_argument("--tournament-table", default=str(MODELS / "tournament_table.npz"))
    ap.add_argument("--tournament-vs-fold", action="store_true",
                    help="the veto compares all-ins with folding even when checking is free (before 2026-12-02)")
    ap.add_argument("--guards", action="store_true", help="decision-layer guards (nlhe.guards); off in the shipped bot")
    ap.add_argument("--no-raise-prior", action="store_true")
    ap.add_argument("--equity-samples", type=int, default=8000)
    ap.add_argument("--default-tendencies", action="store_true",
                    help="diagnostic: the bot's opponent-tendency inputs fixed at their no-history values")
    ap.add_argument("--allin-rule", default=None,
                    help="all-in rule for both of the bot's policies (nlhe.actions.allin_allowed): K,B, 'on' or "
                         "'off' (default: whatever each policy file was trained with)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--v7", default=None, help="the bot under test is a v7 model folder (v7_6max.npz and/or v7.npz)")
    ap.add_argument("--fallback", default=None, help="with --v7: v6 models folder for the format without a v7 model")
    ap.add_argument("--sixmax-tour", default=None,
                    help="with --v7: JSON mapping a table's first-hand stacks to its situation (default: winner takes all)")
    args = ap.parse_args()
    lineup = LINEUPS.get(args.lineup, args.lineup).split(",")
    spec = hero_spec(args)
    jobs = [(spec, lineup, args.seed + i, args.max_hands, args.default_tendencies) for i in range(args.matches)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run_match, jobs, chunksize=1)
    text, summary = summarize(results, lineup)
    print(text)
    if args.out:
        Path(args.out).write_text(json.dumps({"hero": spec, "lineup": lineup, "seed": args.seed,
                                              "default_tendencies": args.default_tendencies,
                                              "summary": summary, "results": results}))


if __name__ == "__main__":
    main()
