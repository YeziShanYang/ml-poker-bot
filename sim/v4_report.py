# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report for a candidate against the shipped policy, from paired evaluation files.

Reads, from an evaluation directory:

- hu_cand.json, hu_base.json: heads-up freezeouts (`match_risk.py --out`), same seeds;
- t6_cand.json, t6_base.json (and t6p_*: a table with PHH bots): 6-seat freezeouts
  (`matches.py --table ... --out`), same seeds; the recommendation uses t6;
- rival_cand.json, rival_base.json and phh_cand.json, phh_base.json: duplicate cash
  (`evaluate.py --out`), same seeds;
- z6A_cand.json, z6A_base.json and z6B_*: Chipzen-like 6-max freezeouts
  (`chipzen6.py --lineup A|B --out`), same seeds;

and writes report.md: paired differences with 95% intervals, all-in sizing (the share
of all-ins that add at least 4x the pot before them), and a recommendation. It ships
nothing.

    python sim/v4_report.py training/runs/v4/eval --out training/runs/v4/report.md
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.match_risk import OVERBET, _pair_values  # noqa: E402


def interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def heads_up(a, b):
    """Per-opponent and pooled paired differences in luck-adjusted match wins, plus sizing."""
    key = lambda d: {(name, sd): pair for (name, pair), sd in zip(d["results"], d["seeds"])}  # noqa: E731
    ka, kb = key(a), key(b)
    by_opp, pooled = defaultdict(list), []
    for k in ka:
        if k in kb:
            d = _pair_values(ka[k])[1] - _pair_values(kb[k])[1]
            by_opp[k[0]].append(d)
            pooled.append(d)
    sizing = {}
    for tag, data in (("cand", a), ("base", b)):
        games = [g for _, pair in data["results"] for g in pair]
        allins = sum(g.get("sizing", {}).get("allins", 0) for g in games)
        over = sum(g.get("sizing", {}).get("overbet_allins", 0) for g in games)
        hands = sum(g["hands"] for g in games)
        sizing[tag] = {"allins_per_100": 100 * allins / max(1, hands), "overbet_share": over / max(1, allins),
                       "overbets_per_100": 100 * over / max(1, hands)}
    return {name: interval(v) + (len(v),) for name, v in by_opp.items()}, interval(pooled) + (len(pooled),), sizing


def table(a, b):
    won_b = dict(zip(b["seeds"], b["won"]))
    d = [float(w) - float(won_b[sd]) for sd, w in zip(a["seeds"], a["won"]) if sd in won_b]
    return float(np.mean(a["won"])), float(np.mean(b["won"])), interval(d), len(d)


def cash(a, b):
    out = {}
    for name, ra in a["results"].items():
        rb = b["results"].get(name)
        if rb is None:
            continue
        n = min(len(ra["per_pair_adjusted"]), len(rb["per_pair_adjusted"]))
        d = (np.array(ra["per_pair_adjusted"][:n]) - np.array(rb["per_pair_adjusted"][:n])) / 10 * 100
        out[name] = (ra["bb_per_100_adjusted"], rb["bb_per_100_adjusted"]) + interval(d) + (n,)
    return out


def chipzen6(a, b):
    """(candidate first place, shipped first place, paired difference interval, matches)."""
    rb = {r["seed"]: r for r in b["results"]}
    pairs = [(r, rb[r["seed"]]) for r in a["results"] if r["seed"] in rb]
    d = [float(x["won"]) - float(y["won"]) for x, y in pairs]
    first = lambda data: float(np.mean([float(r["won"]) for r in data["results"]]))  # noqa: E731
    return first(a), first(b), interval(d), len(d)


def recommend(pooled, t6, per_opp, held_out=None):
    """`held_out`: {label: (mean, half-width)} for opponents kept out of training (rival
    cash, the Chipzen-like tables). The candidate must not be clearly worse on any."""
    hu_m, hu_h = pooled[0], pooled[1]
    lines = []
    worse = [n for n, (m, h, _) in per_opp.items() if m + h < 0 and m < -0.05]
    held_worse = [k for k, (m, h) in (held_out or {}).items() if m + h < 0]
    t6_m, t6_h = (t6[2] if t6 else (0.0, 0.0))
    if hu_m + hu_h < 0 or (t6 and t6_m + t6_h < 0) or held_worse:
        verdict = "Keep the shipped policy: the candidate is worse"
        lines.append("heads-up or 6-seat match wins are lower with 95% confidence"
                     + (", or it is worse on held-out tests: " + ", ".join(held_worse) if held_worse else "") + ".")
    elif hu_m >= 0 and hu_m - hu_h >= -0.01 and (not t6 or (t6_m >= 0 and t6_m - t6_h >= -0.02)) and not worse:
        verdict = "Candidate for live testing"
        lines.append("pooled heads-up match wins hold or improve (lower bound above -1 point), 6-seat first "
                     "place holds or improves (lower bound above -2 points), no opponent is clearly worse, "
                     "and no held-out test is clearly worse.")
    else:
        verdict = "Inconclusive"
        lines.append("the intervals do not separate the two policies under the rules above.")
    if worse:
        lines.append("clearly worse against: " + ", ".join(worse) + ".")
    return verdict, lines


def recommend_specialist(mode, measurements, match_margin=0.02, cash_margin=20.0):
    """Only designated non-training opponents select v6 specialists.

    Match differences are fractions; cash differences are bb/100. Training-bot
    results remain diagnostics. Missing or imprecise results cannot pass.
    """
    required = ("rival freezeout", "rival cash") if mode == "hu" else ("table A", "table B")
    missing = [k for k in required if k not in measurements or
               not np.isfinite(measurements[k][:2]).all() or measurements[k][2] < 2]
    if missing:
        return "Inconclusive", ["Missing usable paired results: " + ", ".join(missing) + "."]
    worse = [k for k in required if sum(measurements[k][:2]) < 0]
    if worse:
        return "Keep the baseline: the candidate is worse", ["Clearly worse on: " + ", ".join(worse) + "."]
    uncertain = [k for k in required if measurements[k][0] - measurements[k][1] <
                 -(cash_margin if k == "rival cash" else match_margin)]
    improved = any(measurements[k][0] - measurements[k][1] > 0 for k in required)
    rule = (f"Selection uses only {', '.join(required)}; each 95% lower bound must be at least "
            f"-{100 * match_margin:g} points for match wins or -{cash_margin:g} bb/100 for cash, "
            "no selected result may be clearly worse, and at least one must be clearly better. "
            "Other results are diagnostics; these are per-metric intervals, not a joint confidence guarantee.")
    if uncertain or not improved:
        return "Inconclusive", [rule]
    return "Candidate for live testing", [rule]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="text files appended verbatim (training, range, PHH bot)")
    ap.add_argument("--guards", action="store_true", help="the evaluation ran with the decision-layer guards on")
    ap.add_argument("--selection", choices=("legacy", "hu", "6max"), default="legacy")
    ap.add_argument("--baseline-label", default="shipped policy")
    ap.add_argument("--match-margin", type=float, default=0.02, help="specialist non-inferiority margin, match-win fraction")
    ap.add_argument("--cash-margin", type=float, default=20.0, help="specialist non-inferiority margin, bb/100")
    args = ap.parse_args()
    if args.match_margin < 0 or args.cash_margin < 0:
        ap.error("non-inferiority margins must be nonnegative")
    e = Path(args.eval_dir)
    md = ["# Candidate against the shipped policy", "",
          "All differences are candidate minus shipped on identical seeds, with 95% intervals. Both play the "
          "shipped configuration (river solver off, all-in veto at 0.02 heads-up and at tables, "
          f"guards {'on' if args.guards else 'off'}, 4-bet prior, 8,000 equity deals); each uses its own policy "
          "and range model. Nothing here ships.", ""]
    held_out = {}
    selection_results = {}
    hu_a, hu_b = load(e / "hu_cand.json"), load(e / "hu_base.json")
    per_opp, pooled, sizing, t6 = {}, (0.0, 0.0, 0), None, None
    if hu_a and hu_b:
        per_opp, pooled, sizing = heads_up(hu_a, hu_b)
        if "rival" in per_opp:
            selection_results["rival freezeout"] = per_opp["rival"]
        md += ["## Heads-up freezeouts (luck-adjusted match wins)", "", "| Opponent | Pairs | Difference |",
               "|---|---|---|"]
        for name, (m, h, n) in per_opp.items():
            md.append(f"| {name} | {n} | {100 * m:+.1f} ± {100 * h:.1f} points |")
        md.append(f"| **all, pooled** | {pooled[2]} | **{100 * pooled[0]:+.1f} ± {100 * pooled[1]:.1f} points** |")
        md += ["", f"All-in sizing over the same matches (an overbet adds at least {OVERBET:g}x the pot before it):", "",
               "| | All-ins per 100 hands | Share that are overbets | Overbets per 100 hands |", "|---|---|---|---|"]
        for tag, label in (("cand", "candidate"), ("base", "shipped")):
            s = sizing[tag]
            md.append(f"| {label} | {s['allins_per_100']:.1f} | {100 * s['overbet_share']:.0f}% | {s['overbets_per_100']:.2f} |")
        md.append("")
    for tag in ("t6", "t6p"):
        t_a, t_b = load(e / f"{tag}_cand.json"), load(e / f"{tag}_base.json")
        if t_a and t_b:
            result = table(t_a, t_b)
            if tag == "t6":
                t6 = result
            ca, cb, (m, h), n = result
            md += [f"## 6-seat freezeouts: {', '.join(t_a['table'])}", "", f"First place: candidate "
                   f"{100 * ca:.1f}%, shipped {100 * cb:.1f}%, difference {100 * m:+.1f} ± {100 * h:.1f} points "
                   f"({n} matches).", ""]
    for tag, title in (("rival", "Rival, duplicate cash"), ("phh", "PHH real-player bot, duplicate cash")):
        a, b = load(e / f"{tag}_cand.json"), load(e / f"{tag}_base.json")
        if a and b:
            md += [f"## {title} (luck-adjusted bb/100)", "", "| Opponent | Candidate | Shipped | Difference | Pairs |",
                   "|---|---|---|---|---|"]
            for name, (ca, cb, m, h, n) in cash(a, b).items():
                md.append(f"| {name} | {ca:+.1f} | {cb:+.1f} | {m:+.1f} ± {h:.1f} | {n} |")
                if tag == "rival":
                    held_out[f"rival cash ({m:+.1f} ± {h:.1f} bb/100)"] = (m, h)
                    if name == "rival":
                        selection_results["rival cash"] = (m, h, n)
            md.append("")
    rows = []
    for lineup in ("A", "B"):
        a, b = load(e / f"z6{lineup}_cand.json"), load(e / f"z6{lineup}_base.json")
        if a and b:
            ca, cb, (m, h), n = chipzen6(a, b)
            rows.append(f"| {lineup} | {100 * ca:.1f}% | {100 * cb:.1f}% | {100 * m:+.1f} ± {100 * h:.1f} points | {n} |")
            held_out[f"Chipzen-like table {lineup} ({100 * m:+.1f} ± {100 * h:.1f} points)"] = (m, h)
            selection_results[f"table {lineup}"] = (m, h, n)
    if rows:
        md += ["## Chipzen-like 6-max freezeouts (held out; first place)", "",
               "| Lineup | Candidate | Shipped | Difference | Matches |", "|---|---|---|---|---|"] + rows + [""]
    if args.selection == "legacy":
        verdict, why = recommend(pooled, t6, per_opp, held_out)
    else:
        verdict, why = recommend_specialist(args.selection, selection_results, args.match_margin, args.cash_margin)
        md += ["Selection opponents are excluded from gradient training but have been used during development; "
               "fresh seeds do not make them untouched opponent families. Retention against training bots is "
               "reported separately and cannot establish generalization.", ""]
    md += ["## Recommendation", "", f"**{verdict}**: " + " ".join(why), ""]
    # In v6 the six-max baseline is v5, not the shipped policy. Leave attached
    # diagnostic files verbatim, and retain legacy report wording by default.
    if args.selection != "legacy" or args.baseline_label != "shipped policy":
        md = [line.replace("shipped policy", args.baseline_label).replace("minus shipped", "minus baseline")
              .replace("shipped configuration", "deployment configuration").replace("Shipped", "Baseline")
              .replace("shipped", "baseline") for line in md]
    for path in args.extra:
        p = Path(path)
        if p.exists():
            md += [f"## {p.name}", "", "```", p.read_text().strip()[-6000:], "```", ""]
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
