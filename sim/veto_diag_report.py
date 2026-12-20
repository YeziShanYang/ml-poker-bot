# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report: heads-up freezeouts with the all-in veto on and off, for several policies.

    python sim/veto_diag_report.py training/runs/hu_veto_diag \\
        --out training/runs/hu_veto_diag/report.md \\
        --reference v3=training/runs/hu_warm_s727/eval/conf_v3.json ...

DIR holds <policy>_on.json and <policy>_off.json (`match_risk.py --out`) for each policy:
"on" plays the all-in veto at its evaluation margin, "off" the same command with
`--tournament 0`; every file uses the same seeds and opponents. The report gives:

- veto off minus veto on, per policy and opponent, raw and luck-adjusted, paired by seed;
- each policy minus the baseline policy under each veto setting, paired the same way;
- how matches were lost (the bust classification of `match_risk.py`) and the bucket of
  the effective stack at the bust;
- per effective-stack bucket (match_risk "depth" records): share of hands, the bot's
  chips per 100 hands, and shoves, all-in calls, veto checks and vetoes per 100 hands;
- with --reference POLICY=FILE, whether the veto-on file reproduces FILE's per-match won
  and luck values exactly, pair by pair.

Intervals are 95% and per metric. The bucket tables are descriptive: different bots
reach different stack depths, so they do not show which decisions were wrong.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.match_risk import DEPTH_BUCKETS, _pair_values, depth_totals  # noqa: E402
from sim.v4_report import interval, load  # noqa: E402

SETTINGS = (("on", "on"), ("off", "off"))


def keyed(d):
    return {(name, sd): pair for (name, pair), sd in zip(d["results"], d["seeds"])}


def opponents(d):
    return list(dict.fromkeys(name for name, _ in d["results"]))


def pts(m, h):
    return f"{100 * m:+.1f} ± {100 * h:.1f}"


def rates(d):
    """{opponent: (raw (mean, half), luck-adjusted (mean, half), pairs)} match-win rates."""
    by_opp = defaultdict(list)
    for name, pair in d["results"]:
        by_opp[name].append(_pair_values(pair))
    return {k: (interval([r for r, _ in v]), interval([a for _, a in v]), len(v)) for k, v in by_opp.items()}


def paired(a, b):
    """{opponent: (raw (mean, half), luck-adjusted (mean, half), pairs)} for a minus b on common seeds."""
    ka, kb = keyed(a), keyed(b)
    by_opp = defaultdict(list)
    for k, pair in ka.items():
        if k in kb:
            (ra, aa), (rb, ab) = _pair_values(pair), _pair_values(kb[k])
            by_opp[k[0]].append((ra - rb, aa - ab))
    return {k: (interval([r for r, _ in v]), interval([x for _, x in v]), len(v)) for k, v in by_opp.items()}


def reproduces(new, ref):
    """(pairs compared, [(opponent, seed)] whose won or luck differ in either match, reference pairs missing)."""
    kn, kr = keyed(new), keyed(ref)
    common = [k for k in kr if k in kn]
    differ = [k for k in common
              if any(g["won"] != h["won"] or g["luck"] != h["luck"] for g, h in zip(kn[k], kr[k]))]
    return len(common), differ, len(kr) - len(common)


def veto_effect(on, off, opponent):
    """Where the veto changed results: veto counts in the veto-on file, and, matching each match by
    seed and seat, whether matches without a veto replay identically with the veto off and how
    matches with one ended under each setting."""
    ko, kf = keyed(on), keyed(off)
    out = {"checked": 0, "vetoes": 0, "quiet": 0, "quiet_same": 0, "fired": 0, "won_on": 0.0, "won_off": 0.0,
           "flip_on": 0, "flip_off": 0}
    for k, pair in ko.items():
        if k[0] != opponent or k not in kf:
            continue
        for g, h in zip(pair, kf[k]):
            stats = g.get("bot_stats", {})
            out["checked"] += stats.get("tournament_checked", 0)
            out["vetoes"] += stats.get("tournament_vetoes", 0)
            if not stats.get("tournament_vetoes", 0):
                out["quiet"] += 1
                out["quiet_same"] += (g["won"], g["luck"], g["hands"]) == (h["won"], h["luck"], h["hands"])
                continue
            out["fired"] += 1
            out["won_on"] += g["won"]
            out["won_off"] += h["won"]
            out["flip_on"] += g["won"] > h["won"]
            out["flip_off"] += h["won"] > g["won"]
    return out


def bust_counts(games):
    """Lost matches by how the bust happened (as `match_risk.report` labels them)."""
    out = defaultdict(int)
    for g in games:
        b = g.get("bust")
        if not b:
            continue
        if b["kind"].startswith("no"):
            out["none"] += 1
        elif b["role"] in ("moved in", "called"):
            out[b["kind"]] += 1
        else:
            out["forced"] += 1
    return out


def games_for(d, name):
    return [g for n, pair in d["results"] if n == name for g in pair]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policies", default="v3,warm,fresh", help="file prefixes; the first is the baseline")
    ap.add_argument("--labels", default="v3 (deployed),warm ck0300,fresh ck0300")
    ap.add_argument("--reference", nargs="*", default=[], help="POLICY=FILE: existing veto-on results to reproduce")
    ap.add_argument("--notes", default=None, help="markdown inserted as the summary section")
    args = ap.parse_args()
    d = Path(args.dir)
    pols = args.policies.split(",")
    labels = dict(zip(pols, args.labels.split(",")))
    data = {(p, s): load(d / f"{p}_{s}.json") for p in pols for s, _ in SETTINGS}
    missing = [f"{p}_{s}.json" for (p, s), v in data.items() if v is None]
    if missing:
        sys.exit("missing: " + ", ".join(missing))
    first = data[(pols[0], "on")]
    opps = opponents(first)
    md = ["# Heads-up freezeouts: the all-in veto on and off", "",
          f"Policies: {', '.join(labels[p] for p in pols)}. Opponents: {', '.join(opps)} "
          f"({', '.join(f'{n} {r[2]} pairs' for n, r in rates(first).items())}), seed {first['seed']}, every "
          "configuration on identical decks. Settings as the warm-versus-fresh evaluation: river solver off, "
          "4-bet prior, 8,000 equity deals. Veto on: margin "
          f"{first['tournament']} with the heads-up and table veto models; veto off: `--tournament 0`, all else "
          "identical. Differences are in match-win points, paired by seed, with 95% intervals per metric; "
          "luck-adjusted values remove all-in runout luck (`sim.luck`). They describe evaluation noise only "
          "(one training seed per policy).", ""]
    if args.notes and Path(args.notes).exists():
        md += ["## What stands out", "", Path(args.notes).read_text().strip(), ""]
    if args.reference:
        md += ["## Reproduction check", "",
               "Veto-on reruns with the per-depth instrumentation against the existing results "
               "(per-match `won` and `luck`, exact equality):", ""]
        for item in args.reference:
            p, path = item.split("=", 1)
            ref = load(path)
            if ref is None or (p, "on") not in data:
                md.append(f"- {p}: reference {path} not found")
                continue
            n, differ, absent = reproduces(data[(p, "on")], ref)
            which = f" ({', '.join(f'{o} seed {sd}' for o, sd in differ)})" if differ else ""
            md.append(f"- {labels.get(p, p)} vs `{path}`: {n} pairs compared, {len(differ)} differ{which}"
                      f"{f', {absent} missing' if absent else ''}{' (identical)' if not differ and not absent else ''}")
        md.append("")

    md += ["## Match-win rates", "", "| Policy | Veto | " + " | ".join(f"{o} raw | {o} luck-adj." for o in opps) + " |",
           "|---|---|" + "---|---|" * len(opps)]
    for p in pols:
        for s, label in SETTINGS:
            r = rates(data[(p, s)])
            md.append(f"| {labels[p]} | {label} | " + " | ".join(
                f"{100 * r[o][0][0]:.1f} ± {100 * r[o][0][1]:.1f}% | {100 * r[o][1][0]:.1f} ± {100 * r[o][1][1]:.1f}%"
                for o in opps) + " |")
    md += ["", "## Veto off minus veto on (points)", "", "Positive: the policy wins more without the veto.", "",
           "| Policy | " + " | ".join(f"{o} raw | {o} luck-adj." for o in opps) + " |",
           "|---|" + "---|---|" * len(opps)]
    for p in pols:
        r = paired(data[(p, "off")], data[(p, "on")])
        md.append(f"| {labels[p]} | " + " | ".join(f"{pts(*r[o][0])} | {pts(*r[o][1])}" for o in opps) + " |")
    md += ["", "## Matches where the veto fired", "",
           "Each match is paired with the same seed and seat in the veto-off file. A match in which the veto never "
           "fired should replay identically with it off (the count in parentheses checks won, luck and hands); when "
           "it does, the on/off difference above comes only from matches with a veto. Checks: all-in decisions the "
           "veto reviewed. Outcome changed: matches won under one setting and lost under the other.", "",
           "| Policy | Opponent | Checks | Vetoes | Matches with no veto (identical with veto off) | Matches with a veto "
           "| Won there, veto on | Won there, veto off | Outcome changed: on won / off won |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in pols:
        for o in opps:
            v = veto_effect(data[(p, "on")], data[(p, "off")], o)
            n = max(1, v["fired"])
            md.append(f"| {labels[p]} | {o} | {v['checked']:,} | {v['vetoes']} ({100 * v['vetoes'] / max(1, v['checked']):.0f}%) | "
                      f"{v['quiet']} ({v['quiet_same']}) | {v['fired']} | {100 * v['won_on'] / n:.1f}% | "
                      f"{100 * v['won_off'] / n:.1f}% | {v['flip_on']} / {v['flip_off']} |")
    md += ["", f"## Policy minus {labels[pols[0]]} (points)", "",
           "| Comparison | Veto | " + " | ".join(f"{o} raw | {o} luck-adj." for o in opps) + " |",
           "|---|---|" + "---|---|" * len(opps)]
    for p in pols[1:]:
        for s, label in SETTINGS:
            r = paired(data[(p, s)], data[(pols[0], s)])
            md.append(f"| {labels[p]} minus {labels[pols[0]]} | {label} | "
                      + " | ".join(f"{pts(*r[o][0])} | {pts(*r[o][1])}" for o in opps) + " |")

    buckets = [label for _, label in DEPTH_BUCKETS]
    md += ["", "## How matches were lost", "",
           "The hand that busted the bot: an all-in before the river it chose (moved in or called), by its equity "
           "against the opponent's cards (behind below 40%, flip 40-60%, ahead above 60%); forced (the blinds put "
           "it all in); or no all-in before the river. Bust depth: the effective stack at the start of that hand, "
           "in big blinds.", ""]
    for o in opps:
        md += [f"### {o}", "", "| Policy | Veto | Lost | Behind | Flip | Ahead | Forced | No all-in pre-river | "
               + " | ".join(f"Bust at {b}" for b in buckets) + " |", "|---|---|---|---|---|---|---|---|" + "---|" * len(buckets)]
        for p in pols:
            for s, label in SETTINGS:
                games = games_for(data[(p, s)], o)
                bc = bust_counts(games)
                _, busts = depth_totals(games)
                lost = sum(1 for g in games if g.get("bust"))
                md.append(f"| {labels[p]} | {label} | {lost} of {len(games)} | {bc['behind']} | {bc['flip']} | "
                          f"{bc['ahead']} | {bc['forced']} | {bc['none']} | " + " | ".join(str(busts[b]) for b in buckets) + " |")
        md.append("")

    md += ["## By effective stack", "",
           "Effective stack: the smaller stack at the start of the hand, in big blinds (blinds stay 5/10 with "
           "1,000-chip stacks, so 100 bb deep at the start). Shoves and all-in calls are the actions the bot played "
           "after any veto, classified as the veto classifies them: a raise to at least the effective stack left, or "
           "a call that puts the bot all in or matches an all-in. Checks are all-in decisions the veto reviewed; a "
           "vetoed action became a fold or check, so with the veto on, checks = shoves + all-in calls + vetoes. "
           "Chips are the bot's net result in those hands. Descriptive only: different bots reach different "
           "depths, so these tables do not show which decisions were wrong.", ""]
    for p in pols:
        for o in opps:
            md += [f"### {labels[p]} against {o}", "",
                   "| Depth | Veto | Hands | Share | Chips/100 hands | Shoves/100 | All-in calls/100 | Checks/100 | Vetoes/100 |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for b in buckets:
                for s, label in SETTINGS:
                    totals, _ = depth_totals(games_for(data[(p, s)], o))
                    all_hands = sum(t["hands"] for t in totals.values())
                    t = totals[b]
                    per = 100 / max(1, t["hands"])
                    md.append(f"| {b} | {label} | {t['hands']:,} | {100 * t['hands'] / max(1, all_hands):.1f}% | "
                              f"{t['net'] * per:+.0f} | {t['shoves'] * per:.1f} | {t['allin_calls'] * per:.1f} | "
                              f"{t['checked'] * per:.1f} | {t['vetoes'] * per:.1f} |")
            md.append("")
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
