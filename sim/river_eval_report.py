# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Paired report of match_risk runs with the river re-solve on against the same bot with it off.

    python sim/river_eval_report.py OFF.json ON.json [ON2.json ...] --out report.md

Each file is a `sim/match_risk.py --out` result on the same seeds. Rows: per opponent, the
off run's luck-adjusted match-win rate and each on run's difference from it over the decks
both played (95% intervals, evaluation noise only), then the mean over the copies; and the
on runs' solver counters and slowest decision.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
if str(HOLDEM) not in sys.path:
    sys.path.insert(0, str(HOLDEM))

from sim.hu_copies_report import diff, merged, pct, pts, rate  # noqa: E402


def counters(path):
    d = json.loads(Path(path).read_text())
    keys = ("solver_eligible", "solver_used", "solver_changed", "solver_skipped_unbalanced", "decisions")
    tot = {k: 0 for k in keys}
    worst = 0.0
    for _, pair in d["results"]:
        for game in pair:
            for k in keys:
                tot[k] += int(game.get("bot_stats", {}).get(k, 0))
            worst = max(worst, float(game.get("max_ms", 0.0)))
    return tot, worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("off")
    ap.add_argument("on", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    off = merged([args.off])
    ons = [(Path(p).stem, merged([p])) for p in args.on]
    md = ["# River re-solve on against off", "",
          "Luck-adjusted duplicate freezeout match wins on the same decks; differences are paired by deck. "
          "Intervals are 95% and cover evaluation noise only.", ""]
    md.append("| opponent | off | " + " | ".join(f"{n} minus off" for n, _ in ons) + " |")
    md.append("|---|---|" + "---|" * len(ons))
    copies = [k for k in off if k.startswith("clone:")]
    for name in sorted(off, key=lambda k: (k.startswith("clone:"), k)):
        cells = [pct(*rate(off[name])[:2])]
        for _, on in ons:
            cells.append(pts(*diff(on.get(name, {}), off[name])[:2]) if on.get(name) else "-")
        md.append(f"| {name[:14]} | " + " | ".join(cells) + " |")
    if copies:
        cells = []
        for _, on in ons:
            ds = [np.mean([on[k][s] - off[k][s] for s in set(on.get(k, {})) & set(off[k])])
                  for k in copies if on.get(k)]
            per = [diff(on[k], off[k]) for k in copies if on.get(k)]
            half = float(np.sqrt(sum(h * h for _, h, _ in per))) / max(1, len(per))
            cells.append(pts(float(np.mean(ds)), half) if ds else "-")
        md.append(f"| mean of {len(copies)} copies | | " + " | ".join(cells) + " |")
    md += ["", "| run | river spots | solver used | changed the action | skipped (unbalanced) | slowest decision |",
           "|---|---|---|---|---|---|"]
    for p in args.on:
        c, worst = counters(p)
        md.append(f"| {Path(p).stem} | {c['solver_eligible']} | {c['solver_used']} | {c['solver_changed']} | "
                  f"{c['solver_skipped_unbalanced']} | {worst / 1000:.1f} s |")
    text = "\n".join(md) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
