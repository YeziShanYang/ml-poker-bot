# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report of a v7 6-max run (`training/sixmax_v7.sh`): report.md from the run folder.

    python sim/sixmax_v7_report.py training/runs/sixmax_v7_s1061 --out report.md

Simulated tournaments (`training/tourney.py eval`): advance rate from first-round tables and wins
at final tables, for each policy on the same tables; differences are table by table. Lineups
(`sim/chipzen6.py`, winner-take-all tables): first place and mean finish, paired by seed. Intervals
are 95% and cover evaluation noise only (one training seed).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.tourney import summary_lines  # noqa: E402


def _load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _rate(d, key, field):
    rows = d[key]
    return 100 * sum(r[field] for r in rows) / max(1, len(rows))


def _interval(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def lineup_lines(e, tags):
    out = ["| lineup | " + " | ".join(f"{t} first place" for t in tags) + " | "
           + " | ".join(f"{t} - v6 (first place, mean finish)" for t in tags if t != "v6") + " |",
           "|---|" + "---|" * (len(tags) + len([t for t in tags if t != "v6"]))]
    for lu in "ABCD":
        runs = {t: _load(e / f"conf_{t}_lineup{lu}.json") for t in tags}
        if runs.get("v6") is None:
            continue
        cells = []
        for t in tags:
            r = runs[t]
            if r is None:
                cells.append("-")
                continue
            m, h = _interval([float(x["won"]) for x in r["results"]])
            cells.append(f"{100 * m:.1f} ± {100 * h:.1f}%")
        diffs = []
        base = {x["seed"]: x for x in runs["v6"]["results"]}
        for t in tags:
            if t == "v6":
                continue
            r = runs[t]
            if r is None:
                diffs.append("-")
                continue
            pairs = [(x, base[x["seed"]]) for x in r["results"] if x["seed"] in base]
            d1, h1 = _interval([float(x["won"]) - float(y["won"]) for x, y in pairs])
            d2, h2 = _interval([x["place"] - y["place"] for x, y in pairs])
            diffs.append(f"{100 * d1:+.1f} ± {100 * h1:.1f}, {d2:+.2f} ± {h2:.2f}")
        out.append(f"| {lu} | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    e = run / "eval"
    man = _load(run / "manifest.json") or {}
    prim = _load(run / "primary.json") or {}
    md = ["# v7 6-max: one network reading every opponent and acting, on the tournament objective", ""]
    md.append(f"- Run: seed {man.get('seed')}, public trunk {man.get('public_trunk')}, teacher {man.get('teacher')}.")
    for name in ("fit0", "fit1"):
        rep = run / name / "report.txt"
        if rep.exists():
            lines = rep.read_text().splitlines()
            md.append(f"- {name}: {lines[1] if len(lines) > 1 else ''}; {lines[3] if len(lines) > 3 else ''}")
    summ = run / "policy_summary.txt"
    if summ.exists():
        md.append(f"- Training: {summ.read_text().splitlines()[0]}.")
    if prim:
        md.append(f"- Selected checkpoint: {prim.get('primary')} ({prim.get('selected_by')}); reached: "
                  f"{prim.get('reached')}; training stopped by the time limit: {bool(prim.get('budget_limited'))}.")
    md += ["", "## Curve (simulated tournaments, development seeds)", "",
           "| policy | advanced from first-round tables | won final tables | selection score |", "|---|---|---|---|"]
    tags = ["v6"] + sorted(p.stem[4:] for p in e.glob("dev_v7_*.json"))
    for t in tags:
        d = _load(e / f"dev_{t}.json")
        if d is None:
            continue
        adv, won = _rate(d, "first_round", "advanced"), _rate(d, "finals", "won")
        md.append(f"| {t} | {adv:.1f}% | {won:.1f}% | {(adv + won) / 2:.1f}% |")
    md += ["", "## Confirmation (simulated tournaments, separate seeds)", ""]
    v6 = _load(e / "conf_v6.json")
    conf_tags = [t for t in (prim.get("primary"), prim.get("last")) if t]
    conf_tags = list(dict.fromkeys(conf_tags))
    for t in conf_tags:
        d = _load(e / f"conf_{t}.json")
        if d is not None and v6 is not None:
            md += [f"- {line}" for line in summary_lines(d, v6, t, "v6")]
    md += ["", "## Chipzen-like lineups (winner-take-all tables, separate seeds)", ""]
    md += lineup_lines(e, ["v6"] + conf_tags)
    md += ["", "The v7 hero plays hands dealt heads-up with the v6.1 heads-up policy, as the reference does. "
           "Intervals are 95% and cover evaluation noise only."]
    text = "\n".join(md) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
