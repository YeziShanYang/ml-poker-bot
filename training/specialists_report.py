# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report of a heads-up specialists run (training/hu_specialists.sh).

For each copy: the starting policy's and the specialists' luck-adjusted match wins against
that copy on the confirmation seeds (the same decks for every policy, so differences are
paired by deck), and the learning curve on the development seeds. Intervals are 95% and
describe evaluation noise only (one training seed per specialist).

    python training/specialists_report.py <run dir> --out <run dir>/report.md
"""

import argparse
import json
import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.hu_copies_report import diff, merged, pct, pts, rate  # noqa: E402


def rows_of(path, key):
    """{seed: pair value} of the copy `key` in a match_risk file, or {} when missing."""
    return merged([path]).get("clone:" + key, {}) if path.exists() else {}


def summary_row(run, key, names):
    """One table row: the starting policy and the selected specialist on the confirmation seeds."""
    e = run / key[:8] / "eval"
    pf = run / key[:8] / "primary.json"
    primary = json.loads(pf.read_text()).get("primary") if pf.exists() else None
    start = rows_of(e / "conf_start.json", key)
    spec = rows_of(e / f"conf_{primary}.json", key) if primary else {}
    s = pct(*rate(start)[:2]) if start else "-"
    p = pct(*rate(spec)[:2]) if spec else "-"
    d = pts(*diff(spec, start)[:2]) if start and spec else "-"
    return f"| {names.get(key, key[:8])} | {s} | {p} | {d} | {primary or '-'} |"


def copy_section(run, key, names, md):
    d = run / key[:8]
    e = d / "eval"
    name = names.get(key, key[:8])
    primary = json.loads((d / "primary.json").read_text()) if (d / "primary.json").exists() else {}
    md.append(f"## {name}\n")
    start = rows_of(e / "conf_start.json", key)
    tags = [t for t in dict.fromkeys([primary.get("primary"), primary.get("last")]) if t]
    md.append("| policy | confirmation seeds | minus starting policy |")
    md.append("|---|---|---|")
    if start:
        m, h, n = rate(start)
        md.append(f"| starting policy (checkpoint 250) | {pct(m, h)} ({n} pairs) | |")
    prior = rows_of(e / "conf_prior.json", key)
    if prior:
        m, h, n = rate(prior)
        dm, dh, _ = diff(prior, start) if start else (float("nan"), float("nan"), 0)
        md.append(f"| earlier specialist | {pct(m, h)} ({n} pairs) | {pts(dm, dh)} |")
    for t in tags:
        r = rows_of(e / f"conf_{t}.json", key)
        if not r:
            continue
        m, h, n = rate(r)
        what = "selected" if t == primary.get("primary") else "last"
        dm, dh, _ = diff(r, start) if start else (float("nan"), float("nan"), 0)
        md.append(f"| specialist {t} ({what}) | {pct(m, h)} ({n} pairs) | {pts(dm, dh)} |")
    md.append("")
    curve = [("start", "starting policy")] + [(f"ck{c}", f"ck{c}") for c in primary.get("reached", "").split()]
    cells = []
    for t, lab in curve:
        r = rows_of(e / f"dev_{t}.json", key)
        if r:
            m, h, _ = rate(r)
            cells.append(f"| {lab} | {pct(m, h)} |")
    if cells:
        md.append("Curve (development seeds):\n")
        md.append("| policy | win rate |")
        md.append("|---|---|")
        md.extend(cells)
        md.append("")
    summary = d / "policy" / "log.jsonl"
    if summary.exists():
        lines = [json.loads(x) for x in summary.read_text().splitlines() if x.strip()]
        if lines:
            secs = sum(x["rollout_s"] + x["learn_s"] for x in lines)
            md.append(f"Training: {len(lines)} iterations, {sum(x['samples'] for x in lines):,} learner decisions, "
                      f"{secs / 3600:.2f} h.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    manifest = json.loads((run / "manifest.json").read_text())
    split = json.loads((run / "split.json").read_text()) if (run / "split.json").exists() else {}
    names = split.get("names", {})
    if (run / "names.json").exists():  # {copy key: display name}, kept beside the run, not in the code
        names.update(json.loads((run / "names.json").read_text()))
    md = ["# Heads-up specialists against fixed copies\n",
          f"- Start: {manifest['initialization']}; opponents: {manifest['opponents']}; {manifest['sessions']}.",
          f"- Reads: {manifest['read_settings']}. Rewards: {manifest['reward_flags']}.",
          f"- Selection: {manifest['selection']}.",
          "- Win rates are luck-adjusted duplicate freezeout match wins on Chipzen's blind levels; every policy "
          "plays the same decks within a seed set. Intervals are 95% and cover evaluation noise only.\n"]
    if len(manifest["copies"]) > 3:
        md.append("| copy | starting policy | selected specialist | difference | checkpoint |")
        md.append("|---|---|---|---|---|")
        md.extend(summary_row(run, key, names) for key in manifest["copies"])
        md.append("")
    for key in manifest["copies"]:
        copy_section(run, key, names, md)
    text = "\n".join(md)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
