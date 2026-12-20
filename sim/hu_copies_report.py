# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report for a heads-up run scored on copies of recorded Chipzen bots (training/hu_copies.sh).

    python sim/hu_copies_report.py RUN_DIR --out RUN_DIR/report.md [--thresholds 70,80]

RUN_DIR holds split.json (`chipzen_clone.py split`: the training and held-out copies, with
display names) and primary.json (the checkpoint chosen on the development seeds), and
RUN_DIR/eval holds `match_risk.py --out` files, all duplicate freezeouts on Chipzen's blind
levels, identical decks for every policy within a seed set:

- dev_<tag>_copies.json, dev_<tag>_ref.json: held-out copies and the rival, development seeds,
  for each curve checkpoint and v6;
- conf_<tag>_heldout.json (held-out copies and the population copy), conf_<tag>_train.json
  (the training copies) and conf_<tag>_ref.json (the rival, the PHH bot, cfr_bot):
  confirmation seeds, for v6, the selected checkpoint and the last one.

Win rates are luck-adjusted match wins; differences are paired by deck, with 95% intervals
that describe evaluation noise only (one training seed). `--thresholds` counts the held-out
copies each policy beats by more than each given win rate.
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

from sim.match_risk import _pair_values  # noqa: E402
from sim.v4_report import interval, load  # noqa: E402

CLONE = "clone:"
POPULATION = "clone:pop"


def per_pair(data):
    """{opponent: {seed: luck-adjusted match wins of the pair}} from a match_risk file."""
    out = defaultdict(dict)
    for (name, pair), seed in zip(data["results"], data["seeds"]):
        out[name][seed] = _pair_values(pair)[1]
    return out


def merged(paths):
    """per_pair of several files together (missing files skipped)."""
    out = defaultdict(dict)
    for p in paths:
        d = load(p)
        if d:
            for name, rows in per_pair(d).items():
                out[name].update(rows)
    return out


def rate(rows):
    """(mean, 95% half-width, pairs) of one opponent's pair results."""
    m, h = interval(list(rows.values()))
    return m, h, len(rows)


def diff(a, b):
    """(mean, half-width, pairs) of a - b over the decks both played."""
    common = sorted(set(a) & set(b))
    m, h = interval([a[s] - b[s] for s in common])
    return m, h, len(common)


def mean_over(per_opp, names):
    """Mean of per-opponent win rates over `names`, with a 95% half-width from their own
    intervals (opponents are independent samples of decks)."""
    rows = [rate(per_opp[n]) for n in names if per_opp.get(n)]
    if not rows:
        return float("nan"), float("nan")
    m = float(np.mean([r[0] for r in rows]))
    h = float(np.sqrt(np.nansum([r[1] ** 2 for r in rows])) / len(rows))
    return m, h


def mean_diff(a, b, names):
    rows = [diff(a[n], b[n]) for n in names if a.get(n) and b.get(n)]
    if not rows:
        return float("nan"), float("nan")
    return float(np.mean([r[0] for r in rows])), float(np.sqrt(np.nansum([r[1] ** 2 for r in rows])) / len(rows))


def pct(m, h=None):
    if m != m:  # nan
        return "-"
    return f"{100 * m:.1f}%" if h is None or h != h else f"{100 * m:.1f} ± {100 * h:.1f}%"


def pts(m, h):
    return "-" if m != m else f"{100 * m:+.1f} ± {100 * h:.1f}"


def label(split, name):
    if name == POPULATION:
        return "(population copy)"
    if name.startswith(CLONE):
        key = name[len(CLONE):]
        return split.get("names", {}).get(key, key[:8])
    return name


def curve_section(run, split, held, md):
    e = run / "eval"
    tags = sorted({p.name[len("dev_"):-len("_copies.json")] for p in e.glob("dev_*_copies.json")},
                  key=lambda t: (t != "v6", t))
    if not tags:
        return
    md.append("## Curve (development seeds)\n")
    md.append("| policy | held-out copies, mean | rival | selection score |")
    md.append("|---|---|---|---|")
    for t in tags:
        pp = merged([e / f"dev_{t}_copies.json", e / f"dev_{t}_ref.json"])
        hm, hh = mean_over(pp, held)
        rm, rh, _ = rate(pp["rival"]) if pp.get("rival") else (float("nan"), float("nan"), 0)
        md.append(f"| {t} | {pct(hm, hh)} | {pct(rm, rh)} | {pct(selection_score(pp, held))} |")
    md.append("")


def selection_score(pp, held):
    """Mean luck-adjusted match wins over the held-out copies and the rival, each counting once."""
    vals = [rate(pp[n])[0] for n in held + ["rival"] if pp.get(n)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--thresholds", default="", help="win rates (percent) to count held-out copies above, e.g. 70,80")
    args = ap.parse_args()
    run = Path(args.run)
    e = run / "eval"
    split = load(run / "split.json") or {}
    held = [CLONE + k for k in split.get("heldout", [])]
    train = [CLONE + k for k in split.get("train", [])]
    prim = load(run / "primary.json") or {}
    sel = prim.get("primary")
    manifest = load(run / "manifest.json") or {}
    thresholds = [float(x) / 100 for x in args.thresholds.split(",") if x.strip()]
    md = ["# Heads-up training against copies of recorded Chipzen bots\n"]
    if manifest:
        md.append(f"- Run: seed {manifest.get('training_seed')}, start {manifest.get('initialization')}, "
                  f"session mix {manifest.get('sessions')}.")
        md.append(f"- Read settings in training: {manifest.get('read_settings')}.")
    md.append(f"- Copies: {len(train)} training opponents, {len(held)} held out "
              f"({split.get('rule', 'see split.json')}).")
    md.append(f"- Selected checkpoint: {sel} ({prim.get('selected_by', '-')}); reached: {prim.get('reached', '-')}; "
              f"training stopped by the time limit: {bool(prim.get('budget_limited'))}.\n")
    curve_section(run, split, held, md)
    tags = [t for t in ["v6", sel, prim.get("last")] if t]
    tags = list(dict.fromkeys(tags))
    conf = {t: merged([e / f"conf_{t}_heldout.json", e / f"conf_{t}_train.json", e / f"conf_{t}_ref.json"])
            for t in tags}
    if "v6" in conf and conf["v6"]:
        others = [t for t in tags if t != "v6"]
        md.append("## Held-out copies (confirmation seeds)\n")
        md.append("| copy | " + " | ".join(tags) + " | " + " | ".join(f"{t} - v6" for t in others) + " |")
        md.append("|---" * (1 + len(tags) + len(others)) + "|")
        for n in held + [POPULATION]:
            cells = [pct(*rate(conf[t][n])[:2]) if conf[t].get(n) else "-" for t in tags]
            ds = [pts(*diff(conf[t][n], conf["v6"][n])[:2]) if conf[t].get(n) and conf["v6"].get(n) else "-"
                  for t in others]
            md.append(f"| {label(split, n)} | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")
        cells = [pct(*mean_over(conf[t], held)) for t in tags]
        ds = [pts(*mean_diff(conf[t], conf["v6"], held)) for t in others]
        md.append("| **mean, held-out copies** | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")
        mins = [pct(min((rate(conf[t][n])[0] for n in held if conf[t].get(n)), default=float("nan"))) for t in tags]
        md.append("| lowest held-out copy | " + " | ".join(mins) + " |" + " |" * len(others))
        for th in thresholds:
            counts = [str(sum(rate(conf[t][n])[0] > th for n in held if conf[t].get(n))) for t in tags]
            md.append(f"| held-out copies above {100 * th:g}% | " + " | ".join(counts) + " |" + " |" * len(others))
        md.append("")
        md.append("## Training copies (opponents the policy trained against; confirmation seeds)\n")
        md.append("| copy | " + " | ".join(tags) + " | " + " | ".join(f"{t} - v6" for t in others) + " |")
        md.append("|---" * (1 + len(tags) + len(others)) + "|")
        for n in train:
            cells = [pct(*rate(conf[t][n])[:2]) if conf[t].get(n) else "-" for t in tags]
            ds = [pts(*diff(conf[t][n], conf["v6"][n])[:2]) if conf[t].get(n) and conf["v6"].get(n) else "-"
                  for t in others]
            md.append(f"| {label(split, n)} | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")
        cells = [pct(*mean_over(conf[t], train)) for t in tags]
        ds = [pts(*mean_diff(conf[t], conf["v6"], train)) for t in others]
        md.append("| **mean, training copies** | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")
        md.append("")
        refs = [n for n in conf["v6"] if not n.startswith(CLONE)]
        if refs:
            md.append("## Other held-out opponents (confirmation seeds)\n")
            md.append("| opponent | " + " | ".join(tags) + " | " + " | ".join(f"{t} - v6" for t in others) + " |")
            md.append("|---" * (1 + len(tags) + len(others)) + "|")
            for n in refs:
                cells = [pct(*rate(conf[t][n])[:2]) if conf[t].get(n) else "-" for t in tags]
                ds = [pts(*diff(conf[t][n], conf["v6"][n])[:2]) if conf[t].get(n) else "-" for t in others]
                md.append(f"| {n} | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")
            md.append("")
    errors = [0, 0, 0]
    for f in sorted(e.glob("*.json")):
        for _, pair in (load(f) or {}).get("results", []):
            for g in pair:
                for i, n in enumerate(g.get("decision_errors", (0, 0))):
                    errors[i] += n
                errors[2] += g.get("bot_stats", {}).get("errors", 0)
    md.append(f"Decision errors over every evaluation match: policies {errors[0]} at the table and {errors[2]} caught "
              f"inside the bot, opponents {errors[1]}.\n")
    md.append("Win rates are luck-adjusted duplicate freezeout match wins on Chipzen's blind levels; v6 plays at "
              "its deployment settings, the new checkpoints at the read settings they trained with. Intervals are "
              "95% and cover evaluation noise only.")
    text = "\n".join(md) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
