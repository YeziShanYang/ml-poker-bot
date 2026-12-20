# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report for a v7 heads-up run (training/hu_v7.sh).

    python sim/hu_v7_report.py RUN_DIR --out RUN_DIR/report.md [--thresholds 70,80]

RUN_DIR holds split.json (training and held-out copies), primary.json (the v7 checkpoint
chosen on the development seeds), distill/ (phi_fit.json, distill_log.jsonl), policy/log.jsonl
and eval/ with `match_risk.py --out` files (duplicate freezeouts on Chipzen's blind levels,
identical decks for every policy within a seed set):

- dev_<tag>_copies.json, dev_<tag>_ref.json: held-out copies and the rival, development seeds;
- conf_<tag>_heldout.json, conf_<tag>_train.json, conf_<tag>_ref.json: confirmation seeds.

Tags: v6 (deployment settings), ref (the reference heads-up candidate at the read settings it
trained with) and v7 checkpoints (v7_<iteration>). Win rates are luck-adjusted match wins.
Differences are paired by deck. Means over copies carry two 95% half-widths: one treating the
copies as independent samples, and one clustered by deck (every copy is played on the same
decks, so the per-deck mean over copies is the unit). Intervals describe evaluation noise only.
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

from sim.hu_copies_report import (CLONE, POPULATION, diff, label, mean_diff, mean_over, merged, pct, pts,  # noqa: E402
                                  rate, selection_score)
from sim.v4_report import load  # noqa: E402


def clustered(a, names, b=None):
    """(mean, 95% half-width) over `names` of a's win rate (or a - b), clustered by deck: the
    decks every copy was played on, each deck's mean over copies as one sample."""
    names = [n for n in names if a.get(n) and (b is None or b.get(n))]
    if not names:
        return float("nan"), float("nan")
    decks = set.intersection(*(set(a[n]) for n in names))
    if b is not None:
        decks &= set.intersection(*(set(b[n]) for n in names))
    decks = sorted(decks)
    if len(decks) < 2:
        return float("nan"), float("nan")
    rows = np.array([[a[n][d] - (b[n][d] if b is not None else 0.0) for n in names] for d in decks])
    per_deck = rows.mean(1)
    return float(per_deck.mean()), float(1.96 * per_deck.std(ddof=1) / np.sqrt(len(per_deck)))


def both(a, names, b=None):
    m, h = (mean_over(a, names) if b is None else mean_diff(a, b, names))
    _, hc = clustered(a, names, b)
    f = pct if b is None else pts
    return f"{f(m, h)} (deck-clustered ±{100 * hc:.1f})" if hc == hc else f(m, h)


def table(md, title, names, conf, tags, split, base="v6"):
    others = [t for t in tags if t != base]
    md.append(f"## {title}\n")
    md.append("| opponent | " + " | ".join(tags) + " | " + " | ".join(f"{t} - {base}" for t in others) + " |")
    md.append("|---" * (1 + len(tags) + len(others)) + "|")
    for n in names:
        cells = [pct(*rate(conf[t][n])[:2]) if conf[t].get(n) else "-" for t in tags]
        ds = [pts(*diff(conf[t][n], conf[base][n])[:2]) if conf[t].get(n) and conf[base].get(n) else "-"
              for t in others]
        md.append(f"| {label(split, n)} | " + " | ".join(cells) + " | " + " | ".join(ds) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--thresholds", default="")
    args = ap.parse_args()
    run = Path(args.run)
    e = run / "eval"
    split = load(run / "split.json") or {}
    held = [CLONE + k for k in split.get("heldout", [])]
    train = [CLONE + k for k in split.get("train", [])]
    prim = load(run / "primary.json") or {}
    manifest = load(run / "manifest.json") or {}
    thresholds = [float(x) / 100 for x in args.thresholds.split(",") if x.strip()]
    md = ["# v7 heads-up: one network that reads opponents and acts, trained on the match objective\n"]
    if manifest:
        md.append(f"- Run: seed {manifest.get('seed')}; public trunk from {manifest.get('public_trunk')}; policy trunk "
                  f"distilled from {manifest.get('teacher')}; sessions {manifest.get('sessions')}.")
    fit = load(run / "distill" / "phi_fit.json")
    if fit:
        md.append(f"- Phi (match-win potential) refit on the teacher's episodes: edge scale "
                  f"{fit['before']['scale']:.2f} -> {fit['after']['scale']:.2f} ({fit['samples']} hand starts; log loss "
                  f"{fit['log_loss_before']:.4f} -> {fit['log_loss_after']:.4f}).")
    dl = run / "distill" / "distill_log.jsonl"
    if dl.exists():
        rows = [json.loads(x) for x in dl.read_text().splitlines() if x.strip()]
        if rows:
            best = min(rows, key=lambda r: r["val_kl"])
            md.append(f"- Distillation: {len(rows)} epochs; best validation KL to the teacher {best['val_kl']:.4f}, "
                      f"top action agreement {100 * best['val_top1']:.1f}% (epoch {best['epoch']}).")
    pl = run / "policy" / "log.jsonl"
    if pl.exists():
        rows = [json.loads(x) for x in pl.read_text().splitlines() if x.strip()]
        if rows:
            secs = sum(r["rollout_s"] + r["learn_s"] for r in rows)
            md.append(f"- PPO: {len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions, "
                      f"{secs / 3600:.2f} h; card cross-entropy (simulated / recorded hands) first "
                      f"{rows[0].get('card_sim', 0):.3f} / {rows[0].get('card_real', 0):.3f}, last "
                      f"{rows[-1].get('card_sim', 0):.3f} / {rows[-1].get('card_real', 0):.3f}.")
            for name, sl in (("first 10", rows[:10]), ("last 10", rows[-10:])):
                tot = {}
                for r in sl:
                    for k, (n, w) in (r.get("matches") or {}).items():
                        group = "copies" if k.startswith(CLONE) else ("pool" if k.startswith("pool") else
                                                                       ("self" if k == "self" else "other bots"))
                        t = tot.setdefault(group, [0, 0.0])
                        t[0] += n
                        t[1] += w
                md.append(f"  - training matches won, {name} iterations: " + ", ".join(
                    f"{g} {100 * w / max(1, n):.0f}% of {n}" for g, (n, w) in sorted(tot.items())))
    md.append(f"- Copies: {len(train)} training opponents, {len(held)} held out.")
    md.append(f"- Selected checkpoint: {prim.get('primary')} ({prim.get('selected_by', '-')}); reached: "
              f"{prim.get('reached', '-')}; stopped by the time limit: {bool(prim.get('budget_limited'))}.\n")
    tags_dev = sorted({p.name[len("dev_"):-len("_copies.json")] for p in e.glob("dev_*_copies.json")},
                      key=lambda t: (t not in ("v6", "ref"), t))
    if tags_dev:
        md.append("## Curve (development seeds)\n")
        md.append("| policy | held-out copies, mean | rival | selection score |")
        md.append("|---|---|---|---|")
        for t in tags_dev:
            pp = merged([e / f"dev_{t}_copies.json", e / f"dev_{t}_ref.json"])
            rm, rh, _ = rate(pp["rival"]) if pp.get("rival") else (float("nan"), float("nan"), 0)
            md.append(f"| {t} | {both(pp, held)} | {pct(rm, rh)} | {pct(selection_score(pp, held))} |")
        md.append("")
    tags = list(dict.fromkeys([t for t in ["v6", "ref", prim.get("primary"), prim.get("last")] if t]))
    conf = {t: merged([e / f"conf_{t}_heldout.json", e / f"conf_{t}_train.json", e / f"conf_{t}_ref.json"])
            for t in tags}
    if conf.get("v6"):
        table(md, "Held-out copies (confirmation seeds)", held + [POPULATION], conf, tags, split)
        others = [t for t in tags if t != "v6"]
        md.append("| **mean, held-out copies** | " + " | ".join(both(conf[t], held) for t in tags) + " | "
                  + " | ".join(both(conf[t], held, conf["v6"]) for t in others) + " |")
        if "ref" in conf and conf["ref"]:
            for t in [x for x in others if x != "ref"]:
                md.append(f"| {t} - ref, held-out copies | {both(conf[t], held, conf['ref'])} |" + " |" * (len(tags) + len(others) - 1))
        mins = [pct(min((rate(conf[t][n])[0] for n in held if conf[t].get(n)), default=float("nan"))) for t in tags]
        md.append("| lowest held-out copy | " + " | ".join(mins) + " |" + " |" * len(others))
        for th in thresholds:
            counts = [str(sum(rate(conf[t][n])[0] > th for n in held if conf[t].get(n))) for t in tags]
            md.append(f"| held-out copies above {100 * th:g}% | " + " | ".join(counts) + " |" + " |" * len(others))
        md.append("")
        table(md, "Training copies (opponents v7 and the reference trained against; confirmation seeds)", train, conf,
              tags, split)
        md.append("| **mean, training copies** | " + " | ".join(both(conf[t], train) for t in tags) + " | "
                  + " | ".join(both(conf[t], train, conf["v6"]) for t in others) + " |")
        md.append("")
        refs = [n for n in conf["v6"] if not n.startswith(CLONE)]
        if refs:
            table(md, "Other held-out opponents (confirmation seeds)", refs, conf, tags, split)
            md.append("")
    errs, ms = {}, {}
    for p in e.glob("*.json"):
        d = load(p)
        if not d or "results" not in d:
            continue
        tag = p.name.split("_", 1)[1].rsplit("_", 1)[0]
        for _, pair in d["results"]:
            for g in pair:
                de = g.get("decision_errors") or [0, 0]
                ee = errs.setdefault(tag, [0, 0])
                ee[0] += de[0]
                ee[1] += de[1]
                ms[tag] = max(ms.get(tag, 0.0), float(g.get("max_ms", 0.0)))
    if errs:
        md.append("Decision errors (bot / opponent) and the bot's slowest decision, over every evaluation match: "
                  + "; ".join(f"{t} {v[0]}/{v[1]}, {ms.get(t, 0):.0f} ms" for t, v in sorted(errs.items())) + ".")
        md.append("")
    md.append("v6 plays at its deployment settings; ref at the read settings it trained with; v7 has no post-policy "
              "rule. Intervals are 95% and cover evaluation noise only.")
    text = "\n".join(md) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
