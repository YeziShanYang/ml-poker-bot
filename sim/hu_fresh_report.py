# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report for the heads-up screening runs (training/hu_fresh.sh, training/hu_cover.sh).

    python sim/hu_fresh_report.py RUN_DIR --out report.md                 # one arm
    python sim/hu_fresh_report.py WARM_DIR --other FRESH_DIR --out cmp.md  # both arms

RUN_DIR/eval holds, on identical decks within each seed set:
- dev_<tag>.json: rival and PHH freezeouts on the development seeds (v3, v6, ck0100 ...);
- conf_<tag>.json, cash_<tag>.json: freezeouts and rival duplicate cash on the confirmation
  seeds, for v3, v6 and the primary checkpoint named in RUN_DIR/primary.json.
All differences are luck-adjusted and paired; intervals are 95% and per metric. They
describe evaluation noise, not training-seed variability (one seed per arm).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.v4_report import cash, heads_up, load  # noqa: E402


def pts(m, h):
    return f"{100 * m:+.1f} ± {100 * h:.1f}"


def fz_diff(a, b):
    if not (a and b):
        return {}
    per_opp, _, _ = heads_up(a, b)
    return {k: pts(m, h) for k, (m, h, n) in per_opp.items()}


def cash_diff(a, b):
    r = cash(a, b).get("rival") if (a and b) else None
    return f"{r[2]:+.1f} ± {r[3]:.1f}" if r else "-"


def primary(run):
    p = load(run / "primary.json") or {}
    return p.get("primary"), bool(p.get("budget_limited")), p.get("reached", "")


def training_section(run, md):
    log = run / "policy" / "log.jsonl"
    if not log.exists():
        return
    rows = [json.loads(line) for line in open(log)]
    secs = sum(r["rollout_s"] + r["learn_s"] for r in rows)
    hands, picks = Counter(), Counter()
    for r in rows:
        for k, v in r["results"].items():
            if not k.startswith("seats:"):
                hands[k.split("/")[0]] += v["hands"]
        picks.update(r.get("anchor_picks", []))
    total = sum(hands.values()) or 1
    md += ["## Training", "",
           f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions, {secs / 3600:.2f} h "
           f"of rollouts and updates. Entropy first/last: {rows[0]['ent']:.3f} / {rows[-1]['ent']:.3f}.", "",
           "Hands by opponent over the run (actual exposure, not session weights):", "",
           "| Opponent | Hands | Share |", "|---|---|---|"]
    md += [f"| {k} | {n:,} | {100 * n / total:.1f}% |" for k, n in hands.most_common()]
    if picks:
        md += ["", "Anchor draws (each iteration draws two anchors for the pool sessions):", ""]
        md += [f"- `{k}`: {n}" for k, n in picks.most_common()]
    md.append("")


def arm_section(run, md, label):
    e = run / "eval"
    prim, limited, reached = primary(run)
    md += [f"## {label}: confirmation seeds", "",
           f"Primary checkpoint: {prim}{' (budget-limited: the planned final checkpoint was not reached)' if limited else ''}. "
           f"Planned checkpoints reached: {reached}.", "",
           "| Comparison | Rival freezeouts (points) | PHH freezeouts (points) | Rival cash (bb/100) |",
           "|---|---|---|---|"]
    for ref in ("v3", "v6"):
        a, b = load(e / f"conf_{prim}.json"), load(e / f"conf_{ref}.json")
        d = fz_diff(a, b)
        md.append(f"| {prim} minus {ref} | {d.get('rival', '-')} | {d.get('phh', '-')} | "
                  f"{cash_diff(load(e / f'cash_{prim}.json'), load(e / f'cash_{ref}.json'))} |")
    d = fz_diff(load(e / "conf_v6.json"), load(e / "conf_v3.json"))
    md.append(f"| v6 minus v3 (reference) | {d.get('rival', '-')} | {d.get('phh', '-')} | "
              f"{cash_diff(load(e / 'cash_v6.json'), load(e / 'cash_v3.json'))} |")
    md += ["", f"## {label}: learning curve (development seeds, smaller budget)", "",
           "| Checkpoint | Rival vs v3 | PHH vs v3 | Rival vs v6 | PHH vs v6 |", "|---|---|---|---|---|"]
    for c in reached.split():
        a = load(e / f"dev_ck{c}.json")
        d3, d6 = fz_diff(a, load(e / "dev_v3.json")), fz_diff(a, load(e / "dev_v6.json"))
        md.append(f"| ck{c} | {d3.get('rival', '-')} | {d3.get('phh', '-')} | {d6.get('rival', '-')} | {d6.get('phh', '-')} |")
    md.append("")


def arm_label(run, default):
    return ((load(run / "manifest.json") or {}).get("arm") or default).capitalize()


def compare_section(warm, fresh, md, lw_name="Warm", lf_name="Fresh"):
    pw, lw, rw = primary(warm)
    pf, lf, rf = primary(fresh)
    md += [f"## {lf_name} minus {lw_name}", ""]
    common = [c for c in rw.split() if c in rf.split()]
    if not common:
        md += ["No planned checkpoint was reached by both arms.", ""]
        return
    md += ["Learning curve, development seeds (identical decks):", "",
           "| Checkpoint | Rival freezeouts (points) | PHH freezeouts (points) |", "|---|---|---|"]
    for c in common:
        d = fz_diff(load(fresh / "eval" / f"dev_ck{c}.json"), load(warm / "eval" / f"dev_ck{c}.json"))
        md.append(f"| ck{c} | {d.get('rival', '-')} | {d.get('phh', '-')} |")
    md.append("")

    def confirmed(tag_w, tag_f, note=""):
        a, b = load(fresh / "eval" / f"conf_{tag_f}.json"), load(warm / "eval" / f"conf_{tag_w}.json")
        if not (a and b):
            return False
        d = fz_diff(a, b)
        both = f"both at {tag_f}" if tag_w == tag_f else f"{tag_f} ({lf_name.lower()}) and {tag_w} ({lw_name.lower()})"
        md.append(f"Confirmation seeds, {both}{note}: rival freezeouts {d.get('rival', '-')} points, PHH freezeouts "
                  f"{d.get('phh', '-')} points, rival cash "
                  f"{cash_diff(load(fresh / 'eval' / f'cash_{tag_f}.json'), load(warm / 'eval' / f'cash_{tag_w}.json'))} bb/100.")
        md.append("")
        return True

    if pw == pf:
        confirmed(pw, pf, " (budget-limited)" if (lw or lf) else "")
        return
    shown = confirmed(pw, pf, ", each arm's primary checkpoint")
    for c in reversed(common):
        if confirmed(f"ck{c}", f"ck{c}", ", the same iteration in both arms"):
            shown = True
            break
    if not shown:
        md += [f"The arms' primary checkpoints differ ({pw} {lw_name.lower()}, {pf} {lf_name.lower()}) and no common "
               f"checkpoint has confirmation results; ck{common[-1]} has development-seed results only.", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--other", default=None, help="a second arm's run directory, compared with RUN as the baseline")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    exp = (load(run / "manifest.json") or {}).get("experiment", "heads-up warm vs fresh start")
    md = [f"# {exp[0].upper() + exp[1:]}", "",
          "Screening run, one training seed per arm. Evaluations use the "
          "deployment settings (river solver off, all-in veto at 0.02, 4-bet prior, 8,000 equity deals). v3 plays "
          "with the shipped range model, v6 and the arms with the v6 heads-up range model. Primary objective: "
          "rival freezeout wins; cash is a separate robustness measure.", ""]
    if args.other:
        other = Path(args.other)
        names = (arm_label(run, "warm"), arm_label(other, "fresh"))
        for r, label in zip((run, other), names):
            arm_section(r, md, label)
        compare_section(run, other, md, *names)
        for r, label in zip((run, other), names):
            md += [f"# {label} arm training", ""]
            training_section(r, md)
    else:
        label = f"{arm_label(run, 'arm')} arm"
        arm_section(run, md, label)
        training_section(run, md)
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
