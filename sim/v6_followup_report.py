# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Checkpoint selection and the report for the v6 follow-up evaluation (training/v6_followup.sh).

    python sim/v6_followup_report.py select EVAL_DIR CK1 CK2 ...   # prints the chosen tag
    python sim/v6_followup_report.py report EVAL_DIR --out report.md

File names in EVAL_DIR, all paired on identical seeds within a group:

- hu_<tag>.json (match_risk.py) and cash_<tag>.json (evaluate.py, rival duplicate cash) for
  the heads-up configurations H0 (v3, shipped range model), H1 (v3, v6 heads-up range
  model), H2 (distilled student), H3 (v6 heads-up final) and V1 (v1 with the river solver);
- sel_<tag>.json: rival freezeouts on the selection seeds for H0 and each checkpoint;
- conf_<tag>.json, confcash_<tag>.json: the confirmation seeds, for H0 and the chosen one;
- z6<L>_<cand|v3>.json (chipzen6.py) for the 6-max lineups.

Selection uses only the luck-adjusted rival freezeout win rate on the selection seeds,
fixed before any result was seen. Confirmation numbers come from separate seeds.
"""

import argparse
import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.v4_report import cash, chipzen6, heads_up, load  # noqa: E402

HU_LABELS = {
    "H1": "v3 policy, v6 heads-up range model",
    "H2": "distilled student (before PPO), v6 range model",
    "H3": "v6 heads-up final, v6 range model",
    "V1": "v1 policy, river solver on, all-in veto off (approximates Yezi1)",
}
LINEUPS = {"A": "Chipzen-like A (4 znit, zstation)", "B": "Chipzen-like B (zstation, 2 zreg, 2 znit)",
           "C": "held-out regulars (3 rival, 2 zreg)", "D": "aggressive (2 lag, maniac, tag, rival)"}


def pts(m, h):
    return f"{100 * m:+.1f} ± {100 * h:.1f}"


def select(e, tags):
    base = load(e / "sel_H0.json")
    best, rows = None, []
    for tag in tags:
        a = load(e / f"sel_{tag}.json")
        if not (a and base):
            continue
        per_opp, _, _ = heads_up(a, base)
        m, h, n = per_opp["rival"]
        rows.append((tag, m, h, n))
        if best is None or m > best[1]:
            best = (tag, m)
    return best[0] if best else None, rows


def hu_section(e, md):
    base, base_cash = load(e / "hu_H0.json"), load(e / "cash_H0.json")
    if not base:
        return
    md += ["## Heads-up: where the v6 heads-up candidate differs from v3", "",
           "Each configuration minus H0 (v3 with the shipped range model), identical decks, luck-adjusted. "
           "Freezeouts in match-win points; rival cash in bb/100.", "",
           "| Configuration | Rival freezeouts | PHH freezeouts | Rival cash |", "|---|---|---|---|"]
    for tag, label in HU_LABELS.items():
        a, c = load(e / f"hu_{tag}.json"), load(e / f"cash_{tag}.json")
        if not a:
            md.append(f"| {tag}: {label} | missing | missing | missing |")
            continue
        per_opp, _, _ = heads_up(a, base)
        fz = {k: pts(m, h) for k, (m, h, n) in per_opp.items()}
        cs = "missing"
        if c and base_cash:
            r = cash(c, base_cash).get("rival")
            if r:
                cs = f"{r[2]:+.1f} ± {r[3]:.1f}"
        md.append(f"| {tag}: {label} | {fz.get('rival', '-')} | {fz.get('phh', '-')} | {cs} |")
    md += ["", "Steps: H1 - H0 is the range-model swap, H2 - H1 the move to the new architecture, "
           "H3 - H2 the PPO run. Differences between rows share H0's noise, so read the steps as "
           "indicative; each row's interval is against H0.", ""]
    v1 = load(e / "hu_V1.json")
    if v1:
        st = {}
        for _, pair in v1["results"]:
            for g in pair:
                for k, v in (g.get("bot_stats") or {}).items():
                    st[k] = st.get(k, 0) + v
        md += [f"V1 river solver in freezeouts: {st.get('solver_eligible', 0)} eligible decisions, "
               f"{st.get('solver_used', 0)} solved, {st.get('solver_skipped_unbalanced', 0)} left to the policy "
               f"because the opponent looked unbalanced, {st.get('solver_changed', 0)} changed the action.", ""]
    _, _, sizing = heads_up(load(e / "hu_H3.json") or base, base)
    md += [f"All-ins per 100 hands: H3 {sizing['cand']['allins_per_100']:.1f}, H0 {sizing['base']['allins_per_100']:.1f}.", ""]


def checkpoint_section(e, md, tags):
    chosen, rows = select(e, tags)
    if not rows:
        return
    md += ["## v6 heads-up checkpoints (selection seeds)", "",
           "Rival freezeouts, luck-adjusted match-win points against H0. The rule, fixed in advance, keeps "
           "the highest; it is then confirmed on separate seeds below.", "",
           "| Checkpoint | Rival freezeouts | Pairs |", "|---|---|---|"]
    md += [f"| {t} | {pts(m, h)} | {n} |" for t, m, h, n in rows]
    md += ["", f"Chosen: **{chosen}**.", ""]
    a, b = load(e / f"conf_{chosen}.json"), load(e / "conf_H0.json")
    if a and b:
        per_opp, pooled, _ = heads_up(a, b)
        md += ["### Confirmation on fresh seeds", "", "| Opponent | Difference | Pairs |", "|---|---|---|"]
        md += [f"| {k} freezeouts | {pts(m, h)} points | {n} |" for k, (m, h, n) in per_opp.items()]
        ca, cb = load(e / f"confcash_{chosen}.json"), load(e / "confcash_H0.json")
        if ca and cb:
            r = cash(ca, cb).get("rival")
            if r:
                md.append(f"| rival cash | {r[2]:+.1f} ± {r[3]:.1f} bb/100 | {r[4]} |")
        md.append("")


def sixmax_section(e, md):
    rows, styles = [], []
    for lineup, label in LINEUPS.items():
        a, b = load(e / f"z6{lineup}_cand.json"), load(e / f"z6{lineup}_v3.json")
        if not (a and b):
            continue
        ca, cb, (m, h), n = chipzen6(a, b)
        rows.append(f"| {label} | {100 * ca:.1f}% | {100 * cb:.1f}% | {pts(m, h)} points | {n} |")
        for tag, d in (("v6 + v3 heads-up", a), ("v3", b)):
            s = d["summary"]["hero"]
            styles.append(f"| {lineup} | {tag} | {s['vpip']:.1f}% | {s['pfr']:.1f}% | {s['allins_per_100']:.2f} | "
                          f"{s['fold_allin']:.1f}% |")
    if rows:
        md += ["## 6-max: v6 candidate (v3 for hands dealt heads-up) against the full v3 bot", "",
               "First place in 6-max freezeouts on identical seeds.", "",
               "| Lineup | v6 + v3 heads-up | v3 | Difference | Matches |", "|---|---|---|---|---|"] + rows + [""]
        md += ["| Lineup | Bot | VPIP | PFR | All-ins per 100 hands | Folds to all-ins |", "|---|---|---|---|---|---|"]
        md += styles + [""]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("eval_dir")
    s.add_argument("tags", nargs="+")
    r = sub.add_parser("report")
    r.add_argument("eval_dir")
    r.add_argument("--checkpoints", nargs="*", default=[])
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    e = Path(args.eval_dir)
    if args.cmd == "select":
        chosen, rows = select(e, args.tags)
        for t, m, h, n in rows:
            print(f"{t}: {pts(m, h)} points ({n} pairs)", file=sys.stderr)
        print(chosen or "")
        return
    md = ["# v6 follow-up evaluation", "",
          "Evaluation only, fresh seeds. Heads-up configurations play the deployment settings (river solver off, "
          "all-in veto at 0.02, 4-bet prior, 8,000 equity deals) unless noted. Intervals are 95%, per metric.", ""]
    hu_section(e, md)
    checkpoint_section(e, md, args.checkpoints)
    sixmax_section(e, md)
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
