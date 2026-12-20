# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""League results: per-round table, candidate selection, confirmation gate and report.

`training/league.sh` saves, for its starting policy and for every round's policy, a
heads-up evaluation against the rival and five weak field bots (`eval_*.json`) and a
six-seat evaluation against the weak lineup (`t6_*.json`), all on the same decks.
This script compares each round with the start on identical decks (luck-adjusted
bb/100 where available) and picks the candidate round with the highest

    score = rival + mean over the five weak bots + 0.25 x six-seat

It then reads the confirmation runs (`confirm/`, written by `training/pipeline_lib.sh`:
fresh seeds, every policy on identical decks) and applies a gate fixed in advance to
the candidate minus the shipped policy: PASS if no confirmation result's 95% interval
lies entirely below zero and at least one lies entirely above zero.

`refine-report` does the same for `training/refine.sh`, which has no rounds: it shows
the refined policy and the policy it started from, each against the shipped policy,
and the refined policy minus its start.

    python sim/league_report.py select OUT          # prints the candidate round
    python sim/league_report.py report OUT          # league: writes OUT/report.md
    python sim/league_report.py refine-report OUT   # refine: writes OUT/report.md
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

WEAK = ("sdk_tag", "tag", "lag", "maniac", "station")
TABLE_WEIGHT = 0.25
BB = 10


def interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def _load(path):
    return json.loads(Path(path).read_text())


def _diff(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    return a[:n] - b[:n]


def heads_up_diffs(a, b, opponent):
    """Per-pair luck-adjusted difference in bb/100 for one opponent of two evaluate.py results."""
    ra, rb = a["results"][opponent], b["results"][opponent]
    return _diff(ra["per_pair_adjusted"], rb["per_pair_adjusted"]) / BB * 100


def table_diffs(a, b):
    return _diff(a["per_deck_chips"], b["per_deck_chips"]) / BB * 100


def exploiter_result(path):
    """(exploiter's win, half-width) in bb/100 from a leaks.py report, or None."""
    p = Path(path)
    text = p.read_text() if p.exists() else ""
    m = re.search(r"([+-]?[\d.]+) ± ([\d.]+) bb/100", text.splitlines()[0]) if text else None
    return (-float(m.group(1)), float(m.group(2))) if m else None


def rounds(out):
    out = Path(out)
    start, t_start = _load(out / "eval_start.json"), _load(out / "t6_start.json")
    weak = [w for w in WEAK if w in start["results"]]
    rows = []
    r = 1
    while (out / f"eval_r{r}.json").exists() and (out / f"t6_r{r}.json").exists():
        e, t = _load(out / f"eval_r{r}.json"), _load(out / f"t6_r{r}.json")
        rival = interval(heads_up_diffs(e, start, "rival"))
        field = interval(np.mean([heads_up_diffs(e, start, w) for w in weak], axis=0))
        table = interval(table_diffs(t, t_start))
        rows.append({"round": r, "rival": rival, "weak": field, "table": table,
                     "score": rival[0] + field[0] + TABLE_WEIGHT * table[0],
                     "exploiter_policy": exploiter_result(out / f"r{r}" / "leaks_exploiter_policy.txt"),
                     "exploiter_full": exploiter_result(out / f"r{r}" / "leaks_exploiter.txt")})
        r += 1
    return rows


def select(rows):
    if not rows:
        raise SystemExit("no evaluated rounds")
    return max(rows, key=lambda row: row["score"])["round"]


TESTS = (("rival", "Rival, heads-up cash", "bb/100"),
         ("t6s", "Six seats, strong lineup", "bb/100"),
         ("t6w", "Six seats, weak lineup", "bb/100"),
         ("fz", "Freezeouts against the rival", "points of win rate"),
         ("h2h", "Head to head against shipped", "bb/100"))


def _paired(test, a, b):
    if test == "rival":
        return heads_up_diffs(a, b, "rival")
    if test == "fz":
        return _diff(a["adjusted"], b["adjusted"]) * 100
    return table_diffs(a, b)


def confirmation(out, tag="cand", base="base"):
    """Confirmation results of TAG minus BASE as (name, unit, (mean, half) or None, n).

    The head-to-head game is TAG against the shipped policy directly (h2h_TAG.json);
    with base other than 'base' it is the difference of the two head-to-head results,
    which share their decks."""
    c = Path(out) / "confirm"
    rows = []
    for test, name, unit in TESTS:
        if test == "h2h":
            fa, fb = c / f"h2h_{tag}.json", c / f"h2h_{base}.json"
            if not fa.exists() or (base != "base" and not fb.exists()):
                rows.append((name, unit, None, 0))
                continue
            da = np.asarray(next(iter(_load(fa)["results"].values()))["per_pair_adjusted"], dtype=float)
            d = da if base == "base" else _diff(
                da, next(iter(_load(fb)["results"].values()))["per_pair_adjusted"])
            d = d / BB * 100
        else:
            fa, fb = c / f"{test}_{tag}.json", c / f"{test}_{base}.json"
            if not (fa.exists() and fb.exists()):
                rows.append((name, unit, None, 0))
                continue
            d = _paired(test, _load(fa), _load(fb))
        rows.append((name, unit, interval(d), len(d)))
    return rows


def gate(metrics):
    """PASS, FAIL or INCOMPLETE under the rule fixed before the confirmation runs."""
    values = [m[2] for m in metrics]
    if any(v is None for v in values):
        return "INCOMPLETE"
    below = any(mean + half < 0 for mean, half in values)
    above = any(mean - half > 0 for mean, half in values)
    return "PASS" if above and not below else "FAIL"


def _fmt(v, digits=0):
    if v is None:
        return "n/a"
    mean, half = v
    star = " *" if abs(mean) > half else ""
    return f"{mean:+.{digits}f} ± {half:.{digits}f}{star}"


def report(out):
    out = Path(out)
    rows = rounds(out)
    cand_file = out / "candidate" / "round.txt"
    cand = int(cand_file.read_text()) if cand_file.exists() else select(rows)
    metrics = confirmation(out)
    verdict = gate(metrics)
    lines = [
        "# League report", "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{out}`.", "",
        "## Rounds", "",
        "Each round's policy minus the starting policy on the same decks, luck-adjusted bb/100 with 95% "
        "intervals (* excludes zero). The exploiter columns give the fresh exploiter's win against the "
        "policy that started the round: against the policy alone, as it was trained, and against the "
        "full bot with the river solver.", "",
        "| Round | Rival | Weak field (5) | Six seats, weak | Score | Exploiter vs policy | Exploiter vs full bot |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        mark = " (candidate)" if row["round"] == cand else ""
        lines.append(f"| {row['round']}{mark} | {_fmt(row['rival'])} | {_fmt(row['weak'])} | {_fmt(row['table'])} "
                     f"| {row['score']:+.0f} | {_fmt(row['exploiter_policy'])} | {_fmt(row['exploiter_full'])} |")
    lines += ["", f"Score = rival + weak field + {TABLE_WEIGHT} x six seats. Candidate: round {cand}.", "",
              "## Confirmation", "",
              "Fresh seeds; the candidate and the shipped policy play identical decks.", "",
              "| Test | Candidate minus shipped | Unit | Pairs or decks |", "| --- | --- | --- | --- |"]
    for name, unit, v, n in metrics:
        lines.append(f"| {name} | {_fmt(v, 1)} | {unit} | {n} |")
    lines += ["", f"**Verdict: {verdict}.** Rule, fixed in advance: pass if no confirmation result's 95% "
              "interval lies entirely below zero and at least one lies entirely above zero.", ""]
    (out / "report.md").write_text("\n".join(lines))
    return verdict


def refine_report(out):
    out = Path(out)
    final, start, gain = (confirmation(out, "cand", "base"), confirmation(out, "start", "base"),
                          confirmation(out, "cand", "start"))
    verdict = gate(final)
    lines = [
        "# Refine report", "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{out}`.", "",
        "Fresh seeds; the refined policy, the policy it started from and the shipped policy play "
        "identical decks. Luck-adjusted where available, 95% intervals (* excludes zero).", "",
        "| Test | Refined minus shipped | Start minus shipped | Refined minus start | Unit | Pairs or decks |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f, s0, g in zip(final, start, gain):
        lines.append(f"| {f[0]} | {_fmt(f[2], 1)} | {_fmt(s0[2], 1)} | {_fmt(g[2], 1)} | {f[1]} | {f[3]} |")
    lines += ["", f"**Verdict for the refined policy: {verdict}.** Rule, fixed in advance: pass if no "
              "result for the refined policy minus shipped has a 95% interval entirely below zero and at "
              "least one has an interval entirely above zero.", ""]
    (out / "report.md").write_text("\n".join(lines))
    return verdict


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("select", "report", "refine-report"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "select":
        print(select(rounds(sys.argv[2])))
    elif sys.argv[1] == "report":
        print(report(sys.argv[2]))
    else:
        print(refine_report(sys.argv[2]))


if __name__ == "__main__":
    main()
