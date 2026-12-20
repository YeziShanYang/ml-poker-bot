# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Evaluate a candidate against a baseline on several named fields, paired, and write reports.

For each field in `sim/fields.json` it runs `sim/harness.py run` twice on the same seed (baseline
hero, candidate hero), compares them table by table, and writes
`reports/<name>/summary.json`, `reports/<name>/summary.md`, and a row at the top of
`reports/LEADERBOARD.md`. In a field, `CHAMP` stands for the baseline and `CAND` for the
candidate, so mirror fields hold copies of either.

Usage:
  python sim/evaluate.py CANDIDATE_DIR [--baseline DIR] [--name NAME] \
      [--fields mixed,aggressive,...] [--tables N] [--seed S] [--workers W] [--payouts fixed|random]
"""

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "sim"


def resolve(entry: str, baseline: Path, candidate: Path) -> str:
    if entry == "CHAMP":
        return str(baseline)
    if entry == "CAND":
        return str(candidate)
    path = ROOT / entry
    if not (path / "agent.py").is_file():
        raise SystemExit(f"Field bot {entry} has no agent.py")
    return str(path)


def run(hero: Path, field: list[str], args, out: Path, seed: str) -> dict:
    command = [
        sys.executable, str(SIM / "harness.py"), "run", "--hero", str(hero), "--field", *field,
        "--tables", str(args.tables), "--seed", seed, "--workers", str(args.workers),
        "--payouts", args.payouts, "--paid", str(args.paid), "--out", str(out),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluate")
    parser.add_argument("candidate")
    parser.add_argument("--baseline", default=str(ROOT / "versions" / "c002_final_baseline"))
    parser.add_argument("--name")
    parser.add_argument("--fields", default="mixed,aggressive,passive,prize,mirror")
    parser.add_argument("--tables", type=int, default=1000)
    parser.add_argument("--seed", default="eval")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--payouts", choices=("fixed", "random"), default="fixed")
    parser.add_argument("--paid", type=int, default=3)
    parser.add_argument("--no-leaderboard", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(SIM))
    from harness import paired, summarize  # noqa: PLC0415

    candidate = Path(args.candidate).resolve()
    baseline = Path(args.baseline).resolve()
    name = args.name or candidate.name
    presets = json.loads((SIM / "fields.json").read_text())
    raw = ROOT / "reports" / "raw" / name
    raw.mkdir(parents=True, exist_ok=True)
    results = []
    for key in args.fields.split(","):
        field = [resolve(e, baseline, candidate) for e in presets[key]["bots"]]
        seed = f"{args.seed}-{key}"
        tag = f"{key}-{args.payouts}-{args.tables}"
        # The baseline's run depends only on its code, the field's code, and the setup: cache it.
        sys.path.insert(0, str(SIM))
        from harness import file_digest  # noqa: PLC0415

        digest = "-".join(file_digest(p) for p in [str(baseline), *field])
        cache = ROOT / "reports" / "raw" / "_baseline_cache" / f"{tag}-{seed}-{hashlib.sha1(digest.encode()).hexdigest()[:12]}.json"
        if cache.exists():
            base = json.loads(cache.read_text())
        else:
            cache.parent.mkdir(parents=True, exist_ok=True)
            base = run(baseline, field, args, cache, seed)
        cand = run(candidate, field, args, raw / f"{tag}-candidate.json", seed)
        comparison = paired(base, cand)
        hero = summarize(cand["records"], cand["meta"]["hero_label"])
        results.append(
            {
                "field": key,
                "opponents": presets[key]["bots"],
                "seed": seed,
                "comparison": comparison,
                "candidate_places": hero["places"],
                "baseline_places": summarize(base["records"], base["meta"]["hero_label"])["places"],
                "candidate_failed_decisions": hero["failed_decisions"],
                "candidate_errors": cand["errors"].get(str(candidate), [])[:5],
                "latency_under_load": cand["latency_under_load"].get(candidate.name),
            }
        )
        print(f"{key}: {comparison['mean_diff']:+.2f} ± {comparison['se_diff']:.2f}", flush=True)
    diffs = [r["comparison"]["mean_diff"] for r in results]
    ses = [r["comparison"]["se_diff"] for r in results]
    failures = sum(r["candidate_failed_decisions"] for r in results)
    worst = min(d - 2 * s for d, s in zip(diffs, ses))
    best = max(d + 2 * s for d, s in zip(diffs, ses))
    if failures:
        verdict = "worse (failed decisions)"
    elif worst > 0:
        verdict = "better"
    elif best < 0:
        verdict = "worse"
    elif all(d > 0 for d in diffs) and sum(d / s for d, s in zip(diffs, ses) if s) / len(diffs) > 2:
        verdict = "likely better"
    else:
        verdict = "unclear"
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    summary = {
        "candidate": name,
        "candidate_path": str(candidate.relative_to(ROOT)) if candidate.is_relative_to(ROOT) else str(candidate),
        "baseline_path": str(baseline.relative_to(ROOT)) if baseline.is_relative_to(ROOT) else str(baseline),
        "when": stamp,
        "tables_per_field": args.tables,
        "payouts": args.payouts,
        "verdict": verdict,
        "failed_decisions": failures,
        "fields": results,
    }
    out = ROOT / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = [
        f"# {name} vs {summary['baseline_path']}",
        "",
        f"**Verdict: {verdict}.** {stamp}. Paired: same seeds and seats for both bots;"
        f" {args.tables} tables per field; payouts {args.payouts}; kit engine, 250-hand cap.",
        "",
        "| Field | Opponents | Baseline pts | Candidate pts | Diff (95% CI) | Cand. 1st / last | Failed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        c = r["comparison"]
        places = r["candidate_places"]
        last = max(int(p) for p in places) if places else 0
        lines.append(
            f"| {r['field']} | {', '.join(Path(o).name for o in r['opponents'])} | {c['baseline_mean']}"
            f" | {c['candidate_mean']} | {c['mean_diff']:+.2f} ({c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f})"
            f" | {places.get('1', places.get(1, 0))} / {places.get(str(last), places.get(last, 0))}"
            f" | {r['candidate_failed_decisions']} |"
        )
    lines += [
        "",
        "Points are per table (100 per table; fair share 12.5). Latency here is under parallel load and"
        " not a safety measurement; see the isolated latency section if present.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    if not args.no_leaderboard:
        board = ROOT / "reports" / "LEADERBOARD.md"
        header = (
            "# Leaderboard (newest first)\n\n"
            "| Candidate | When (PT) | Fields | Tables | Diff vs baseline (points/table ± SE) | Failed"
            " | Max latency (isolated) | Verdict |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        )
        rows = board.read_text().split("\n")[4:] if board.exists() else []
        row = (
            f"| {name} | {stamp} | {', '.join(r['field'] for r in results)} | {args.tables} | "
            + ", ".join(f"{r['field']} {r['comparison']['mean_diff']:+.2f}±{r['comparison']['se_diff']:.2f}" for r in results)
            + f" vs {Path(summary['baseline_path']).name or 'root'} | {failures} | see sim/latency.py | {verdict} |"
        )
        board.write_text(header + "\n".join([row] + [x for x in rows if x.strip()]) + "\n")
    print(json.dumps({"verdict": verdict, "report": str(out / "summary.md")}))


if __name__ == "__main__":
    main()
