# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Report for the heads-up training-opponent audit (training/opponent_audit.sh).

    python sim/opponent_audit_report.py AUDIT_DIR [--out AUDIT_DIR/report.md]

AUDIT_DIR holds one `sim/match_risk.py --opponent-stats` file per opponent (<label>.json),
all on the same seeds. The report has one table sorted by the bot's luck-adjusted match-win
rate, with the opponent's style and its share of learner hands in two heads-up runs, then
how the bot's lost matches ended and the all-ins it chose. AUDIT_DIR/notes.md, when present,
is appended.

Shares of training hands come from the runs' logs. A rule bot's share is its hands over all
learner hands, self-play included. Each iteration draws 4 pool opponents and pool sessions pick
among them evenly, so a pool policy gets a quarter of that iteration's pool hands when drawn.
The hu_fresh-mix run logs which anchors it drew. In the v6 run the older policies were initial
pool entries that snapshots evicted, so their share is the expectation: each iteration's pool
hands over the pool's size, while the entry was in the pool.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
REPO = HOLDEM
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sim.match_risk import DEPTH_BUCKETS, STARTING_STACK, depth_totals, equity_bin, style_rates  # noqa: E402

RUNS = HOLDEM / "training" / "runs"
SHARE_RUNS = {"v6 HU": RUNS / "v6_hu_s616" / "policy", "hu_fresh mix": RUNS / "hu_basebb_s727" / "policy"}
REFERENCES = [  # (label, luck-adjusted win %, raw win %, note): earlier runs, not played here
    ("rival (held out)", 57.9, 59.0, "seed 19850, reference only"),
    ("PHH bot (held out)", None, 80.0, "seed 19850, reference only"),
]


def interval(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def load_audit(directory):
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        data = json.loads(path.read_text())
        specs = data.get("opponent_specs") or [{}]
        pairs = [pair for _, pair in data["results"]]
        rows.append({"label": path.stem, "spec": specs[0].get("spec", specs[0].get("name", path.stem)),
                     "pairs": pairs, "seed": data.get("seed")})
    return rows


def win_rates(pairs):
    raw = [(a["won"] + b["won"]) / 2 for a, b in pairs]
    adj = [sum(g["won"] - g["luck"] / (2 * STARTING_STACK) for g in p) / 2 for p in pairs]
    return interval(raw), interval(adj)


def share_key(spec):
    """The name a run's log or config gives this opponent."""
    kind, _, arg = spec.partition(":")
    if kind in ("policy", "tilted"):
        p = Path(arg)
        return str((p if p.is_absolute() else REPO / p).resolve())
    return {"pop": f"pop_{arg}", "agent": arg, "train": arg}.get(kind, spec)


def run_shares(policy_dir):
    """{opponent key: share of learner hands} for one run, or {} when its log is missing."""
    log, cfg_path = policy_dir / "log.jsonl", policy_dir / "config.json"
    if not log.exists() or not cfg_path.exists():
        return {}
    cfg = json.loads(cfg_path.read_text())
    resolve = lambda f: str((REPO / f).resolve())  # noqa: E731
    anchors = [resolve(f) for f in (cfg.get("pool_anchors") or "").split(",") if f]
    init = [resolve(f) for f in (cfg.get("pool_init") or "").split(",") if f]
    hands, total = defaultdict(float), 0.0
    for line in open(log):
        r = json.loads(line)
        i = int(r["iter"])
        it_hands = {k.split("/")[0]: v["hands"] for k, v in r["results"].items() if not k.startswith("seats:")}
        total += sum(it_hands.values())
        for k, v in it_hands.items():
            if k not in ("pool", "self"):
                hands[k] += v
        pool = it_hands.get("pool", 0)
        hands["self"] += it_hands.get("self", 0)
        hands["pool (all)"] += pool
        if anchors:
            for name in r.get("anchor_picks", []):
                hands[resolve(name)] += pool / 4
        elif init:  # snapshots join after every `snapshot` iterations and evict the oldest entries
            snaps = i // int(cfg.get("snapshot", 5))
            size = min(len(init) + snaps, int(cfg.get("pool_size", 40)))
            evicted = max(0, len(init) + snaps - int(cfg.get("pool_size", 40)))
            for k, name in enumerate(init):
                if k >= evicted:
                    hands[name] += pool / size
    return {k: v / total for k, v in hands.items()} if total else {}


def pct(x, d=0):
    return "-" if x is None else f"{100 * x:.{d}f}"


def num(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def share_cell(shares, key):
    if not shares:
        return "-"
    v = shares.get(key)
    return "0" if not v else (f"{100 * v:.1f}" if v >= 0.001 else "<0.1")


def report(directory):
    rows = load_audit(directory)
    shares = {name: run_shares(path) for name, path in SHARE_RUNS.items()}
    for row in rows:
        (row["raw"], row["raw_h"]), (row["adj"], row["adj_h"]) = win_rates(row["pairs"])
        games = [g for p in row["pairs"] for g in p]
        row["games"] = games
        row["style"] = style_rates([g["opp_style"] for g in games if g.get("opp_style")])
        row["hands"] = float(np.mean([g["hands"] for g in games]))
        row["errors"] = sum(g.get("opp_errors", 0) for g in games)
    rows.sort(key=lambda r: -r["adj"])
    seeds = sorted({r["seed"] for r in rows})
    md = ["# Heads-up training-opponent audit", "",
          f"v3 with its deployment settings (no solver, all-in veto at 0.02 with the shipped tournament "
          f"models, 4-bet prior, 8,000 equity deals) against each heads-up training opponent, built as "
          f"the PPO rollouts build it (`sim/training_opponents.py`). Duplicate freezeout pairs from "
          f"1,000 chips at 5/10, seed {', '.join(map(str, seeds))} (seeds base + 7919 i). Win rates are "
          f"v3's, with 95% intervals over pairs; luck-adjusted removes all-in runout luck.", "",
          "Opponent columns, over the audit matches: VPIP and PFR in % of hands; postflop aggression is "
          "the % of its postflop actions that bet or raise; shoves per 100 hands; bet/pot is the mean "
          "postflop bet or raise (chips added over the pot before it) leaving out all-ins, and AI% the "
          "share of its postflop bets that were all in. Big bets add at least the pot after the flop "
          "(all-ins included): per 100 hands, their mean equity against v3's actual cards on that "
          "street, and their mean made-hand percentile on the board. Shares are % of learner hands in "
          "the v6 heads-up run and in the hu_fresh-mix run (hu_basebb_s727); 0 means that run never "
          "played it. Training plays pool policies with a tilt (`--tilt`, a quarter of them extreme); "
          "the policy rows here are untilted, and v3_pool_tilted shows the effect of the tilt on one.", "",
          "| Opponent | v3 win % (luck-adj.) | raw | Hands/match | VPIP | PFR | Post agg. | Shoves/100 "
          "| Bet/pot | AI% | Big bets/100 | Big-bet equity | Big-bet pct | Share v6 HU | Share hu_fresh |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, key = r["style"], share_key(r["spec"])
        md.append(f"| {r['label']} | {100 * r['adj']:.1f} ± {100 * r['adj_h']:.1f} | {100 * r['raw']:.1f} "
                  f"| {r['hands']:.0f} | {pct(s['vpip'])} | {pct(s['pfr'])} | {pct(s['post_aggr'])} "
                  f"| {num(s['shoves_100'])} | {num(s['bet_pot'], 2)} | {pct(s['post_allin_share'])} "
                  f"| {num(s['big_bets_100'])} | {num(s['big_eq'], 2)} | {num(s['big_pct'], 2)} "
                  f"| {share_cell(shares['v6 HU'], key)} | {share_cell(shares['hu_fresh mix'], key)} |")
    for label, adj, raw, note in REFERENCES:
        md.append(f"| {label} | {'-' if adj is None else f'{adj:.1f}'} | {raw:.1f} | | | | | | | | | | "
                  f"| {note} | |")
    md += ["", "Other shares of learner hands: "
           + "; ".join(f"{name}: self-play {share_cell(sh, 'self')}%, all pool seats "
                       f"{share_cell(sh, 'pool (all)')}%" for name, sh in shares.items() if sh), ""]
    md += ["## How v3's lost matches ended, and the all-ins it chose", "",
           "Lost matches by the hand that busted v3 (equity when the chips went in before the river: "
           "behind < 40%, flip 40-60%, ahead > 60%; 'forced' when v3 neither moved in nor called). "
           "Chosen all-ins are stack-risking moves or calls per 100 matches. Shoves and all-in calls "
           "are v3's, per 100 hands at each effective depth in big blinds.", "",
           "| Opponent | Lost | Behind | Flip | Ahead | Forced | No all-in | Chosen all-ins /100 matches "
           "(behind, flip, ahead) | v3 shoves /100 hands <10, 10-20, 20-40, >40 | v3 all-in calls /100 hands "
           "| Opp. errors |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        games = r["games"]
        lost = [g["bust"] for g in games if g["bust"]]
        kinds = defaultdict(int)
        for b in lost:
            if b["kind"].startswith("no"):
                kinds["none"] += 1
            elif b["role"] in ("moved in", "called"):
                kinds[b["kind"]] += 1
            else:
                kinds["forced"] += 1
        chosen = [e for g in games for e in g["events"] if e["at_risk"] and e["role"] in ("moved in", "called")]
        bins = defaultdict(int)
        for e in chosen:
            bins[equity_bin(e["eq"])] += 1
        per = 100 / len(games)
        totals, _ = depth_totals(games)
        shove = ", ".join(num(100 * totals[lb]["shoves"] / max(1, totals[lb]["hands"]))
                          for _, lb in DEPTH_BUCKETS)
        call = ", ".join(num(100 * totals[lb]["allin_calls"] / max(1, totals[lb]["hands"]))
                         for _, lb in DEPTH_BUCKETS)
        md.append(f"| {r['label']} | {len(lost)} of {len(games)} | {kinds['behind']} | {kinds['flip']} "
                  f"| {kinds['ahead']} | {kinds['forced']} | {kinds['none']} | {len(chosen) * per:.0f} "
                  f"({bins['behind'] * per:.0f}, {bins['flip'] * per:.0f}, {bins['ahead'] * per:.0f}) "
                  f"| {shove} | {call} | {r['errors']} |")
    md += ["", "Opponent specs: " + "; ".join(f"{r['label']} = `{r['spec']}`" for r in rows), ""]
    notes = Path(directory) / "notes.md"
    if notes.exists():
        md += ["", notes.read_text().strip(), ""]
    return "\n".join(md) + "\n", rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--out", default=None, help="default: DIRECTORY/report.md")
    args = ap.parse_args()
    text, rows = report(args.directory)
    Path(args.out or Path(args.directory) / "report.md").write_text(text)
    for r in rows:
        print(f"{r['label']:<22}{100 * r['adj']:6.1f} ± {100 * r['adj_h']:4.1f}  raw {100 * r['raw']:5.1f}  "
              f"{r['hands']:5.0f} hands/match")


if __name__ == "__main__":
    main()
