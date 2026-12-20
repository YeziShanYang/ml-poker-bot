# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit a clone profile for one platform bot from its replays.

    python tools/clone_profile.py TheLibrarian
    python tools/clone_profile.py ShadowBoxer --replays data/replays

Writes ``field/clones/<name>.json``, which ``field/clone.py`` plays. Every
fight decision the bot made while free becomes one count, keyed by the
situation it saw (``field/clone.py`` documents the key). The situation comes
from replaying the recorded round through the arena engine and building the
seat's view with ``sim/view.py``, so the profile and the clone read the same
view. Rounds the engine cannot start (both seats dash on tick 0) are
skipped. The tool prints how
often the profile's most likely action matches the bot's actual choice on
held-out matches, next to always guessing the bot's most common action.

Run from ``variants/bigbadbots/``.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "field"))
sys.path.insert(0, str(ROOT))

from chipzen.bigbadbots import parse_bigbadbots_turn_request  # noqa: E402
from clone import MIN_COUNT, opp_class, situation  # noqa: E402
from sim import view  # noqa: E402
from sim.engine import Build, Engine  # noqa: E402
from sim.fidelity import start_positions  # noqa: E402
from sim.rules import BODIES, PARTS, RULE_SET  # noqa: E402

def decisions(replay: dict, seat: int):
    """(key list, input) for each tick the seat was free to act."""
    builds = [
        Build(
            body=replay["bodies"][s],
            special=BODIES[replay["bodies"][s]][3],
            attrs=replay["attributes"][s],
            effects=replay["effects"][s],
        )
        for s in (0, 1)
    ]
    for rnd in replay["rounds"]:
        positions = start_positions(replay, rnd)
        if positions is None:
            continue
        inputs = rnd["frames"]["input"]
        engine = Engine(RULE_SET, builds)
        engine.start_round(positions)
        windup = 0
        for t in range(len(inputs[0])):
            state = parse_bigbadbots_turn_request(view.fight_request(engine, seat, t + 1, 1000))
            windup = windup + 1 if opp_class(state.opp.action, state.opp.phase) == "windup" else 0
            if state.me.phase is None:
                yield situation(state, windup), inputs[seat][t]
            engine.step([inputs[0][t], inputs[1][t]])
            if engine.round_over():
                break


def gearup(replays: list[tuple[dict, int]]) -> dict:
    picked, offered = Counter(), Counter()
    shares = defaultdict(list)
    fitted, owned_fittable = Counter(), Counter()
    for replay, s in replays:
        for b in replay["offers"][s]:
            offered[b] += 1
        body = replay["bodies"][s]
        picked[body] += 1
        credits = 1000 - BODIES[body][0]
        for lot in replay["auction"]:
            bid = lot["bids"][s]
            if credits > 0:
                shares[lot["part"]].append(bid / credits)
            if lot["winner"] == s:
                credits -= bid
        slots = BODIES[body][2]
        fit = [p for p in replay["fitted"][s] if p]
        for lot in replay["auction"]:
            if lot["winner"] == s and PARTS.get(lot["part"], ("?",))[0] in slots:
                owned_fittable[lot["part"]] += 1
                fitted[lot["part"]] += lot["part"] in fit
    all_shares = [x for v in shares.values() for x in v]
    return {
        "body_rate": {b: (picked[b] + 0.5) / (offered[b] + 1.0) for b in offered},
        "bid_share": {p: statistics.median(v) for p, v in shares.items()},
        "bid_share_default": statistics.median(all_shares) if all_shares else 0.1,
        "fit_rate": {p: fitted[p] / owned_fittable[p] for p in owned_fittable},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name")
    ap.add_argument("--replays", default="data/replays")
    ap.add_argument("--out", default=str(ROOT / "field" / "clones"))
    ap.add_argument("--holdout", type=float, default=0.2)
    args = ap.parse_args(argv)

    games = []
    for path in sorted(glob.glob(f"{args.replays}/*.json")):
        d = json.loads(Path(path).read_text())
        replay = d["replay"]
        if replay.get("rule_set_id") != "bigbadbots-1.3":
            continue
        for p in d["match"]["participants"]:
            if p["name"] == args.name:
                games.append((replay, p["seat"]))
    if not games:
        print(f"no 1.3 replays for {args.name}")
        return 1
    cut = int(len(games) * (1 - args.holdout))
    train, test = games[:cut], games[cut:]

    def fit(subset):
        table: dict[str, Counter] = defaultdict(Counter)
        for replay, s in subset:
            for key_list, label in decisions(replay, s):
                for k in key_list:
                    table[k][label] += 1
        return table

    table = fit(train)
    overall = Counter()
    for k, c in table.items():
        if "|" not in k:
            overall.update(c)
    guess = overall.most_common(1)[0][0]
    hit = base = n = 0
    for replay, s in test:
        for key_list, label in decisions(replay, s):
            counts = next((table[k] for k in key_list if sum(table.get(k, {}).values()) >= MIN_COUNT), None)
            n += 1
            base += label == guess
            hit += counts is not None and counts.most_common(1)[0][0] == label
    print(f"{args.name}: {len(games)} matches ({len(train)} fit, {len(test)} held out), {sum(overall.values())} decisions")
    if n:
        print(f"held-out top-1 match {100 * hit / n:.1f}% vs {100 * base / n:.1f}% always '{guess}'")

    table = fit(games)
    profile = {"name": args.name, "matches": len(games), **gearup(games), "policy": {k: dict(c) for k, c in table.items()}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(profile, separators=(",", ":")))
    top = sorted(profile["body_rate"].items(), key=lambda kv: -kv[1])[:4]
    print("bodies by pick rate:", ", ".join(f"{b} {r:.2f}" for b, r in top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
