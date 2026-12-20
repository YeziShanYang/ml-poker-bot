# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How closely the arena engine reproduces recorded platform rounds.

Each recorded round is replayed through ``sim/engine.py`` open loop: the same
builds, the same start positions, and both seats' recorded inputs tick by
tick, with nothing reset from the recording along the way. Every row is
compared with the recorded frame (x to 0.01, hp and stamina to 0.1, action and
phase exactly), and every round's winner with the recorded winner.

    python -m sim.fidelity                       # every 1.3 replay
    python -m sim.fidelity --max 40 --show 5     # print the first divergences

Run from ``variants/bigbadbots/``.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "sim"

from .engine import Build, Engine  # noqa: E402
from .rules import BODIES, RULE_SET  # noqa: E402

TOL = {"x": 0.0101, "hp": 0.0501, "stamina": 0.0501}


def start_positions(replay: dict, rnd: dict) -> tuple[float, float] | None:
    """Row 0 minus each seat's own step on tick 0.

    A seat that started a move on tick 0 did not step, unless the move is a
    dash strike, which lunges on its first tick.
    """
    frames = rnd["frames"]
    for s in (0, 1):
        if frames["action"][s][0] == "dash_strike":
            continue
        speed = replay["attributes"][s]["speed"]
        rate = 0.1 + 0.004 * speed
        face = 1 if s == 0 else -1
        inp = frames["input"][s][0] if frames["action"][s][0] is None else "idle"
        step = rate * face * (1 if inp == "move_in" else -1 if inp == "move_out" else 0)
        x0 = frames["x"][s][0] - step
        shift = x0 - (4.0 if s == 0 else 8.0)
        return (4.0 + shift, 8.0 + shift)
    return None


def start_shifts(replay: dict, rnd: dict, step: float = 0.0005) -> list[float]:
    """The shifts, added to both ``start_positions``, under which every
    recorded x is the engine's x rounded to 0.01.

    The record rounds x to 0.01, so the start is known only to within 0.005
    of it, and the view shows x to 0.001. Below that rounding the start
    decides ties: a strike at exactly its reach lands or misses by the last
    bit of the distance.
    """
    positions = start_positions(replay, rnd)
    if positions is None:
        return []
    builds = [
        Build(
            body=replay["bodies"][s],
            special=BODIES[replay["bodies"][s]][3],
            attrs=replay["attributes"][s],
            effects=replay["effects"][s],
        )
        for s in (0, 1)
    ]
    frames = rnd["frames"]
    out = []
    for j in range(-int(round(0.005 / step)), int(round(0.005 / step)) + 1):
        u = j * step
        engine = Engine(RULE_SET, builds)
        engine.start_round((positions[0] + u, positions[1] + u))
        ok = True
        for t in range(len(frames["x"][0])):
            engine.step([frames["input"][0][t], frames["input"][1][t]])
            if any(abs(f.x - frames["x"][s][t]) > 0.005 + 1e-9 for s, f in enumerate(engine.fighters)):
                ok = False
                break
            if engine.round_over():
                break
        if ok:
            out.append(round(u, 6))
    return out


def replay_round(replay: dict, rnd: dict) -> dict:
    builds = [
        Build(
            body=replay["bodies"][s],
            special=BODIES[replay["bodies"][s]][3],
            attrs=replay["attributes"][s],
            effects=replay["effects"][s],
        )
        for s in (0, 1)
    ]
    frames = rnd["frames"]
    n = len(frames["x"][0])
    positions = start_positions(replay, rnd)
    if positions is None:
        return {"skipped": True}
    engine = Engine(RULE_SET, builds)
    engine.start_round(positions)
    mismatches: Counter = Counter()
    first = None
    for t in range(n):
        engine.step([frames["input"][0][t], frames["input"][1][t]])
        for s, f in enumerate(engine.fighters):
            got = {"x": f.x, "hp": f.hp, "stamina": f.stamina, "action": f.action, "phase": f.phase}
            for key, value in got.items():
                want = frames[key][s][t]
                if key in TOL:
                    bad = want is None or abs(value - want) > TOL[key]
                else:
                    bad = value != want
                if bad:
                    mismatches[key] += 1
                    if first is None:
                        first = {"t": t, "seat": s, "field": key, "engine": value, "recorded": want}
        if engine.round_over() and t < n - 1:
            mismatches["ended_early"] += 1
            break
    return {
        "skipped": False,
        "rows": n,
        "mismatches": mismatches,
        "first": first,
        "winner_ok": engine.winner == rnd["winner"],
        "ticks_ok": engine.tick == n,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay recorded rounds through the arena engine")
    ap.add_argument("--replays", default="data/replays")
    ap.add_argument("--max", type=int, default=0, help="at most this many replays (0 = all)")
    ap.add_argument("--show", type=int, default=0, help="print this many first divergences")
    args = ap.parse_args(argv)

    files = sorted(glob.glob(f"{args.replays}/*.json"))
    if args.max:
        files = files[: args.max]
    rounds = exact = winners = skipped = 0
    rows = 0
    field_bad: Counter = Counter()
    shown = 0
    for path in files:
        replay = json.loads(Path(path).read_text())["replay"]
        if replay.get("rule_set_id") != "bigbadbots-1.3":
            continue
        for i, rnd in enumerate(replay["rounds"]):
            out = replay_round(replay, rnd)
            if out["skipped"]:
                skipped += 1
                continue
            rounds += 1
            rows += out["rows"]
            field_bad.update(out["mismatches"])
            exact += not out["mismatches"]
            winners += out["winner_ok"]
            if out["first"] and shown < args.show:
                shown += 1
                print(f"{Path(path).name[:8]} round {i + 1}: first divergence {out['first']}")
    print(f"rounds replayed      {rounds} (skipped {skipped}: both seats dash on tick 0)")
    print(f"rounds exact         {exact} ({100 * exact / max(1, rounds):.1f}%)")
    print(f"round winners match  {winners} ({100 * winners / max(1, rounds):.1f}%)")
    print(f"fighter rows         {2 * rows}")
    for key in ("x", "hp", "stamina", "action", "phase", "ended_early"):
        print(f"  {key:12s} wrong in {field_bad[key]:7d} rows ({100 * field_bad[key] / max(1, 2 * rows):.3f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
