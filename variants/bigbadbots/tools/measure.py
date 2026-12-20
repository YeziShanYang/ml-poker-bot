# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Measure the engine from replay logs: frame lengths, stamina, damage, movement.

Each replay frame row is one tick for each fighter (``x``, ``hp``, ``stamina``,
``action``, ``phase``, ``input``, ``blocking``, ``missed``), and each round has
an event list (hits, blocks, whiffs, specials). This reads every replay in a
folder and prints, per fighter build where it matters:

- startup / active / recovery lengths of each move, against the fighter's speed
- stamina paid to start each move
- damage per hit and per block, against attacker power and defender guard
- move rate against speed, and stamina regeneration per idle tick

    python variants/bigbadbots/tools/measure.py variants/bigbadbots/data/replays
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def phases(actions, phase_col, start, move):
    """Lengths of the startup/active/recovery runs of one move starting at ``start``."""
    lengths = {"startup": 0, "active": 0, "recovery": 0}
    t = start
    while t < len(actions) and actions[t] == move and phase_col[t] in lengths:
        lengths[phase_col[t]] += 1
        t += 1
    complete = t < len(actions) and actions[t] not in ("hitstun", "dazed")
    return lengths, complete


def load(folder: Path):
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        yield path.stem, data.get("replay", data)


def main(folder: str) -> None:
    frames_by = defaultdict(list)  # (move, speed) -> [(s, a, r)]
    stamina_cost = defaultdict(list)  # move -> [cost]
    dmg_rows = []  # (move, result, dmg, power, guard)
    move_rate = defaultdict(list)  # speed -> [dx]
    regen = defaultdict(list)  # stamina attr -> [d stamina]
    hitstun = []
    for match_id, rp in load(Path(folder)):
        attrs = rp["attributes"]
        for rnd in rp["rounds"]:
            f = rnd["frames"]
            n = len(f["x"][0])
            for s in (0, 1):
                act, ph, st, x, inp = f["action"][s], f["phase"][s], f["stamina"][s], f["x"][s], f["input"][s]
                spd = attrs[s].get("speed")
                for t in range(1, n):
                    if act[t] and act[t] not in ("hitstun", "dazed") and ph[t] == "startup" and (act[t - 1] != act[t] or ph[t - 1] not in ("startup",)):
                        lengths, complete = phases(act, ph, t, act[t])
                        if complete:
                            frames_by[(act[t], spd)].append((lengths["startup"], lengths["active"], lengths["recovery"]))
                        stamina_cost[act[t]].append(round(st[t - 1] - st[t], 2))
                    if act[t] == "hitstun" and act[t - 1] != "hitstun":
                        k = t
                        while k < n and act[k] == "hitstun":
                            k += 1
                        hitstun.append(k - t)
                    if act[t - 1] is None and act[t] is None and inp[t - 1] in ("move_in", "move_out"):
                        other = 1 - s
                        if f["action"][other][t - 1] is None and f["hp"][s][t] == f["hp"][s][t - 1]:
                            move_rate[spd].append(round(abs(x[t] - x[t - 1]), 3))
                    if act[t - 1] is None and act[t] is None and inp[t - 1] == "idle" and f["hp"][s][t] == f["hp"][s][t - 1]:
                        regen[attrs[s].get("stamina")].append(round(st[t] - st[t - 1], 3))
            for e in rnd["events"]:
                if "dmg" in e:
                    who, tgt = e["who"], e["target"]
                    dmg_rows.append((e.get("move", "-"), e["result"], e["dmg"], attrs[who].get("power"), attrs[tgt].get("guard")))
    print("== frame lengths (startup, active, recovery) by move and speed")
    for (move, spd), rows in sorted(frames_by.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        common = max(set(rows), key=rows.count)
        print(f"{move:12s} speed {spd:>3}  n={len(rows):3d}  mode={common}  all={sorted(set(rows))[:6]}")
    print("== stamina cost to start")
    for move, rows in sorted(stamina_cost.items()):
        print(f"{move:12s} n={len(rows):3d} values={sorted(set(rows))[:8]}")
    print("== hitstun lengths", sorted(set(hitstun)), "n", len(hitstun))
    print("== move rate by speed")
    for spd, rows in sorted(move_rate.items(), key=lambda kv: kv[0] or 0):
        print(f"speed {spd}: {sorted(set(rows))[:6]}")
    print("== idle stamina regen by stamina attribute")
    for k, rows in sorted(regen.items(), key=lambda kv: kv[0] or 0):
        pos = [r for r in rows if r > 0]
        print(f"stamina {k}: {sorted(set(pos))[:6]}")
    print("== damage rows (move, result, dmg, attacker power, defender guard)")
    for row in sorted(dmg_rows)[:80]:
        print(row)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "variants/bigbadbots/data/replays")
