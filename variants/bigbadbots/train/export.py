# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Writes the recorded rounds as text for ``imitate``: builds, start and inputs.

    python train/export.py data/replays > rounds.txt

One line per round: match number, held-out flag, winner, then per seat the bot
name, special, six attributes and three effects, then the start, the number of
ticks and both seats' inputs. One match in eight is held out. Rounds whose
start the record does not pin down, or that the engine does not reproduce, are
left out.
"""

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.fidelity import replay_round, start_positions  # noqa: E402
from sim.rules import BODIES  # noqa: E402

INPUTS = ("idle", "move_in", "move_out", "block", "punch_high", "kick_low", "kick_high", "uppercut", "throw", "special")
ACTIONS = ("punch_high", "kick_low", "kick_high", "uppercut", "throw", "lance", "venom", "dash_strike", "quake",
           "blink", "counter", "bulwark", "stone_skin", "overdrive", "frenzy")
ATTRS = ("health", "power", "speed", "reach", "guard", "stamina")


def main() -> None:
    kept = left = 0
    for path in sorted(glob.glob(f"{sys.argv[1]}/*.json")):
        d = json.loads(Path(path).read_text())
        r = d["replay"]
        match = int(d["match"]["id"][:6], 16)
        names = [p["name"].replace(" ", "_") for p in sorted(d["match"]["participants"], key=lambda p: p["seat"])]
        for rnd in r["rounds"]:
            result = replay_round(r, rnd)
            if result["skipped"] or not result["winner_ok"] or not result["ticks_ok"]:
                left += 1
                continue
            kept += 1
            row = [match, int(match % 8 == 0), -1 if rnd["winner"] is None else rnd["winner"]]
            for s in (0, 1):
                e = r["effects"][s] or {}
                row += [names[s], ACTIONS.index(BODIES[r["bodies"][s]][3]), *(r["attributes"][s][k] for k in ATTRS),
                        e.get("regen_mult", 0), e.get("block_chip", 0), int(e.get("recovery", 0))]
            row += [repr(x) for x in start_positions(r, rnd)]
            a, b = rnd["frames"]["input"]
            row.append(len(a))
            for i, j in zip(a, b):
                row += [INPUTS.index(i) if i in INPUTS else 0, INPUTS.index(j) if j in INPUTS else 0]
            print(*row)
    print(f"{kept} rounds, {left} left out", file=sys.stderr)


if __name__ == "__main__":
    main()
