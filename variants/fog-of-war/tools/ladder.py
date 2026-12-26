# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Turn a folder of fetch_replays.py records into lines for fit.cpp and habits.cpp.

    python tools/ladder.py REPLAY_DIR > ladder.txt

Games between two of the platform's own practice bots are left out.
"""

import json
import sys
from pathlib import Path

PRACTICE = ("Fog Raider", "Fog Wanderer")

for path in sorted(Path(sys.argv[1]).glob("*.json")):
    d = json.loads(path.read_text())
    names = [p["name"] for p in d["match"]["participants"]]
    if all(n.startswith(PRACTICE) for n in names):
        continue
    winner = d["replay"]["outcome"].get("winner")
    white = list(d["replay"]["sides"]).index("white")
    print(0.5 if winner is None else int(winner == white), 1, *(s["move"] for s in d["replay"]["steps"]))
