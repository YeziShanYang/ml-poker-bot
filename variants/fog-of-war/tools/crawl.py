# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Turn the human-game crawl in github.com/opowell/obscuro-chess into lines for tools/fit.cpp.

    python tools/crawl.py fow-crawl-<date>.json > human.txt
"""

import json
import sys

RESULT = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}

seen = set()
with open(sys.argv[1]) as f:
    games = json.load(f)["games"]
for game in games:
    key = game["gameId"]
    if game["variant"] == "Fog of War" and game["moves"] and game["result"] in RESULT and key not in seen:
        seen.add(key)
        print(RESULT[game["result"]], 1, *game["moves"])
