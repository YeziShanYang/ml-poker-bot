# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""List our bots' latest Chipzen matches, found by name.

    python variants/latest_results.py [--name Fafnir] [--hours 26] [--delay 1.0]

A bot gets a new id with every upload, so an id from an earlier run finds nothing.
This reads the public list of finished matches back to the given age and prints every
match with a bot whose name contains --name: time, game, seats, result, bot id, match id.
Give the ids to each variant's tools/fetch_replays.py for the replays. chipzen.ai's
robots.txt lists /api/ under Disallow: run it sparingly.
"""

import argparse
import collections
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone


def get(path, delay):
    time.sleep(delay)
    req = urllib.request.Request("https://chipzen.ai/api" + path, headers={"User-Agent": "replay-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="Fafnir")
    ap.add_argument("--hours", type=float, default=26)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--pages", type=int, default=60, help="most list pages (of 100 matches) to read")
    args = ap.parse_args()
    since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    found, oldest = {}, None
    for page in range(1, args.pages + 1):
        matches = get(f"/matches/?status=completed&page={page}&page_size=100", args.delay)["matches"]
        for m in matches:
            if any(args.name.lower() in p["name"].lower() for p in m["participants"]):
                found[m["id"]] = m
        if not matches:
            break
        oldest = datetime.fromisoformat(matches[-1]["completed_at"].replace("Z", "+00:00"))
        if oldest < since:
            break
    else:
        print(f"stopped at {args.pages} pages, back to {oldest}: earlier matches are missing")
    total = collections.defaultdict(collections.Counter)
    for m in sorted(found.values(), key=lambda m: m["completed_at"]):
        if datetime.fromisoformat(m["completed_at"].replace("Z", "+00:00")) < since:
            continue
        seats = sorted(m["participants"], key=lambda p: p["seat"])
        ours = [p for p in seats if args.name.lower() in p["name"].lower()]
        for p in ours:
            total[m["game_type"], p["name"], p["bot_id"]][p["placement"]] += 1
        print(m["completed_at"][:16], m["game_type"], m["match_type"], " v ".join(f"{p['name']} (place {p['placement']})" for p in seats), m["id"])
    for (game, name, bot), places in sorted(total.items(), key=str):
        print(f"{game}  {name}  {bot}  " + ", ".join(f"place {k}: {n}" for k, n in sorted(places.items(), key=str)))
    if not total:
        print(f"no matches of a bot named {args.name!r} in the last {args.hours:g} hours")


if __name__ == "__main__":
    main()
