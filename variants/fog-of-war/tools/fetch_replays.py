# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Download Fog of War match records from chipzen.ai, starting from one bot.

    python tools/fetch_replays.py OUT_DIR --bot BOT_ID [--max 300] [--delay 1.0]

Lists each bot's matches, adds its opponents to the crawl, and saves the record
and replay log of every completed game as ``OUT_DIR/<match id>.json``. Files
already there are skipped. chipzen.ai's robots.txt lists /api/ under Disallow:
run it sparingly.
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--bot", action="append", required=True)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--pages", type=int, default=3, help="match-list pages (of 100) per bot")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def get(path):
        time.sleep(args.delay)
        req = urllib.request.Request("https://chipzen.ai/api" + path, headers={"User-Agent": "replay-fetch/1.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    return None
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(10 * (attempt + 1))
        return None

    queue, seen = list(args.bot), set()
    have = {p.stem for p in out.glob("*.json")}
    while queue and len(have) < args.max:
        bot = queue.pop(0)
        if bot in seen:
            continue
        seen.add(bot)
        for page in range(1, args.pages + 1):
            d = get(f"/matches/?bot_id={bot}&status=completed&page={page}&page_size=100")
            if not d or not d["matches"]:
                break
            for m in d["matches"]:
                if m["game_type"] != "fogofwar" or m["id"] in have or len(have) >= args.max:
                    continue
                queue += [p["bot_id"] for p in m["participants"] if p.get("bot_id")]
                log = get(f"/matches/{m['id']}/replay_log")
                if log and log.get("steps"):
                    (out / f"{m['id']}.json").write_text(json.dumps({"match": m, "replay": log}, separators=(",", ":")))
                    have.add(m["id"])
            if page * 100 >= d["total"]:
                break
        print(f"{len(have)} games, {len(seen)} bots", flush=True)


if __name__ == "__main__":
    main()
