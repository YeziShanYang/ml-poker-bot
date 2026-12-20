# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Download public Big Bad Bots replays from chipzen.ai.

Starting from one or more bot ids, it lists each bot's matches
(``GET /api/matches/?bot_id=...``), keeps the completed ``bigbadbots`` ones,
adds every opponent bot it meets to the crawl, and saves each match's record
and replay log (``GET /api/matches/{id}`` and ``/api/matches/{id}/replay_log``)
as ``<out>/<match_id>.json``. Requests are throttled and files already on disk
are skipped, so a stopped run can be resumed.

    python variants/bigbadbots/tools/fetch_replays.py --seed-match b68f9232-0fb6-44c8-8097-7b9eaf43a945 --max 600
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://chipzen.ai/api"
USER_AGENT = "b3-replay-fetch/1.0"


class Client:
    def __init__(self, delay: float):
        self.delay = delay
        self.last = 0.0
        self.requests = 0

    def get(self, path: str):
        wait = self.last + self.delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()
        self.requests += 1
        req = urllib.request.Request(API + path, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    time.sleep(10 * (attempt + 1))
                    continue
                if exc.code in (403, 404):
                    return None
                raise
            except (urllib.error.URLError, TimeoutError):
                time.sleep(3 * (attempt + 1))
        return None


def bot_matches(client: Client, bot_id: str, limit_pages: int):
    for page in range(1, limit_pages + 1):
        data = client.get(f"/matches/?bot_id={bot_id}&status=completed&page={page}&page_size=100")
        if not data or not data.get("matches"):
            return
        yield from data["matches"]
        if page * data.get("page_size", 100) >= data.get("total", 0):
            return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed-match", action="append", default=[], help="a match id whose bots start the crawl")
    ap.add_argument("--seed-bot", action="append", default=[], help="a bot id to start the crawl")
    ap.add_argument("--out", default="variants/bigbadbots/data/replays")
    ap.add_argument("--max", type=int, default=600, help="stop after this many replays on disk")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests")
    ap.add_argument("--pages", type=int, default=5, help="match-list pages (of 100) per bot")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = Client(args.delay)
    bots: list[str] = list(args.seed_bot)
    for match_id in args.seed_match:
        record = client.get(f"/matches/{match_id}")
        for p in (record or {}).get("participants", []):
            if p.get("bot_id"):
                bots.append(p["bot_id"])
    seen_bots: set[str] = set()
    names: dict[str, str] = {}
    have = {p.stem for p in out.glob("*.json")}
    print(f"{len(have)} replays already on disk", flush=True)
    while bots and len(have) < args.max:
        bot_id = bots.pop(0)
        if bot_id in seen_bots:
            continue
        seen_bots.add(bot_id)
        new = 0
        for m in bot_matches(client, bot_id, args.pages):
            if m.get("game_type") != "bigbadbots" or m.get("status") != "completed":
                continue
            for p in m.get("participants", []):
                if p.get("bot_id"):
                    names[p["bot_id"]] = p.get("name", "")
                    if p["bot_id"] not in seen_bots:
                        bots.append(p["bot_id"])
            if m["id"] in have or len(have) >= args.max:
                continue
            replay = client.get(f"/matches/{m['id']}/replay_log")
            if not replay or "rounds" not in replay:
                continue
            (out / f"{m['id']}.json").write_text(json.dumps({"match": m, "replay": replay}, separators=(",", ":")))
            have.add(m["id"])
            new += 1
        print(f"bot {names.get(bot_id, bot_id)}: +{new} replays, {len(have)} total, {client.requests} requests", flush=True)
    (out.parent / "bots.json").write_text(json.dumps(names, indent=1, sort_keys=True))
    print(f"done: {len(have)} replays, {len(names)} bots, {client.requests} requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
