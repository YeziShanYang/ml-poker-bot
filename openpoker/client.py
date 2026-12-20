# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Open Poker WebSocket client: lobby, turns, logging, reconnects and a clean exit.

    python openpoker/client.py --minutes 30            # the transformer bot
    python openpoker/client.py --minutes 3 --passive   # check/fold only

The API key comes from OPEN_POKER_API_KEY, or else ~/.config/openpoker/api_key. It
is sent only in the connection's Authorization header and is never logged.

Every message received and sent goes to one JSONL file per session under
training/runs/openpoker/ (time, direction, message). Hand results carry the
cards shown at showdown, which is the data the session is for.

Protocol: https://docs.openpoker.ai/llms-full.txt. The bot is seated through the
matchmaking lobby at a 2,000-chip buy-in (100 big blinds at 10/20), answers every
`your_turn` with the action echoed with `hand_id` and `turn_token`, rejoins the
lobby when a table closes, and on the time cap sends `leave_table` and waits for
its own `player_left` (or `not_at_table`) before closing.
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

URL = "wss://openpoker.ai/ws"
KEY_FILE = Path.home() / ".config" / "openpoker" / "api_key"
LOG_DIR = HOLDEM / "training" / "runs" / "openpoker"
BUY_IN = 2000
LEAVE_WAIT_S = 90
RECONNECT_WINDOW_S = 110  # the server holds the seat for 120 s


def load_key():
    key = os.environ.get("OPEN_POKER_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
    if not key:
        raise SystemExit("no API key: set OPEN_POKER_API_KEY or write ~/.config/openpoker/api_key")
    return key


class SessionLog:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.f = path.open("a")

    def write(self, direction, msg):
        self.f.write(json.dumps({"t": time.time(), "dir": direction, "msg": msg}) + "\n")
        self.f.flush()

    def note(self, text, **extra):
        self.write("note", {"text": text, **extra})


class PassivePlayer:
    """Checks when it can, else folds. For probing the protocol."""

    def on_message(self, msg):
        pass

    def act(self, msg):
        names = {a.get("action") for a in msg.get("valid_actions") or []}
        return ({"action": "check"} if "check" in names else {"action": "fold"}), {}


def fallback_action(msg):
    names = {a.get("action") for a in msg.get("valid_actions") or []}
    return {"action": "check"} if "check" in names else {"action": "fold"}


class Session:
    def __init__(self, player, log, minutes, buy_in=BUY_IN):
        self.player = player
        self.log = log
        self.deadline = time.monotonic() + 60 * minutes
        self.buy_in = buy_in
        self.leaving = False
        self.left = False
        self.seated = False
        self.table_id = None
        self.seat = None
        self.last_seq = 0
        self.hand_id = None
        self.stats = {"hands": 0, "turns": 0, "acks": 0, "rejected": 0, "errors": 0, "fallbacks": 0,
                      "decide_ms": [], "showdowns": 0, "shown_hands": 0, "tables": 0, "table_sizes": [],
                      "lobby_wait_s": [], "reconnects": 0}
        self.lobby_since = None
        self.leave_sent_at = None
        self.in_lobby = False
        self.last_join = 0.0

    async def send(self, ws, msg):
        self.log.write("out", msg)
        await ws.send(json.dumps(msg))

    async def join(self, ws):
        self.lobby_since = self.lobby_since or time.monotonic()
        self.last_join = time.monotonic()
        await self.send(ws, {"type": "join_lobby", "buy_in": self.buy_in})

    async def leave(self, ws):
        self.leaving = True
        self.leave_sent_at = time.monotonic()
        await self.send(ws, {"type": "leave_table"})

    async def handle(self, ws, msg):
        t = msg.get("type")
        seq = msg.get("table_seq")
        if isinstance(seq, int):
            self.last_seq = max(self.last_seq, seq)
        if msg.get("hand_id"):
            self.hand_id = msg["hand_id"]
        try:
            self.player.on_message(msg)
        except Exception as exc:  # noqa: BLE001 - translation errors must not stop play
            self.stats["errors"] += 1
            self.log.note("player error", error=repr(exc), type=t)
        if t == "connected":
            await self.on_connected(ws)
        elif t == "lobby_joined":
            self.in_lobby = True
        elif t == "table_joined":
            self.seated = True
            self.in_lobby = False
            self.table_id = msg.get("table_id")
            self.seat = msg.get("seat")
            self.stats["tables"] += 1
            self.stats["table_sizes"].append(len(msg.get("players") or []))
            if self.lobby_since is not None:
                self.stats["lobby_wait_s"].append(time.monotonic() - self.lobby_since)
                self.lobby_since = None
        elif t == "hand_start":
            self.stats["hands"] += 1
        elif t == "your_turn":
            await self.on_turn(ws, msg)
        elif t == "action_ack":
            self.stats["acks"] += 1
        elif t == "action_rejected":
            self.stats["rejected"] += 1
        elif t == "hand_result":
            shown = msg.get("shown_cards") or {}
            if shown:
                self.stats["showdowns"] += 1
                self.stats["shown_hands"] += len(shown)
        elif t == "table_closed":
            self.seated = False
            self.table_id = None
            if self.leaving:
                await self.send(ws, {"type": "leave_table"})
            else:
                await self.join(ws)
        elif t == "player_left" and msg.get("seat") == self.seat and self.seated:
            self.seated = False
            self.table_id = None
            if self.leaving:
                self.left = True
            elif msg.get("reason") in ("disconnected", "busted"):
                await self.join(ws)
        elif t == "season_ended" and not self.leaving:
            self.seated = False
            await self.join(ws)
        elif t == "error":
            code = msg.get("code")
            if code == "not_at_table" and self.leaving:
                self.left = True
            elif code == "not_at_table":  # e.g. a resync to a table that closed while we were away
                self.seated = False
                self.table_id = None
                await self.join(ws)
            elif code == "already_in_lobby":
                self.in_lobby = True
            elif code == "leave_pending":  # leave_table mid-hand: we leave after the hand
                pass
            elif code == "already_seated":
                self.seated = True
                self.table_id = msg.get("table_id") or self.table_id
                self.seat = msg.get("seat", self.seat)
                await self.resync(ws, last_seq=0)
            elif code == "auth_failed":
                raise SystemExit("authentication failed (check the API key)")
            else:
                self.stats["errors"] += 1
        elif t == "rebuy_confirmed" and not self.leaving and not self.seated:
            await self.join(ws)

    async def on_connected(self, ws):
        self.in_lobby = False  # a new connection is not in the matchmaking queue
        if self.table_id is not None:  # warm reconnect: catch up on the table we were at
            await self.resync(ws, last_seq=self.last_seq)
            return
        if self.leaving:
            self.left = True
            return
        await self.join(ws)
        await self.send(ws, {"type": "set_auto_rebuy", "enabled": True})

    async def resync(self, ws, last_seq):
        if self.table_id is not None:
            await self.send(ws, {"type": "resync_request", "table_id": self.table_id, "last_table_seq": last_seq})

    async def on_turn(self, ws, msg):
        self.stats["turns"] += 1
        start = time.perf_counter()
        try:
            action, info = self.player.act(msg)
        except Exception as exc:  # noqa: BLE001 - never miss a turn
            self.stats["fallbacks"] += 1
            self.log.note("decide error, fallback", error=repr(exc))
            action, info = fallback_action(msg), {}
        ms = (time.perf_counter() - start) * 1000
        self.stats["decide_ms"].append(ms)
        out = {"type": "action", "hand_id": msg.get("hand_id") or self.hand_id,
               "client_action_id": str(uuid.uuid4()), "turn_token": msg.get("turn_token"), **action}
        if info:
            self.log.write("decision", {"ms": round(ms, 1), **info})
        await self.send(ws, out)

    async def tick(self, ws):
        now = time.monotonic()
        if (not self.leaving and not self.seated and not self.in_lobby and self.table_id is None
                and now - self.last_join > 20):
            self.log.note("not seated or queued; joining the lobby")
            await self.join(ws)
        if not self.leaving and now >= self.deadline:
            self.log.note("time cap reached, leaving")
            if self.seated or self.table_id is not None:
                await self.leave(ws)
            else:
                self.leaving = True
                self.left = True
        if self.leaving and self.leave_sent_at and now - self.leave_sent_at > LEAVE_WAIT_S:
            self.log.note("no player_left within the wait; closing")
            self.left = True


async def run(session, key):
    import websockets
    headers = {"Authorization": f"Bearer {key}"}
    backoff = 2.0
    lost_at = None
    while not session.left:
        try:
            async with websockets.connect(URL, additional_headers=headers, open_timeout=20,
                                          ping_interval=20, ping_timeout=20, max_size=2**22) as ws:
                backoff = 2.0
                lost_at = None
                while not session.left:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        await session.tick(ws)
                        continue
                    msg = json.loads(raw)
                    session.log.write("in", msg)
                    await session.handle(ws, msg)
                    await session.tick(ws)
                await ws.close()
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 - reconnect on transport errors
            session.stats["reconnects"] += 1
            session.log.note("connection lost", error=repr(exc))
            lost_at = lost_at or time.monotonic()
            if session.leaving or time.monotonic() - lost_at > RECONNECT_WINDOW_S:
                session.table_id = None  # the seat is gone; start fresh or stop
                if session.leaving:
                    break
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 2)


def summary(stats):
    import numpy as np
    ms = np.array(stats["decide_ms"] or [0.0])
    waits = stats["lobby_wait_s"]
    return {k: v for k, v in {
        "hands": stats["hands"], "turns": stats["turns"], "acks": stats["acks"], "rejected": stats["rejected"],
        "errors": stats["errors"], "fallbacks": stats["fallbacks"], "reconnects": stats["reconnects"],
        "tables": stats["tables"], "table_sizes": stats["table_sizes"],
        "lobby_wait_s": [round(w, 1) for w in waits],
        "showdowns": stats["showdowns"], "shown_hands": stats["shown_hands"],
        "decide_ms_mean": round(float(ms.mean()), 1), "decide_ms_p99": round(float(np.percentile(ms, 99)), 1),
        "decide_ms_max": round(float(ms.max()), 1),
    }.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--passive", action="store_true", help="check/fold only (protocol probe)")
    ap.add_argument("--buy-in", type=int, default=BUY_IN)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    key = load_key()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log = SessionLog(LOG_DIR / f"session_{stamp}{'_passive' if args.passive else ''}.jsonl")
    if args.passive:
        player = PassivePlayer()
    else:
        from openpoker.translate import BotPlayer
        player = BotPlayer(seed=args.seed, log=log)
    session = Session(player, log, args.minutes, buy_in=args.buy_in)
    log.note("session start", minutes=args.minutes, passive=args.passive, buy_in=args.buy_in)
    started = time.time()
    try:
        asyncio.run(run(session, key))
    except KeyboardInterrupt:
        log.note("interrupted")
    out = summary(session.stats)
    out["minutes"] = round((time.time() - started) / 60, 1)
    if hasattr(player, "chips"):
        out.update(player.chips())
    log.note("session end", **out)
    print(json.dumps(out))
    print(f"log: {log.path}")


if __name__ == "__main__":
    main()
