# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Whole matches against the finished image, over a real WebSocket.

    python tools/table.py b3-bot:v5 --seeds 1,2,3 --foe rusher
    python tools/table.py b3-bot:v5 --cpus 0.05 --turn-ms 1000     # a very slow host

The image runs with the platform's limits (read-only, no privileges, 2 GB) and
the clock is enforced as on the platform: 250 ms a tick, then one 3 s bank for
the whole match. A late answer is replaced by the platform's default. The
opponent is an arena bot (``sim/players.py``). Needs docker.

Run from ``variants/bigbadbots/``.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bot"))

from sim import match, players  # noqa: E402
from sim.rules import RULE_SET  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

LIMITS = "--network host --read-only --tmpfs /tmp:exec --cap-drop ALL --security-opt no-new-privileges --init --ulimit nofile=256:256 --memory 2g"
GAME = {"game_type": "bigbadbots", "variant": "bigbadbots", "state_shape": "bigbadbots"}
WINDOW_MS, BANK_MS = 250, 3000


class Seat:
    """The image's seat at the table: the same calls as ``sim.players.Player``."""

    def __init__(self, ws, turn_ms: int):
        self.ws, self.turn_ms, self.bank = ws, turn_ms, float(BANK_MS)
        self.seq = self.errors = self.missed = self.late = 0
        self.decide_ms: list[float] = []
        self.gear_ms: list[int] = []

    def send(self, message: dict) -> None:
        self.seq += 1
        self.ws.send(json.dumps(dict(message, seq=self.seq, server_ts="2026-01-01T00:00:00Z")))

    def wait(self, kind: str, seconds: float, request_id: str | None = None) -> dict | None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            try:
                message = json.loads(self.ws.recv(timeout=left))
            except TimeoutError:
                return None
            if message.get("type") == kind and request_id in (None, message.get("request_id")):
                return message
        return None

    def match_start(self, message: dict) -> None:
        hello = {"type": "hello", "match_id": message["match_id"], "supported_versions": ["1.0"], "selected_version": "1.0"}
        self.send(dict(hello, game_type="bigbadbots", game=GAME, capabilities=[]))
        self.wait("hello", 10)
        seats = [{"seat": i, "is_self": i == message["seat"], "display_name": f"seat {i}"} for i in (0, 1)]
        self.send(dict(message, turn_timeout_ms=self.turn_ms, your_seat=message["seat"], seats=seats))

    def match_end(self, message: dict) -> None:
        self.send(dict(message, reason="complete", results=[]))
        time.sleep(0.2)

    def ask(self, request: dict):
        fight = request["state"]["phase"] == "fight"
        limit = WINDOW_MS + self.bank if fight else self.turn_ms
        start = time.monotonic()
        self.send(dict(request, timeout_ms=int(limit)))
        answer = self.wait("turn_action", limit / 1000, request["request_id"])
        ms = (time.monotonic() - start) * 1000
        if fight:
            self.decide_ms.append(ms)
            self.late += ms > WINDOW_MS
            self.bank = max(0.0, self.bank - max(0.0, ms - WINDOW_MS))
        else:
            self.gear_ms.append(round(ms))
        if answer is None:
            self.missed += 1
            return None
        if answer["action"] not in request["valid_actions"]:
            self.errors += 1
            return None
        return answer["action"], answer.get("params") or {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--seeds", default="1", help="comma-separated; the image takes seat 0 on even seeds")
    ap.add_argument("--foe", default="zoner")
    ap.add_argument("--cpus", default="1")
    ap.add_argument("--turn-ms", type=int, default=5000, help="time limit of a gear-up call")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    results: queue.Queue = queue.Queue()
    seeds = [int(s) for s in args.seeds.split(",")]
    waiting = list(seeds)

    def host(ws) -> None:
        seed = waiting.pop(0)
        me, seat = Seat(ws, args.turn_ms), seed % 2
        pair = [me, players.Player(args.foe)][:: -1 if seat else 1]
        try:
            record = match.play_match(RULE_SET, ("image", args.foe), seed, players=pair)
            results.put((me, seat, record, None))
        except Exception as exc:
            results.put((me, seat, None, exc))

    server = serve(host, "127.0.0.1", args.port, ping_interval=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bad = 0
    for seed in seeds:
        name = f"b3-table-{args.port}"
        env = ["-e", f"CHIPZEN_WS_URL=ws://127.0.0.1:{args.port}/ws/match/local/seat", "-e", "CHIPZEN_TOKEN="]
        command = ["docker", "run", "--rm", "--name", name, *LIMITS.split(), "--cpus", args.cpus, *env, args.image]
        bot = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines: list[str] = []
        reader = threading.Thread(target=lambda out=bot.stdout, into=lines: into.extend(out), daemon=True)
        reader.start()
        try:
            me, seat, record, error = results.get(timeout=300)
        except queue.Empty:
            me, record, error = None, None, "no result in 300 s"
        time.sleep(0.5)
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        reader.join(5)
        problems = [line.strip()[:160] for line in lines if line.startswith(("B3ERR", "Traceback")) or " raised an exception" in line]
        if record is None:
            bad += 1
            print(f"seed {seed}: FAILED {error!r}")
        else:
            wrong = me.missed + me.errors + record["violations"][seat]
            bad += bool(wrong)
            ms = sorted(me.decide_ms)
            outcome = "won" if record["winner"] == seat else "drew" if record["winner"] is None else "lost"
            print(
                f"seed {seed}: {outcome} {record['rounds_won']} in seat {seat}, {len(ms)} ticks, median {ms[len(ms) // 2]:.1f} ms, "
                f"slowest {ms[-1]:.0f} ms, gear-up {me.gear_ms} ms, late {me.late}, missed {me.missed}, "
                f"illegal {me.errors + record['violations'][seat]}, bank left {me.bank:.0f} ms"
            )
        for line in problems[:5]:
            print("    " + line)
    server.shutdown()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
