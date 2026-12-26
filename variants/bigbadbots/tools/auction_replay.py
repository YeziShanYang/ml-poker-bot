# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Replay recorded gear-ups with a bot in one seat and the recorded opponent's
bids in the other.

    python tools/auction_replay.py                 # b3 in every seat of every 1.3 replay
    python tools/auction_replay.py --bot b3v1 --show 5

For each seat of each recorded match, the bot gets that seat's body offer and
bids on the recorded lots. The other seat plays its recorded body and bids
(clamped to the credits it has left, which can differ from the recording once
the bot wins a lot the opponent won). Both sides are then fitted with the
exhaustive fitting, and the result is the bot's build rating minus the
opponent's (``b3.gearup.rating``: log-odds of winning a round). The recorded
seat's own build is scored the same way, for comparison.

The recorded bids do not react to the bot, so this measures the bidder
against the platform bots' habits, not against bots that adapt to it.

Run from ``variants/bigbadbots/``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing
import statistics
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bot"))

from b3 import gearup  # noqa: E402
from sim.match import GearUp  # noqa: E402
from sim.players import Player  # noqa: E402
from sim.rules import RULE_SET  # noqa: E402

ATTR_RANGE = (0.0, 100.0)


class Recorded:
    """The recorded seat: its body and its bids, whatever happens."""

    def __init__(self, replay: dict, seat: int):
        self.body = replay["bodies"][seat]
        self.bids = [lot["bids"][seat] for lot in replay["auction"]]
        self.lot = 0
        self.errors = 0
        self.decide_ms: list[float] = []

    def ask(self, request: dict):
        phase = request["state"]["phase"]
        if phase == "body_shop":
            return "choose_body", {"body": self.body}
        if phase == "auction":
            amount = self.bids[request["state"]["lot_index"]]
            return "bid", {"amount": min(amount, int(request["state"]["me"]["credits"]))}
        return "fit", {}


def score(g: GearUp, seat: int) -> float:
    body = RULE_SET["bodies"][g.body[seat]]
    stats = {k: float(v) for k, v in body["stats"].items()}
    parts = [dict(id=p, **RULE_SET["parts"][p]) for p in g.owned[seat]]
    _, value = gearup.best_fitting(stats, list(body["slots"]), parts, ATTR_RANGE)
    return value


def recorded_score(replay: dict, seat: int) -> float:
    body = RULE_SET["bodies"][replay["bodies"][seat]]
    stats = {k: float(v) for k, v in body["stats"].items()}
    won = [dict(id=lot["part"], **RULE_SET["parts"][lot["part"]]) for lot in replay["auction"] if lot["winner"] == seat]
    _, value = gearup.best_fitting(stats, list(body["slots"]), won, ATTR_RANGE)
    return value


def replay_gearup(spec: str, replay: dict, seat: int, seed: int) -> dict:
    g = GearUp(RULE_SET, seed, f"replay-{seed}")
    g.offers[seat] = list(replay["offers"][seat])
    g.offers[1 - seat] = list(replay["offers"][1 - seat])
    g.lots = [lot["part"] for lot in replay["auction"]]
    players = [None, None]
    players[seat] = Player(spec)
    players[1 - seat] = Recorded(replay, 1 - seat)
    config = {"variant": "bigbadbots", "rule_set_id": "bigbadbots-1.3", "num_players": 2, "rule_set": RULE_SET}
    players[seat].match_start({"type": "match_start", "match_id": g.match_id, "seat": seat, "game_config": config})
    g.run(players, iter(range(1, 10**9)))
    mine, theirs = score(g, seat), score(g, 1 - seat)
    return {
        "edge": mine - theirs,
        "recorded_edge": recorded_score(replay, seat) - recorded_score(replay, 1 - seat),
        "left": g.credits[seat],
        "body": g.body[seat],
        "won": [p for p in g.owned[seat]],
        "bids": [h["bids"][seat] for h in g.history],
        "opp_bids": [h["bids"][1 - seat] for h in g.history],
        "lots": list(g.lots),
    }


def run_one(spec: str, replay: dict, seat: int, seed: int, opp: str | None) -> dict:
    return dict(replay_gearup(spec, replay, seat, seed), opp=opp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bot", default="b3")
    ap.add_argument("--replays", default="data/replays")
    ap.add_argument("--show", type=int, default=0, help="print this many gear-ups")
    ap.add_argument("--vs", default="", help="only seats whose opponent has one of these names (comma-separated)")
    ap.add_argument("--half", type=int, choices=(0, 1), help="only this half of the matches, split by match id")
    ap.add_argument("--jobs", type=int, default=1, help="processes to run in")
    args = ap.parse_args(argv)

    jobs = []
    for i, path in enumerate(sorted(glob.glob(f"{args.replays}/*.json"))):
        d = json.loads(Path(path).read_text())
        replay = d["replay"]
        if replay.get("rule_set_id") != "bigbadbots-1.3" or not replay.get("auction"):
            continue
        if args.half is not None and zlib.crc32(d["match"]["id"][:8].encode()) % 2 != args.half:
            continue
        names = {p["seat"]: p["name"] for p in d["match"]["participants"]}
        for seat in (0, 1):
            if args.vs and names.get(1 - seat) not in args.vs.split(","):
                continue
            jobs.append((args.bot, replay, seat, i * 2 + seat, names.get(1 - seat)))
    if args.jobs > 1:
        with multiprocessing.Pool(args.jobs) as pool:
            rows = pool.starmap(run_one, jobs, chunksize=8)
    else:
        rows = [run_one(*job) for job in jobs]
    if not rows:
        print("no 1.3 gear-ups found")
        return 1
    for out in rows[: args.show]:
        print(f"vs {out['opp']}: {out['body']} edge {out['edge']:+.2f} left {out['left']} won {out['won']}")
        for lot, b, o in zip(out["lots"], out["bids"], out["opp_bids"]):
            print(f"    {lot:12s} bid {b:4d}  opp {o:4d}")
    edges = [r["edge"] for r in rows]
    rec = [r["recorded_edge"] for r in rows]
    print(f"{args.bot}: {len(rows)} gear-ups")
    error = statistics.stdev(edges) / len(edges) ** 0.5 if len(edges) > 1 else 0.0
    print(f"  build edge over opponent  mean {statistics.mean(edges):+.3f} (standard error {error:.3f})  median {statistics.median(edges):+.3f}  (log-odds per round)")
    print(f"  recorded seats' edge      mean {statistics.mean(rec):+.3f}")
    print(f"  credits left              mean {statistics.mean(r['left'] for r in rows):.0f}")
    print(f"  edge > 0 in {100 * sum(e > 0 for e in edges) / len(edges):.1f}% of gear-ups")
    chance = [1 / (1 + math.exp(-e)) for e in edges]
    print(f"  rated chance of a round   mean {100 * statistics.mean(chance):.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
