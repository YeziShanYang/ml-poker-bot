# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Where would the bot lose? Its own gear-up on many auctions, then many matches
with the builds it ends up with.

    g++ -O3 -march=native -std=c++17 -pthread -o matchups train/matchups.cpp
    python tools/weak_spots.py --matchups ./matchups --foe equal=bot/b3/fight.bin --foe talos=talos.bin

The auctions are the recorded ones (the opponent keeps its body and bids,
``tools/auction_replay.py``) and fresh ones against bidders no recorded bot
uses: all credits on the first fast part, the exact sure-win bid, high bids on
everything useful, our own bidder, and one that sees our bid before it answers.
Each pair of builds is then fought out against every ``--foe`` network, and the
share of matches won is shown by opponent, body and build edge. ``--gears``
writes the pairs of builds for ``train/ppo.cpp`` and ``train/losses.cpp``.

Run from ``variants/bigbadbots/``. Needs numpy (through ``train/fit_builds.py``).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import glob
import io
import json
import math
import multiprocessing
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in ("train", "tools", "bot", ""):
    sys.path.insert(0, str(ROOT / folder))

from auction_replay import ATTR_RANGE as CAP  # noqa: E402
from auction_replay import Recorded, score  # noqa: E402
from b3 import gearup  # noqa: E402
from bot import B3Bot  # noqa: E402
from chipzen.bigbadbots import parse_bigbadbots_turn_request  # noqa: E402
from fit_builds import BODIES, PARTS  # noqa: E402
from sim import view  # noqa: E402
from sim.match import GearUp  # noqa: E402
from sim.players import Player  # noqa: E402
from sim.rules import RULE_SET  # noqa: E402

CONFIG = {"variant": "bigbadbots", "rule_set_id": "bigbadbots-1.3", "num_players": 2, "rule_set": RULE_SET}
BIDDERS = ("ourselves", "all-in", "sure-win", "high", "sees-our-bid")
BIG = 2.0  # rating gain of a part worth fighting for


def stats_and_slots(body: str):
    b = RULE_SET["bodies"][body]
    return {k: float(v) for k, v in b["stats"].items()}, list(b["slots"])


def part(pid: str) -> dict:
    return dict(RULE_SET["parts"][pid], id=pid)


def gear(g: GearUp, seat: int) -> str:
    """The seat's build as the trainers write it, "body:part,part,"."""
    fit, _ = gearup.best_fitting(*stats_and_slots(g.body[seat]), [part(p) for p in g.owned[seat]], CAP)
    return f"{BODIES.index(g.body[seat])}:" + "".join(f"{PARTS.index(p['id'])}," for p in fit.values())


class Bidder:
    """Picks its body and fits as our bot does, and bids by a rule."""

    errors = 0

    def __init__(self, kind: str):
        self.kind, self.bot, self.seen = kind, B3Bot(), None

    def match_start(self, message: dict) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.bot.on_match_start(message)

    def ask(self, request: dict):
        state = request["state"]
        if state["phase"] != "auction" or self.kind == "ourselves":
            answer = self.bot.decide(parse_bigbadbots_turn_request(request))
            return answer.action, answer.params
        me, opp, lot = state["me"], state["opp"], part(state["lot"]["id"])
        mine, theirs = stats_and_slots(me["body"]), stats_and_slots(opp["body"])
        own, others = [part(p) for p in me["owned"]], [part(p) for p in opp["owned"]]
        gain = gearup.build_gain(*mine, own, lot, CAP)
        loss = gearup.build_gain(*theirs, others, lot, CAP)
        credits, sure = me["credits"], opp["credits"] + 1
        last = state["lot_index"] == state["lots_total"] - 1
        if self.kind == "all-in":
            amount = credits if gain >= BIG else 0
        elif self.kind == "sure-win":
            amount = sure if gain >= BIG or (last and max(gain, loss) > 0) else 0
        elif self.kind == "high":
            amount = int(0.75 * opp["credits"]) if gain >= BIG else credits // 6 if max(gain, loss) > 0 else 0
        else:
            amount = self.answer(request, mine, theirs, own, others, lot, gain, loss)
        return "bid", {"amount": int(max(0, min(credits, amount)))}

    def answer(self, request, mine, theirs, own, others, lot, gain, loss) -> int:
        """The better of one credit more than our bid and one less."""
        state = parse_bigbadbots_turn_request(request)
        self.bot._remember_lot(lot)
        self.bot._learn_bids(state)
        empties = gearup.empty_slots(*mine, own, CAP)
        types = sorted(empties)
        now = tuple(empties[t] for t in types)
        filled = tuple(n - (t == lot["slot"] and n > 0 and gain > 0) for t, n in zip(types, now))
        future = gearup.future_parts(self.bot._unseen_parts(state), *mine, own, *theirs, others, CAP)

        def later(credits: int, slots: tuple, against: int) -> float:
            plan = gearup.AuctionPlan(future, state.lots_total - state.lot_index - 1, against, self.bot.bids, types)
            return plan.value(0, credits, slots)

        credits, against, seen = state.me.credits, state.opp.credits, self.seen
        lose = later(credits, now, against - seen) - (loss if seen > 0 else 0.0)
        if credits > seen and gain + later(credits - seen - 1, filled, against) > lose:
            return seen + 1
        return seen - 1


def finish(g: GearUp, seat: int, foe: str) -> dict:
    return {
        "foe": foe, "mine": gear(g, seat), "theirs": gear(g, 1 - seat), "body": g.body[seat], "their body": g.body[1 - seat],
        "edge": score(g, seat) - score(g, 1 - seat),
    }


def seat_us(g: GearUp, seat: int) -> Player:
    us = Player("b3")
    us.match_start({"type": "match_start", "match_id": g.match_id, "seat": seat, "game_config": CONFIG})
    return us


def recorded(replay: dict, seat: int, seed: int, foe: str) -> dict:
    g = GearUp(RULE_SET, seed, f"replay-{seed}")
    g.offers = [list(o) for o in replay["offers"]]
    g.lots = [lot["part"] for lot in replay["auction"]]
    players = [None, None]
    players[seat], players[1 - seat] = seat_us(g, seat), Recorded(replay, 1 - seat)
    g.run(players, iter(range(1, 10**9)))
    return finish(g, seat, foe)


def fresh(kind: str, seed: int) -> dict:
    seat = seed % 2
    g = GearUp(RULE_SET, 900_000 + seed // 2, f"weak-{seed}")
    us, them = seat_us(g, seat), Bidder(kind)
    them.match_start({"type": "match_start", "match_id": g.match_id, "seat": 1 - seat, "game_config": CONFIG})
    if kind == "sees-our-bid":
        ask, look = us.ask, them.ask
        bids: dict[int, tuple] = {}

        def bid(index: int):
            if index not in bids:
                bids[index] = ask(view.auction_request(g, seat, 10**8 + index, index))
            return bids[index]

        def ours(request: dict):
            auction = request["state"]["phase"] == "auction"
            return bid(request["state"]["lot_index"]) if auction else ask(request)

        def after(request: dict):
            if request["state"]["phase"] == "auction":
                them.seen = min(g.credits[seat], bid(request["state"]["lot_index"])[1]["amount"])
            return look(request)

        us.ask, them.ask = ours, after
    players = [None, None]
    players[seat], players[1 - seat] = us, them
    g.run(players, iter(range(1, 10**9)))
    return finish(g, seat, kind)


def run(job: tuple) -> dict:
    return (recorded if len(job) == 4 else fresh)(*job)


def table(rows: list[dict], foes: list[str], title: str, key, least: int) -> None:
    groups = collections.defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    print(f"\n{title:22s} {'pairs':>5s} " + " ".join(f"{f:>10s}" for f in foes))
    mean = {k: [sum(r[f] for r in v) / len(v) for f in foes] for k, v in groups.items()}
    for k in sorted(groups, key=lambda k: mean[k]):
        if len(groups[k]) >= least:
            print(f"{k:22s} {len(groups[k]):5d} " + " ".join(f"{100 * m:9.1f}%" for m in mean[k]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matchups", required=True, help="the compiled train/matchups.cpp")
    ap.add_argument("--foe", action="append", required=True, help="NAME=NET, the opponent's fighter")
    ap.add_argument("--net", default="bot/b3/fight.bin")
    ap.add_argument("--replays", default="data/replays")
    ap.add_argument("--every", type=int, default=4, help="use one recorded gear-up in this many")
    ap.add_argument("--fresh", type=int, default=60, help="auctions per invented bidder")
    ap.add_argument("--matches", type=int, default=16, help="matches per pair of builds")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--gears", help="write the pairs of builds here")
    args = ap.parse_args(argv)

    jobs: list[tuple] = []
    for i, path in enumerate(sorted(glob.glob(f"{args.replays}/*.json"))):
        d = json.loads(Path(path).read_text())
        if d["replay"].get("rule_set_id") != "bigbadbots-1.3" or not d["replay"].get("auction"):
            continue
        names = {p["seat"]: p["name"] for p in d["match"]["participants"]}
        jobs += [(d["replay"], s, 2 * i + s, str(names.get(1 - s))) for s in (0, 1)]
    jobs = jobs[:: args.every] + [(kind, seed) for kind in BIDDERS for seed in range(args.fresh)]
    with multiprocessing.Pool(args.jobs) as pool:
        rows = pool.map(run, jobs, chunksize=4)
    if args.gears:
        Path(args.gears).write_text("".join(f"{r['mine']} {r['theirs']}\n" for r in rows))
    foes = dict(f.split("=", 1) for f in args.foe)
    for name, net in foes.items():
        pairs = "".join(f"{r['mine']} {r['theirs']} {net}\n" for r in rows)
        out = subprocess.run([args.matchups, args.net, str(args.matches)], input=pairs, capture_output=True, text=True, check=True)
        for row, line in zip(rows, out.stdout.splitlines()):
            row[name] = float(line.split()[0])
    names = list(foes)
    print("matches won against each fighter")
    table(rows, names, "all", lambda r: "all", 1)
    table(rows, names, "bidder", lambda r: r["foe"], 8)
    table(rows, names, "our body", lambda r: r["body"], 8)
    table(rows, names, "their body", lambda r: r["their body"], 8)
    table(rows, names, "our build's edge", lambda r: f"{2 * math.floor(max(-6, min(6, r['edge'])) / 2):+d} and up", 5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
