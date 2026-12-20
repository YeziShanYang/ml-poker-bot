# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""What one attribute is worth in the fight, measured in self-play.

The bot plays a copy of itself on the same body with the body's base stats,
except that one seat gets ``--delta`` more of ``--attr``. There is no gear-up
and no part effects. Each seed is played with the boosted seat first and
second. The result is the boosted seat's share of rounds, as log-odds with a
standard error.

Two copies of one bot make the fairest test of a stat, and the least
representative opponent: neither leaves openings the other does not. With
``--noise p`` both seats replace their answer with a random input on a share
p of the ticks they are free. The seats stay equal in skill, but both now
leave openings, so the run shows how a stat's worth changes when mistakes
can be punished.

    python tools/attribute_value.py --attr power --delta 30 --seeds 20
    python tools/attribute_value.py --attr speed --delta 15 --bodies wisp,viper --bot path/to/bot

Run from ``variants/bigbadbots/``. A run of 20 seeds on four bodies (160 matches) takes
about 8 minutes on 8 laptop cores.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def play(job: tuple) -> dict:
    bot_path, body, attr, delta, seed, boosted, noise = job
    import random
    sys.path.insert(0, str(ROOT))
    from sim import view
    from sim.engine import Build, Engine
    from sim.players import Player
    from sim.rules import BODIES, RULE_SET

    stats = dict(BODIES[body][1])
    builds = []
    for s in (0, 1):
        attrs = dict(stats)
        if s == boosted:
            attrs[attr] = min(100, attrs[attr] + delta)
        builds.append(Build(body=body, special=BODIES[body][3], attrs=attrs, effects={}))
    match_id = f"attr-{body}-{attr}-{seed}-{boosted}"
    spec = f"{bot_path}/bot.py:B3Bot"
    players = [Player(spec), Player(spec)]
    config = {
        "variant": "bigbadbots",
        "rule_set_id": "bigbadbots-1.3",
        "num_players": 2,
        "rule_set": RULE_SET,
        "engine_version": "arena",
        "response_clock": {"deadline_ms": 250, "time_bank_ms": 3000, "bank_scope": "match"},
        "seed_commitment": "0" * 64,
    }
    for s in (0, 1):
        players[s].match_start(
            {"type": "match_start", "match_id": match_id, "seat": s, "game_config": config, "turn_timeout_ms": 1000}
        )
    engine = Engine(RULE_SET, builds, seed=seed, match_id=match_id)
    counter = iter(range(1, 10**9))
    rng = random.Random(f"{match_id}-noise")
    rounds = []
    while not engine.match_over():
        engine.start_round()
        last = ["idle", "idle"]
        while not engine.round_over():
            inputs = []
            for s in (0, 1):
                request = view.fight_request(engine, s, next(counter), 3250)
                answer = players[s].ask(request)
                free = request["state"]["me"]["phase"] is None
                if free and noise > 0 and rng.random() < noise:
                    answer = (rng.choice(list(view.FIGHT_ACTIONS)), {})
                if answer:
                    inputs.append(answer[0])
                else:
                    inputs.append(last[s] if last[s] in ("block", "move_in", "move_out") else "idle")
            last = inputs
            engine.step(inputs)
        record = engine.finish_round()
        rounds.append({"winner": record.get("winner"), "ticks": record.get("ticks")})
    return {"body": body, "boosted": boosted, "seed": seed, "rounds": rounds, "winner": engine.match_winner()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attr", required=True, choices=["health", "power", "speed", "reach", "guard", "stamina"])
    ap.add_argument("--delta", type=int, default=30)
    ap.add_argument("--bodies", default="wisp,viper,mantis,kite")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.0, help="share of free ticks each seat plays at random")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bot", default=str(ROOT / "bot"), help="the bot folder to load")
    ap.add_argument("--json", default=None, help="write every match here")
    args = ap.parse_args(argv)

    jobs = [
        (args.bot, body, args.attr, args.delta, args.first_seed + k, boosted, args.noise)
        for body in args.bodies.split(",")
        for k in range(args.seeds)
        for boosted in (0, 1)
    ]
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(play, jobs))
    won = played = timeouts = 0
    by_body: dict[str, list[int]] = {}
    for r in results:
        for rnd in r["rounds"]:
            timeouts += (rnd["ticks"] or 0) >= 600
            if rnd["winner"] not in (0, 1):
                continue
            w = rnd["winner"] == r["boosted"]
            won += w
            played += 1
            tally = by_body.setdefault(r["body"], [0, 0])
            tally[0] += w
            tally[1] += 1
    logodds = math.log((won + 0.5) / (played - won + 0.5))
    se = math.sqrt(1 / (won + 0.5) + 1 / (played - won + 0.5))
    print(
        f"{args.attr} +{args.delta} (noise {args.noise:g}): boosted seat won {won}/{played} rounds ({100 * won / max(1, played):.1f}%), "
        f"log-odds {logodds:+.3f} +/- {se:.3f} ({logodds / args.delta:+.4f} a point), "
        f"{timeouts} rounds to time, {time.time() - start:.0f}s"
    )
    for body, (w, n) in by_body.items():
        print(f"   {body:8s} {w}/{n}")
    if args.json:
        Path(args.json).write_text(json.dumps(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
