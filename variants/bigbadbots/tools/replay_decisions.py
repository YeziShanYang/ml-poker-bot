# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Replay one of the bot's platform matches through the bot and compare its
answers with the inputs it sent.

    python tools/replay_decisions.py data/replays/<match>.json YSFB
    python tools/replay_decisions.py data/replays/<match>.json YSFB --bot path/to/bot --show 10

The recorded rounds are replayed through the arena engine with both seats'
recorded inputs. On every tick the bot gets the arena's view for its seat
(``sim/view.py``) and answers; the answer is compared with what it sent on
the platform. The bot is seeded from the real match id, as on the platform,
so with the same code its neutral-tick draws repeat too.

Run with the code that played the match (``--bot`` takes a checkout of its
``bot/`` folder). Then disagreement on a tick where the choice is
deterministic (busy, punish, read) means the arena's view differs from the
server's. Run with newer code, it shows where that code would play
differently.

The record rounds x to 0.01, so each round's start is known only to within
0.005. Each round starts from the record's own start, or the nearest shift
of it that the record allows (``sim.fidelity.start_shifts``). With
``--fit-start`` the tool replays each round from the allowed shifts, nearest
first, and keeps the first that agrees on every tick (or the best): a strike
at exactly its reach lands or misses by the digits the record drops, and the
bot's answer can turn on it.

Run from ``variants/bigbadbots/``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replay", help="a {match, replay} JSON from tools/fetch_replays.py")
    ap.add_argument("name", help="the bot's name in the match")
    ap.add_argument("--bot", default=str(ROOT / "bot"), help="the bot folder to load (default: this checkout)")
    ap.add_argument("--show", type=int, default=0, help="print this many disagreements")
    ap.add_argument("--fit-start", action="store_true", help="pick each round's start shift by agreement")
    args = ap.parse_args(argv)

    # The bot's own b3 package must load before sim/, whose engine shim
    # imports b3 from this checkout otherwise.
    sys.path.insert(0, str(Path(args.bot).resolve()))
    import b3.engine  # noqa: F401
    import bot as botmod

    sys.path.insert(1, str(ROOT))
    from chipzen.bigbadbots import parse_bigbadbots_turn_request

    from sim import view
    from sim.engine import Build, Engine
    from sim.fidelity import start_positions, start_shifts
    from sim.rules import BODIES, RULE_SET

    d = json.loads(Path(args.replay).read_text())
    replay, match = d["replay"], d["match"]
    seats = [p["seat"] for p in match["participants"] if p["name"] == args.name]
    if not seats:
        print(f"{args.name} did not play {match['id']}")
        return 1
    seat = seats[0]
    builds = [
        Build(replay["bodies"][s], BODIES[replay["bodies"][s]][3], replay["attributes"][s], replay["effects"][s])
        for s in (0, 1)
    ]
    bot = botmod.B3Bot()
    config = {"variant": "bigbadbots", "rule_set_id": replay.get("rule_set_id", "bigbadbots-1.3"), "num_players": 2, "rule_set": RULE_SET}
    with contextlib.redirect_stdout(io.StringIO()):
        bot.on_match_start({"type": "match_start", "match_id": match["id"], "seat": seat, "game_config": config})
    # The gear-up is not replayed: give the brain the builds' recorded effects.
    bot.brain.my_effects = dict(replay["effects"][seat] or {})
    bot.brain.opp_effects = dict(replay["effects"][1 - seat] or {})

    def play_round(i, rnd, shift, brain, engine, seq):
        """Replay one round; return (tally, seq, disagreements)."""
        frames = rnd["frames"]
        a, b = start_positions(replay, rnd)
        engine.start_round((a + shift, b + shift))
        tally: Counter = Counter()
        bad = []
        for t in range(len(frames["x"][0])):
            seq += 1
            state = parse_bigbadbots_turn_request(view.fight_request(engine, seat, seq, 3000))
            before = dict(brain.stats)
            answer = brain.decide(state)
            case = next((k for k in brain.stats if brain.stats[k] != before.get(k)), "?")
            sent = frames["input"][seat][t]
            tally[(case, answer == sent)] += 1
            if answer != sent:
                bad.append(
                    f"round {i + 1} tick {t}: sent {sent}, bot {answer} ({case}); distance {state.distance:.3f}, "
                    f"opp {state.opp.action}/{state.opp.phase}/{state.opp.frames_left}"
                )
            engine.step([frames["input"][0][t], frames["input"][1][t]])
            if engine.round_over():
                break
        engine.finish_round()
        return tally, seq, bad

    brain = bot.brain
    engine = Engine(RULE_SET, builds)
    tally: Counter = Counter()
    disagreements: list[str] = []
    seq = 0
    skipped = 0
    for i, rnd in enumerate(replay["rounds"]):
        shifts = start_shifts(replay, rnd)
        if not shifts:
            skipped += 1
            continue
        # The record's own start when it fits, then outward from it.
        candidates = sorted(shifts, key=abs)
        if not args.fit_start:
            candidates = candidates[:1]
        best = None
        for u in candidates:
            trial_brain, trial_engine = (copy.deepcopy(brain), copy.deepcopy(engine)) if len(candidates) > 1 else (brain, engine)
            got, end_seq, bad = play_round(i, rnd, u, trial_brain, trial_engine, seq)
            if best is None or len(bad) < len(best[3]):
                best = (u, trial_brain, trial_engine, bad, got, end_seq)
            if not bad:
                break
        u, brain, engine, bad, got, seq = best
        tally.update(got)
        disagreements.extend(bad)
        if args.fit_start:
            print(f"  round {i + 1}: start shift {u:+.4f} (allowed {shifts[0]:+.4f} to {shifts[-1]:+.4f})")
    for line in disagreements[: args.show]:
        print(line)
    total = sum(tally.values())
    agree = sum(v for (_, ok), v in tally.items() if ok)
    print(f"{args.name} in {match['id'][:8]}: {agree}/{total} ticks agree ({100 * agree / max(1, total):.1f}%)")
    for case in ("busy", "punish", "read", "neutral"):
        n = tally[(case, True)] + tally[(case, False)]
        if n:
            print(f"  {case:8s} {tally[(case, True)]}/{n}")
    if skipped:
        print(f"  {skipped} rounds skipped (both seats dash on tick 0, or no start fits the record)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
