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

Run from ``bigbadbots/``.
"""

from __future__ import annotations

import argparse
import contextlib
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
    from sim.fidelity import start_positions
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

    engine = Engine(RULE_SET, builds)
    tally: Counter = Counter()
    shown = 0
    seq = 0
    skipped = 0
    for i, rnd in enumerate(replay["rounds"]):
        frames = rnd["frames"]
        positions = start_positions(replay, rnd)
        if positions is None:
            skipped += 1
            continue
        engine.start_round(positions)
        for t in range(len(frames["x"][0])):
            seq += 1
            state = parse_bigbadbots_turn_request(view.fight_request(engine, seat, seq, 3000))
            before = dict(bot.brain.stats)
            answer = bot.brain.decide(state)
            case = next((k for k in bot.brain.stats if bot.brain.stats[k] != before.get(k)), "?")
            sent = frames["input"][seat][t]
            tally[(case, answer == sent)] += 1
            if answer != sent and shown < args.show:
                shown += 1
                print(
                    f"round {i + 1} tick {t}: sent {sent}, bot {answer} ({case}); distance {state.distance:.2f}, "
                    f"opp {state.opp.action}/{state.opp.phase}/{state.opp.frames_left}"
                )
            engine.step([frames["input"][0][t], frames["input"][1][t]])
            if engine.round_over():
                break
        engine.finish_round()
    total = sum(tally.values())
    agree = sum(v for (_, ok), v in tally.items() if ok)
    print(f"{args.name} in {match['id'][:8]}: {agree}/{total} ticks agree ({100 * agree / max(1, total):.1f}%)")
    for case in ("busy", "punish", "read", "neutral"):
        n = tally[(case, True)] + tally[(case, False)]
        if n:
            print(f"  {case:8s} {tally[(case, True)]}/{n}")
    if skipped:
        print(f"  {skipped} rounds skipped (both seats dash on tick 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
