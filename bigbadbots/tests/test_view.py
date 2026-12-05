"""The arena view shows each fighter's next row, as the platform does.

Replaying the bot's own platform matches showed which convention the server
uses: with the next row, the bot's recorded inputs are reproduced on every
tick where its choice is deterministic.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chipzen.bigbadbots import parse_bigbadbots_turn_request  # noqa: E402

from b3 import search  # noqa: E402
from b3.engine import STARTUP  # noqa: E402
from sim import view  # noqa: E402
from sim.engine import Build, Engine  # noqa: E402
from sim.rules import BODIES, RULE_SET  # noqa: E402


def _engine(a="viper", b="viper", positions=(4.0, 8.0)):
    builds = [Build(body=x, special=BODIES[x][3], attrs=dict(BODIES[x][1])) for x in (a, b)]
    e = Engine(RULE_SET, builds)
    e.start_round(positions)
    return e


def _views(e, seat):
    return parse_bigbadbots_turn_request(view.fight_request(e, seat, 1, 1000))


def test_a_wind_up_is_masked_for_startup_minus_one_views_plus_the_first_active_row():
    for move in ("punch_high", "kick_low", "kick_high", "uppercut", "throw"):
        e = _engine()
        e.step(["idle", move])
        masked = 0
        while _views(e, 0).opp.action == "attack":
            masked += 1
            e.step(["idle", "idle"])
        assert masked == STARTUP[move] - 1 + 1, move  # after_hit masks the first active row
        assert _views(e, 0).opp.phase in ("active", "recovery")


def test_a_fighter_whose_queue_is_empty_is_shown_free():
    e = _engine()
    e.step(["punch_high", "idle"])
    while e.fighters[0].queue:
        assert _views(e, 0).me.phase is not None
        e.step(["idle", "idle"])
    # Its last recovery row was just played; its input on the next tick counts.
    assert e.fighters[0].phase == "recovery"
    assert _views(e, 0).me.phase is None


def test_frames_left_counts_the_shown_phase_from_the_shown_row():
    e = _engine()
    e.step(["kick_high", "idle"])
    s = _views(e, 0)
    assert s.me.phase == "startup" and s.me.frames_left == STARTUP["kick_high"] - 1


def test_world_rebuilds_the_queue_from_the_view():
    e = _engine()
    e.step(["idle", "kick_high"])
    while _views(e, 0).opp.action == "attack":
        e.step(["idle", "idle"])
    s = _views(e, 0)
    assert s.opp.phase == "recovery"
    world = search.World(RULE_SET, e.fighters[0].build, e.fighters[1].build)
    base = world.base(s, 0.0, 0.0)
    assert len(base.fighters[1].queue) == len(e.fighters[1].queue)


def test_with_windup_drops_moves_that_would_have_been_revealed():
    e = _engine()
    e.step(["idle", "kick_high"])
    for _ in range(3):
        e.step(["idle", "idle"])
    s = _views(e, 0)
    assert s.opp.action == "attack"
    world = search.World(RULE_SET, e.fighters[0].build, e.fighters[1].build)
    base = world.base(s, 0.0, 0.0)
    # Four masked views so far: a punch (2) or a low kick (3) would show by now.
    assert world.with_windup(base, s, "punch_high", 4) is None
    assert world.with_windup(base, s, "kick_low", 4) is None
    assert world.with_windup(base, s, "uppercut", 4) is not None
    assert world.with_windup(base, s, "kick_high", 4) is not None
