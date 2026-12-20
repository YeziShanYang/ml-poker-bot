# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The arena view shows each fighter's next row, as the platform does, with
frames_left counting the rows left until the fighter is free.

Replaying the bot's own platform matches showed which convention the server
uses: with the next row and that count, the bot's recorded inputs are
reproduced on every tick.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chipzen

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


def test_the_sdk_fixtures_count_frames_left_across_phases():
    # The conformance fixtures are server requests from recorded matches. A
    # fighter's count falls by one a tick through its whole move, phase
    # changes included: it is the rows left until the fighter is free.
    path = Path(chipzen.__file__).parent / "fixtures" / "bigbadbots" / "act.json"
    seen = defaultdict(dict)
    for pair in json.loads(path.read_text())["pairs"]:
        state = pair["request"]["state"]
        if state.get("phase") == "fight":
            seen[(pair["source"], pair["request"]["seat"])][state["tick"]] = state["me"]
    across = 0
    for views in seen.values():
        for t, me in views.items():
            nxt = views.get(t + 1)
            if nxt and me["action"] and me["action"] == nxt["action"] and me["action"] not in ("hitstun", "dazed"):
                assert nxt["frames_left"] == me["frames_left"] - 1
                across += me["phase"] != nxt["phase"]
    assert across >= 2


def test_frames_left_counts_the_rows_until_free():
    e = _engine()
    e.step(["kick_high", "idle"])
    for _ in range(20):
        f = e.fighters[0]
        me = _views(e, 0).me
        assert me.frames_left == (len(f.queue) if f.queue else 0)
        if not f.queue:
            break
        e.step(["idle", "idle"])
    assert _views(e, 1).opp.phase is None


def test_the_world_rebuilds_my_queue_in_every_phase():
    e = _engine()
    e.step(["kick_high", "idle"])
    world = search.World(RULE_SET, e.fighters[0].build, e.fighters[1].build)
    while e.fighters[0].queue:
        base = world.base(_views(e, 0), 0.0, 0.0)
        assert base.fighters[0].queue == e.fighters[0].queue
        e.step(["idle", "idle"])


def test_the_brain_measures_a_frames_left_offset_on_both_sides(monkeypatch):
    from b3.fight import FightBrain
    from b3.tables import Tables

    for shift in (0, 1):
        monkeypatch.setattr(view, "FRAMES_LEFT_SHIFT", shift)
        e = _engine(positions=(4.0, 8.0))
        brain = FightBrain(Tables(RULE_SET))
        brain.my_effects = brain.opp_effects = {}
        for mine, theirs in (("kick_low", "punch_high"),) + (("idle", "idle"),) * 12:
            s = _views(e, 0)
            brain.decide(s)
            brain._note_choice(s, mine)  # the move played, whatever the brain chose
            e.step([mine, theirs])
        assert brain.world.frames_offset(0) == shift
        assert brain.world.frames_offset(1) == shift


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


def test_the_brain_tracks_venom_it_cannot_see():
    from b3.fight import FightBrain
    from b3.tables import Tables

    e = _engine(positions=(4.0, 5.0))
    brain = FightBrain(Tables(RULE_SET))
    brain.my_effects = brain.opp_effects = {}
    hit_at = None
    for t in range(12):
        brain.decide(_views(e, 0))
        e.step(["special" if t == 0 else "idle", "idle"])
        if hit_at is None and e.fighters[1].venom_left:
            hit_at = t
    assert hit_at is not None
    s = _views(e, 0)
    brain.decide(s)
    base = brain.world.base(s, 0.0, 0.0)
    assert base.fighters[1].venom_left == e.fighters[1].venom_left > 0


def test_rollouts_expect_counter_strikes_from_an_opponent_that_makes_them():
    e = _engine(positions=(4.0, 5.4))
    s = _views(e, 0)
    world = search.World(RULE_SET, e.fighters[0].build, e.fighters[1].build)
    base = world.base(s, 0.0, 0.0)
    always = (1.0,) * (2 * search.COUNTER_VIEWS)
    never = (0.0,) * (2 * search.COUNTER_VIEWS)
    countered = search.rollout(base, ["kick_high", "idle"], counter=always)
    assert countered < search.rollout(base, ["kick_high", "idle"]) - 10
    assert search.rollout(base, ["kick_high", "idle"], counter=never) == search.rollout(base, ["kick_high", "idle"])


def test_the_tracker_counts_counter_strikes_by_view():
    from b3.fight import FightBrain
    from b3.tables import Tables

    e = _engine(positions=(4.0, 5.4))
    brain = FightBrain(Tables(RULE_SET))
    brain.my_effects = brain.opp_effects = {}
    assert brain._counters() is None
    # My high kick; the opponent waits one view, then punches on its second.
    for mine, theirs in (("kick_high", "idle"), ("idle", "idle"), ("idle", "punch_high"), ("idle", "idle")):
        brain.decide(_views(e, 0))
        e.step([mine, theirs])
    brain.decide(_views(e, 0))
    cells = brain.track.counter_counts
    assert cells[search.counter_cell(1, True)] == [0.0, 1.0]
    assert cells[search.counter_cell(2, True)] == [1.0, 1.0]
    assert brain._counters()[search.counter_cell(2, True)] == 0.25


def test_held_charges_and_buffs_count_past_the_rollout():
    # Frenzy's charges and overdrive's buff are still worth something when the
    # rollout ends. Whether starting overdrive pays depends on the stamina
    # price (at 0.3 a point its cost and crash outweigh the buff), so for it
    # the test checks the held value, not the choice.
    for body in ("brawler", "scrapper"):
        e = _engine(body, body, positions=(2.0, 10.0))
        s = _views(e, 0)
        world = search.World(RULE_SET, e.fighters[0].build, e.fighters[1].build)
        base = world.base(s, 0.0, 0.0)
        after = base.clone()
        after.step(["special", "idle"])
        for _ in range(10):
            if not after.fighters[0].queue:
                break
            after.step(["idle", "idle"])
        f = after.fighters[0]
        left = after.round_ticks - after.tick
        held = search.held_value(after, f, left)
        f.charges = 0
        f.buff_until = {}
        assert held > search.held_value(after, f, left), body
        if body == "brawler":
            assert search.rollout(base, ["special", "idle"]) > search.rollout(base, ["idle", "idle"])


def test_start_shifts_recover_the_start_below_the_records_rounding():
    from sim.fidelity import start_positions, start_shifts

    # Mantis moves 0.26 a tick and viper 0.34. Record a round started 0.0033
    # off the round numbers, with x rounded to 0.01 as the platform records it.
    builds = [Build(body=x, special=BODIES[x][3], attrs=dict(BODIES[x][1])) for x in ("mantis", "viper")]
    e = Engine(RULE_SET, builds)
    e.start_round((4.0033, 8.0033))
    inputs = [["move_in", "move_out", "move_in", "idle"] * 5, ["move_out", "move_in", "idle", "move_in"] * 5]
    frames = {"x": [[], []], "input": inputs, "action": [[], []]}
    for t in range(len(inputs[0])):
        e.step([inputs[0][t], inputs[1][t]])
        for s, f in enumerate(e.fighters):
            frames["x"][s].append(round(f.x, 2))
            frames["action"][s].append(f.action)
    replay = {
        "bodies": ["mantis", "viper"],
        "attributes": [dict(BODIES["mantis"][1]), dict(BODIES["viper"][1])],
        "effects": [{}, {}],
    }
    rnd = {"frames": frames}
    a, _ = start_positions(replay, rnd)
    shifts = start_shifts(replay, rnd, step=0.0001)
    assert shifts
    assert min(abs(a + u - 4.0033) for u in shifts) < 1e-6
    assert max(shifts) - min(shifts) < 0.0101
