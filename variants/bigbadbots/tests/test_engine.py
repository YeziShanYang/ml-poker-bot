# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The arena engine: fitted formulas, frame timing, and a full match."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.engine import Build, Engine  # noqa: E402
from sim.match import play_match  # noqa: E402
from sim.rules import BODIES, PARTS, RULE_SET, load_rule_set  # noqa: E402


def _build(body, **attrs):
    stats = dict(BODIES[body][1], **attrs)
    return Build(body=body, special=BODIES[body][3], attrs=stats)


def _engine(a="viper", b="viper", positions=(4.0, 5.5), **kw):
    e = Engine(RULE_SET, [_build(a, **kw), _build(b, **kw)])
    e.start_round(positions)
    return e


def _run(e, inputs, ticks):
    for _ in range(ticks):
        e.step(list(inputs))


def test_punch_damage_matches_the_fitted_formula():
    e = _engine(power=40, guard=40)
    _run(e, ["punch_high", "idle"], 1)
    _run(e, ["idle", "idle"], 2)  # two startup rows, then active
    hp = e.fighters[1].max_hp - e.fighters[1].hp
    assert abs(hp - 5 * 2.3 * 1.4 * (1 - 40 / 350)) < 1e-9
    assert e.fighters[1].action == "hitstun"


def test_repeats_cut_damage_and_floor_at_three():
    e = _engine(power=40, guard=40)
    dealt = []
    for _ in range(5):
        e.fighters[0].x, e.fighters[1].x = 4.0, 5.2
        before = e.fighters[1].hp
        e.step(["punch_high", "idle"])
        while not e.fighters[0].free():
            e.step(["idle", "idle"])
        dealt.append(before - e.fighters[1].hp)
        e.fighters[0].stamina = e.fighters[0].max_stamina
    ratios = [round(d / dealt[0], 2) for d in dealt]
    assert ratios == [1.0, 0.85, 0.7, 0.55, 0.55]


def test_recovery_shrinks_a_row_per_22_speed():
    for speed, rows in ((22, 5), (43, 5), (44, 4), (66, 3), (88, 2)):
        f = _engine(speed=speed).fighters[0]
        assert f.recovery("kick_high", 0) == rows, speed


def test_blocked_kick_low_drains_double_and_chips():
    e = _engine(positions=(4.0, 5.3))
    e.step(["kick_low", "block"])
    e.step(["idle", "block"])
    e.step(["idle", "block"])
    assert e.fighters[1].action is None
    e.step(["idle", "block"])  # active row
    f = e.fighters[1]
    drain = 16 * (1 - f.base["guard"] / 350)
    assert abs((f.max_stamina - 4 * 0.3 - drain) - f.stamina) < 1e-9
    assert f.hp < f.max_hp


def test_throw_beats_block_and_whiffs_past_its_range():
    e = _engine(positions=(4.0, 5.2))
    _run(e, ["throw", "block"], 4)
    assert e.fighters[1].action == "hitstun"
    e = _engine(positions=(4.0, 5.4))
    _run(e, ["throw", "block"], 4)
    assert e.fighters[1].hp == e.fighters[1].max_hp


def test_a_dash_measures_the_gap_in_seat_order():
    # As recorded on 31 December: kite at 5.26 dashes while the viper at 6.78 steps in by 0.44.
    def play(dasher):
        bodies = ["kite", "viper"] if dasher == 0 else ["viper", "kite"]
        e = Engine(RULE_SET, [_build(b, speed=75 if b == "kite" else 85) for b in bodies])
        e.start_round((5.26, 6.78))
        e.step(["special", "move_in"] if dasher == 0 else ["move_in", "special"])
        return [f.x for f in e.fighters]

    # Seat 0 covers the gap as it was before seat 1's step; then both are pushed apart.
    a, b = play(0)
    assert abs(a - 5.41) < 0.006 and abs(b - 6.56) < 0.006
    # Seat 1 finds the gap already closed by seat 0's step.
    a, b = play(1)
    assert abs(a - 5.665) < 0.006 and abs(b - 6.815) < 0.006


def test_timeout_goes_to_damage_dealt():
    e = _engine(positions=(2.0, 10.0))
    e.fighters[0].dealt = 5.0
    _run(e, ["idle", "idle"], 600)
    assert e.round_over() and e.winner == 0


def test_rule_set_bodies_and_parts_are_consistent():
    rules = load_rule_set()
    slot_types = set(rules["slot_types"])
    for body in rules["bodies"].values():
        assert set(body["slots"]) <= slot_types
    for part in PARTS.values():
        assert part[0] in slot_types


def test_full_match_between_starters_finishes():
    record = play_match(load_rule_set(), ("rusher", "masher"), seed=7)
    assert record["winner"] in (0, 1, None)
    assert sum(record["rounds_won"]) <= 5
    assert record["errors"] == [0, 0]
    assert all(r["ticks"] <= 600 for r in record["rounds"])
