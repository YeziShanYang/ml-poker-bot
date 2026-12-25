# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fight decisions in hand-built spots, and the per-tick time budget."""

from __future__ import annotations

import random
import time
from collections import Counter

from b3 import solver
from b3.engine import STARTUP
from b3.fight import FightBrain
from conftest import fighter, fight_state

ATTACK_SET = {"punch_high", "uppercut", "kick_high", "kick_low", "throw", "special"}


def test_solver_rock_paper_scissors():
    rps = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    sr, sc, value = solver.solve(rps, 400)
    assert all(abs(p - 1 / 3) < 0.03 for p in sr + sc)
    assert abs(value) < 0.02
    assert solver.exploitability(rps, sr, sc) < 0.05


def test_solver_dominated_row_gets_no_weight():
    matrix = [[3, 3], [1, 1], [2, 4]]
    sr, _, _ = solver.solve(matrix, 300)
    assert sr[1] < 0.02


def test_busy_fighter_idles(tables):
    brain = FightBrain(tables, use_policy=False)
    s = fight_state(me=fighter(action="kick_high", phase="recovery", frames_left=3))
    assert brain.decide(s) == "idle"


def test_punishes_recovery_with_a_move_that_lands_in_time(tables):
    brain = FightBrain(tables, use_policy=False)
    s = fight_state(
        me=fighter(x=4.0),
        # Five recovery rows from the next one: an uppercut started now lands on
        # the fifth, and one started a tick later would not.
        opp=fighter(x=5.4, action="uppercut", phase="recovery", frames_left=5, last_attack="uppercut"),
    )
    choice = brain.decide(s)
    assert choice in ATTACK_SET
    move = brain.world.e.fighters[0].special if choice == "special" else choice
    # Lands before the opponent's six recovery rows run out.
    assert STARTUP[move] <= 5


def test_walks_in_to_punish_when_just_out_of_range(tables):
    brain = FightBrain(tables, use_policy=False)
    s = fight_state(
        me=fighter(x=4.0),
        opp=fighter(x=6.3, action="uppercut", phase="recovery", frames_left=12, last_attack="uppercut"),
    )
    assert brain.decide(s) in {"move_in", "special"}


def _prime_windups(brain, move_id, n=12):
    for bucket in brain.track.windup_counts:
        bucket[move_id] = float(n)


def test_reads_a_throw_habit_and_does_not_block(tables):
    brain = FightBrain(tables, use_policy=False)
    _prime_windups(brain, "throw")
    s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.3, action="attack", phase="startup", frames_left=None))
    assert brain.decide(s) != "block"


def test_blocks_or_beats_a_slow_strike_habit(tables):
    brain = FightBrain(tables, use_policy=False)
    _prime_windups(brain, "kick_high")
    s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.3, action="attack", phase="startup", frames_left=None))
    choice = brain.decide(s)
    # A fast strike lands before a 6-tick kick; a block also beats it.
    assert choice in {"punch_high", "kick_low", "throw", "block", "special", "move_out"}
    assert choice != "idle"


def test_far_apart_it_walks_in(tables):
    brain = FightBrain(tables, use_policy=False, seed=1)
    counts = Counter()
    for i in range(60):
        brain.prev = brain.track.prev = None
        s = fight_state(me=fighter(x=2.0), opp=fighter(x=9.0), tick=10 + i, seq=200 + i)
        counts[brain.decide(s)] += 1
    assert counts["move_in"] >= 40, counts


def test_neutral_in_range_mixes(tables):
    """Both free inside each other's reach: an alert opponent steps out of any
    wind-up, so the equilibrium mixes footsies rather than swinging."""
    brain = FightBrain(tables, use_policy=False, seed=2)
    counts = Counter()
    for i in range(200):
        brain.prev = brain.track.prev = None
        s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.4), tick=10 + i, seq=300 + i)
        counts[brain.decide(s)] += 1
    assert len(counts) >= 3, counts


def test_dazed_opponent_gets_hit(tables):
    brain = FightBrain(tables, use_policy=False)
    s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.4, action="dazed", phase="dazed", frames_left=10))
    assert brain.decide(s) in ATTACK_SET


def test_neutral_matrix_is_finite(tables):
    brain = FightBrain(tables, use_policy=False)
    s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.4))
    brain.track.observe(s)
    brain._sync_world(s)
    rows, cols, m = brain.neutral_matrix(brain.world.base(s, 0.0, 0.0))
    assert len(rows) == len(m) and len(cols) == len(m[0])
    assert all(abs(v) < 1e4 for row in m for v in row)


def test_learns_the_opponents_neutral_habit(tables):
    """An opponent that always steps in gets counted as stepping in."""
    brain = FightBrain(tables, use_policy=False, seed=3)
    x_opp = 9.0
    for i in range(10):
        s = fight_state(me=fighter(x=2.0), opp=fighter(x=x_opp), tick=10 + i, seq=400 + i)
        brain.decide(s)
        x_opp -= 0.3
    far = brain.track.neutral_counts[2]
    assert far["move_in"] >= 8, far


def test_round_change_resets_round_score(tables):
    brain = FightBrain(tables, use_policy=False)
    brain.decide(fight_state(opp=fighter(x=5.4, hp=166.0), tick=50, seq=1))
    brain.decide(fight_state(opp=fighter(x=5.4, hp=150.0), tick=51, seq=2))
    assert brain.track.dealt == 16.0
    brain.decide(fight_state(tick=0, round_=2, seq=3))
    assert brain.track.dealt == 0.0
    assert len(brain.track.match_stats["rounds"]) == 1


def test_decide_stays_well_inside_the_window(tables):
    """Worst case is a neutral tick (matrix solve). Keep it under 40 ms in CPython."""
    brain = FightBrain(tables, use_policy=False, seed=4)
    rng = random.Random(0)
    worst = 0.0
    for i in range(300):
        me = fighter(x=rng.uniform(1, 6), stamina=rng.uniform(10, 100))
        opp = fighter(x=rng.uniform(6.5, 11), stamina=rng.uniform(10, 100))
        if rng.random() < 0.3:
            opp.update(action="attack", phase="startup", frames_left=None)
        s = fight_state(me=me, opp=opp, tick=i, seq=1000 + i)
        start = time.perf_counter()
        brain.decide(s)
        worst = max(worst, time.perf_counter() - start)
    assert worst < 0.040, worst


def test_a_late_decision_stops_adding_options(tables):
    brain = FightBrain(tables, use_policy=False, seed=3, deadline_ms=0.0)
    s = fight_state(me=fighter(x=4.0), opp=fighter(x=5.4))
    assert brain.decide(s) == "idle"  # only the first option was searched
    assert brain.stats_late > 0
    assert not brain.cache
