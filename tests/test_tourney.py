# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The 6-max tournament objective and simulator (training/tourney.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training import objective as O  # noqa: E402
from training.tourney import (FEATURES, START_STACK, SixMaxTourney, _field_bots, blinds, features,  # noqa: E402
                              level_at, play_table, sample_episode, soft_log_loss, state_of)


def _obj(**kw):
    return SixMaxTourney(hu_scale=1.0, hu_ref_total_bb=200.0, **kw)


def test_blind_schedule_matches_recorded_tables():
    assert blinds(0) == (50, 100)
    assert blinds(1) == (75, 150)
    assert blinds(13) == (3000, 6000)
    assert blinds(16) == (10000, 20000)
    assert blinds(40) == blinds(16)  # the last level holds
    assert level_at(0, 1) == 0 and level_at(0, 20) == 0 and level_at(0, 21) == 1
    assert level_at(5, 41) == 7


def test_payoffs():
    obj = _obj(final_scale=0.0)
    first = O.TourneyState((0, 25000, 20000, 15000, 0, 0), 300, advance=3, final=False, extra={"field_chips": 120000})
    assert first.done
    assert obj.payoff(first, 0) == 0.0
    # no edge: carrying chips is worth their share of the tournament's chips
    assert obj.payoff(first, 1) == pytest.approx(25000 / 120000, abs=1e-3)
    assert obj.payoff(first, 1) > obj.payoff(first, 2) > obj.payoff(first, 3) > 0
    won = O.TourneyState((0, 0, 120000, 0, 0, 0), 1000, advance=2, final=True)
    assert obj.payoff(won, 2) == 1.0 and obj.payoff(won, 0) == 0.0
    two = O.TourneyState((0, 80000, 40000, 0, 0, 0), 1000, advance=2, final=True)
    assert two.done
    assert obj.payoff(two, 1) == pytest.approx(obj.hu.potential(two, 1))
    assert obj.payoff(two, 1) > obj.payoff(two, 2) > 0


def test_edge_makes_chips_concave():
    obj = _obj(final_scale=3.0)
    chips = (10000, 20000, 40000, 80000)
    v = [obj.carry_value(c, 120000, 600) for c in chips]
    assert all(b > a for a, b in zip(v, v[1:]))
    per_chip = [(v[i + 1] - v[i]) / (chips[i + 1] - chips[i]) for i in range(3)]
    assert per_chip[0] > per_chip[1] > per_chip[2]  # each extra chip is worth less
    assert v[1] < 2 * v[0]  # doubling is worth less than double
    assert obj.carry_value(10000, 120000, 600) > 10000 / 120000  # an edge is worth more than a chip share


def test_potential_base_and_range():
    obj = _obj(final_scale=1.5)
    st = O.TourneyState((10000, 10000, 10000, 10000, 10000, 10000), 100, advance=3, final=False,
                        extra={"field_chips": 120000})
    assert obj.potential(st, 0) == pytest.approx(obj.base(st, 0))
    obj.coef_table = np.array([0.3] + [0.1] * len(FEATURES))
    p = obj.potential(st, 0)
    assert 0 < p < 1 and p != pytest.approx(obj.base(st, 0))
    busted = O.TourneyState((0, 20000, 10000, 10000, 10000, 10000), 100, advance=3, final=False,
                            extra={"field_chips": 120000})
    assert obj.potential(busted, 0) == 0.0
    assert len(features(st, 0)) == len(FEATURES)


def test_shaped_rewards_telescope():
    obj = _obj(final_scale=2.0, coef_table=np.linspace(-0.2, 0.2, len(FEATURES) + 1))
    ep = {"field_chips": 120000, "advance": 3, "final": False, "kind": "first_round"}
    path = [(10000,) * 6, (14000, 6000, 10000, 10000, 10000, 10000), (20000, 0, 10000, 10000, 10000, 10000),
            (26000, 0, 4000, 10000, 10000, 10000), (30000, 0, 0, 10000, 0, 20000)]
    states = [state_of(ep, s, 100) for s in path]
    assert states[-1].done
    total = sum(obj.shaped_reward(a, b, 0) for a, b in zip(states, states[1:]))
    assert total == pytest.approx(obj.phi(states[-1], 0) - obj.phi(states[0], 0))
    assert obj.phi(states[-1], 0) == pytest.approx(obj.payoff(states[-1], 0))


def test_fit_recovers_final_edge_and_corrections():
    rng = np.random.default_rng(0)
    true = _obj(final_scale=2.5)
    final_samples = []
    for _ in range(3000):
        share = rng.uniform(0.03, 0.6)
        tbb = rng.uniform(80, 300)
        p = true.final_win(share, tbb)
        rest = (1 - share) / 5
        stacks = tuple(int(x * 100000) for x in [share] + [rest] * 5)
        st = O.TourneyState(stacks, int(round(sum(stacks) / tbb)), advance=2, final=True)
        final_samples.append((st, 0, float(rng.random() < p)))
    fitted = SixMaxTourney(final_scale=0.0, hu_scale=1.0, hu_ref_total_bb=200.0).fit([], final_samples)
    assert fitted.final_scale == pytest.approx(2.5, abs=0.6)
    # first-round payoffs that depend on the bubble beyond the base: the correction learns it
    samples = []
    for _ in range(3000):
        alive = int(rng.integers(4, 7))
        stacks = [int(x) for x in rng.integers(2000, 30000, size=alive)] + [0] * (6 - alive)
        st = O.TourneyState(tuple(stacks), 400, advance=3, final=False, extra={"field_chips": 120000})
        base = fitted.base(st, 0)
        bubble = features(st, 0)[0]
        p = 1 / (1 + np.exp(-(np.log(base / (1 - base)) - 0.8 * bubble)))
        samples.append((st, 0, float(rng.random() < p)))
    refit = fitted.fit(samples)
    assert refit.coef_table[1] < -0.3  # bubble weight
    assert soft_log_loss(refit, samples) < soft_log_loss(fitted, samples)


def test_serialization_round_trip():
    obj = _obj(final_scale=1.7, coef_table=np.arange(len(FEATURES) + 1) / 10.0)
    back = O.from_dict(obj.to_dict())
    assert isinstance(back, SixMaxTourney)
    st = O.TourneyState((12000, 9000, 0, 15000, 0, 24000), 300, advance=3, final=False,
                        extra={"field_chips": 120000})
    assert back.potential(st, 3) == pytest.approx(obj.potential(st, 3))
    assert back.hu.scale == pytest.approx(1.0)


def test_sample_episode_kinds():
    rng = np.random.default_rng(1)
    kinds = set()
    for _ in range(300):
        ep = sample_episode(rng)
        kinds.add(ep["kind"])
        assert 4 <= len(ep["stacks"]) <= 6
        assert ep["field_chips"] >= sum(ep["stacks"])
        if ep["kind"] == "first_round":
            assert not ep["final"] and ep["advance"] in (2, 3) and set(ep["stacks"]) == {START_STACK}
        else:
            assert ep["final"] and ep["advance"] == 2
        if ep["kind"] == "final":
            assert ep["field_chips"] == sum(ep["stacks"]) and ep["start_level"] >= 3
    assert kinds == {"first_round", "final", "single_table"}
    pool = [([30000, 20000, 10000, 25000, 15000, 20000], 7)]
    ep = next(e for e in (sample_episode(rng, pool) for _ in range(100)) if e["kind"] == "final")
    assert ep["stacks"] == pool[0][0] and ep["start_level"] == 7


def test_play_table_stops_and_conserves_chips():
    bots = _field_bots(["znit", "zreg", "zstation", "pop_lag", "pop_maniac"], 3)
    stacks = [30000, 12000, 8000, 40000, 30000]
    r = play_table(bots, stacks, 6, 3, seed=12)
    assert sum(1 for x in r["end"] if x > 0) <= 3
    assert sum(r["end"]) == sum(stacks)
    assert r["boundaries"][0] == (tuple(stacks), blinds(6)[1])
    assert len(r["boundaries"]) == r["hands"]
    assert all(e == 0 for e in r["errors"])
    for k, (_, bb) in enumerate(r["boundaries"]):
        assert bb == blinds(level_at(6, k + 1))[1]
