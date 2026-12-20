# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.objective import (MatchWin, TourneyState, allin_outcomes, from_dict, log_loss,  # noqa: E402
                                win_prob)


def test_match_win_payoff_and_phi():
    obj = MatchWin(scale=2.0, ref_total_bb=200)
    mid = TourneyState((1000, 1000), 10)
    assert not mid.done
    assert 0.5 < obj.phi(mid, 0) < 1.0  # an edge makes an even share worth more than half
    won = TourneyState((2000, 0), 50)
    assert won.done and obj.phi(won, 0) == 1.0 and obj.phi(won, 1) == 0.0


def test_shaped_rewards_telescope_to_payoff():
    obj = MatchWin(scale=1.5, ref_total_bb=200)
    path = [TourneyState((1000, 1000), 10), TourneyState((1300, 700), 10), TourneyState((600, 1400), 20),
            TourneyState((0, 2000), 20)]
    total = sum(obj.shaped_reward(a, b, 0) for a, b in zip(path, path[1:]))
    assert abs(total - (0.0 - obj.phi(path[0], 0))) < 1e-12


def test_zero_edge_is_chip_share():
    assert abs(float(win_prob(0.3, 0.0)) - 0.3) < 1e-9
    obj = MatchWin(scale=0.0, ref_total_bb=200)
    assert abs(obj.phi(TourneyState((300, 700), 10), 0) - 0.3) < 1e-9


def test_allin_outcomes_and_expected_phi():
    out = allin_outcomes((600, 1000), (600, 1000), (0, 1), 0.25)
    (pa, sa), (pb, sb) = out
    assert (pa, pb) == (0.25, 0.75)
    assert sa == (1200, 400) and sb == (0, 1600)
    obj = MatchWin(scale=1.0, ref_total_bb=200)
    states = [(p, TourneyState(s, 10)) for p, s in out]
    e = obj.expected_phi(states, 0)
    assert abs(e - (0.25 * obj.phi(states[0][1], 0))) < 1e-12


def test_fit_recovers_edge_direction():
    rng = np.random.default_rng(0)
    true = MatchWin(scale=4.0, ref_total_bb=200)
    samples = []
    for _ in range(3000):
        s = rng.uniform(0.05, 0.95)
        st = TourneyState((int(2000 * s), 2000 - int(2000 * s)), 10)
        y = float(rng.random() < true.potential(st, 0))
        samples.append((st, 0, y))
    fitted = MatchWin(scale=0.0, ref_total_bb=200).fit(samples)
    assert 2.5 < fitted.scale < 5.5
    assert log_loss(fitted, samples) <= log_loss(MatchWin(scale=0.0, ref_total_bb=200), samples)


def test_round_trip():
    obj = MatchWin(scale=1.25, ref_total_bb=150)
    back = from_dict(obj.to_dict())
    assert isinstance(back, MatchWin) and back.scale == 1.25 and back.ref_total_bb == 150
