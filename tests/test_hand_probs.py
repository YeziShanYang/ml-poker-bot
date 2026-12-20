# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""nlhe.hand_probs: the policy's probabilities for every candidate hole match Policy.evaluate on the hand held."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS = HOLDEM / "bot" / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "range.npz").exists(), reason="shipped weights not present")


def _exact_vs_random(hole, board, opponents, samples, rng):
    """River equity against one random hand, exactly (the bot's own estimate is Monte Carlo)."""
    from nlhe import cards as C
    from nlhe import evaluator as E
    assert len(board) == 5 and opponents == 1
    values = E.combo_values(list(board))
    live = (values >= 0) & ~C.blocked_mask(list(hole))
    mine = E.evaluate_one(list(hole) + list(board))
    return float(((values < mine) + 0.5 * (values == mine))[live].mean())


@pytest.fixture(scope="module")
def decisions():
    from nlhe import evaluator as E
    from sim.harness import play_match
    from sim.river_diag import Recorder, make_bot
    real = E.equity_vs_random

    def patched(hole, board, opponents, samples, rng):
        if len(board) == 5:
            return _exact_vs_random(hole, board, opponents, samples, rng)
        return real(hole, board, opponents, samples, rng)

    E.equity_vs_random = patched
    try:
        bots = [make_bot(MODELS, 3, 200), make_bot(MODELS, 4, 200)]
        recs = [Recorder(b) for b in bots]
        play_match(bots, seed=21, starting_stack=1000, small_blind=5, big_blind=10, max_hands=40)
    finally:
        E.equity_vs_random = real
    return [(bots[s], row) for s in (0, 1) for row in recs[s].rows]


def _probs(bot, row, holes, **kw):
    from nlhe.hand_probs import hand_probs
    return hand_probs(bot.policy, row["o"], holes, row["opponent"], row["seats"], bot.range_model, row["memory"],
                      row["calib"], row["fourbets"], np.random.default_rng(0), 200, **kw)


def test_river_matches_policy_evaluate(decisions):
    river = [(b, r) for b, r in decisions if r["o"].street == 3]
    assert river
    for bot, row in river:
        p = _probs(bot, row, [row["o"].hole], both_orders=False)[0]
        assert np.allclose(p, row["probs"], atol=1e-5)


def test_both_orders_is_the_mean_of_each_order(decisions):
    bot, row = next((b, r) for b, r in decisions if r["o"].street == 2)
    from nlhe import cards as C
    holes = C.COMBOS[~C.blocked_mask(list(row["o"].board))][:40].astype(np.int64)
    both = _probs(bot, row, holes)
    one = _probs(bot, row, holes, both_orders=False)
    other = _probs(bot, row, holes[:, ::-1], both_orders=False)
    # fresh deals per call, so equal up to the Monte Carlo noise in the flop and turn features
    assert np.abs(both - 0.5 * (one + other)).max() < 0.15
    assert np.allclose(both.sum(axis=1), 1.0)


def test_preflop_scores_each_class_once(decisions):
    from nlhe import cards as C
    bot, row = next((b, r) for b, r in decisions if r["o"].street == 0)
    p = _probs(bot, row, C.COMBOS)
    for cls in (0, 12, 90):
        rows = p[C.COMBO_CLASS == cls]
        assert np.allclose(rows, rows[0])


def test_behavior_drops_small_actions_and_renormalizes():
    from nlhe.hand_probs import behavior
    p = np.array([[0.5, 0.48, 0.02], [0.01, 0.01, 0.01]])
    b = behavior(p, 0.03)
    assert np.allclose(b[0], [0.5 / 0.98, 0.48 / 0.98, 0.0])
    assert np.allclose(b[1], [1 / 3] * 3)
