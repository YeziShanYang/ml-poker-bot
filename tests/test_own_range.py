# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""nlhe.own_range: our heads-up range by Bayes over our own pipeline."""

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


@pytest.fixture(scope="module")
def hand():
    """One recorded hand that reached the flop: (bot, our decision rows, final history)."""
    from sim.harness import play_match
    from sim.river_diag import Recorder, make_bot
    bots = [make_bot(MODELS, 5, 200), make_bot(MODELS, 6, 200)]
    recs = [Recorder(b) for b in bots]
    m = play_match(bots, seed=33, starting_stack=1000, small_blind=5, big_blind=10, max_hands=40, record=True)
    for r in m["hand_records"]:
        rows = [row for row in recs[0].rows if row["hand"] == r["n"]]
        if any(row["o"].street >= 1 for row in rows):
            return bots[0], rows, r["history"]
    pytest.skip("no hand reached the flop")


def _sent(entry):
    from nlhe.own_range import sent_key
    return sent_key(entry["action"], entry["amount"])


def _observe(rng, bot, row, history, deadline=None):
    rng.observe_policy(bot.policy, row["o"], _sent(history[len(row["o"].history)]), row["opponent"], row["seats"],
                       bot.range_model, row["memory"], row["calib"], row["fourbets"], np.random.default_rng(0),
                       deadline)


def test_range_keeps_our_hand_and_narrows(hand):
    from nlhe import cards as C
    from nlhe.own_range import OwnRange
    bot, rows, history = hand
    rng = OwnRange(samples=64)
    rng.reset("h")
    for row in rows:
        _observe(rng, bot, row, history)
    o = rows[-1]["o"]
    w = rng.weights(o.board, o.hole)
    k = C.COMBO_INDEX[o.hole[0], o.hole[1]]
    assert w[k] > 0 and rng.complete
    assert np.all(w[C.blocked_mask(list(o.board))] == 0)
    assert w.max() / w[w > 0].min() > 2  # the betting says something about our hand


def test_deadline_leaves_unscored_combos_alone(hand):
    from nlhe.own_range import OwnRange
    bot, rows, history = hand
    row = next(r for r in rows if r["o"].street >= 1)
    full, cut = OwnRange(samples=64), OwnRange(samples=64)
    _observe(full, bot, row, history)
    _observe(cut, bot, row, history, deadline=0.0)  # already passed: only the first chunk is scored
    assert not cut.complete
    assert (cut.w == 1.0).sum() > (full.w == 1.0).sum()


def test_strategy_column_multiplies_in_with_a_floor():
    from nlhe import cards as C
    from nlhe.own_range import FLOOR, OwnRange
    rng = OwnRange()
    col = np.zeros(C.N_COMBOS)
    col[:10] = 0.5
    rng.observe_strategy(col)
    assert np.allclose(rng.w[:10], 0.5) and np.allclose(rng.w[10:], FLOOR)
    rng.reset("new hand")
    assert np.all(rng.w == 1.0)


@pytest.mark.parametrize("mode", ["exact", "estimate", "safe"])
def test_bot_with_river_resolve_plays_heads_up(mode):
    from bot import TransformerBot
    from field.styles import make
    from sim.harness import play_match
    bot = TransformerBot(models=MODELS, seed=1, solver=True, fixed_work=True, summary=False, query=False,
                         equity_samples=64, tournament=False, tournament_table=False, river_ranges=mode)
    out = play_match([bot, make("tag", 2)], seed=8, starting_stack=1000, small_blind=5, big_blind=10, max_hands=40)
    s = bot.stats
    assert out["errors"][0] == 0 and s["errors"] == 0 and s["solver_failed"] == 0
    assert s["solver_used"] > 0
    assert (bot.own_range is not None) == (mode != "estimate")
    if mode == "safe":
        assert bot.safe_gadget == "maxmargin" and "margin_min_bb" in bot.river.last
    if mode == "exact":
        assert bot.river_fractions == (0.33, 0.75, 1.25, 2.0) and not bot.river_exploit
