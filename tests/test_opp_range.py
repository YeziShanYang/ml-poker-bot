# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""nlhe.opp_range: the opponent's range by Bayes over the copy network, and the bot's use of it."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS = HOLDEM / "bot" / "models"
COPIES = HOLDEM / "training" / "runs" / "chipzen_clone" / "clone.npz"
pytestmark = pytest.mark.skipif(not (COPIES.exists() and (MODELS / "range.npz").exists()),
                                reason="copy network or shipped weights not present")


def _model():
    from nlhe.copy_model import CloneModel
    return CloneModel(COPIES, MODELS / "tables.npz")


def test_copy_probs_match_the_copy_bot_on_the_river():
    """On the river the copy's own equity is Monte Carlo; with it exact both agree."""
    from field.clone_bot import CloneBot, features, legal, masked_probs
    from nlhe import cards as C
    from nlhe.obs import observe
    from nlhe.opp_range import copy_probs
    from sim.harness import play_match
    model = _model()
    bot = CloneBot(model, model.bots[0], seed=3)
    seen = []
    real = bot.decide

    def decide(state):
        o = observe(state, 0)
        if len(o.board) == 5:
            seen.append((o, bot.start_bb or o.bb, bot.hand_number))
        return real(state)

    bot.decide = decide
    from field.styles import make
    play_match([bot, make("station", 4)], seed=5, starting_stack=1000, small_blind=5, big_blind=10, max_hands=30)
    assert seen
    from nlhe import evaluator as E
    for o, start_bb, hand_number in seen[:5]:
        values = E.combo_values(list(o.board))
        live = (values >= 0) & ~C.blocked_mask(list(o.hole))
        mine = E.evaluate_one(list(o.hole) + list(o.board))
        eq = float(((values < mine) + 0.5 * (values == mine))[live].mean())
        num, cls, hist = features(o, start_bb, hand_number, eq, model.pre_eq)
        want = masked_probs(model.logits(num[None], [cls], hist[None], [bot.bot])[0], legal(o))
        got = copy_probs(model, bot.bot, o, [o.hole], start_bb, hand_number, np.random.default_rng(0))[0]
        assert np.allclose(got, want, atol=1e-5)


def test_bot_reads_the_opponent_through_the_copy():
    from bot import TransformerBot
    from field.clone_bot import CloneBot
    from sim.harness import play_match
    model = _model()
    bot = TransformerBot(models=MODELS, seed=1, solver=True, fixed_work=True, summary=False, query=False,
                         equity_samples=64, tournament=False, tournament_table=False, river_opponent="copy",
                         copies=COPIES)
    assert bot.opp_range is not None
    bot.copy_keys = {"*": model.bots[0]}
    sent = []
    real = bot._decide

    def decide(state, start):
        action = real(state, start)
        if len(state.board) < 5:  # before the river the policy's choice is what goes out
            from nlhe.actions import to_chipzen
            from nlhe.obs import observe
            want = to_chipzen(observe(state, bot.big_blind), bot.last["choice"])
            sent.append(action.action == want[0] and (want[0] != "raise" or action.amount == want[1]))
        return action

    bot._decide = decide
    out = play_match([bot, CloneBot(model, model.bots[0], seed=2)], seed=9, starting_stack=1000, small_blind=5,
                     big_blind=10, max_hands=40)
    assert out["errors"][0] == 0 and bot.stats["errors"] == 0 and bot.stats["solver_failed"] == 0
    assert bot.stats["solver_used"] > 0
    assert bot.opp_range.done  # the opponent's actions were scored
    assert sent and all(sent)
