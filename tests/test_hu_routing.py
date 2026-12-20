# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A separate heads-up policy plays hands dealt to two players and only those."""

import shutil
import sys
from pathlib import Path

import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS = HOLDEM / "bot" / "models"


@pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")
def test_heads_up_hands_use_the_heads_up_policy(tmp_path):
    from bot import TransformerBot
    from field.styles import make
    from sim.harness import play_match

    hu = tmp_path / "hu"
    hu.mkdir()
    shutil.copy(MODELS / "policy.npz", hu / "policy.npz")
    bot = TransformerBot(summary=False, solver=False, pushfold_bb=0, hu_models=hu, seed=1)
    # three players until someone busts, then heads-up hands
    play_match([bot, make("tag", 2), make("station", 3)], seed=4, starting_stack=1000, small_blind=5,
               big_blind=10, max_hands=120)
    assert bot.stats["hu_policy"] > 0 and bot.stats["hu_policy"] < bot.stats["decisions"]
    # without hu_models (and no models/hu), no hand is routed
    plain = TransformerBot(summary=False, solver=False, seed=1)
    assert plain.hu_policy is None
