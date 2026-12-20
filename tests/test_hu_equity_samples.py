# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The heads-up policy reads with its own equity deal count when its folder or the caller sets one,
and with the main count otherwise."""

import json
import shutil
import sys
from pathlib import Path

import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS = HOLDEM / "bot" / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")


def _hu_folder(tmp_path, config=None):
    hu = tmp_path / "hu"
    hu.mkdir()
    shutil.copy(MODELS / "policy.npz", hu / "policy.npz")
    if config is not None:
        (hu / "config.json").write_text(json.dumps(config))
    return hu


def test_default_keeps_one_deal_count(tmp_path):
    from bot import EQUITY_SAMPLES, TransformerBot
    bot = TransformerBot(summary=False, solver=False, hu_models=_hu_folder(tmp_path), seed=1)
    assert bot.equity_samples == bot.hu_equity_samples == EQUITY_SAMPLES
    assert bot.policy.equity_samples == bot.hu_policy.equity_samples == EQUITY_SAMPLES


def test_folder_config_and_argument(tmp_path):
    from bot import TransformerBot
    hu = _hu_folder(tmp_path, {"equity_samples": 2000})
    bot = TransformerBot(summary=False, solver=False, hu_models=hu, equity_samples=8000, seed=1)
    assert (bot.policy.equity_samples, bot.hu_policy.equity_samples) == (8000, 2000)
    bot = TransformerBot(summary=False, solver=False, hu_models=hu, equity_samples=8000, hu_equity_samples=500, seed=1)
    assert bot.hu_policy.equity_samples == 500


def test_reads_use_the_deciding_policys_count(tmp_path, monkeypatch):
    import bot as bot_module
    from field.styles import make
    from sim.harness import play_match

    seen = []
    real = bot_module.read_batch

    def spy(model, items, rng, adjust=None, samples=0):
        seen.append((len(items[0][0].live), samples))
        return real(model, items, rng, adjust=adjust, samples=samples)

    monkeypatch.setattr(bot_module, "read_batch", spy)
    hu = _hu_folder(tmp_path, {"equity_samples": 100})
    b = bot_module.TransformerBot(summary=False, solver=False, pushfold_bb=0, hu_models=hu, equity_samples=300, seed=1)
    play_match([b, make("tag", 2), make("station", 3)], seed=4, starting_stack=1000, small_blind=5,
               big_blind=10, max_hands=120)
    assert {s for n, s in seen if n == 2} == {100}
    assert {s for n, s in seen if n > 2} == {300}
