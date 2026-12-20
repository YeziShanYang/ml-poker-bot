# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The simulation-search bot plays legally, never raises, and stays inside its time budget."""

import numpy as np
import pytest

from field.styles import make
from field import sim_bot
from sim.harness import play_cash


@pytest.fixture(autouse=True)
def raise_inside_bot(monkeypatch):
    # With this set the bot re-raises instead of falling back, so a bug shows up as a harness error.
    monkeypatch.setenv("SIMBOT_DEBUG", "1")


def _times(out, seat=0):
    return np.array(out["decide_ms"][seat])


def test_heads_up_legal_and_fast(latency_checks):
    for opp in ("tag", "maniac"):
        out = play_cash([make("x:sim_bot", 1), make(opp, 2)], seed=3, hands=120)
        assert out["errors"] == [0, 0], (opp, out["errors"])
        assert out["results"].sum() == 0
        ms = _times(out)
        if latency_checks:
            assert ms.mean() < 100 and ms.max() < 1000


def test_six_max_legal_and_fast(latency_checks):
    names = ("x:sim_bot", "tag", "lag", "station", "nit", "maniac")
    bots = [make(n, i) for i, n in enumerate(names)]
    out = play_cash(bots, seed=4, hands=120)
    assert sum(out["errors"]) == 0, out["errors"]
    assert out["results"].sum() == 0
    ms = _times(out)
    if latency_checks:
        assert ms.mean() < 100 and ms.max() < 1000


def test_short_stacks_and_make():
    out = play_cash([sim_bot.make(seed=5), make("station", 6)], seed=7, hands=60, stack_bb=8)
    assert out["errors"] == [0, 0]
    assert isinstance(sim_bot.make(), sim_bot.SimBot)


def test_bad_state_falls_back(monkeypatch):
    from chipzen import GameState
    monkeypatch.delenv("SIMBOT_DEBUG", raising=False)
    bot = sim_bot.SimBot(seed=1)
    broken = GameState(phase="preflop", hole_cards=[], valid_actions=["fold", "call"])
    assert bot.decide(broken).action == "fold"
    broken = GameState(phase="preflop", hole_cards=[], valid_actions=["check", "raise"])
    assert bot.decide(broken).action == "check"
