# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""EhsBot: legal actions, no exceptions, and a decision-time bound."""

import numpy as np
from chipzen import Action, Bot, GameState

from field import ehs_bot
from field.styles import make
from sim import harness


class Checked(Bot):
    """Wraps the EHS bot, recording every decision and whether it was legal."""

    def __init__(self, seed):
        self.inner = ehs_bot.make(seed=seed)
        self.illegal = []
        self.raised = []
        self.times = []

    def on_match_start(self, info):
        self.inner.on_match_start(info)

    def on_round_result(self, message):
        self.inner.on_round_result(message)

    def decide(self, state):
        import time
        t = time.perf_counter()
        action = self.inner.decide(state)
        self.times.append((time.perf_counter() - t) * 1000)
        kind = action.action
        if kind not in state.valid_actions:
            self.illegal.append((kind, state.valid_actions))
        elif kind == "raise":
            self.raised.append(1)
            if not state.min_raise <= action.amount <= state.max_raise:
                # A short all-in below the minimum is only legal at max_raise.
                if action.amount != state.max_raise:
                    self.illegal.append((kind, action.amount, state.min_raise, state.max_raise))
        return action


def _play(opponents, seed, hands):
    me = Checked(seed)
    bots = [me] + [make(n, seed + i) for i, n in enumerate(opponents)]
    out = harness.play_match(bots, seed=seed, starting_stack=1000, small_blind=5, big_blind=10, max_hands=hands)
    return me, out


def test_headsup_legal():
    for seed, opp in enumerate(["tag", "lag", "station", "maniac", "nit"]):
        me, out = _play([opp], seed, 60)
        assert not me.illegal, me.illegal[:3]
        assert out["errors"][0] == 0


def test_six_max_legal():
    for seed in range(2):
        me, out = _play(["rival", "tag", "lag", "station", "nit"], seed, 60)
        assert not me.illegal, me.illegal[:3]
        assert out["errors"][0] == 0
        assert me.raised


def test_decision_time():
    me, _ = _play(["rival", "tag", "lag", "station", "nit"], 7, 80)
    assert float(np.mean(me.times)) < 15
    assert max(me.times) < 500


def test_exception_falls_back():
    bot = ehs_bot.make()
    state = GameState(phase="flop", hole_cards=["Zz", "Kd"], board=["Qs", "Jh", "2c"], pot=40, your_stack=500,
                      opponent_stacks=[500], your_seat=0, dealer_seat=0, to_call=0, min_raise=10,
                      max_raise=500, valid_actions=["check", "raise"], action_history=[])
    assert bot.decide(state).action in ("check", "fold")  # unparseable card: falls back to check
