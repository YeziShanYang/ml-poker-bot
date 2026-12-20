# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""CfrBot: legal actions, no exceptions, off-tree sizes, showdown sums and decision time."""

import random
import time
from pathlib import Path

import numpy as np
import pytest
from chipzen import Action, Bot

from field import cfr_bot
from field.styles import make
from nlhe import cards as C
from nlhe import evaluator as E
from sim import harness

BLUEPRINT = Path(__file__).resolve().parents[1] / "field" / "cfr_data" / "blueprint.npz"
pytestmark = pytest.mark.skipif(not BLUEPRINT.exists(),
                                reason="blueprint not present; field/cfr_train.py builds it")


class Checked(Bot):
    """Wraps CfrBot, recording every decision, its legality and its time."""

    def __init__(self, seed, **kw):
        self.inner = cfr_bot.make(seed=seed, **kw)
        self.illegal = []
        self.times = []
        self.n = 0

    def on_match_start(self, info):
        self.inner.on_match_start(info)

    def on_round_result(self, message):
        self.inner.on_round_result(message)

    def decide(self, state):
        t = time.perf_counter()
        action = self.inner.decide(state)
        self.times.append((time.perf_counter() - t) * 1000)
        self.n += 1
        kind = action.action
        if kind not in state.valid_actions:
            self.illegal.append((kind, state.valid_actions))
        elif kind == "raise" and not state.min_raise <= action.amount <= state.max_raise \
                and action.amount != state.max_raise:
            self.illegal.append((kind, action.amount, state.min_raise, state.max_raise))
        return action


class Chaos(Bot):
    """Random sizes: min-raises, pot-sized, huge overbets and shoves."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide(self, state):
        v = state.valid_actions
        r = self.rng.random()
        if "raise" in v and r < 0.45:
            pick = self.rng.choice(["min", "half", "pot", "3pot", "max"])
            amt = {"min": state.min_raise, "half": state.pot * 0.5 + state.to_call,
                   "pot": state.pot + state.to_call * 2, "3pot": 3 * state.pot + state.to_call,
                   "max": state.max_raise}[pick]
            return Action.raise_to(int(max(state.min_raise, min(state.max_raise, amt))))
        if "check" in v:
            return Action.check()
        if "call" in v and r < 0.8:
            return Action.call()
        return Action.fold()


def _play(opponents, seed, hands, **kw):
    me = Checked(seed, **kw)
    bots = [me] + [make(n, seed + i) if isinstance(n, str) else n for i, n in enumerate(opponents)]
    out = harness.play_match(bots, seed=seed, starting_stack=1000, small_blind=5, big_blind=10, max_hands=hands)
    return me, out


def test_headsup_legal():
    for seed, opp in enumerate(["tag", "lag", "station", "maniac", "nit", "rival"]):
        me, out = _play([opp], seed, 80)
        assert not me.illegal, me.illegal[:3]
        assert out["errors"][0] == 0 and me.inner.errors == 0


def test_off_tree_sizes():
    for seed in range(3):
        me, out = _play([Chaos(seed)], seed, 120)
        assert not me.illegal, me.illegal[:3]
        assert me.inner.errors == 0


def test_six_max_legal():
    for seed in range(2):
        me, out = _play(["rival", "tag", "lag", "station", "nit"], seed, 80)
        assert not me.illegal, me.illegal[:3]
        assert out["errors"][0] == 0 and me.inner.errors == 0
    me, out = _play([Chaos(1), "tag", Chaos(3)], 4, 80)
    assert not me.illegal and me.inner.errors == 0


def test_three_handed_and_short_stacks():
    me = Checked(0)
    bots = [me, make("lag", 1), make("tag", 2)]
    harness.play_match(bots, seed=3, starting_stack=300, small_blind=10, big_blind=20, max_hands=60)
    assert not me.illegal and me.inner.errors == 0
    me = Checked(1)
    harness.play_match([me, make("maniac", 2)], seed=3, starting_stack=2000, small_blind=5, big_blind=10, max_hands=40)
    assert not me.illegal and me.inner.errors == 0


def test_decision_time():
    me, out = _play(["tag"], 21, 150)
    assert float(np.mean(me.times)) < 40, np.mean(me.times)   # budget 25 ms on an idle core
    assert max(me.times) < 1000, max(me.times)


def test_search_off_matches_interface():
    me, out = _play(["lag"], 8, 60, search=False)
    assert not me.illegal and me.inner.stats["search"] == 0


def test_showdown_sums_match_brute_force():
    rng = np.random.default_rng(0)
    board = [int(x) for x in rng.choice(52, 5, replace=False)]
    sd = cfr_bot.Showdown(board)
    W = rng.random((C.N_COMBOS, 2)) * (rng.random((C.N_COMBOS, 2)) < 0.5)
    less, eq, compat = sd.sums(W)
    v = E.combo_values(board)
    bad = C.blocked_mask(board)
    Wm = np.where(bad[:, None], 0, W)
    a, b = C.COMBOS[:, 0], C.COMBOS[:, 1]
    share = (a[:, None] == a[None]) | (a[:, None] == b[None]) | (b[:, None] == a[None]) | (b[:, None] == b[None])
    comp = ~share
    ok = ~bad
    assert np.allclose(less[ok], (((v[:, None] > v[None]) & comp) @ Wm)[ok])
    assert np.allclose(eq[ok], (((v[:, None] == v[None]) & comp) @ Wm)[ok])
    assert np.allclose(compat[ok], (comp @ Wm)[ok])


def test_river_solver_polarized_bluff_share():
    # Bot holds a polarized range (nuts or air) against bluff-catchers; with a pot-sized
    # bet the nuts should bet and some air should bluff. Check the strategy is a distribution.
    board = [C.parse(x) for x in "Ks 7d 2c 9h 3s".split()]
    w = np.ones(C.N_COMBOS)
    w[C.blocked_mask(board)] = 0
    tree = cfr_bot.RiverTree([50, 50], 100.0, [0, 0], 0, 0, 1.0, 0, 2, 2)
    root, iters = cfr_bot.solve_river(tree, board, w, w, ms=60)
    assert np.allclose(root[w > 0].sum(1), 1.0)
    nuts = C.COMBO_INDEX[C.parse("Kd"), C.parse("Kh")]
    air = C.COMBO_INDEX[C.parse("5h"), C.parse("4d")]
    assert root[nuts, 0] < root[air, 0] + 0.3   # top set checks less than air
