# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Blueprints at several stack depths: the trainer's tree at a given depth, and CfrBot
playing the blueprint nearest each hand's effective stack."""

from pathlib import Path

import numpy as np
import pytest

from field import cfr_bot
from field import cfr_train as T
from sim import harness


def test_grid_at_100_matches_the_original():
    old = np.array([2.0 * 1.12 ** i for i in range(46) if 2.0 * 1.12 ** i < 192] + [200.0])
    assert np.array_equal(T.make_grid(100), old)
    assert np.array_equal(T.GRID, old)
    assert T.Tree().n == T.Tree(stack=100).n == 5314


def test_tree_at_20_bb():
    tree = T.Tree(stack=20)
    assert tree.grid[-1] == 40.0 and tree.grid[-2] < 0.96 * 40
    # nobody can win or lose more than the stack
    assert max(abs(c) for c, k in zip(tree.const, tree.kind) if k in (2, 3)) <= 20.0 + 1e-9
    root = tree.root
    labels = tree.labels[root]
    assert labels[0] == "F" and labels[-1] == "A"
    # street roots start below the all-in pot, and none is at the top bin
    assert all(tree.grid[b] < 40.0 for (_, b) in tree.roots)
    assert tree.n < T.Tree().n


def test_pot_from_spr_inverts_at_any_depth():
    for stack in (15.0, 40.0, 100.0):
        for pot in (2.0, 6.0, 20.0):
            spr = (stack - pot / 2) / pot
            assert abs(T.pot_from_spr(spr, stack) - pot) < 1e-9
    assert T.depth_tag(20) == "s020" and T.depth_tag(100) == "s100"


# ---------------------------------------------------------------------- the bot
BLUEPRINT = Path(__file__).resolve().parents[1] / "field" / "cfr_data" / "blueprint.npz"
needs_blueprint = pytest.mark.skipif(not BLUEPRINT.exists(),
                                     reason="blueprint not present; field/cfr_train.py builds it")


def _data_dir(tmp_path, depths=(15,)):
    """A data directory with the main blueprint and uniform blueprints at `depths`: every
    action equally likely, so a depth's tree is easy to recognise in the bot's play."""
    (tmp_path / "blueprint.npz").symlink_to(BLUEPRINT)
    main = np.load(BLUEPRINT)
    k = int(main["k"])
    T.configure(k)
    for d in depths:
        tree = T.Tree(stack=d)
        table = np.zeros((tree.n_info, T.AMAX), np.float16)
        for i in range(tree.n):
            if tree.kind[i] < 2:
                table[tree.base[i]:tree.base[i] + T.NB[tree.street[i]], :tree.nact[i]] = 1.0 / tree.nact[i]
        np.savez_compressed(tmp_path / f"blueprint_{T.depth_tag(d)}.npz", table=table,
                            seen=np.ones(tree.n_info, bool), iters=1, n_nodes=tree.n, n_info=tree.n_info,
                            k=k, stack=float(d), flop=main["flop"], turn=main["turn"])
    return tmp_path


def _facing_shove(depth, cls_name="72o"):
    from sim.cfr_shortstack import NAMES, spot_state
    return spot_state(NAMES.index(cls_name), depth, "call")[0]


def _p_call(bot, state):
    return sum(p for a, p in bot.action_probs(state) if a.action == "call")


def test_nearest_depth_and_hand_big_blind():
    entries = [{"stack": 15.0}, {"stack": 40.0}, {"stack": 100.0}]
    pick = lambda bb: cfr_bot.nearest_depth(entries, bb)["stack"]  # noqa: E731
    assert pick(5) == 15 and pick(24) == 15 and pick(25) == 40 and pick(63) == 40
    assert pick(64) == 100 and pick(400) == 100
    hist = [{"action": "post_small_blind", "amount": 20}, {"action": "post_big_blind", "amount": 40}]
    assert cfr_bot.hand_big_blind(hist, 10) == 40
    short = [{"action": "post_small_blind", "amount": 20}, {"action": "post_big_blind", "amount": 7}]
    assert cfr_bot.hand_big_blind(short, 10) == 40
    assert cfr_bot.hand_big_blind([], 10) == 10


@needs_blueprint
def test_bot_plays_the_nearest_depth(tmp_path):
    data = _data_dir(tmp_path)
    entries = cfr_bot.blueprints(data)
    assert [e["stack"] for e in entries] == [15.0, 100.0]
    assert cfr_bot.shared(data)["stack"] == 100.0
    multi = cfr_bot.make(seed=0, data=data, search=False)
    single = cfr_bot.make(seed=0, data=data, search=False, depths=False)
    # 72o facing a 12 bb shove: the uniform 15 bb tree calls half the time, the 100 bb tree folds
    state = _facing_shove(12)
    assert abs(_p_call(multi, state) - 0.5) < 1e-6
    assert _p_call(single, state) == 0.0
    assert multi.S["stack"] == 15.0 and single.S["stack"] == 100.0
    # at 80 bb both play the main blueprint
    state = _facing_shove(80)
    assert _p_call(multi, state) == _p_call(single, state) == 0.0
    assert multi.S["stack"] == 100.0


@needs_blueprint
def test_depths_follow_the_rising_blinds(tmp_path):
    # 45 bb at the start (the 40 bb tree), the blinds rising every 10 hands, river search on
    data = _data_dir(tmp_path, depths=(15, 40))
    bots = [cfr_bot.make(seed=1, data=data), cfr_bot.make(seed=2, data=data, depths=False)]
    out = harness.play_match(bots, seed=5, starting_stack=450, small_blind=5, big_blind=10, max_hands=40,
                             escalate_every=10, levels=harness.CHIPZEN_LEVELS)
    assert out["errors"] == [0, 0] and bots[0].errors == 0 and bots[1].errors == 0
    assert 40 in bots[0].depth_counts and bots[1].depth_counts == {}
    assert set(bots[0].depth_counts) <= {15, 40, 100}


@needs_blueprint
def test_only_the_main_blueprint_plays_as_before(tmp_path):
    (tmp_path / "blueprint.npz").symlink_to(BLUEPRINT)
    played = []
    for depths in (True, False):
        # no river search: its time budget makes the number of solver iterations vary
        bots = [cfr_bot.make(seed=3, data=tmp_path, depths=depths, search=False),
                cfr_bot.make(seed=4, data=tmp_path, search=False)]
        m = harness.play_match(bots, seed=9, starting_stack=400, small_blind=5, big_blind=10, max_hands=30,
                               record=True)
        played.append([r["history"] for r in m["hand_records"]])
    assert played[0] == played[1]
