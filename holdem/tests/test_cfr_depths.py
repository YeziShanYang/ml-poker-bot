"""Blueprints at several stack depths: the trainer's tree at a given depth."""

import numpy as np

from field import cfr_train as T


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
