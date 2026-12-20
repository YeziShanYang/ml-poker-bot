# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""nlhe.safe_resolve: the safe river re-solve gives no opponent combo more than the blueprint does."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _river_spot(facing, seed=0):
    from chipzen import GameState
    from nlhe.engine import Hand
    from nlhe.obs import observe
    deck = list(np.random.default_rng(seed).permutation(52))
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck)
    hand.act(0, "call")
    hand.act(1, "check")
    for _ in range(2):  # flop and turn checked through; seat 1 acts first after the flop
        hand.act(1, "check")
        hand.act(0, "check")
    if facing:
        hand.act(1, "raise", 15)
    hero = 0 if facing else 1
    gs = GameState.from_turn_request(hand.request(hero), your_seat=hero, dealer_seat=0)
    return hand, observe(gs, 10)


def _toy_policy(o, holes):
    """Bets and calls more with stronger hands: a deliberately crude blueprint."""
    from nlhe import cards as C
    from nlhe import evaluator as E
    from nlhe.features import legal_mask
    v = E.combo_values(list(o.board))
    s = np.array([v[C.COMBO_INDEX[int(a), int(b)]] for a, b in holes], dtype=float)
    x = np.clip(s / float(9 << 20), 0.0, 1.0)  # a fixed scale, so a hole's answer does not depend on the batch
    logits = np.stack([-3 * x, 0 * x, 3 * x - 2, 4 * x - 3, 2 * x - 1, 6 * x - 5.5, -3 + 0 * x], axis=1)
    z = np.where(legal_mask(o)[None, :7], logits, -np.inf)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    p = z / z.sum(axis=1, keepdims=True)
    p = np.where(p >= 0.03, p, 0.0)
    return p / p.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("facing", [False, True])
@pytest.mark.parametrize("gadget", ["maxmargin", "resolve"])
def test_resolve_is_no_more_exploitable_than_the_blueprint(facing, gadget):
    from nlhe import cards as C
    from nlhe.safe_resolve import SafeResolve
    hand, o = _river_spot(facing)
    ours = np.where(C.blocked_mask(list(o.board)), 0.0, 1.0)
    sr = SafeResolve(o, hand, ours, _toy_policy, 7)
    assert sr.nodes_scored >= 1
    out = sr.run(gadget, iterations=300)
    m = out["margin"][out["covered"]]
    assert m.min() > -0.01 * o.pot  # safe up to convergence
    assert m.mean() > 0  # the crude blueprint leaves room, and the re-solve takes some of it
    assert np.allclose(out["strategy"].sum(axis=0), 1.0)


def test_blueprint_root_is_the_policy_on_the_tree():
    from nlhe import cards as C
    from nlhe.safe_resolve import SafeResolve, edge_map
    hand, o = _river_spot(False)
    ours = np.where(C.blocked_mask(list(o.board)), 0.0, 1.0)
    sr = SafeResolve(o, hand, ours, _toy_policy, 7)
    root = sr.blueprint_root()
    live = np.flatnonzero(ours > 0)[:50]
    p = _toy_policy(o, C.COMBOS[live])
    edges = edge_map(sr.base, 0, o, 7)
    want = np.zeros((root.shape[0], len(live)))
    for a in range(7):
        if edges[a] >= 0:
            want[edges[a]] += p[:, a]
    assert np.allclose(root[:, live], want, atol=1e-6)


def test_resolve_gadget_needs_positive_weights():
    from nlhe import cards as C
    from nlhe.safe_resolve import SafeResolve
    hand, o = _river_spot(True)
    ours = np.where(C.blocked_mask(list(o.board)), 0.0, 1.0)
    sr = SafeResolve(o, hand, ours, _toy_policy, 7)
    w = np.ones(C.N_COMBOS)
    w[np.flatnonzero(ours)[0]] = 0.0
    with pytest.raises(ValueError):
        sr.run("resolve", weights=w, iterations=5)
