# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Jam/fold equilibrium, its use in the bot, and the all-in luck adjustment."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.pushfold import PushFold  # noqa: E402
from sim.luck import allin_luck  # noqa: E402
from training.build_pushfold import (DEPTHS, class_equity, exploitability, pair_counts,  # noqa: E402
                                     solve)

CLASS = {C.class_name(i): i for i in range(169)}


@pytest.fixture(scope="module")
def equity():
    eq, _ = class_equity(400, 1, 3)
    return eq


def test_pair_counts():
    counts = pair_counts()
    assert counts.sum() == 1326 * 1225
    assert np.array_equal(counts, counts.T)
    assert counts[CLASS["AA"], CLASS["AA"]] == 6  # one way to split the four aces into two pairs, x6 orders
    assert counts[CLASS["AKs"], CLASS["AKo"]] == 4 * 6  # each suited AK leaves six offsuit AK combos


def test_equity_table(equity):
    assert np.allclose(equity + equity.T, 1.0)
    assert 0.78 < equity[CLASS["AA"], CLASS["KK"]] < 0.86
    assert equity[CLASS["72o"], CLASS["AA"]] < 0.2


def test_solve_is_an_equilibrium(equity):
    counts = pair_counts()
    w = counts.sum(1) / counts.sum()
    shares = []
    for depth in (4.0, 10.0, 20.0):
        jam, call = solve(equity, counts, depth, iterations=1500)
        e_sb, e_bb = exploitability(jam, call, equity, counts, depth)
        assert e_sb < 2e-3 and e_bb < 2e-3
        shares.append(w @ jam)
        assert jam[CLASS["AA"]] > 0.99 and call[CLASS["AA"]] > 0.99
    assert shares[0] > shares[1] > shares[2]  # ranges tighten as stacks deepen
    assert 0.5 < shares[1] < 0.66


def _table(tmp_path):
    jam = np.zeros((len(DEPTHS), 169), dtype=np.float32)
    call = np.zeros((len(DEPTHS), 169), dtype=np.float32)
    jam[:, CLASS["AA"]] = 1.0
    call[:, CLASS["AA"]] = 1.0
    path = tmp_path / "pf.npz"
    np.savez(path, depths=DEPTHS, jam=jam, call=call)
    return path


def _obs(hand, seat):
    msg = hand.request(seat, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=seat, dealer_seat=hand.dealer), hand.bb)


def _hand(stack_bb, hole, seat):
    others = [c for c in range(52) if c not in hole]
    deck = list(hole) + others if seat == 0 else others[:2] + list(hole) + others[2:]
    return Hand([stack_bb * 10, stack_bb * 10], 0, 5, 10, 0, deck, 1)


def test_pushfold_spots(tmp_path):
    pf = PushFold(_table(tmp_path), max_bb=12)
    aces = (C.parse("As"), C.parse("Ah"))
    rng = np.random.default_rng(0)
    h = _hand(10, aces, 0)
    assert pf.spot(_obs(h, 0)) == ("jam", 10.0)
    assert pf.decide(_obs(h, 0), rng) == 5  # all in
    assert pf.spot(_obs(_hand(20, aces, 0), 0)) is None  # deeper than max_bb
    assert pf.spot(_obs(h, 0), ante=1) is None
    h = _hand(10, aces, 1)
    h.act(0, "raise", h.request_state(0)[1]["max_raise"])
    assert pf.spot(_obs(h, 1)) == ("call", 10.0)
    assert pf.decide(_obs(h, 1), rng) == 1  # call
    h = _hand(10, aces, 1)
    h.act(0, "raise", 20)  # a min-raise is not covered by the jam/fold game
    assert pf.spot(_obs(h, 1)) is None
    h = _hand(10, aces, 1)
    h.act(0, "call", 0)  # nor is a limp
    assert pf.spot(_obs(h, 1)) is None
    trash = (C.parse("7c"), C.parse("2d"))
    assert pf.decide(_obs(_hand(10, trash, 0), 0), rng) == 0  # fold


def test_allin_luck_is_realized_minus_expected():
    aces, kings = (C.parse("As"), C.parse("Ah")), (C.parse("Ks"), C.parse("Kh"))
    rest = [c for c in range(52) if c not in aces + kings]
    blanks = [C.parse(x) for x in ("2c", "3d", "8c", "9d", "Jc")]  # no king, no flush or straight
    deck = list(aces) + list(kings) + blanks + [c for c in rest if c not in blanks]
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck, 1)
    hand.act(0, "raise", hand.request_state(0)[1]["max_raise"])
    hand.act(1, "call", 0)
    assert hand.done and hand.stacks == [2000, 0]
    luck = allin_luck(hand, np.random.default_rng(0))
    assert luck[0] == pytest.approx(-luck[1])
    assert 0.12 * 2000 < luck[0] < 0.22 * 2000  # aces were about 82% to win the 2,000 pot
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck, 1)
    hand.act(0, "fold", 0)
    assert allin_luck(hand, np.random.default_rng(0)) == {}
