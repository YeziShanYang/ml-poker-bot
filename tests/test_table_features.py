# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Table features: who is still to act, callers, all-ins, stacks and postflop order."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe.engine import Hand  # noqa: E402
from nlhe.features import F_STATE, F_TABLE, TABLE_START, state_vector, table_features  # noqa: E402
from nlhe.obs import observe  # noqa: E402


def _obs(hand, seat):
    msg = hand.request(seat, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=seat, dealer_seat=hand.dealer), hand.bb)


def test_six_max_limp_raise_call():
    hand = Hand([1000] * 6, 0, 5, 10, 0, list(range(52)), 1)  # button 0, blinds 1 and 2
    assert hand.actor == 3
    assert hand.act(3, "call", 0)        # limp
    assert hand.act(4, "raise", 30)
    assert hand.act(5, "fold", 0)
    assert hand.act(0, "call", 0)        # calls the raise
    o = _obs(hand, 1)                    # small blind to act
    f = table_features(o)
    assert f[0] == pytest.approx(2 / 5)  # big blind (has not acted) and the limper (faces the raise)
    assert f[1] == 0.0
    assert f[2] == pytest.approx(1 / 5)  # the button called the raise; the earlier limp no longer counts
    assert f[3] == 0.0
    assert f[4] == pytest.approx(f[5])   # nobody has lost chips beyond this street's bets
    assert f[6] == pytest.approx(4 / 5)  # the small blind acts first after the flop
    assert f[7] == 0.0
    v = state_vector(o, 0.5, 0.5)
    assert len(v) == F_STATE and np.array_equal(v[TABLE_START:TABLE_START + F_TABLE], f)


def test_heads_up_big_blind_after_a_limp_closes_the_street():
    hand = Hand([1000, 400], 0, 5, 10, 0, list(range(52)), 1)
    assert hand.act(0, "call", 0)        # button limps
    o = _obs(hand, 1)
    f = table_features(o)
    assert f[0] == 0.0 and f[1] == 1.0   # checking ends the street
    assert f[2] == pytest.approx(1 / 5)
    assert f[6] == pytest.approx(1 / 5) and f[7] == 0.0  # the button acts after us on later streets


def test_all_in_opponent():
    hand = Hand([1000, 1000, 200], 0, 5, 10, 0, list(range(52)), 1)  # seat 2 is the big blind
    assert hand.actor == 0
    assert hand.act(0, "raise", 30)
    assert hand.act(1, "fold", 0)
    assert hand.act(2, "raise", 200)     # all in
    o = _obs(hand, 0)
    f = table_features(o)
    assert f[3] == pytest.approx(1 / 5)
    assert f[0] == 0.0                   # an all-in player cannot act again
    assert f[7] == 1.0                   # the button acts last after the flop
