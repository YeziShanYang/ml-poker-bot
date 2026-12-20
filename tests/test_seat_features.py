# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Per-seat opponent blocks: order, dynamic facts, tendencies, and old weights unaffected."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import features as F  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402

MODELS = HOLDEM / "bot" / "models"


def _obs(hand, seat):
    msg = hand.request(seat, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=seat, dealer_seat=hand.dealer), hand.bb)


def test_order_and_dynamic_facts():
    hand = Hand([1000, 1000, 1000, 500, 1000, 1000], 0, 5, 10, 0, list(range(52)), 1)
    assert hand.act(3, "raise", 500)      # all in
    assert hand.act(4, "fold", 0)
    o = _obs(hand, 5)
    assert F.seat_order(o) == [0, 1, 2, 3, 4]
    f = F.seat_features(o)
    assert f[0, 0] == 1.0 and f[0, 1] == 1.0 and f[0, 3] == 1.0   # button: in, still to act
    assert f[3, 2] == 1.0 and f[3, 3] == 0.0                      # seat 3 is all in
    assert f[4, 1] == 0.0 and f[4, 3] == 0.0                      # seat 4 folded
    assert f[2, 5] == pytest.approx(10 / o.pot)                   # big blind's bet
    assert np.allclose(f[:, F.SEAT_DYNAMIC:], F.DEFAULT_SEAT_STATS)


def test_heads_up_uses_one_slot_and_tracked_stats():
    hand = Hand([1000, 1000], 0, 5, 10, 0, list(range(52)), 1)
    tracker = Tracker()
    tracker.update([{"seat": 1, "action": "post_small_blind", "amount": 5, "phase": "preflop"},
                    {"seat": 0, "action": "post_big_blind", "amount": 10, "phase": "preflop"},
                    {"seat": 1, "action": "fold", "amount": 0, "phase": "preflop"}])
    o = _obs(hand, 0)
    f = F.seat_features(o, tracker.seat_rows([1]))
    assert f[0, 0] == 1.0 and not f[1:].any()
    assert np.allclose(f[0, F.SEAT_DYNAMIC:], tracker.seat_row(1))
    assert tracker.seat_row(1)[0] < F.DEFAULT_SEAT_STATS[0]       # folded preflop: VPIP below the prior
    v = F.state_vector(o, 0.5, 0.5, None, None, tracker.seat_rows([1]))
    assert len(v) == F.F_STATE and np.array_equal(v[F.SEATS_START:F.SEAT_RANGE_START].reshape(F.SEAT_SLOTS, F.F_SEAT), f)


@pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")
def test_older_weights_ignore_the_seat_block():
    from nlhe.transformer import Transformer
    model = Transformer(MODELS / "policy.npz")
    hand = Hand([1000] * 6, 0, 5, 10, 0, list(range(52)), 1)
    o = _obs(hand, 3)
    tracker = Tracker()
    enc_a = F.encode(o, 0.4, 0.5)
    enc_b = F.encode(o, 0.4, 0.5, seats={s: tracker.seat_row(s) * 0 + 0.9 for s in range(6)})
    out_a = model.forward(enc_a[0][None], enc_a[1][None], enc_a[2][None], enc_a[3][None])[0]
    out_b = model.forward(enc_b[0][None], enc_b[1][None], enc_b[2][None], enc_b[3][None])[0]
    assert np.array_equal(out_a, out_b)
