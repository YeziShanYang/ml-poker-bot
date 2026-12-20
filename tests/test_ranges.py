# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Range estimation: replayed views match what each player was actually shown."""

from pathlib import Path

import numpy as np
from chipzen import GameState

from nlhe import cards as C
from nlhe.actions import legal_mask, to_chipzen
from nlhe.engine import Hand
from nlhe.obs import observe
from nlhe.opponents import Tracker
from nlhe.ranges import RangeEstimator, replay_views, tendency_bias

MODELS = Path(__file__).resolve().parents[1] / "bot" / "models"


def test_replayed_views_match_recorded_requests():
    rng = np.random.default_rng(5)
    checked = 0
    for trial in range(150):
        n = int(rng.integers(2, 7))
        stacks = [int(x) for x in rng.integers(20, 2000, size=n)]
        hand = Hand(stacks, int(rng.integers(n)), 5, 10, int(rng.integers(0, 2)), rng.permutation(52))
        sent = []  # (history length, seat, state dict)
        while not hand.done:
            s = hand.actor
            msg = hand.request(s)
            sent.append((len(hand.history), s, msg))
            gs = GameState.from_turn_request(msg, your_seat=s, dealer_seat=hand.dealer)
            o = observe(gs, 10)
            views = replay_views(o, 5, hand.ante)
            assert len(views) == len(sent) - 1
            for (i, seat, vgs, entry), (hist_len, s2, m2) in zip(views, sent[:-1]):
                assert seat == s2 and i == hist_len
                st = m2["state"]
                assert vgs.pot == st["pot"] and vgs.to_call == st["to_call"]
                assert vgs.min_raise == st["min_raise"] and vgs.max_raise == st["max_raise"]
                assert vgs.your_stack == st["your_stack"]
                assert vgs.opponent_stacks == st["opponent_stacks"]
                assert sorted(vgs.valid_actions) == sorted(m2["valid_actions"])
                assert [str(c) for c in vgs.board] == st["board"]
                checked += 1
            a = int(rng.choice(np.flatnonzero(legal_mask(o))))
            name, amount = to_chipzen(o, a)
            hand.act(s, name, amount)
    assert checked > 500


def test_ranges_are_normalized_weights_and_respect_blockers():
    from nlhe.policy import Policy
    policy = Policy(MODELS / "policy.npz", MODELS / "tables.npz", seed=0)
    est = RangeEstimator(policy)
    rng = np.random.default_rng(2)
    for _ in range(3):
        hand = Hand([1000, 1000], 0, 5, 10, 0, rng.permutation(52))
        o = None
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=0)
            o = observe(gs, 10)
            if o.street >= 1:
                break
            hand.act(s, *to_chipzen(o, int(rng.choice(np.flatnonzero(legal_mask(o))))))
        if o is None or o.street == 0 or hand.done:
            continue
        est.reset(id(hand))
        r = est.ranges(o, Tracker(), 5, 0, [o.seat, 1 - o.seat])
        opp = r[1 - o.seat]
        assert (opp >= 0).all() and opp.max() > 0
        assert (opp[C.blocked_mask(o.board)] == 0).all()
        assert (opp[C.blocked_mask(o.hole)] == 0).all()


def test_tendency_bias_signs():
    us = np.array([0.6, 0.35, 0.15, 0.35, 0.40, 0.5], dtype=np.float32)
    maniac = np.array([0.8, 0.6, 0.3, 0.7, 0.2, 0.5], dtype=np.float32)
    fold, aggressive = tendency_bias(maniac, us, street=2)
    assert aggressive > 0 and fold < 0
    assert tendency_bias(us, us, street=1) == (0.0, 0.0)


def test_calibrator_flattens_reads_that_miss_revealed_hands():
    from nlhe.calibration import ReadCalibrator
    live = np.ones(C.N_COMBOS, dtype=bool)
    confident = np.full(C.N_COMBOS, 1e-4)
    confident[:50] = 1.0
    confident /= confident.sum()
    cal = ReadCalibrator()
    assert np.allclose(cal.weights(1), [0.6, 0.25, 0.15])
    rng = np.random.default_rng(0)
    for _ in range(15):  # the opponent keeps showing hands the read considered unlikely
        cal.new_hand()
        cal.adjust(1, confident)
        cal.showdown(1, int(rng.integers(200, C.N_COMBOS)))
    w = cal.weights(1)
    assert w[2] > 0.9  # trust has moved to the uniform read
    for _ in range(15):  # a different opponent whose hands match the read
        cal.new_hand()
        cal.adjust(2, confident)
        cal.showdown(2, int(rng.integers(0, 50)))
    assert cal.weights(2)[0] > 0.9
