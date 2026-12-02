"""Opponent model (nlhe/opponent_model.py): NumPy and PyTorch agree, the opponent state uses
only earlier hands with equal weights, hand records hide cards that were not shown, and the
rollout records replies and hand records."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.features import F_ACTION, F_STATE, MAX_ACTIONS, NO_CARD  # noqa: E402
from nlhe.opponent_model import (F_ACT, F_HAND, N_ACTIONS, OpponentModel, candidate_block,  # noqa: E402
                                 combo_features, hand_record)
from training.opponent_torch import OpponentNet, export_opponent_npz  # noqa: E402
from training.train_opponent import Batcher, Groups  # noqa: E402

MODELS = HOLDEM / "bot" / "models"


def random_hands(rng, n):
    cards = np.full((n, 7), NO_CARD, dtype=np.int64)
    for i in range(n):
        k = int(rng.integers(0, 6))
        cards[i, :k] = rng.choice(52, k, replace=False)
        if rng.random() < 0.3:
            cards[i, 5:7] = rng.choice([c for c in range(52) if c not in cards[i]], 2, replace=False)
    valid = np.zeros((n, MAX_ACTIONS), bool)
    for i in range(n):
        valid[i, :int(rng.integers(2, MAX_ACTIONS))] = True
    actions = rng.normal(size=(n, MAX_ACTIONS, F_ACT)).astype(np.float32) * valid[..., None]
    return cards, rng.normal(size=(n, F_HAND)).astype(np.float32), actions, valid


def random_decisions(rng, n):
    cards = np.full((n, 7), NO_CARD, dtype=np.int64)
    for i in range(n):
        k = 2 + int(rng.choice([0, 3, 4, 5]))
        cards[i, :k] = rng.choice(52, k, replace=False)
    valid = np.zeros((n, MAX_ACTIONS), bool)
    for i in range(n):
        valid[i, :int(rng.integers(2, MAX_ACTIONS))] = True
    actions = rng.normal(size=(n, MAX_ACTIONS, F_ACTION)).astype(np.float32) * valid[..., None]
    flags = (rng.random((n, MAX_ACTIONS)) < 0.5) & valid
    return (cards, rng.normal(size=(n, F_STATE)).astype(np.float32), actions, valid, flags,
            rng.normal(size=(n, 8)).astype(np.float32))


def test_numpy_matches_torch(tmp_path):
    torch.manual_seed(0)
    net = OpponentNet().eval()
    path = tmp_path / "opp.npz"
    export_opponent_npz(net, path)
    model = OpponentModel(path)
    rng = np.random.default_rng(1)
    hc, hn, ha, hv = random_hands(rng, 5)
    with torch.no_grad():
        ref = net.encode_hands(torch.as_tensor(hc), torch.as_tensor(hn), torch.as_tensor(ha),
                               torch.as_tensor(hv)).numpy()
    np.testing.assert_allclose(model.encode_hands(hc, hn, ha, hv), ref, atol=2e-4)
    cards, numeric, actions, valid, flags, target = random_decisions(rng, 4)
    state = np.concatenate([model.encode_hands(hc, hn, ha, hv)[:4], rng.random((4, 1)).astype(np.float32)], 1)
    buckets = rng.choice([0, 1, 2, 3, 255], size=(4, C.N_COMBOS))
    strength = rng.random(C.N_COMBOS)
    cf = combo_features(cards, buckets, strength)
    batcher = Batcher.__new__(Batcher)
    batcher.strength = torch.as_tensor(strength.astype(np.float32))
    batcher.combo_cards = torch.as_tensor(C.COMBOS.astype(np.int64))
    np.testing.assert_allclose(batcher.combo_feats(torch.as_tensor(cards), torch.as_tensor(buckets)).numpy(), cf)
    with torch.no_grad():
        logits_t, z_t = net(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                            torch.as_tensor(valid), torch.as_tensor(flags), torch.as_tensor(target),
                            torch.as_tensor(state), torch.as_tensor(cf))
    logits, z = model.forward(cards, numeric, actions, valid, flags, target, state, cf)
    np.testing.assert_allclose(logits, logits_t.numpy(), atol=3e-4)
    np.testing.assert_allclose(z, z_t.numpy(), atol=2e-4)
    combos = np.array([0, 17, 500, 1325])
    feats = cf[:, combos]
    cand = candidate_block(numeric)
    out = model.response(z, cand, feats, combos)
    assert out.shape == (4, len(combos), N_ACTIONS, N_ACTIONS)
    with torch.no_grad():
        for a in range(N_ACTIONS):
            ref = net.response(z_t, torch.as_tensor(cand), torch.as_tensor(feats),
                               torch.as_tensor(np.broadcast_to(combos, (4, len(combos))).copy()),
                               torch.full((4, len(combos)), a, dtype=torch.long)).numpy()
            np.testing.assert_allclose(out[:, :, a], ref, atol=2e-4)


def synthetic_groups(rng, hands=6):
    """One opponent seen for `hands` finished hands, with a decision row in each hand and
    one more in the next."""
    hc, hn, ha, hv = random_hands(rng, hands)
    H = {"session": np.full(hands, 7), "observer": np.zeros(hands, int), "target_seat": np.ones(hands, int),
         "hand_number": np.arange(1, hands + 1), "cards": hc.astype(np.int8), "numeric": hn,
         "actions": ha.astype(np.float16), "valid": hv, "shown": np.zeros(hands, bool)}
    n = hands + 1
    cards, numeric, actions, valid, flags, target = random_decisions(rng, n)
    R = {"session": np.full(n, 7), "observer": np.zeros(n, int), "target_seat": np.ones(n, int),
         "hand_number": np.arange(1, n + 1), "cards": cards.astype(np.int8), "numeric": numeric,
         "actions": actions.astype(np.float16), "action_valid": valid, "target_flags": flags, "target": target,
         "opp_combo": np.zeros(n, int), "buckets": np.full((n, C.N_COMBOS), 255, np.uint8),
         "our_action": np.ones(n, int), "response": -np.ones(n, int), "opp_name": np.array(["L"] * n),
         "street": np.zeros(n, int)}
    return R, H


def test_opponent_state_is_causal_and_equally_weighted():
    rng = np.random.default_rng(2)
    R, H = synthetic_groups(rng)
    G = Groups(R, H)
    np.testing.assert_array_equal(G.prior, R["hand_number"] - 1)
    torch.manual_seed(0)
    net = OpponentNet().eval()
    batcher = Batcher(G, torch.device("cpu"), np.zeros(C.N_COMBOS))
    with torch.no_grad():
        rec, keep, rows, start, end, hid = batcher.build([0])
        state, n = batcher.states(net, rec, keep, start, end, hid)
        vec = net.encode_hands(*batcher.hand_tensors(G.hand_order)).numpy()
    for i, r in enumerate(rows):
        t = int(R["hand_number"][r])
        expect = vec[:t - 1].mean(0) if t > 1 else np.zeros(vec.shape[1])
        np.testing.assert_allclose(state[i, :-1].numpy(), expect, atol=1e-5)
        assert state[i, -1].item() == pytest.approx(np.log1p(t - 1) / 5.0)
    # changing hand 4 and later leaves the states of rows in hands 1-4 unchanged
    H2 = {k: v.copy() for k, v in H.items()}
    H2["numeric"][3:] += 5.0
    G2 = Groups(R, H2)
    b2 = Batcher(G2, torch.device("cpu"), np.zeros(C.N_COMBOS))
    with torch.no_grad():
        rec2, keep2, rows2, s2, e2, h2 = b2.build([0])
        state2, _ = b2.states(net, rec2, keep2, s2, e2, h2)
    early = R["hand_number"][rows] <= 4
    np.testing.assert_allclose(state2[early].numpy(), state[early].numpy(), atol=1e-6)
    assert not np.allclose(state2[~early].numpy(), state[~early].numpy())


def play(hand, script):
    for action, amount in script:
        hand.act(hand.actor, action, amount)
    return hand


def test_hand_record_hides_cards_not_shown():
    deck = list(range(52))
    hand = play(Hand([1000, 1000], 0, 5, 10, 0, deck), [("raise", 30), ("fold", 0)])
    assert hand.done and not hand.result["showdown"]
    cards, numeric, actions, valid = hand_record(hand.history, hand.start_stacks, hand.dealer, 10,
                                                 list(hand.board), 1, 0, None, hand.stacks[0] - 1000)
    assert (cards == NO_CARD).all()  # no board and the target's cards were not shown
    assert numeric[6] == 0.0 and numeric[8] == 0.0 and numeric[7] > 0
    seats = [h["seat"] for h in hand.history]
    np.testing.assert_array_equal(actions[:valid.sum(), -1], [float(s == 0) for s in seats])
    # checked down to showdown: the board and the target's cards appear
    hand = play(Hand([1000, 1000], 0, 5, 10, 0, deck), [("call", 0), ("check", 0)] + [("check", 0)] * 6)
    assert hand.done and hand.result["showdown"]
    cards, numeric, _, _ = hand_record(hand.history, hand.start_stacks, hand.dealer, 10, list(hand.board),
                                       1, 0, hand.hole[0], hand.stacks[0] - 1000)
    assert (cards != NO_CARD).all() and numeric[6] == 1.0 and numeric[5] == 1.0


def test_rollout_records_replies_and_hand_records():
    from training import selfplay as SP
    cfg = {"tables": 6, "p_self": 0.5, "p_pool": 0.0, "p_heads_up": 1.0, "record_range": True,
           "record_opponent": True, "population": True, "range_model": (MODELS / "range.npz").read_bytes()}
    data, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 5, 400, cfg))
    rows, hands = data["range"], data["opp_hands"]
    bets = np.isin(rows["our_action"], [2, 3, 4, 5, 6])
    assert bets.any() and (rows["response"][bets] >= 0).mean() > 0.8  # a bet is always answered
    assert (rows["response"][rows["our_action"] == 0] == -1).all()  # nothing answers a fold
    assert set(np.unique(rows["response"][rows["our_action"] == 5])) <= {-1, 0, 1}  # only fold or call an all-in
    assert len(hands["session"]) > 0 and hands["shown"].any() and not hands["shown"].all()
    G = Groups(rows, hands)
    np.testing.assert_array_equal(G.prior, rows["hand_number"] - 1)  # every earlier hand has a record
