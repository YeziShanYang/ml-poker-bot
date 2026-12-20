# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The NumPy transformer reproduces the PyTorch model; features are well-formed."""

import io
from pathlib import Path

import numpy as np
import torch
from chipzen import GameState

from nlhe import features as F
from nlhe.actions import legal_mask, to_chipzen
from nlhe.obs import observe
from nlhe.transformer import Transformer
from sim.engine import Hand
from training.model_torch import PolicyTransformer, export_npz

TABLES = F.Tables(Path(__file__).resolve().parents[1] / "bot" / "models" / "tables.npz")


def random_decisions(n, seed=0):
    """Observations from random legal play at random table sizes and stacks."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        seats = int(rng.integers(2, 7))
        stacks = [int(x) for x in rng.integers(30, 3000, size=seats)]
        hand = Hand(stacks, int(rng.integers(seats)), 5, 10, 0, rng.permutation(52))
        while not hand.done:
            s = hand.actor
            msg = hand.request(s)
            gs = GameState.from_turn_request(msg, your_seat=s, dealer_seat=hand.dealer)
            o = observe(gs, 10)
            out.append(o)
            mask = legal_mask(o)
            action = int(rng.choice(np.flatnonzero(mask)))
            name, amount = to_chipzen(o, action)
            assert name in msg["valid_actions"]
            hand.act(s, name, amount)
    return out[:n]


def batch(obs, seed=0):
    rng = np.random.default_rng(seed)
    eq = F.equity_batch([F.equity_request(o) for o in obs], TABLES, rng)
    rows = [F.encode(o, e[0], e[1]) for o, e in zip(obs, eq)]
    return [np.stack(col) for col in zip(*rows)]


def test_numpy_matches_torch():
    torch.manual_seed(0)
    model = PolicyTransformer(d=64, heads=4, layers=2).eval()
    for p in model.parameters():  # move off the near-zero init so the check is meaningful
        p.data += 0.05 * torch.randn_like(p)
    buf = io.BytesIO()
    export_npz(model, buf)
    buf.seek(0)
    np_model = Transformer(buf)
    cards, numeric, actions, action_valid, mask = batch(random_decisions(200))
    logits, value = np_model.forward(cards, numeric, actions, action_valid)
    with torch.no_grad():
        t_logits, t_value = model(torch.as_tensor(cards), torch.as_tensor(numeric),
                                  torch.as_tensor(actions), torch.as_tensor(action_valid))
    assert np.allclose(logits, t_logits.numpy(), atol=2e-4)
    assert np.allclose(value, t_value.numpy(), atol=2e-4)


def test_features_finite_and_masks_legal():
    obs = random_decisions(400, seed=3)
    cards, numeric, actions, action_valid, mask = batch(obs, seed=3)
    assert np.isfinite(numeric).all() and np.isfinite(actions).all()
    assert mask.any(axis=1).all()
    assert (np.abs(numeric) <= 3.5).all()
    # equity features in [0, 1]
    assert ((numeric[:, 26:28] >= 0) & (numeric[:, 26:28] <= 1)).all()


def test_batched_equity_matches_single():
    rng = np.random.default_rng(1)
    from nlhe import evaluator as E
    hole, board = (48, 44), (0, 9, 22)
    single = E.equity_vs_random(hole, board, 2, 40000, rng)
    batched = F.equity_batch([(hole, board, 2)], TABLES, rng, samples=40000)[0, 0]
    assert abs(single - batched) < 0.01


def test_range_model_numpy_matches_torch():
    from nlhe.memory import F_MEMORY, MAX_MEMORY
    from nlhe.range_model import RangeModel, target_inputs
    from training.model_torch import RangeTransformer, export_range_npz
    torch.manual_seed(1)
    model = RangeTransformer().eval()
    for p in model.parameters():
        p.data += 0.05 * torch.randn_like(p)
    buf = io.BytesIO()
    export_range_npz(model, buf)
    buf.seek(0)
    np_model = RangeModel(buf)
    obs = random_decisions(64, seed=4)
    cards, numeric, actions, action_valid, _ = batch(obs)
    targets = [target_inputs(o, [s for s in o.live if s != o.seat][0]) for o in obs]
    flags = np.stack([t[0] for t in targets])
    target = np.stack([t[1] for t in targets])
    rng = np.random.default_rng(0)
    memory = rng.normal(size=(64, MAX_MEMORY, F_MEMORY)).astype(np.float32)
    memory_valid = np.arange(MAX_MEMORY)[None, :] < rng.integers(0, MAX_MEMORY + 1, size=64)[:, None]
    args = (cards, numeric, actions, action_valid, flags, target, memory, memory_valid)
    logits = np_model.forward(*args)
    with torch.no_grad():
        t = model(*(torch.as_tensor(a) for a in args))
    assert np.allclose(logits, t.numpy(), atol=3e-4)


def _query_batch(obs, seed=0):
    from nlhe.query_features import hand_features, public_inputs, canonical_hands
    rng = np.random.default_rng(seed)
    eq = F.equity_batch([F.equity_request(o) for o in obs], TABLES, rng)
    pubs = [public_inputs(o) for o in obs]
    board, pub, actions, valid, mask = [np.stack(c) for c in zip(*pubs)]
    cards = np.stack([canonical_hands([o.hole], o.board)[0] for o in obs])
    feats = np.stack([hand_features([o.hole], o.board, e[0], e[1])[0] for o, e in zip(obs, eq)])
    return board, pub, actions, valid, cards, feats


def test_query_model_numpy_matches_torch_and_all_hands_matches_single():
    from nlhe import cards as C
    from nlhe.query_features import all_hand_inputs, public_inputs
    from nlhe.query_model import QueryModel
    from training.model_torch import HandQueryPolicy, export_query_npz
    for head in ("attn", "mlp"):
        torch.manual_seed(2)
        model = HandQueryPolicy(hand_head=head).eval()
        for p in model.parameters():
            p.data += 0.05 * torch.randn_like(p)
        buf = io.BytesIO()
        export_query_npz(model, buf)
        buf.seek(0)
        np_model = QueryModel(buf)
        obs = random_decisions(80, seed=6)
        args = _query_batch(obs)
        logits, value = np_model.forward(*args)
        with torch.no_grad():
            t_logits, t_value = model(*(torch.as_tensor(a) for a in args))
        assert np.allclose(logits, t_logits.numpy(), atol=3e-4)
        assert np.allclose(value, t_value.numpy(), atol=3e-4)
        # One encoding scoring many hands gives each hand the same output as its own pass.
        o = next(x for x in obs if len(x.board) >= 3)
        live = ~C.blocked_mask(list(o.board))
        holes = C.COMBOS[live][:40].astype(np.int64)
        rng = np.random.default_rng(0)
        hcards, hfeats = all_hand_inputs(o, holes, TABLES, rng)
        board, pub, actions, valid, _ = public_inputs(o)
        mem, neg = np_model.encode(board[None], pub[None], actions[None], valid[None])
        all_logits, _ = np_model.decode(mem, neg, pub[None], hcards[None], hfeats[None])
        one = np.stack([np_model.forward(board[None], pub[None], actions[None], valid[None],
                                         hcards[i:i + 1], hfeats[i:i + 1])[0][0] for i in range(10)])
        assert np.allclose(all_logits[0, :10], one, atol=1e-4)
