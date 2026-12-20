# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent tokens, candidate-action head and their features: NumPy matches PyTorch,
widening keeps old decisions, and the new feature rows describe the situation."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe.actions import ALLIN, CALL, FOLD, SMALL  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.transformer import Transformer  # noqa: E402
from training.model_torch import PolicyTransformer, export_npz, load_widened, npz_state_dict  # noqa: E402

MODELS = HOLDEM / "bot" / "models"


def _obs(hand, seat):
    msg = hand.request(seat, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=seat, dealer_seat=hand.dealer), hand.bb)


def _batch(rng, n=6):
    """Encoded decisions from random six- and two-seat hands, with fake range reads."""
    tables = F.Tables(MODELS / "tables.npz")
    rows = []
    for i in range(n):
        seats = 6 if i % 2 else 2
        hand = Hand([1000] * seats, 0, 5, 10, 0, list(rng.permutation(52)), 1)
        for _ in range(int(rng.integers(0, 4))):
            if hand.done:
                break
            hand.act(hand.actor, "call" if "call" in _obs(hand, hand.actor).valid else "check", 0)
        if hand.done:
            continue
        o = _obs(hand, hand.actor)
        enc = F.encode(o, 0.5, 0.5)
        ranges = {}
        for s in o.live:
            if s != o.seat and s not in o.folded:
                p = rng.random(C.N_COMBOS)
                p[C.blocked_mask(list(o.hole) + list(o.board))] = 0
                ranges[s] = p / p.sum()
        F.set_seat_ranges(enc[1], o, ranges, tables.preflop[:, 0])
        rows.append(enc)
    return [np.stack([r[k] for r in rows]) for k in range(4)]


@pytest.mark.parametrize("seat_tokens,cand_head", [(True, True), (True, False), (False, True)])
def test_numpy_matches_torch(seat_tokens, cand_head):
    torch.manual_seed(0)
    model = PolicyTransformer(seat_tokens=seat_tokens, cand_head=cand_head).eval()
    if cand_head:  # move the zero-initialized output so the head actually contributes
        torch.nn.init.normal_(model.cand_out.weight, std=0.5)
    buf = io.BytesIO()
    export_npz(model, buf)
    buf.seek(0)
    npm = Transformer(buf)
    cards, numeric, actions, valid = _batch(np.random.default_rng(1))
    logits, value = npm.forward(cards, numeric, actions, valid)
    with torch.no_grad():
        tl, tv = model(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                       torch.as_tensor(valid))
    assert np.allclose(logits, tl.numpy(), atol=1e-4)
    assert np.allclose(value, tv.numpy(), atol=1e-4)
    # the npz round-trips into a torch model of the same shape
    buf.seek(0)
    again = PolicyTransformer(seat_tokens=seat_tokens, cand_head=cand_head).eval()
    again.load_state_dict(npz_state_dict(buf))
    with torch.no_grad():
        assert torch.allclose(again(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                                    torch.as_tensor(valid))[0], tl, atol=1e-5)


@pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")
def test_widening_with_candidate_head_keeps_old_decisions():
    old = Transformer(MODELS / "policy.npz")
    model = PolicyTransformer(n_actions=old.n_actions, cand_head=True).eval()
    load_widened(model, npz_state_dict(MODELS / "policy.npz"))
    cards, numeric, actions, valid = _batch(np.random.default_rng(2))
    ref, ref_v = old.forward(cards, numeric, actions, valid)
    with torch.no_grad():
        got, got_v = model(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                           torch.as_tensor(valid))
    assert np.allclose(ref, got.numpy(), atol=1e-4) and np.allclose(ref_v, got_v.numpy(), atol=1e-4)


@pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")
def test_seat_token_model_starts_from_old_embeddings():
    old = npz_state_dict(MODELS / "policy.npz")
    model = PolicyTransformer(n_actions=old["pol.weight"].shape[0], seat_tokens=True)
    load_widened(model, old)
    pos = model.pos_emb.detach()
    assert torch.equal(pos[:8], old["pos_emb"][:8]) and torch.equal(pos[13:], old["pos_emb"][8:])
    assert torch.equal(model.kind_emb.weight.detach()[:6], old["kind_emb.weight"])


def test_empty_seat_slots_are_padding():
    torch.manual_seed(0)
    model = PolicyTransformer(seat_tokens=True).eval()
    cards, numeric, actions, valid = _batch(np.random.default_rng(3), n=2)
    hu = [i for i in range(len(cards)) if numeric[i, F.SEATS_START + F.F_SEAT] == 0][0]  # one opponent
    x = [torch.as_tensor(a[hu:hu + 1]) for a in (cards, numeric, actions, valid)]
    lo = F.SEAT_RANGE_START + F.F_SEAT_RANGE  # the empty slots' range rows
    with torch.no_grad():
        # the state token and the head also read the raw vector; cut those paths so only
        # the seat tokens see these columns
        model.state_in.weight[:, lo:F.CAND_START] = 0
        model.head.weight[:, model.cfg["d"] + lo:model.cfg["d"] + F.CAND_START] = 0
        ref = model(*x)[0]
        junk = x[1].clone()
        junk[0, lo:F.CAND_START] = 5.0
        assert torch.allclose(model(x[0], junk, x[2], x[3])[0], ref, atol=1e-6)


def test_action_rows_mark_seat_slots():
    hand = Hand([1000] * 6, 0, 5, 10, 0, list(range(52)), 1)
    o = _obs(hand, hand.actor)  # first to act preflop: blinds posted by the two seats before us
    rows = np.array(F.action_rows(o))
    slots = rows[:, F.ACTION_SLOT_START:].argmax(1)
    order = F.seat_order(o)
    for (s, *_), k in zip(o.history, slots):
        assert k == (0 if s == o.seat else order.index(s) + 1)


def test_candidate_rows_describe_real_sizes():
    hand = Hand([1000, 1000], 0, 5, 10, 0, list(range(52)), 1)
    o = _obs(hand, hand.actor)  # button facing the big blind
    rows = F.candidate_rows(o)
    assert rows[FOLD, 0] == 1 and rows[FOLD, 1:].sum() == 0
    assert rows[CALL, 1] == pytest.approx(min(6, 5 / o.pot) / 2)
    assert rows[SMALL, 6] == 1.0  # a third of the pot is below the minimum raise: clamped
    assert rows[ALLIN, 5] == 1.0 and rows[ALLIN, 7] == 1.0 and rows[ALLIN, 2] == pytest.approx(1.0)


def test_range_rows_on_a_paired_board():
    tables = F.Tables(MODELS / "tables.npz")
    hand = Hand([1000, 1000], 0, 5, 10, 0, list(range(52)), 1)
    hand.act(hand.actor, "call", 0)
    hand.act(hand.actor, "check", 0)
    o = _obs(hand, hand.actor)
    opp = [s for s in o.live if s != o.seat][0]
    p = np.ones(C.N_COMBOS)
    p[C.blocked_mask(list(o.hole) + list(o.board))] = 0
    row = F.seat_range_rows(o, {opp: p}, tables.preflop[:, 0])[0]
    assert row[0] == 1 and row[1] == pytest.approx(0.0, abs=1e-9)  # uniform range
    assert row[4:11].sum() == pytest.approx(1.0)
    assert 0 <= row[2] + row[3] <= 1
    # a range of one combo is fully concentrated and sits in one class
    q = np.zeros(C.N_COMBOS)
    q[np.flatnonzero(p)[0]] = 1.0
    one = F.seat_range_rows(o, {opp: q}, tables.preflop[:, 0])[0]
    assert one[1] == 1.0 and sorted(one[4:11])[-1] == 1.0
