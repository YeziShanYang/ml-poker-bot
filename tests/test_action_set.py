# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The seven-action set (2x pot appended after all-in) and six-action weights."""

import sys
from pathlib import Path

import numpy as np
import torch

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.transformer import Transformer, masked_softmax  # noqa: E402
from sim.engine import Hand  # noqa: E402
from training.model_torch import PolicyTransformer, export_npz, load_widened, npz_state_dict  # noqa: E402


def old_legal_mask(o):
    """The six-action mask as it was before the 2x size."""
    mask = np.zeros(6, dtype=bool)
    mask[A.FOLD] = "fold" in o.valid
    mask[A.CALL] = "check" in o.valid or "call" in o.valid
    if "raise" in o.valid:
        mask[A.ALLIN] = True
        previous = None
        for k, total in enumerate(A.raise_totals(o)[:3]):
            if total < o.max_raise and total != previous:
                mask[A.SMALL + k] = True
            previous = total
    if not mask.any():
        mask[A.CALL] = True
    return mask


def random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        seats = int(rng.integers(2, 7))
        stacks = [int(rng.integers(5, 300)) * 10 for _ in range(seats)]
        hand = Hand(stacks, 0, 5, 10, 0, rng.permutation(52), 1)
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
            o = observe(gs, 10)
            out.append(o)
            mask = A.legal_mask(o)
            a = int(rng.choice(np.flatnonzero(mask)))
            name, amount = A.to_chipzen(o, a)
            hand.act(s, name, amount)
    return out


def test_six_action_mask_is_unchanged_and_a_prefix():
    for o in random_states(400):
        assert (A.legal_mask(o, 6) == old_legal_mask(o)).all()
        assert (A.legal_mask(o)[:6] == A.legal_mask(o, 6)).all()


def test_two_pot_size_and_masking():
    seen = 0
    for o in random_states(400, seed=1):
        mask = A.legal_mask(o)
        totals = A.raise_totals(o)
        if mask[A.XLARGE]:
            seen += 1
            name, amount = A.to_chipzen(o, A.XLARGE)
            assert name == "raise" and amount == totals[3] < o.max_raise
            assert totals[3] > totals[2]  # never a duplicate of the 5/4 size
            expected = int(round(o.current_bet + 2.0 * (o.pot + o.to_call)))
            assert amount == max(min(o.min_raise, o.max_raise), expected)
    assert seen > 20


def test_widened_policy_keeps_old_logits():
    torch.manual_seed(0)
    old = PolicyTransformer(d=32, heads=4, layers=1, ff=64, n_actions=6).eval()
    new = PolicyTransformer(d=32, heads=4, layers=1, ff=64, n_actions=7).eval()
    load_widened(new, old.state_dict())
    B = 5
    cards = torch.randint(0, 52, (B, 7))
    numeric = torch.randn(B, old.n_numeric)
    actions = torch.randn(B, 32, old.act_in.in_features)
    valid = torch.zeros(B, 32, dtype=torch.bool)
    valid[:, :4] = True
    with torch.no_grad():
        lo, vo = old(cards, numeric, actions, valid)
        ln, vn = new(cards, numeric, actions, valid)
    assert torch.allclose(lo, ln[:, :6], atol=1e-6) and torch.allclose(vo, vn, atol=1e-6)
    assert torch.allclose(ln[:, A.XLARGE], ln[:, A.LARGE] - np.log(2.0), atol=1e-5)


def test_npz_round_trip_and_six_action_inference(tmp_path):
    torch.manual_seed(1)
    m = PolicyTransformer(d=32, heads=4, layers=2, ff=64, n_actions=6).eval()
    path = tmp_path / "p.npz"
    export_npz(m, path)
    again = PolicyTransformer(d=32, heads=4, layers=2, ff=64, n_actions=6).eval()
    again.load_state_dict(npz_state_dict(path))
    for k, v in m.state_dict().items():
        assert torch.equal(v, again.state_dict()[k]), k
    t = Transformer(path)
    assert t.n_actions == 6
    logits = np.random.default_rng(0).normal(size=(3, 6)).astype(np.float32)
    mask = np.ones((3, 7), dtype=bool)
    mask[:, A.MEDIUM] = False
    p = masked_softmax(logits, mask)
    assert p.shape == (3, 6) and np.allclose(p.sum(1), 1) and (p[:, A.MEDIUM] == 0).all()
