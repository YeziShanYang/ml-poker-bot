# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Privileged critic: features, the extra value head in both implementations, loading, PPO."""

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nlhe import cards as C
from nlhe.transformer import Transformer
from training.model_torch import PolicyTransformer, export_npz, load_widened
from training.selfplay import PRIV_DIM, heads_up_equity, privileged_features

from test_model import batch, random_decisions

HOLDEM = Path(__file__).resolve().parents[1]


def _hand(holes, board, folded=()):
    """The attributes `privileged_features` reads, for seats 0..n-1."""
    return SimpleNamespace(live=list(range(len(holes))), folded=set(folded),
                           hole={s: tuple(C.parse(c) for c in h) for s, h in enumerate(holes)},
                           board=[C.parse(c) for c in board])


def test_river_shares_are_exact():
    hand = _hand([("As", "Ah"), ("Ks", "Kh")], ["2c", "7d", "9h", "Tc", "3s"])
    f = privileged_features([(hand, 0), (hand, 1)], np.random.default_rng(0))
    assert f[0, 0] == 1.0 and f[1, 0] == 0.0
    assert f[0, 1] == pytest.approx(1 / 5)
    board_royal = _hand([("2s", "3h"), ("4s", "5h")], ["Ac", "Kc", "Qc", "Jc", "Tc"])
    f = privileged_features([(board_royal, 0)], np.random.default_rng(0))
    assert f[0, 0] == 0.5


def test_multiway_shares_sum_to_one_and_folded_players_are_ignored():
    holes = [("As", "Ah"), ("Ks", "Kh"), ("Qs", "Qh"), ("7c", "2d")]
    hand = _hand(holes, ["2c", "8d", "9h", "Jc"], folded=[3])  # turn: exact over the river cards
    f = privileged_features([(hand, s) for s in range(3)], np.random.default_rng(0))
    assert f[:, 0].sum() == pytest.approx(1.0)
    assert np.allclose(f[:, 1], 2 / 5)


def test_turn_matches_exact_heads_up_equity_and_preflop_is_close():
    rng = np.random.default_rng(1)
    hand = _hand([("Ah", "Kh"), ("Qs", "Qd")], ["2h", "7h", "Qc", "3s"])
    f = privileged_features([(hand, 0)], rng)
    exact = heads_up_equity(hand.hole[0], hand.hole[1], hand.board, rng)
    assert f[0, 0] == pytest.approx(exact, abs=1e-6)
    pre = _hand([("As", "Ah"), ("Ks", "Kh")], [])
    f = privileged_features([(pre, 0)], rng, samples=4000)
    assert f[0, 0] == pytest.approx(0.82, abs=0.03)  # AA against KK


def _model(priv_dim, seed=0, perturb=True):
    torch.manual_seed(seed)
    m = PolicyTransformer(d=64, heads=4, layers=2, priv_dim=priv_dim).eval()
    if perturb:
        for p in m.parameters():
            p.data += 0.05 * torch.randn_like(p)
    return m


def _numpy(model):
    buf = io.BytesIO()
    export_npz(model, buf)
    buf.seek(0)
    return Transformer(buf)


def _inputs(n=120):
    cards, numeric, actions, valid, _ = batch(random_decisions(n))
    priv = np.random.default_rng(0).random((n, PRIV_DIM)).astype(np.float32)
    return cards, numeric, actions, valid, priv


def test_numpy_matches_torch_with_privileged_head():
    model = _model(PRIV_DIM)
    cards, numeric, actions, valid, priv = _inputs()
    logits, value, pvalue = _numpy(model).forward(cards, numeric, actions, valid, priv=priv)
    with torch.no_grad():
        t = model(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                  torch.as_tensor(valid), priv=torch.as_tensor(priv))
    for a, b in zip((logits, value, pvalue), t):
        assert np.allclose(a, b.numpy(), atol=2e-4)


def test_plain_weights_load_unchanged_and_new_head_starts_as_the_value_head():
    plain = _model(0)
    widened = _model(PRIV_DIM, seed=5, perturb=False)
    load_widened(widened, plain.state_dict())
    cards, numeric, actions, valid, priv = _inputs(60)
    args = (torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions), torch.as_tensor(valid))
    with torch.no_grad():
        l0, v0 = plain(*args)
        l1, v1, p1 = widened(*args, priv=torch.as_tensor(priv))
    assert torch.equal(l0, l1) and torch.equal(v0, v1)
    assert torch.allclose(p1, v1, atol=1e-6)
    # Exported with the head, the NumPy model still gives the plain outputs without priv.
    lp, vp = _numpy(plain).forward(cards, numeric, actions, valid)
    lw, vw = _numpy(widened).forward(cards, numeric, actions, valid)
    assert np.array_equal(lp, lw) and np.array_equal(vp, vw)
    # And a privileged checkpoint loads into a plain model (the head is dropped).
    back = _model(0, seed=9, perturb=False)
    load_widened(back, widened.state_dict())
    with torch.no_grad():
        l2, v2 = back(*args)
    assert torch.equal(l2, l0) and torch.equal(v2, v0)


def test_ppo_smoke_with_privileged_critic(tmp_path):
    out = tmp_path / "run"
    cmd = [sys.executable, str(HOLDEM / "training" / "ppo.py"), "--out", str(out), "--iters", "2",
           "--snapshot", "1", "--workers", "1", "--samples", "150", "--tables", "4",
           "--privileged-critic", "--p-self", "0.5", "--p-pool", "0.0"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and all("pvl" in r and "adv_std" in r for r in log)
    state = torch.load(out / "checkpoint.pt", map_location="cpu")["model"]
    assert "pval_in.weight" in state
    assert Transformer(out / "policy_latest.npz").privileged
