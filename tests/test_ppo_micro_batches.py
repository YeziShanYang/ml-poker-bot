# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Length-sorted micro-batches give the same PPO update as whole minibatches."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe.actions import N_ACTIONS  # noqa: E402
from nlhe.features import F_ACTION, F_STATE, MAX_ACTIONS, NO_CARD  # noqa: E402
from training.model_torch import PolicyTransformer  # noqa: E402
from training.ppo import TRANSFORMER_INPUTS, ppo_update, to_device  # noqa: E402


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    cards = rng.integers(0, 52, size=(n, 7))
    cards[rng.random(n) < 0.5, 2:] = NO_CARD
    lengths = np.minimum(MAX_ACTIONS, 2 + rng.geometric(0.25, size=n))
    valid = np.arange(MAX_ACTIONS)[None] < lengths[:, None]
    mask = rng.random((n, N_ACTIONS)) < 0.7
    act = rng.integers(0, N_ACTIONS, size=n)
    mask[np.arange(n), act] = True
    return {"cards": cards, "numeric": rng.normal(size=(n, F_STATE)).astype(np.float32),
            "actions": (rng.normal(size=(n, MAX_ACTIONS, F_ACTION)) * valid[..., None]).astype(np.float32),
            "action_valid": valid, "mask": mask, "act": act,
            "logp": rng.normal(-1.5, 0.3, size=n).astype(np.float32),
            "adv": rng.normal(size=n).astype(np.float32), "ret": rng.normal(size=n).astype(np.float32)}


def test_micro_batches_match_whole_minibatches():
    data = to_device(_data(), "cpu", TRANSFORMER_INPUTS)
    out = []
    for parts in (1, 4):
        torch.manual_seed(0)
        model = PolicyTransformer(d=32, heads=4, layers=2, ff=64)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        args = SimpleNamespace(epochs=2, minibatch=256, clip=0.2, vf=0.5, grad_clip=0.5, target_kl=1e9,
                               micro_batches=parts)
        torch.manual_seed(1)
        stats = ppo_update(model, opt, data, args, 0.01)
        out.append((model, stats))
    (a, sa), (b, sb) = out
    assert max(float((p - q).detach().abs().max()) for p, q in zip(a.parameters(), b.parameters())) < 1e-5
    for key in sa:
        assert abs(sa[key] - sb[key]) < 1e-5
