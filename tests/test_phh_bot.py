# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The PHH real-player bot and deep-stack training sessions."""

import sys
from pathlib import Path

import numpy as np
import torch

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe.features import F_STATE  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.range_model import target_inputs  # noqa: E402
from sim.engine import Hand  # noqa: E402
from training.phh_bot import PhhBot, PhhModel, export, public_encoding  # noqa: E402
from training.selfplay import session_stacks  # noqa: E402
from training.train_predictor import Predictor  # noqa: E402


def _model(tmp_path):
    torch.manual_seed(0)
    m = Predictor(d=32, heads=4, layers=2, ff=64, head=64, dropout=0.0, n_numeric=F_STATE, n_actions=6).eval()
    with torch.no_grad():
        m.act_cond.weight.normal_(0, 0.3)
        m.range.weight.normal_(0, 0.3)
    pt = tmp_path / "p.pt"
    torch.save({"state": m.state_dict(), "cfg": m.cfg}, pt)
    export(pt, tmp_path / "p.npz")
    return m, PhhModel(tmp_path / "p.npz")


def _states(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        hand = Hand([1000] * 3, 0, 5, 10, 0, rng.permutation(52), 1)
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
            out.append((gs, observe(gs, 10)))
            hand.act(s, "call" if "call" in gs.valid_actions else "check", 0)
    return out


def test_numpy_matches_torch_and_bayes(tmp_path):
    m, nm = _model(tmp_path)
    for gs, o in _states(12):
        cards, numeric, acts, valid, legal, mapping = public_encoding(o, 6)
        flags, target = target_inputs(o, o.seat)
        t = lambda x, dt: torch.as_tensor(np.asarray(x)[None].astype(dt))  # noqa: E731
        with torch.no_grad():
            z = m.trunk(t(cards, np.int64), t(numeric, np.float32), t(acts, np.float32), t(valid, bool),
                        t(flags, bool), t(target, np.float32))
            prior_t = torch.softmax(m.action_head(z).masked_fill(~t(legal, bool), -1e9), 1)[0].numpy()
            a, b = (__import__("nlhe.features", fromlist=["canonical"]).canonical(c, mapping) for c in o.hole)
            combo = int(C.COMBO_INDEX[a, b])
            cand = np.flatnonzero(legal)
            out = m.range(z + m.act_cond(torch.as_tensor(cand)))
            logits = out[:, m.combo_a] + out[:, m.combo_b] + out[:, m.combo_cls]
            blocked = m.incidence[torch.as_tensor(cards[2:])].any(dim=0)
            card_lp = torch.log_softmax(logits.masked_fill(blocked[None], -1e9), 1)[:, combo].numpy()
        post_t = np.zeros(6)
        post_t[cand] = prior_t[cand] * np.exp(card_lp)
        post_t /= post_t.sum()
        post, prior = nm.policy(o)
        assert np.allclose(prior, prior_t, atol=1e-5)
        assert np.allclose(post, post_t, atol=1e-5)


def test_bot_plays_legal_actions(tmp_path):
    _, nm = _model(tmp_path)
    bot = PhhBot(nm, seed=3)
    bot.on_match_start({"game_config": {"big_blind": 10}})
    rng = np.random.default_rng(1)
    for _ in range(20):
        hand = Hand([int(rng.integers(20, 300)) * 10 for _ in range(4)], 0, 5, 10, 0, rng.permutation(52), 1)
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
            act = bot.decide(gs)
            assert act.action in gs.valid_actions
            assert hand.act(s, act.action, getattr(act, "amount", 0) or 0)


def test_deep_sessions():
    rng = np.random.default_rng(0)
    eff = np.array([sorted(session_stacks(rng, 2, 10, 1.0))[0] / 10 for _ in range(4000)])
    assert eff.min() >= 40 and eff.max() <= 250 * 1.25 and 85 < np.median(eff) < 120
    old = np.array([sorted(session_stacks(rng, 2, 10, 0.0))[0] / 10 for _ in range(4000)])
    assert (old < 40).mean() > 0.2  # the original mix keeps short stacks common
