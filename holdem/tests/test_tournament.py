"""Tournament model inference, monotonicity, and the all-in veto in constructed spots."""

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
from nlhe.engine import Hand  # noqa: E402
from nlhe.features import Tables  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.tournament import TournamentModel, commit_kind, review, win_prob  # noqa: E402
from training.train_tournament import EdgeModel, save, win_prob_torch  # noqa: E402

TABLES = Tables(HOLDEM / "bot" / "models" / "tables.npz")


def _model(tmp_path, hidden=0, k=None, seed=0):
    torch.manual_seed(seed)
    m = EdgeModel(6, hidden)
    if k is not None:  # a constant edge: zero weights, bias k
        with torch.no_grad():
            m.l1.weight.zero_()
            m.l1.bias.fill_(k)
    path = tmp_path / f"t{hidden}_{k}.npz"
    save(m, np.full(6, 0.4), np.full(6, 0.2), path)
    return m, TournamentModel(path)


def test_inference_matches_training(tmp_path):
    rng = np.random.default_rng(0)
    for hidden in (0, 8):
        m, tm = _model(tmp_path, hidden=hidden, seed=hidden)
        for _ in range(5):
            tend = rng.uniform(0.1, 0.8, 6)
            share = np.linspace(0, 1, 11)
            x = torch.as_tensor(((tend - 0.4) / 0.2)[None], dtype=torch.float32)
            k = float(m(x)[0].detach())
            want = win_prob_torch(torch.as_tensor(share, dtype=torch.float32), torch.full((11,), k)).numpy()
            assert abs(tm.edge(tend, 200.0) - k) < 1e-5
            assert np.allclose(tm.win_prob(share, tend, 200.0), want, atol=1e-5)
            assert abs(tm.edge(tend, 100.0) - k / 2) < 1e-5  # k scales with total chips in big blinds


def test_monotone_with_fixed_ends():
    s = np.linspace(0, 1, 201)
    for k in (-8.0, -0.5, 0.0, 1e-6, 0.5, 3.0, 25.0):
        w = win_prob(s, k)
        assert abs(w[0]) < 1e-9 and abs(w[-1] - 1) < 1e-9
        assert np.all(np.diff(w) >= -1e-12)


def _facing_shove(hole):
    """Heads-up, 1,000 chips each: the button moves all in, the big blind (seat 1) to act."""
    deck = list(range(52))
    for c in hole:
        deck.remove(c)
    deck = deck[:2] + list(hole) + deck[2:]  # seat 1 gets deck[2:4]
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck, 1)
    assert hand.act(0, "raise", 1000)
    msg = hand.request(1, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=1, dealer_seat=0), 10)


def _button_first(hole):
    deck = list(hole) + [c for c in range(52) if c not in hole]
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck, 1)
    msg = hand.request(0, request_id="t")
    return observe(GameState.from_turn_request(msg, your_seat=0, dealer_seat=0), 10)


def test_veto_bad_flip_keep_strong_hand(tmp_path):
    _, tm = _model(tmp_path, k=1.0)
    tracker = Tracker()
    rng = np.random.default_rng(1)
    seven_deuce = (C.parse("7c"), C.parse("2d"))
    aces = (C.parse("As"), C.parse("Ah"))
    o = _facing_shove(seven_deuce)
    assert commit_kind(o, "call", 0) == "call"
    bad = review(o, "call", 0, tm, tracker.features([0]), tracker.rates(0), None, TABLES, rng, 0.02)
    assert bad["veto"] and bad["equity"] < 0.45
    o = _facing_shove(aces)
    good = review(o, "call", 0, tm, tracker.features([0]), tracker.rates(0), None, TABLES, rng, 0.02)
    assert not good["veto"] and good["equity"] > 0.8
    # moving in first with 7-2 offsuit against a moderate edge is vetoed, with aces it is kept
    o = _button_first(seven_deuce)
    assert commit_kind(o, "raise", o.max_raise) == "shove"
    shove = review(o, "raise", o.max_raise, tm, tracker.features([1]), tracker.rates(1), None, TABLES, rng, 0.02)
    assert shove["veto"] and 0 < shove["fold_p"] < 1
    o = _button_first(aces)
    assert not review(o, "raise", o.max_raise, tm, tracker.features([1]), tracker.rates(1), None, TABLES, rng,
                      0.02)["veto"]
    # a small raise does not put a stack at stake
    assert commit_kind(o, "raise", 30) is None


def test_even_match_follows_chip_value(tmp_path):
    """With k = 0 the veto only fires when committing loses chips in expectation."""
    _, tm = _model(tmp_path, k=0.0)
    tracker = Tracker()
    rng = np.random.default_rng(2)
    o = _facing_shove((C.parse("Kc"), C.parse("Qd")))  # about 60% against a random hand
    r = review(o, "call", 0, tm, tracker.features([0]), tracker.rates(0), None, TABLES, rng, 0.02)
    assert not r["veto"]
