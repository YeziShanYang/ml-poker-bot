"""PPO training controls: hand-share balancing and 6-max sessions that stop at two players."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("torch")

from training.ppo import parse_weights, update_balance  # noqa: E402
from training.selfplay import DEFAULT_CFG, Session  # noqa: E402


def test_parse_weights():
    assert parse_weights("a=0.5,b,c=2") == {"a": 0.5, "b": 1.0, "c": 2.0}
    assert parse_weights("") is None and parse_weights(None) is None


def test_balance_moves_shares_toward_weights():
    """A toy table pool: sessions against nits last three times as long, and a session
    drawn now is seen in the counts for the next 20 iterations."""
    targets = [{"pop_nit": 1.0, "pop_maniac": 1.0}]
    length = {"pop_nit": 3.0, "pop_maniac": 1.0}
    factors, ema, recent = {}, {}, []
    for _ in range(600):
        draw = {k: w * factors.get(k, 1.0) for k, w in targets[0].items()}
        total = sum(draw.values())
        recent = (recent + [{k: v / total for k, v in draw.items()}])[-20:]
        results = {f"seats:{k}": {"hands": 400 * length[k] * np.mean([r[k] for r in recent])} for k in length}
        factors, ema = update_balance(factors, ema, results, targets)
    hands = {k: results[f"seats:{k}"]["hands"] for k in length}
    assert hands["pop_nit"] / sum(hands.values()) == pytest.approx(0.5, abs=0.03)
    assert factors["pop_nit"] < factors["pop_maniac"]


def test_six_max_session_ends_at_two_players():
    cfg = dict(DEFAULT_CFG, p_heads_up=0.0, p_self=1.0, p_six=1.0, end_at_heads_up=True)
    sess = Session(np.random.default_rng(0), cfg, 0, 1)
    assert sess.n == 6 and sess.alive()
    sess.stacks = [1000, 1000, 1000, 0, 0, 0]
    assert sess.alive()
    sess.stacks = [1000, 1000, 0, 0, 0, 0]
    assert not sess.alive()
    hu = Session(np.random.default_rng(0), dict(cfg, p_heads_up=1.0), 0, 2)
    assert hu.n == 2 and hu.alive()  # heads-up sessions are unaffected
