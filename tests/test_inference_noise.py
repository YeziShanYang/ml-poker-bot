# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Repeated decisions on one state give nearly the same mix.

The postflop equity features and the read's pot share are Monte Carlo estimates. With
training's 64 deals the policy's fold probability on this flop ranged over tens of
points between calls; the live bot uses `bot.EQUITY_SAMPLES` deals. The spot: heads-up
at 100 big blinds, we hold Kc2s in the big blind against a 2.5 big-blind open, and
after we check a 7d2d3d flop the opponent bets half the pot.
"""

import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe.actions import FOLD  # noqa: E402
from nlhe.engine import Hand  # noqa: E402


def _flop_state():
    used = [C.parse(c) for c in ["Kd", "5d", "Kc", "2s", "7d", "2d", "3d", "9c", "Jh"]]
    hand = Hand([10000, 10000], 0, 50, 100, 0, used + [c for c in range(52) if c not in used], 2)
    assert hand.act(0, "raise", 250) and hand.act(1, "call")
    assert hand.act(1, "check") and hand.act(0, "raise", 250)
    return GameState.from_turn_request(hand.request(1, request_id="t"), your_seat=1, dealer_seat=0)


def _fold_probs(samples, calls=6):
    from bot import TransformerBot
    bot = TransformerBot(seed=0, solver=False, summary=False, equity_samples=samples)
    state = _flop_state()
    out = []
    for _ in range(calls):
        bot.decide(state)
        out.append(float(bot.last["probs"][FOLD]))
    assert bot.stats["errors"] == 0
    return out


def _fold_probs_unseeded(samples, calls):
    from bot import TransformerBot
    bot = TransformerBot(seed=0, solver=False, summary=False, equity_samples=samples, seeded_features=False)
    state = _flop_state()
    out = []
    for _ in range(calls):
        bot.decide(state)
        out.append(float(bot.last["probs"][FOLD]))
    return out


def test_repeated_decisions_agree():
    from bot import EQUITY_SAMPLES
    live = _fold_probs(EQUITY_SAMPLES)
    assert max(live) - min(live) < 0.01, live


def test_more_deals_reduce_the_spread_across_draws():
    """Without seeding, draws differ; 8,000 deals spread the mix far less than training's 64."""
    from nlhe.features import EQUITY_SAMPLES
    noisy, live = _fold_probs_unseeded(EQUITY_SAMPLES, 8), _fold_probs_unseeded(8000, 8)
    assert max(noisy) - min(noisy) > 0.25, noisy
    assert max(live) - min(live) < 0.5 * (max(noisy) - min(noisy)), live
