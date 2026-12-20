# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The 4-bet prior: when it applies, how it is weighted, and the read in a recorded hand.

The hand: heads-up, blinds 50/100, 9,295 against 10,705 (93 big blinds effective).
The small blind opens to 300, we 3-bet to 1,050 with JJ, and the small blind 4-bets
to 3,150. Without the prior the range model put 7% on AA/KK and 77% outside
QQ+/AK/pairs; the opponent held QQ.
"""

import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe import raise_prior as RP  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402

SB, BB = 0, 1


def _four_bet(hole=("Jh", "Jd"), stacks=(9295, 10705), big_blind=100):
    used = [C.parse(c) for c in ["Qs", "Qc", *hole]]
    deck = used + [c for c in range(52) if c not in used]
    bb = big_blind
    hand = Hand(list(stacks), SB, bb // 2, bb, 0, deck, 11)
    assert hand.act(SB, "raise", 3 * bb) and hand.act(BB, "raise", int(10.5 * bb))
    assert hand.act(SB, "raise", int(31.5 * bb))
    msg = hand.request(BB, request_id="t")
    return hand, GameState.from_turn_request(msg, your_seat=BB, dealer_seat=SB)


def _value_share(r):
    return float(r[RP.VALUE].sum() / r.sum())


def test_raise_level_and_depth():
    _, state = _four_bet()
    o = observe(state, 100)
    assert RP.raise_level(o, SB) == 3 and RP.raise_level(o, BB) == 2
    assert abs(RP.depth_bb(o, SB) - 92.95) < 1e-9
    _, short = _four_bet(stacks=(1500, 1500), big_blind=50)  # 30 big blinds: left to the model
    o = observe(short, 50)
    flat = np.full(C.N_COMBOS, 1.0 / C.N_COMBOS)
    assert RP.blend(o, SB, flat, 0, 0)[1] == 0.0


def test_weight_follows_the_opponents_four_bets():
    assert abs(RP.weight(0, 0) - 0.8) < 1e-12
    assert RP.weight(3, 3) < 0.1  # three 4-bets in three chances: light
    assert RP.weight(10, 0) > 0.95  # declined ten times: value-only
    assert RP.weight(20, 2) > RP.weight(20, 8)


def test_blend_mixes_the_prior_at_that_weight():
    _, state = _four_bet()
    o = observe(state, 100)
    live = (~C.blocked_mask(list(o.hole))).astype(float)
    flat = live / live.sum()
    r0, w0 = RP.blend(o, SB, flat, 10, 0)
    r1, w1 = RP.blend(o, SB, flat, 3, 3)
    assert w0 == RP.weight(10, 0) and w1 == RP.weight(3, 3)
    prior_value = 0.85 + 0.15 * RP.VALUE[live > 0].sum() / live.sum()
    flat_value = RP.VALUE[live > 0].sum() / live.sum()
    assert abs(_value_share(r0) - (w0 * prior_value + (1 - w0) * flat_value)) < 1e-9
    assert _value_share(r1) < _value_share(r0)
    assert abs(r0.sum() - 1) < 1e-9 and r0[live == 0].sum() == 0


def test_tracker_counts_four_bet_chances():
    hand, _ = _four_bet()
    t = Tracker()
    t.update([dict(h) for h in hand.history])
    assert t.fourbets(SB) == (1.0, 1.0) and t.fourbets(BB) == (0.0, 0.0)
    assert len(t.rates(SB)) == 6  # the model's features are unchanged


def test_bot_read_after_the_four_bet_is_mostly_value():
    from bot import TransformerBot
    for prior, check in ((True, lambda v: v > 0.6), (False, lambda v: v < 0.3)):
        bot = TransformerBot(seed=1, solver=False, summary=False, raise_prior=prior)
        bot.on_match_start({"seats": [{"seat": 0}, {"seat": 1, "is_self": True}], "your_seat": BB,
                            "game_config": {"starting_stack": 10000, "small_blind": 50, "big_blind": 100}})
        _, state = _four_bet()
        bot.decide(state)
        read = bot.last_range[SB]
        assert check(_value_share(read)), (prior, _value_share(read))
        assert bot.stats["errors"] == 0
