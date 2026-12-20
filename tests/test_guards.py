# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Decision-layer guards: commitment to all-in and folds overruled on price.

The spot is rebuilt from a recorded 6-max match: blinds 50/100, five players left,
we (seat 4) are the small blind with 9,900. The under-the-gun player opens to
3,890; the policy's small raise was clamped to the minimum raise, 7,680 (78% of the
stack), and after the shove the bot folded 2,220 more into a pot of about 19,900.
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
from nlhe.actions import ALLIN, CALL, FOLD, LARGE, MEDIUM, SMALL, raise_totals, to_chipzen  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.guards import call_price, commit_raise, price_call  # noqa: E402
from nlhe.obs import observe  # noqa: E402

STACKS = [0, 20100, 10000, 10000, 9900, 10000]
ME, DEALER = 4, 3


def _hand(hole, shove=False):
    hole = [C.parse(c) for c in hole]
    rest = [c for c in range(52) if c not in hole]
    deck = rest[:2 * ME] + hole + rest[2 * ME:]
    hand = Hand(list(STACKS), DEALER, 50, 100, 0, deck, 4)
    assert hand.act(1, "raise", 3890)
    assert hand.act(2, "fold") and hand.act(3, "fold")
    if shove:
        assert hand.act(ME, "raise", 7680)
        assert hand.act(5, "fold")
        assert hand.act(1, "raise", 20100)
    assert hand.to_act == ME
    msg = hand.request(ME, request_id="t")
    state = GameState.from_turn_request(msg, your_seat=ME, dealer_seat=DEALER)
    return state, observe(state, 100)


def test_min_raise_into_most_of_the_stack_goes_all_in():
    _, o = _hand(("Ah", "Qd"))
    assert raise_totals(o)[0] == 7680  # the clamped small raise, the case being fixed
    for action in (SMALL, MEDIUM, LARGE):
        assert commit_raise(o, action) == ALLIN
        assert to_chipzen(o, commit_raise(o, action)) == ("raise", 9900)
    assert commit_raise(o, FOLD) == FOLD and commit_raise(o, CALL) == CALL


def test_normal_open_is_unchanged():
    hand = Hand([10000] * 6, 0, 50, 100, 0, list(range(52)), 1)
    assert hand.act(3, "fold")
    msg = hand.request(4, request_id="t")
    o = observe(GameState.from_turn_request(msg, your_seat=4, dealer_seat=0), 100)
    for action in (SMALL, MEDIUM, LARGE):
        assert commit_raise(o, action) == action


def test_short_three_bet_commits_but_deep_does_not():
    """15 bb behind against a 2.5 bb open: the 8.8 bb three-bet leaves 6 bb and goes all in."""
    hand = Hand([1500, 1500], 0, 50, 100, 0, list(range(52)), 1)
    assert hand.act(0, "raise", 250)
    o = observe(GameState.from_turn_request(hand.request(1, request_id="t"), your_seat=1, dealer_seat=0), 100)
    assert commit_raise(o, SMALL) == SMALL
    assert commit_raise(o, LARGE) == ALLIN


def test_price_overrules_fold_facing_the_shove():
    rng = np.random.default_rng(0)
    _, o = _hand(("Ah", "Qd"), shove=True)
    assert o.to_call == 2220
    assert abs(call_price(o) - 2220 / 19900) < 1e-9  # about 11%
    # a tight shoving range: the top 10% of hands by preflop strength
    from nlhe.features import Tables
    tables = Tables(HOLDEM / "bot" / "models" / "tables.npz")
    strength = np.array([tables.preflop[C.hand_class(int(a), int(b)), 0] for a, b in C.COMBOS])
    tight = (strength >= np.quantile(strength, 0.9)).astype(np.float64)
    for hole in (("Ah", "Qd"), ("Kc", "Jd"), ("9s", "8s"), ("3c", "3d"), ("Ad", "2c"), ("Tc", "6d"), ("7c", "2d")):
        _, o = _hand(hole, shove=True)
        for opp_range in (None, tight):
            call, info = price_call(o, opp_range, rng)
            assert call == CALL, (hole, info)
            assert info["equity"] > info["price"] + 0.03


def test_price_check_skips_small_pots_and_open_betting():
    rng = np.random.default_rng(0)
    hand = Hand([10000] * 2, 0, 50, 100, 0, list(range(52)), 1)
    assert hand.act(0, "raise", 250)
    o = observe(GameState.from_turn_request(hand.request(1, request_id="t"), your_seat=1, dealer_seat=0), 100)
    assert price_call(o, None, rng) == (None, None)  # small pot
    _, o = _hand(("Ah", "Qd"))
    assert price_call(o, None, rng) == (None, None)  # a 3,840 call with 6,010 behind: betting can follow


def test_bot_applies_both_guards():
    from bot import TransformerBot
    bot = TransformerBot(seed=0, solver=False, summary=False, guards=True)
    state, _ = _hand(("Ah", "Qd"))
    bot.policy.choose = lambda probs: SMALL
    action = bot.decide(state)
    assert (action.action, action.amount) == ("raise", 9900)
    assert bot.stats["commit_allin"] == 1
    state, _ = _hand(("Kc", "Jd"), shove=True)
    bot.policy.choose = lambda probs: FOLD
    action = bot.decide(state)
    assert action.action == "call" and bot.stats["price_calls"] == 1
    assert bot.stats["errors"] == 0
