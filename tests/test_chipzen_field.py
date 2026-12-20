# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Chipzen 6-max field bots (field/chipzen_field.py) and the chipzen6 table statistics."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from field.chipzen_field import STYLES, ChipzenBot, bettor_range, combo_strength, threshold  # noqa: E402
from field.styles import make  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from sim.chipzen6 import engine_events, finish_place, hand_counts  # noqa: E402
from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, blinds_at  # noqa: E402

BOARD = ("9h", "2s", "Tc", "8d", "Qs")


def _turn_spot(hole, bet):
    """Heads-up limped pot checked to the turn; the button bets `bet` into 200 and we act."""
    hole = [C.parse(c) for c in hole]
    board = [C.parse(c) for c in BOARD]
    rest = [c for c in range(52) if c not in hole and c not in board]
    deck = rest[:2] + hole + board + rest[2:]
    hand = Hand([10_000, 10_000], 0, 50, 100, 0, deck, 1)
    assert hand.act(0, "call") and hand.act(1, "check")
    assert hand.act(1, "check") and hand.act(0, "check")
    assert hand.act(1, "check") and hand.act(0, "raise", bet)
    assert hand.to_act == 1
    return GameState.from_turn_request(hand.request(1, request_id="t"), your_seat=1, dealer_seat=0)


def _preflop_spot(hole, open_to=None):
    """Six seats, we are under the gun (seat 3, button 0); with `open_to`, seat 3 opens and we are seat 4."""
    me = 4 if open_to else 3
    hole = [C.parse(c) for c in hole]
    rest = [c for c in range(52) if c not in hole]
    deck = rest[:2 * me] + hole + rest[2 * me:]
    hand = Hand([10_000] * 6, 0, 50, 100, 0, deck, 1)
    if open_to:
        assert hand.act(3, "raise", open_to)
    assert hand.to_act == me
    return GameState.from_turn_request(hand.request(me, request_id="t"), your_seat=me, dealer_seat=0)


def _decide(style, state, seed=1):
    return ChipzenBot(style, seed=seed, samples=3000).decide(state).action


def test_make_builds_the_field_bots():
    for name in ("znit", "zreg", "zstation"):
        assert isinstance(make(name, 3), ChipzenBot)


def test_bettor_range_tightens_with_bet_size():
    for style in STYLES.values():
        assert threshold(style, 0.5) < threshold(style, 1.0) < threshold(style, 30.0) < style.t_max
    strength, valid, _ = combo_strength([C.parse("As"), C.parse("Ad")], [C.parse(c) for c in BOARD[:4]])
    means = []
    for r in (0.5, 1.0, 30.0):
        w = bettor_range(strength, valid, threshold(STYLES["znit"], r))
        means.append(float((w * strength).sum() / w.sum()))
    assert means[0] < means[1] < means[2]


def test_nit_calls_a_small_bet_but_folds_top_pair_to_a_huge_shove():
    top_pair = ("Ts", "Ac")
    assert _decide("znit", _turn_spot(top_pair, 100)) == "call"
    assert _decide("znit", _turn_spot(top_pair, 9_900)) == "fold"


def test_nit_calls_the_huge_shove_with_a_straight():
    assert _decide("znit", _turn_spot(("Jh", "7h"), 9_900)) == "call"


def test_station_pays_off_where_the_nit_folds():
    assert _decide("zstation", _turn_spot(("Ts", "Ac"), 9_900)) == "call"


def test_nit_preflop():
    assert _decide("znit", _preflop_spot(("7c", "2d"))) == "fold"
    assert _decide("znit", _preflop_spot(("As", "Ah"))) in ("call", "raise")
    assert _decide("znit", _preflop_spot(("8s", "7s"), open_to=300)) == "fold"
    assert _decide("znit", _preflop_spot(("As", "Ah"), open_to=300)) in ("call", "raise")


def test_regular_raises_first_in_and_folds_to_raises():
    assert _decide("zreg", _preflop_spot(("Kd", "9s"))) == "raise"
    assert _decide("zreg", _preflop_spot(("Kd", "9s"), open_to=300)) == "fold"


def test_engine_events_convert_raise_totals_to_chips_added():
    history = [{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
               {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
               {"seat": 0, "action": "raise", "amount": 300, "phase": "preflop"},
               {"seat": 1, "action": "raise", "amount": 900, "phase": "preflop"},
               {"seat": 0, "action": "call", "amount": 600, "phase": "preflop"},
               {"seat": 1, "action": "raise", "amount": 500, "phase": "flop"}]
    assert [e[2] for e in engine_events(history)] == [50, 100, 250, 800, 600, 500]


def test_hand_counts():
    label = {0: "a", 1: "b", 2: "c"}
    counts = defaultdict(lambda: defaultdict(int))
    pre = [(0, "post_small_blind", 50, "preflop"), (1, "post_big_blind", 100, "preflop"),
           (2, "call", 100, "preflop"), (0, "raise", 350, "preflop"), (1, "fold", 0, "preflop"),
           (2, "call", 300, "preflop")]
    # pot 900; seat 0 moves in for its last 600 (under 4x the pot) and seat 2 folds
    hand_counts(pre + [(0, "raise", 600, "flop"), (2, "fold", 0, "flop")], {0: 1000, 1: 1000, 2: 1000}, counts, label)
    a, b, c = counts["a"], counts["b"], counts["c"]
    assert (a["vpip"], a["pfr"], a["limp"], a["allins"], a["overbet_allins"]) == (1, 1, 0, 1, 0)
    assert (b["vpip"], b["vs_raise"], b["vs_raise_fold"]) == (0, 1, 1)
    assert (c["vpip"], c["limp"], c["vs_raise"], c["vs_raise_fold"]) == (1, 1, 1, 0)
    assert (c["faced_allin"], c["fold_allin"], c["faced_bet"], c["faced_overbet"]) == (1, 1, 0, 0)
    # a limped pot of 200 and a 4,800 shove: an overbet all-in, and an overbet folded to
    limped = [(0, "post_small_blind", 50, "preflop"), (1, "post_big_blind", 100, "preflop"),
              (0, "call", 50, "preflop"), (1, "check", 0, "preflop"),
              (1, "check", 0, "flop"), (0, "raise", 4900, "flop"), (1, "fold", 0, "flop")]
    hand_counts(limped, {0: 5000, 1: 5000}, counts, label)
    assert (a["allins"], a["overbet_allins"], a["limp"]) == (2, 1, 1)
    assert (b["faced_overbet"], b["fold_overbet"], b["hands"]) == (1, 1, 2)


def test_finish_place():
    survived = [{"start": [100, 200, 0], "end": [0, 300, 0]}]
    assert finish_place(survived, 1) == 1
    assert finish_place(survived, 0) == 2
    # two seats out in the same hand: the one that started it with more chips places higher
    together = [{"start": [300, 200, 500], "end": [0, 0, 1000]}]
    assert finish_place(together, 0) == 2 and finish_place(together, 1) == 3


def test_chipzen_blind_levels():
    def at(n):
        return blinds_at(n, 50, 100, CHIPZEN_LEVEL_HANDS, 2.0, CHIPZEN_LEVELS)
    assert at(1) == (50, 100) and at(20) == (50, 100)
    assert at(21) == (75, 150) and at(41) == (100, 200)
    assert at(241) == (2000, 4000) and at(261) == (4000, 8000)
    assert blinds_at(21, 5, 10, 20) == (10, 20)  # the plain doubling schedule is unchanged
    assert np.isclose(CHIPZEN_LEVELS[0], 1)
