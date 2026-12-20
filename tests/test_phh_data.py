# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""PHH hands replay through the engine as rows with the actor's cards hidden."""

import numpy as np

from nlhe import actions as A
from nlhe.features import NO_CARD
from training.phh_data import HIDDEN, LINE_RIVER, Rows, parse, prepare, replay

PLURIBUS_11 = """
variant = 'NT'
ante_trimming_status = true
antes = [0, 0, 0, 0, 0, 0]
blinds_or_straddles = [50, 100, 0, 0, 0, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000, 10000, 10000, 10000]
actions = ['d dh p1 4hAc', 'd dh p2 Ah6s', 'd dh p3 4cKh', 'd dh p4 2s4s', 'd dh p5 2c9c', 'd dh p6 4dKc', 'p3 f', 'p4 f', 'p5 f', 'p6 f', 'p1 cc', 'p2 cc', 'd db 5d6h2h', 'p1 cc', 'p2 cbr 130', 'p1 cc', 'd db 3h', 'p1 cc', 'p2 cbr 300', 'p1 cc', 'd db Js', 'p1 cc', 'p2 cc', 'p1 sm 4hAc', 'p2 sm']
hand = 11
players = ['Pluribus', 'MrBlue', 'MrBlonde', 'MrWhite', 'MrPink', 'MrBrown']
finishing_stacks = [10530, 9470, 10000, 10000, 10000, 10000]
"""

HEADS_UP = """
[1]
variant = 'NT'
antes = [0, 0]
blinds_or_straddles = [1, 2]
starting_stacks = [252.50, 367.50]
actions = ['d dh p1 ????', 'd dh p2 ????', 'p2 cbr 6', 'p1 cc', 'd db 2d3c5s', 'p1 cc', 'p2 cbr 4', 'p1 cc', 'd db Qs', 'p1 cc', 'p2 cbr 9', 'p1 cc', 'd db Ac', 'p1 cc', 'p2 cbr 20', 'p1 cc', 'p1 sm 7h6d', 'p2 sm 3dTs']
seat_count = 2

[2]
variant = 'NT'
antes = [0, 0]
blinds_or_straddles = [4, 2]
starting_stacks = [76, 104]
actions = ['d dh p1 ????', 'd dh p2 ????', 'p1 cbr 76', 'p2 f']
seat_count = 2

[3]
variant = 'NT'
antes = [0, 0, 0, 0, 0]
blinds_or_straddles = [1, 2, 0, 0, 0]
starting_stacks = [100, 100, 100, 100, 100]
actions = ['p3 f']
seat_count = 9
"""


def _run(text, keep=1.0):
    rows, events, reasons = Rows(), [], []
    rng = np.random.default_rng(0)
    for h in parse(text):
        p, reason = prepare(h)
        if p is None:
            reasons.append(reason)
            continue
        reasons.append(replay(p, rng, rows, events, "pluribus", 0, keep, keep))
    return rows.arrays(), events, reasons


def test_pluribus_hand_replays_with_known_cards_hidden_from_the_inputs():
    rows, _, reasons = _run(PLURIBUS_11)
    assert reasons == [None]
    # 14 voluntary actions: 4 folds, then the blinds' play to the river.
    assert len(rows["act"]) == 14
    assert list(rows["act"][:4]) == [A.FOLD] * 4
    assert rows["known"].all()
    assert (rows["cards"][:, :2] == NO_CARD).all()
    assert np.abs(rows["numeric"][:, HIDDEN]).max() == 0.0
    # The flop bet of 130 into 200 maps to the 3/4-pot size (150) rather than 1/3 (66).
    assert rows["act"][rows["street"] == 1][1] == A.MEDIUM


def test_heads_up_button_order_and_tracked_river_line():
    rows, events, reasons = _run(HEADS_UP)
    assert reasons[:2] == [None, None]
    assert reasons[2] == "table size"
    # Hand 1: the second player (button, small blind) opens and bets every street.
    assert rows["act"][0] in (A.SMALL, A.MEDIUM, A.LARGE)
    assert [e["kind"] for e in events] == [LINE_RIVER]
    assert events[0]["known"] and events[0]["strong"] == 0  # T3 on 2-3-5-Q-A: a pair
    # Hand 2: the first player posted the small blind and moves in.
    shove = np.nonzero(rows["act"] == A.ALLIN)[0]
    assert len(shove) == 1


def test_range_rows_for_known_observer_and_opponent():
    from nlhe import cards as C
    from nlhe.range_model import canonical_combo_index
    h = parse(PLURIBUS_11)[0]
    p, reason = prepare(h)
    assert reason is None
    out = Rows()
    rng = np.random.default_rng(0)
    assert replay(p, rng, Rows(), [], "pluribus", 0, 0.0, 0.0, None, 7, range_out=out, keep_range=0.0) is None
    r = out.arrays()
    # Every decision while two or more players are in has one row per other player (all cards known in
    # Pluribus hands): 4 preflop folds see 5, 4, 3, 2 opponents; then 9 heads-up decisions see one.
    assert len(r["street"]) == 5 + 4 + 3 + 2 + 1 + 9
    assert (r["keep"] == 1.0).all() and (r["opp_kind"] == 4).all() and (r["session"] == 7).all()
    assert not r["memory_valid"].any()
    first = r["street"] == 0
    assert (r["cards"][first][:, :2] != NO_CARD).all()  # the observer's own cards are visible
    # Row 0: p3 (seat 2) to act, target p1 (seat 0) holds 4h Ac.
    o_hole = (C.parse("4c"), C.parse("Kh"))
    canon = canonical_combo_index(o_hole, [])
    assert r["opp_combo"][0] == canon[C.COMBO_INDEX[C.parse("4h"), C.parse("Ac")]]
