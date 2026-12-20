# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Engine checks against the Chipzen protocol's worked example and its stated rules."""

import numpy as np

from nlhe import cards as C
from sim.engine import Hand


def deck_for(holes, board):
    """A deck dealing `holes[s]` to seat s and `board` as the five board cards."""
    order = [C.parse(c) for pair in holes for c in pair] + [C.parse(c) for c in board]
    rest = [c for c in range(52) if c not in order]
    return order + rest


def test_protocol_worked_example():
    # POKER-GAME-STATE-PROTOCOL.md section 4: seat 0 is the dealer, blinds 5/10.
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck_for([("As", "Kh"), ("Jd", "Tc")],
                                                     ["Qs", "7h", "3d", "2c", "4c"]))
    assert hand.actor == 0
    valid, st = hand.request_state(0)
    assert valid == ["fold", "call", "raise"]
    assert (st["pot"], st["your_stack"], st["opponent_stacks"], st["to_call"],
            st["min_raise"], st["max_raise"]) == (15, 995, [990], 5, 20, 1000)
    hand.act(0, "raise", 30)
    assert hand.events[-1][2] == {"action": "raise", "amount": 30, "pot": 40,
                                  "stacks": [970, 990], "is_timeout": False}
    valid, st = hand.request_state(1)
    assert valid == ["fold", "call", "raise"]
    assert (st["pot"], st["to_call"], st["min_raise"], st["max_raise"]) == (40, 20, 50, 1000)
    hand.act(1, "call")
    assert hand.events[-2][2]["amount"] == 20 and hand.events[-2][2]["pot"] == 60
    assert hand.events[-1] == ("phase_change", {"phase": "flop", "board": ["Qs", "7h", "3d"]})
    assert hand.actor == 1  # big blind acts first after the flop
    valid, st = hand.request_state(1)
    assert valid == ["check", "raise"]
    assert st["board"] == ["Qs", "7h", "3d"]
    assert (st["pot"], st["to_call"], st["min_raise"], st["max_raise"]) == (60, 0, 10, 970)
    hand.act(1, "check")
    valid, st = hand.request_state(0)
    assert valid == ["check", "raise"] and st["min_raise"] == 10
    hand.act(0, "raise", 40)
    valid, st = hand.request_state(1)
    assert valid == ["fold", "call", "raise"]
    assert (st["pot"], st["to_call"], st["min_raise"], st["max_raise"]) == (100, 40, 80, 970)
    hand.act(1, "fold")
    r = hand.result
    assert r["stacks"] == [1030, 970]
    assert r["payouts"] == [{"seat": 0, "amount": 100}]
    assert r["winner_seats"] == [0] and r["showdown"] == [] and r["pot"] == 100


def test_short_big_blind_keeps_full_bet_and_returns_uncalled():
    # Big blind has 3 chips: to_call is measured against the full blind (section 5.1).
    hand = Hand([1000, 3], 0, 5, 10, 0, deck_for([("2c", "7d"), ("As", "Ah")],
                                                  ["Ks", "Qd", "9h", "4c", "3s"]))
    valid, st = hand.request_state(0)
    assert st["to_call"] == 5 and "raise" not in valid  # nobody left to raise against
    hand.act(0, "call")
    assert hand.done
    # Seat 1 wins the 6-chip main pot; seat 0 gets its unmatched 7 chips back.
    assert hand.result["stacks"] == [997, 6]


def test_incomplete_all_in_raise_does_not_reopen():
    # Three-way: seat 1 (button) opens to 30, seat 2 (SB) shoves 45 total, which is
    # less than a full raise (needs 50). Seat 0 (BB) has not acted and may raise;
    # after seat 0 calls, the opener may only call or fold.
    deck = deck_for([("2c", "3d"), ("4h", "5s"), ("6c", "7d")], ["Ks", "Qd", "9h", "8c", "Ts"])
    hand = Hand([1000, 1000, 45], 1, 5, 10, 0, deck)
    assert (hand.sb_seat, hand.bb_seat) == (2, 0)
    assert hand.actor == 1
    hand.act(1, "raise", 30)
    assert hand.actor == 2
    valid, st = hand.request_state(2)
    assert "raise" in valid and st["min_raise"] == 50 and st["max_raise"] == 45
    hand.act(2, "raise", 45)  # all-in for less than a full raise
    valid, st = hand.request_state(0)
    assert "raise" in valid and st["min_raise"] == 65  # increment stays 20
    hand.act(0, "call")
    valid, st = hand.request_state(1)
    assert valid == ["fold", "call"] and st["to_call"] == 15


def test_side_pots_and_odd_chips():
    # Seat 0 all-in for 100, seats 1 and 2 have 1000. Board makes a straight for
    # everyone except seat 0, who has quads. Seats 1 and 2 tie for the side pot.
    deck = deck_for([("9c", "9d"), ("2c", "3c"), ("2d", "3d")],
                    ["9h", "9s", "Ts", "Jh", "Qc"])
    hand = Hand([100, 1000, 1000], 2, 5, 10, 0, deck)
    # dealer 2, SB 0, BB 1, first to act is seat 2
    hand.act(2, "raise", 100)
    hand.act(0, "call")       # all in
    hand.act(1, "raise", 301)  # BB raises
    hand.act(2, "call")
    while not hand.done:
        hand.act(hand.actor, "check")
    # main pot 300 to seat 0 (quads); side pot 402 split between 1 and 2, no odd chip
    assert hand.result["stacks"] == [300, 900, 900]


def test_odd_chip_goes_left_of_button():
    deck = deck_for([("2c", "3d"), ("2h", "3s")], ["As", "Ks", "Qd", "Jc", "Th"])
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck)
    hand.act(0, "raise", 11)  # odd-sized bets are legal amounts here (min 20 clamps)
    hand.act(1, "call")
    while not hand.done:
        hand.act(hand.actor, "check")
    assert sum(hand.result["stacks"]) == 2000


def test_random_play_conserves_chips_and_stays_legal():
    rng = np.random.default_rng(1)
    for trial in range(400):
        n = int(rng.integers(2, 7))
        stacks = [int(x) for x in rng.integers(1, 400, size=n)]
        if rng.random() < 0.2:
            stacks[int(rng.integers(n))] = 0
        live = [s for s in range(n) if stacks[s] > 0]
        if len(live) < 2:
            continue
        hand = Hand(stacks, live[int(rng.integers(len(live)))], 5, 10,
                    int(rng.integers(0, 3)), rng.permutation(52))
        while not hand.done:
            s = hand.actor
            valid, st = hand.request_state(s)
            assert st["your_stack"] > 0
            a = valid[int(rng.integers(len(valid)))]
            low = min(st["min_raise"], st["max_raise"]) - 5
            amt = int(rng.integers(low, st["max_raise"] + 5)) if a == "raise" else 0
            assert hand.act(s, a, amt)
        assert sum(hand.result["stacks"]) == sum(stacks)
        assert all(x >= 0 for x in hand.result["stacks"])


def test_combo_values_on_boards_that_block_flush_and_trips():
    from nlhe import evaluator as E
    # Monotone and trips boards used to overflow when blocked combos were evaluated.
    for board in (["Ah", "Kh", "Qh", "9h", "2h"], ["9c", "9d", "9h", "2s", "5c"]):
        b = [C.parse(c) for c in board]
        values = E.combo_values(b)
        blocked = C.blocked_mask(b)
        assert (values[blocked] == -1).all() and (values[~blocked] >= 0).all()
        for i in np.flatnonzero(~blocked)[:50]:
            assert values[i] == E.reference_value(list(C.COMBOS[i]) + b)
