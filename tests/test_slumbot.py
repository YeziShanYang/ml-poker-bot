# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Slumbot client: action strings replay through the engine to Slumbot's own results (no network)."""

from types import SimpleNamespace

import numpy as np
import pytest

from nlhe import cards as C
from sim.slumbot import (BOT, HERO, STACK, Desync, apply_tokens, new_engine_hand, parse_actions, sync_cards,
                         to_incr)

# Hands recorded from the live API: client_pos, our cards, Slumbot's cards, board, action, our winnings.
RECORDED = [
    (0, ["6c", "3d"], ["Kd", "Qs"], [], "b200f", -100),
    (1, ["Ah", "2d"], ["Kc", "3c"], ["Jc", "4c", "3d", "6s", "8d"], "b200c/kk/kk/b200f", -200),
    (0, ["Qd", "9h"], ["Kc", "9c"], ["Th", "8s", "7s", "6h", "Ks"], "b200c/kk/b500c/b1750f", 700),
    (1, ["Jd", "7s"], ["As", "8h"], [], "b250b750f", -250),
    (0, ["7h", "7c"], ["6s", "4s"], ["Ad", "Td", "8h", "Jc", "Jh"], "b200c/kk/kb200c/kb800f", -400),
]


def test_parse_actions():
    assert parse_actions("b200c/kk/kb300c/kb1200c") == [
        (0, 200), (0, "c"), (1, "k"), (1, "k"), (2, "k"), (2, 300), (2, "c"), (3, "k"), (3, 1200), (3, "c")]
    assert parse_actions("b20000c///") == [(0, 20000), (0, "c")]
    with pytest.raises(ValueError):
        parse_actions("bx")


@pytest.mark.parametrize("client_pos,hole,bot,board,action,winnings", RECORDED)
def test_recorded_hands_replay_to_slumbots_result(client_pos, hole, bot, board, action, winnings):
    rng = np.random.default_rng(0)
    hand = new_engine_hand(client_pos, [C.parse(c) for c in hole], rng, 1)
    assert hand.dealer == (HERO if client_pos == 1 else BOT)
    sync_cards(hand, board, bot, rng)
    apply_tokens(hand, parse_actions(action), 0, None)
    assert hand.done
    assert hand.stacks[HERO] - STACK == winnings


def test_streetwise_reveal_keeps_placeholders_off_the_board():
    """Cards revealed street by street replace placeholders without duplicates."""
    rng = np.random.default_rng(1)
    hand = new_engine_hand(0, [C.parse("7h"), C.parse("7c")], rng, 1)
    tokens = parse_actions("b200c/kk/kb200c/kb800f")
    board = ["Ad", "Td", "8h", "Jc", "Jh"]
    applied = 0
    # Each reply carries the board of the street its last action opens: after "b200c" the flop, etc.
    for upto, shown in ((2, 3), (4, 4), (7, 5)):
        sync_cards(hand, board[:shown], None, rng)
        apply_tokens(hand, tokens[:upto], applied, None)
        applied = upto
        cards = list(hand.hole[HERO]) + list(hand.hole[BOT]) + list(hand.full_board)
        assert len(set(cards)) == 9
    sync_cards(hand, board, ["6s", "4s"], rng)
    apply_tokens(hand, tokens, applied, None)
    assert hand.done and hand.stacks[HERO] - STACK == -400


def test_mismatched_board_is_a_desync():
    rng = np.random.default_rng(2)
    hand = new_engine_hand(1, [C.parse("Ah"), C.parse("2d")], rng, 1)
    sync_cards(hand, [], None, rng)
    apply_tokens(hand, parse_actions("b200c/"), 0, None)
    with pytest.raises(Desync):
        sync_cards(hand, ["2c", "2h", "2s"] if hand.board[0] != C.parse("2c") else ["3c", "3h", "3s"], None, rng)


def test_to_incr():
    rng = np.random.default_rng(3)
    hand = new_engine_hand(1, [C.parse("Ah"), C.parse("Kd")], rng, 1)  # we are the small blind, to act
    act = lambda name, amount=0: SimpleNamespace(action=name, amount=amount)  # noqa: E731
    assert to_incr(hand, act("raise", 250)) == ("b250", 250)
    assert to_incr(hand, act("raise", 10)) == ("b200", 200)  # clamped up to the minimum raise
    assert to_incr(hand, act("raise", 99999)) == (f"b{STACK}", STACK)
    assert to_incr(hand, act("call")) == ("c", "c")
    assert to_incr(hand, act("fold")) == ("f", "f")
    apply_tokens(hand, parse_actions("c"), 0, None)  # we limp; Slumbot's big blind checks
    apply_tokens(hand, parse_actions("ck/"), 1, None)
    assert hand.actor == BOT  # big blind acts first after the flop
    apply_tokens(hand, parse_actions("ck/k"), 2, None)
    assert to_incr(hand, act("fold")) == ("k", "k")  # never fold when checking is free
