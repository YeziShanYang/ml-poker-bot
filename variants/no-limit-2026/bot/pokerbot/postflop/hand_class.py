# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Classify our two kept cards on the board into strength tiers and draws."""

import eval7

from ..cards import EVAL, RANKS

RANK_VALUE = {r: i + 2 for i, r in enumerate(RANKS)}
HANDTYPE_RANK = {"High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3, "Straight": 4, "Flush": 5,
                 "Full House": 6, "Quads": 7, "Straight Flush": 8}
STRAIGHT_MASKS = [31 << hi - 4 for hi in range(6, 15)] + [1 << 14 | 15 << 2]


def _rank_mask(ranks):
    mask = 0
    for r in ranks:
        mask |= 1 << r
    return mask


def _straight_info(have, hole_mask):
    made = any(have & m == m and m & hole_mask for m in STRAIGHT_MASKS)
    outs = 0
    for m in STRAIGHT_MASKS:
        missing = m & ~have
        if missing and missing & missing - 1 == 0 and m & hole_mask:
            outs |= missing
    return made, bin(outs).count("1")


def analyze(hole, board):
    """Tier and draws for our kept cards.

    tier 5: monster (set, or a straight or better made with our cards)
    tier 4: strong (overpair 10+, top pair good kicker, two pair, trips)
    tier 3: top pair / small overpair     tier 2: middle pair / underpair
    tier 1: weak pair                     tier 0: nothing
    Draw flags (flush draw, open-ended, gutshot) are set only before the river.
    """
    hole_cards = [EVAL[c] for c in hole]
    board_cards = [EVAL[c] for c in board]
    value = eval7.evaluate(hole_cards + board_cards)
    hand_type = HANDTYPE_RANK.get(eval7.handtype(value), 0)
    board_type = HANDTYPE_RANK.get(eval7.handtype(eval7.evaluate(board_cards)), 0) if board_cards else 0
    hole_ranks = sorted((RANK_VALUE[c[0]] for c in hole), reverse=True)
    board_ranks = sorted((RANK_VALUE[c[0]] for c in board), reverse=True)
    top = board_ranks[0] if board_ranks else 0
    second = board_ranks[1] if len(board_ranks) > 1 else 0
    tier = 0
    if len(hole_ranks) == 2 and hole_ranks[0] == hole_ranks[1]:
        pair = hole_ranks[0]
        if pair in board_ranks:
            tier = 5
        elif pair > top:
            tier = 4 if pair >= 10 else 3
        elif pair > second:
            tier = 2
        else:
            tier = 1
    else:
        matches = [r for r in hole_ranks if r in board_ranks]
        if len(matches) == 2:
            tier = 4 if board_type == 0 else 3
        elif len(matches) == 1:
            m = matches[0]
            kicker = hole_ranks[0] if hole_ranks[1] == m else hole_ranks[1]
            if board_ranks.count(m) >= 2:
                tier = 5 if kicker >= 12 else 4
            elif m == top:
                tier = 4 if kicker >= 11 else 3
            elif m == second:
                tier = 2
            else:
                tier = 1
    if hand_type >= 4 and hand_type > board_type:
        tier = 5
    flush_draw = open_ended = gutshot = False
    if len(board) < 5 and hand_type < 4:
        suits = [c[1] for c in hole] + [c[1] for c in board]
        for s in set(c[1] for c in hole):
            if suits.count(s) == 4:
                flush_draw = True
        all_ranks = hole_ranks + board_ranks
        have = _rank_mask(all_ranks) | (1 << 14 if 14 in all_ranks else 0)
        made, outs = _straight_info(have, _rank_mask(hole_ranks))
        if not made:
            open_ended = outs >= 2
            gutshot = outs == 1
    return {"tier": tier, "type": hand_type, "value": value, "fd": flush_draw, "oesd": open_ended,
            "gut": gutshot, "ace_high": tier == 0 and hole_ranks and hole_ranks[0] == 14,
            "hi": hole_ranks[0] if hole_ranks else 0}
