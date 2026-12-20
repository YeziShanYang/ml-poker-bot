# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Cards, hand ranks and straight-draw masks shared by every stage of the bot.

Cards are two-character strings such as "Ah" or "7c". Every lookup here is built once at
import time, so decisions only do dictionary reads.
"""

import eval7

RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = tuple(rank + suit for rank in RANKS for suit in SUITS)
INDEX = {card: i for i, card in enumerate(DECK)}  # 0..51, rank-major
VALUE = {card: RANKS.index(card[0]) + 2 for card in DECK}  # 2..14 (ace high)
EVAL = {card: eval7.Card(card) for card in DECK}
BIT = {card: 1 << (VALUE[card] - 2) for card in DECK}  # one bit per rank

# Five-rank straight windows as rank bitmasks, including the wheel (A-2-3-4-5).
WINDOWS = tuple(sum(1 << i for i in range(k, k + 5)) for k in range(9)) + (
    sum(1 << i for i in (12, 0, 1, 2, 3)),
)


def _straight_outs(mask):
    """Ranks that would complete a straight, given the ranks present in `mask`."""
    outs = 0
    for window in WINDOWS:
        missing = window & ~mask
        if missing and missing & (missing - 1) == 0:
            outs |= missing
    return outs


# STRAIGHT_OUTS[rank_mask] -> bitmask of ranks that complete a straight.
STRAIGHT_OUTS = tuple(_straight_outs(mask) for mask in range(8192))


def _straight_high(ranks):
    ranks = set(ranks)
    if 14 in ranks:
        ranks.add(1)
    for high in range(14, 4, -1):
        if all(r in ranks for r in range(high - 4, high + 1)):
            return high
    return 0


def hand_rank(cards):
    """Comparable integer for the best hand in `cards`, in eval7's encoding.

    eval7 needs five or more cards. Smaller sets (a three-card flop, or a flop plus one
    exposed card) are scored here with the same layout: category in the high byte, then
    the deciding ranks in four-bit nibbles. That makes "the exposed card plus the board"
    a guaranteed lower bound on an opponent's hand that compares directly with ours.
    """
    if len(cards) >= 5:
        return eval7.evaluate([EVAL[c] for c in cards])
    counts = {}
    suits = {}
    for c in cards:
        r = VALUE[c]
        counts[r] = counts.get(r, 0) + 1
        suits.setdefault(c[1], []).append(r)
    ordered = sorted(counts, reverse=True)
    flush = next((sorted(rs, reverse=True) for rs in suits.values() if len(rs) >= 5), [])
    straight = _straight_high(ordered)
    straight_flush = _straight_high(flush) if flush else 0
    trips = sorted((r for r in ordered if counts[r] >= 3), reverse=True)
    pairs = sorted((r for r in ordered if counts[r] >= 2), reverse=True)
    quads = next((r for r in ordered if counts[r] == 4), 0)
    if straight_flush:
        category, kickers = 8, [straight_flush]
    elif quads:
        category, kickers = 7, [quads] + [r for r in ordered if r != quads][:1]
    elif trips and any(r != trips[0] for r in pairs):
        category, kickers = 6, [trips[0], next(r for r in pairs if r != trips[0])]
    elif flush:
        category, kickers = 5, flush[:5]
    elif straight:
        category, kickers = 4, [straight]
    elif trips:
        category, kickers = 3, [trips[0]] + [r for r in ordered if r != trips[0]][:2]
    elif len(pairs) >= 2:
        category, kickers = 2, pairs[:2] + [r for r in ordered if r not in pairs[:2]][:1]
    elif pairs:
        category, kickers = 1, pairs[:1] + [r for r in ordered if r != pairs[0]][:3]
    else:
        category, kickers = 0, ordered[:5]
    return (category << 24) + sum((r - 2) << (16 - 4 * i) for i, r in enumerate(kickers))


def category(rank):
    """Hand category of a `hand_rank` value: 0 high card ... 8 straight flush."""
    return rank >> 24
