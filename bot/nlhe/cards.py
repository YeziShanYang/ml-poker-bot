# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Card encoding shared by every module.

A card is an int in 0..51: rank * 4 + suit, with ranks 0..12 for 2..A and suits
0..3 for c, d, h, s. The 1,326 two-card combinations are indexed in a fixed order
(`COMBOS`), and `COMBO_INDEX[a, b]` maps a pair of cards back to its row.
"""

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def parse(card):
    """'Ah' -> 50. Accepts an int, a two-character string, or an SDK `Card`."""
    if isinstance(card, (int, np.integer)):
        return int(card)
    text = str(card)
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def name(card):
    return RANKS[card >> 2] + SUITS[card & 3]


def rank(card):
    return card >> 2


def suit(card):
    return card & 3


def _combos():
    rows = [(a, b) for a in range(52) for b in range(a + 1, 52)]
    combos = np.array(rows, dtype=np.int16)
    index = np.full((52, 52), -1, dtype=np.int32)
    for i, (a, b) in enumerate(rows):
        index[a, b] = i
        index[b, a] = i
    return combos, index


COMBOS, COMBO_INDEX = _combos()
N_COMBOS = len(COMBOS)

# CARD_IN_COMBO[c] is a boolean row over the 1,326 combos: does the combo use card c?
CARD_IN_COMBO = np.zeros((52, N_COMBOS), dtype=bool)
for _c in range(52):
    CARD_IN_COMBO[_c] = (COMBOS[:, 0] == _c) | (COMBOS[:, 1] == _c)


def blocked_mask(cards):
    """Boolean mask over combos that use any of `cards`."""
    mask = np.zeros(N_COMBOS, dtype=bool)
    for c in cards:
        mask |= CARD_IN_COMBO[c]
    return mask


def hand_class(a, b):
    """Index 0..168 of the starting-hand class (pair, suited, offsuit)."""
    ra, rb = a >> 2, b >> 2
    hi, lo = max(ra, rb), min(ra, rb)
    if hi == lo:
        return hi  # 0..12 pairs
    suited = (a & 3) == (b & 3)
    # 78 suited then 78 offsuit classes, by (hi, lo)
    k = hi * (hi - 1) // 2 + lo
    return 13 + k + (0 if suited else 78)


COMBO_CLASS = np.array([hand_class(int(a), int(b)) for a, b in COMBOS], dtype=np.int16)


def class_name(index):
    if index < 13:
        return RANKS[index] * 2
    k = index - 13
    suited = k < 78
    k = k if suited else k - 78
    hi = 1
    while (hi + 1) * hi // 2 <= k:
        hi += 1
    lo = k - hi * (hi - 1) // 2
    return RANKS[hi] + RANKS[lo] + ("s" if suited else "o")
