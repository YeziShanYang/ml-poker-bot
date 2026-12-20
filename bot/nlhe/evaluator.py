# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Vectorized 5-, 6- and 7-card hold'em hand evaluation in NumPy.

A hand's value is an int where larger is better:
category << 20 | five 4-bit rank fields (most significant first), with categories
0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush, 6 full house,
7 quads, 8 straight flush.

Without a flush, the value depends only on the multiset of ranks. Each card adds
5**rank to a key, which is unique while no rank appears more than four times, so
`np.searchsorted` into a sorted table of every multiset of 5 to 7 ranks gives the
value. A flush is detected from 4-bit suit counters, and its rank bitmask indexes
an 8,192-entry table. With at most seven cards, a hand that holds a flush cannot
also hold quads or a full house, so the flush value is then final.

The tables are built at import (about 50 k multisets, a fraction of a second).
"""

from itertools import combinations, combinations_with_replacement

import numpy as np

from .cards import COMBOS, N_COMBOS

CATEGORY_NAMES = (
    "High Card", "Pair", "Two Pair", "Three of a Kind", "Straight",
    "Flush", "Full House", "Four of a Kind", "Straight Flush",
)

_RANK_KEY = np.array([5 ** (c >> 2) for c in range(52)], dtype=np.int64)
_SUIT_KEY = np.array([1 << (4 * (c & 3)) for c in range(52)], dtype=np.int64)
_RANK_BIT = np.array([1 << (c >> 2) for c in range(52)], dtype=np.int64)
_SUIT_OF = np.array([c & 3 for c in range(52)], dtype=np.int64)


def _pack(category, ranks):
    value = category
    for r in list(ranks)[:5] + [0] * (5 - len(ranks)):
        value = (value << 4) | r
    return value


def _straight_high(mask):
    """High rank of the best straight in a 13-bit rank mask, or -1."""
    for high in range(12, 3, -1):
        need = 0b11111 << (high - 4)
        if mask & need == need:
            return high
    if mask & 0b1000000001111 == 0b1000000001111:  # A-2-3-4-5
        return 3
    return -1


def _value_from_counts(counts):
    """Best non-flush hand value from a 13-long list of rank counts."""
    groups = sorted(((n, r) for r, n in enumerate(counts) if n), reverse=True)
    mask = sum(1 << r for r, n in enumerate(counts) if n)
    singles = sorted((r for r, n in enumerate(counts) if n), reverse=True)
    top_n, top_r = groups[0]
    if top_n == 4:
        kicker = max(r for r in singles if r != top_r)
        return _pack(7, [top_r, kicker])
    if top_n == 3 and len(groups) > 1 and groups[1][0] >= 2:
        return _pack(6, [top_r, groups[1][1]])
    high = _straight_high(mask)
    if high >= 0:
        return _pack(4, [high])
    if top_n == 3:
        return _pack(3, [top_r] + [r for r in singles if r != top_r][:2])
    if top_n == 2 and groups[1][0] == 2:
        pair_hi, pair_lo = groups[0][1], groups[1][1]
        kicker = max(r for r in singles if r not in (pair_hi, pair_lo))
        return _pack(2, [pair_hi, pair_lo, kicker])
    if top_n == 2:
        return _pack(1, [top_r] + [r for r in singles if r != top_r][:3])
    return _pack(0, singles[:5])


def _flush_value(mask):
    high = _straight_high(mask)
    if high >= 0:
        return _pack(8, [high])
    ranks = [r for r in range(12, -1, -1) if mask >> r & 1]
    return _pack(5, ranks[:5])


def _build_tables():
    keys, values = [], []
    for size in (5, 6, 7):
        for multiset in combinations_with_replacement(range(13), size):
            counts = [0] * 13
            for r in multiset:
                counts[r] += 1
            if max(counts) > 4:
                continue
            keys.append(sum(5 ** r for r in multiset))
            values.append(_value_from_counts(counts))
    order = np.argsort(keys)
    nf_keys = np.array(keys, dtype=np.int64)[order]
    nf_values = np.array(values, dtype=np.int64)[order]
    flush = np.zeros(1 << 13, dtype=np.int64)
    for mask in range(1 << 13):
        if bin(mask).count("1") >= 5:
            flush[mask] = _flush_value(mask)
    return nf_keys, nf_values, flush


_NF_KEYS, _NF_VALUES, _FLUSH_VALUES = _build_tables()


def evaluate(cards):
    """Values of hands given as an int array of shape (..., k), 5 <= k <= 7."""
    cards = np.asarray(cards, dtype=np.int64)
    shape = cards.shape[:-1]
    flat = cards.reshape(-1, cards.shape[-1])
    # Hands must not repeat a card; clipping only keeps a malformed row from raising.
    index = np.minimum(np.searchsorted(_NF_KEYS, _RANK_KEY[flat].sum(axis=1)), len(_NF_KEYS) - 1)
    values = _NF_VALUES[index]
    suit_counts = _SUIT_KEY[flat].sum(axis=1)
    flush_suit = np.full(len(flat), -1, dtype=np.int64)
    for s in range(4):
        flush_suit[((suit_counts >> (4 * s)) & 15) >= 5] = s
    rows = np.nonzero(flush_suit >= 0)[0]
    if len(rows):
        sub = flat[rows]
        in_suit = _SUIT_OF[sub] == flush_suit[rows, None]
        masks = np.bitwise_or.reduce(_RANK_BIT[sub] * in_suit, axis=1)
        values[rows] = _FLUSH_VALUES[masks]
    return values.reshape(shape)


def evaluate_one(cards):
    return int(evaluate(np.asarray(cards, dtype=np.int64)[None, :])[0])


def category(value):
    return int(value) >> 20


def category_name(value):
    return CATEGORY_NAMES[category(value)]


def reference_value(cards):
    """Slow best-of-21 evaluation, kept for tests: max over every 5-card subset."""
    best = -1
    for five in combinations(cards, 5):
        counts = [0] * 13
        for c in five:
            counts[c >> 2] += 1
        suits = {c & 3 for c in five}
        if len(suits) == 1:
            mask = sum(1 << (c >> 2) for c in five)
            value = _flush_value(mask)
        else:
            value = _value_from_counts(counts)
        best = max(best, value)
    return best


def combo_values(board):
    """Value of every one of the 1,326 hole-card combos on a 3- to 5-card board.

    Combos that share a card with the board get -1.
    """
    board = np.asarray(board, dtype=np.int64)
    blocked = np.isin(COMBOS[:, 0], board) | np.isin(COMBOS[:, 1], board)
    rows = np.nonzero(~blocked)[0]
    hands = np.concatenate(
        [COMBOS[rows].astype(np.int64), np.broadcast_to(board, (len(rows), len(board)))], axis=1
    )
    values = np.full(N_COMBOS, -1, dtype=np.int64)
    values[rows] = evaluate(hands)
    return values


def sample_cards(rng, known, count, n):
    """`n` rows of `count` distinct cards, none of them in `known` (a sequence of ints).

    Rejection sampling: draw, then redraw any card that repeats an earlier one or a
    known card. Cheap because `count` is small next to the 52-card deck.
    """
    known = np.asarray(sorted(set(int(c) for c in known)), dtype=np.int64)
    out = rng.integers(0, 52, size=(n, count))
    for _ in range(64):
        bad = np.isin(out, known)
        for j in range(1, count):
            bad[:, j] |= (out[:, :j] == out[:, j:j + 1]).any(axis=1)
        if not bad.any():
            return out
        out[bad] = rng.integers(0, 52, size=int(bad.sum()))
    raise RuntimeError("card sampling did not converge")


def equity_vs_random(hole, board, opponents, samples, rng):
    """Monte Carlo share of the pot won against `opponents` uniformly random hands.

    Ties split the pot. Returns a float in [0, 1].
    """
    hole = [int(c) for c in hole]
    board = [int(c) for c in board]
    missing = 5 - len(board)
    count = missing + 2 * opponents
    draw = sample_cards(rng, hole + board, count, samples)
    full_board = np.concatenate(
        [np.broadcast_to(np.asarray(board, dtype=np.int64), (samples, len(board))), draw[:, :missing]],
        axis=1,
    )
    mine = evaluate(np.concatenate([np.broadcast_to(np.asarray(hole), (samples, 2)), full_board], axis=1))
    best_other = np.full(samples, -1, dtype=np.int64)
    n_best = np.zeros(samples, dtype=np.int64)
    for k in range(opponents):
        theirs = evaluate(
            np.concatenate([draw[:, missing + 2 * k: missing + 2 * k + 2], full_board], axis=1)
        )
        better = theirs > best_other
        n_best = np.where(better, 1, np.where(theirs == best_other, n_best + 1, n_best))
        best_other = np.maximum(best_other, theirs)
    share = np.where(mine > best_other, 1.0, np.where(mine == best_other, 1.0 / (n_best + 1), 0.0))
    return float(share.mean())
