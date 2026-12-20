# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Preflop hand strength for three hole cards, from the precomputed tables."""

from .. import learned
from ..cards import INDEX, VALUE


def percentile(cards):
    """Percentile of a three-card hand among all 22,100 (0 = worst, 1 = best)."""
    try:
        key = tuple(sorted(INDEX[c] for c in cards))
        if key in learned.PERCENTILE:
            return learned.PERCENTILE[key]
    except Exception:  # noqa: BLE001
        pass
    # Fallback heuristic if the table is missing: high cards and pairs.
    ranks = sorted((INDEX[c] // 4 for c in cards if c in INDEX), reverse=True)
    if not ranks:
        return 0.5
    score = sum(ranks) / (13.0 * len(ranks))
    if len(set(ranks)) < len(ranks):
        score += 0.3
    return min(0.99, score)


def equity_vs_top(p, x):
    """Equity of a hand at percentile p against a range made of the top fraction x of hands.

    Averages the bucket-vs-bucket equity matrix over the opponent buckets in that range,
    with a fractional weight for the partial bucket at its edge.
    """
    buckets = learned.BUCKETS
    hero_bucket = min(buckets - 1, max(0, int(p * buckets)))
    row = learned.BUCKET_EQUITY[hero_bucket]
    width = max(0.02, min(1.0, x)) * buckets
    whole = int(width)
    total = learned.BUCKET_EQUITY_SUFFIX[hero_bucket][whole]
    if whole < buckets:
        total += (width - whole) * row[buckets - whole - 1]
    return total / width


def best_pair_score(cards):
    """Hand-tuned score of the best two-card hold'em hand inside three cards.

    Used as an input feature of the open-fold model, which was fitted on this score.
    """
    scores = []
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            a, b = sorted((VALUE[cards[i]], VALUE[cards[j]]), reverse=True)
            if a == b:
                score = 0.43 + 0.041 * a
            else:
                score = 0.16 + 0.022 * a + 0.010 * b
                score += 0.055 * (cards[i][1] == cards[j][1])
                score += 0.035 * (a - b == 1) + 0.015 * (a - b == 2)
                score += 0.035 * (a == 14 and b >= 10)
            scores.append(score)
    scores.sort(reverse=True)
    # Small bonus for a second good pair: three cards give a choice on the flop.
    return min(0.995, scores[0] + (0.025 * max(0.0, scores[1] - 0.45) if len(scores) > 1 else 0))
