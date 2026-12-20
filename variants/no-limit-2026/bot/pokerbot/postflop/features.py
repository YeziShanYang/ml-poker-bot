# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Features and likelihood of the postflop response model.

The same `features` function is used offline to fit the model
(`training/fit_response_model.py`) and live to evaluate it, so training and inference
cannot drift apart.

The model is a multinomial logistic regression over {fold, call, raise} for a player
holding (hidden, exposed) on a board. Every player exposes one card after the flop, so
only their single hidden card is unknown: at most 45 possibilities on the flop, few enough
to sum over.
"""

import math

import eval7

from ..cards import BIT, EVAL, STRAIGHT_OUTS, VALUE

FEATURE_NAMES = (
    "bias",
    "hand strength (category + top rank) / 9",
    "improves on the board (river), else strength",
    "highest hole card / 14",
    "four to a flush",
    "straight outs / 2",
    "price / stack",
    "pot odds",
    "log1p(stack / pot) / 4",
    "players in hand / 8",
    "aggressor's exposed card: board strength it makes",
    "aggressor's exposed card: suit count on board / 5",
)


def board_info(board):
    """Per-board values reused across every candidate hidden card."""
    cards = tuple(EVAL[c] for c in board)
    rank = eval7.evaluate(cards) if len(board) == 5 else 0
    mask = 0
    for c in board:
        mask |= BIT[c]
    suits = {s: sum(c[1] == s for c in board) for s in "cdhs"}
    return board, cards, rank, mask, suits, {}


def features(hidden, shown, info, stack, pot, call, players, threat=None):
    """Feature vector for a player holding `hidden` + `shown`, facing `call` chips.

    `threat` is the exposed card of the player who bet into them, if any.
    """
    board, cards, board_rank, mask, suits, threat_cache = info
    rank = eval7.evaluate(cards + (EVAL[hidden], EVAL[shown]))
    strength = ((rank >> 24) + ((rank >> 16) & 15) / 16) / 9
    hidden_value = VALUE[hidden]
    shown_value = VALUE[shown]
    flush = straight = 0.
    if len(board) < 5:
        flush = float(any(suits[s] + (hidden[1] == s) + (shown[1] == s) == 4 for s in (hidden[1], shown[1])))
        straight = min(1., STRAIGHT_OUTS[mask | BIT[hidden] | BIT[shown]].bit_count() / 2)
    if threat is None:
        threat_values = (0., 0.)
    else:
        threat_values = threat_cache.get(threat)
        if threat_values is None:
            threat_rank = eval7.evaluate(cards + (EVAL[threat],))
            threat_values = (((threat_rank >> 24) + ((threat_rank >> 16) & 15) / 16) / 9, suits[threat[1]] / 5)
            threat_cache[threat] = threat_values
    return (1., strength, float(rank > board_rank) if board_rank else strength,
            max(hidden_value, shown_value) / 14, flush, straight,
            min(call, stack) / max(1, stack), min(call, stack) / max(1, pot + min(call, stack)),
            math.log1p(stack / max(1, pot)) / 4, players / 8) + threat_values


def probabilities(x, weights, can_fold=True, can_raise=True):
    """(P(fold), P(call), P(raise)) by softmax; fold is the reference class (logit 0)."""
    logits = [0., sum(v * w[1] for v, w in zip(x, weights)), sum(v * w[2] for v, w in zip(x, weights))]
    if not can_fold:
        logits[0] = -1000.
    if not can_raise:
        logits[2] = -1000.
    high = max(logits)
    p = [math.exp(v - high) for v in logits]
    total = sum(p)
    return p[0] / total, p[1] / total, p[2] / total
