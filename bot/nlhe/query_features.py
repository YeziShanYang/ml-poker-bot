# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Inputs for the hand-query model, split by whether they depend on our hole cards.

The public part (state numbers that do not involve our cards, the board and the
hand's actions) is encoded once per decision. The per-hand part (two cards and four
numbers about them) is computed for any set of hands at once, so one forward pass can
score every hand a player could hold.

Suits are relabelled by order of first appearance on the board, then in the hand. The
public tokens only contain board suits, so a hand's relabelling of the suits that are
not on the board never conflicts with the shared public encoding.

Per-hand numbers: pot share against as many random hands as there are opponents, pot
share against one random hand, made-hand class on the board, and a flush-draw flag.
Before the flop the pot shares come from the preflop table. After it, the single-hand
path (training rollouts) uses the batched Monte Carlo estimate from `features`, and
the all-hands path draws shared runouts and compares each hand exactly against every
compatible opponent combo on each runout; both estimate the same quantity.
"""

import numpy as np

from . import cards as C
from . import evaluator as E
from .features import F_STATE, NO_CARD, action_rows, state_vector, MAX_ACTIONS, F_ACTION
from .actions import legal_mask

HAND_DEPENDENT = (26, 27) + tuple(range(28, 37)) + (40,)
PUBLIC_IDX = np.array([i for i in range(52) if i not in HAND_DEPENDENT])
F_PUBLIC = len(PUBLIC_IDX)  # 40
F_HAND = 15  # pot shares (2), made-hand class (9), flush draw, range read (3)
RUNOUTS = 16
CARD_COMBOS = np.array([np.flatnonzero(C.CARD_IN_COMBO[c]) for c in range(52)])  # (52, 51)


def board_map(board):
    mapping = {}
    for c in board:
        if c & 3 not in mapping:
            mapping[c & 3] = len(mapping)
    return mapping


def canonical_hands(holes, board):
    """(N, 2) canonical cards, higher rank first, suits by board then hand order."""
    base = board_map(board)
    out = np.empty((len(holes), 2), dtype=np.int64)
    for i, (a, b) in enumerate(holes):
        m = dict(base)
        for c in (a, b):
            if c & 3 not in m:
                m[c & 3] = len(m)
        ca, cb = (a >> 2) * 4 + m[a & 3], (b >> 2) * 4 + m[b & 3]
        out[i] = (ca, cb) if (ca >> 2, ca & 3) >= (cb >> 2, cb & 3) else (cb, ca)
    return out


def public_inputs(o, opponent=None):
    """(board cards (5,), public features (F_PUBLIC,), actions, action_valid, legal mask)."""
    v = state_vector(o, 0.0, 0.0, opponent, None)
    m = board_map(o.board)
    board = np.full(5, NO_CARD, dtype=np.int64)
    for i, c in enumerate(o.board):
        board[i] = (c >> 2) * 4 + m[c & 3]
    actions = np.zeros((MAX_ACTIONS, F_ACTION), dtype=np.float32)
    valid = np.zeros(MAX_ACTIONS, dtype=bool)
    rows = action_rows(o)[-MAX_ACTIONS:]
    if rows:
        actions[:len(rows)] = rows
        valid[:len(rows)] = True
    return board, v[PUBLIC_IDX].astype(np.float32), actions, valid, legal_mask(o)


def _draws_and_classes(holes, board):
    n = len(holes)
    feats = np.zeros((n, 10), dtype=np.float32)  # class one-hot (9), flush draw
    if len(board) < 3:
        return feats
    hands = np.concatenate([holes, np.broadcast_to(np.array(board), (n, len(board)))], axis=1)
    feats[np.arange(n), E.evaluate(hands) >> 20] = 1.0
    if len(board) < 5:
        board_suits = np.bincount(np.array(board) & 3, minlength=4)
        for s in range(4):
            n_hole = ((holes & 3) == s).sum(axis=1)
            feats[:, 9] = np.maximum(feats[:, 9], ((n_hole > 0) & (board_suits[s] + n_hole == 4)))
    return feats


def hand_features(holes, board, eq_multi, eq_hu, read=None):
    """(N, F_HAND) from precomputed pot shares.

    `read` is (pot share against the opponent's predicted range, its concentration)
    for the hand being played, or None when there is no read (then the slot holds the
    pot share against a random hand and the flag is 0, as in `features.set_read`)."""
    out = np.zeros((len(holes), F_HAND), dtype=np.float32)
    out[:, 0] = eq_multi
    out[:, 1] = eq_hu
    out[:, 2:12] = _draws_and_classes(np.asarray(holes, dtype=np.int64), list(board))
    if read is None:
        out[:, 12] = eq_hu
    else:
        out[:, 12], out[:, 13], out[:, 14] = read[0], 1.0, read[1]
    return out


def all_hands_equity(holes, board, opponents, tables, rng, runouts=RUNOUTS):
    """(eq vs `opponents` random hands, eq vs one) for every hole in `holes` (N, 2)."""
    holes = np.asarray(holes, dtype=np.int64)
    n = len(holes)
    board = [int(c) for c in board]
    if not board:
        cls = np.array([C.hand_class(int(a), int(b)) for a, b in holes])
        row = tables.preflop[cls]
        return row[:, min(opponents, 5) - 1].astype(np.float64), row[:, 0].astype(np.float64)
    missing = 5 - len(board)
    if missing == 0:
        outs = [[]]
    else:
        outs = E.sample_cards(rng, board, missing, runouts).tolist()
    hole_idx = C.COMBO_INDEX[holes[:, 0], holes[:, 1]]
    hu_sum = np.zeros(n)
    multi_sum = np.zeros(n)
    count = np.zeros(n)
    for extra in outs:
        full = board + [int(c) for c in extra]
        values = E.combo_values(full)
        live = values >= 0
        lv = np.sort(values[live])
        v = values[hole_idx]
        ok = v >= 0
        below = np.searchsorted(lv, v, "left").astype(np.float64)
        ties = np.searchsorted(lv, v, "right") - below
        total = float(live.sum()) + 1.0
        for col in (0, 1):
            vals = values[CARD_COMBOS[holes[:, col]]]
            m = vals >= 0
            below -= ((vals < v[:, None]) & m).sum(axis=1)
            ties -= ((vals == v[:, None]) & m).sum(axis=1)
            total = total - m.sum(axis=1)
        ties += 1.0  # the hole's own combo was removed twice above
        hs = (below + 0.5 * ties) / np.maximum(total, 1.0)
        hu_sum += np.where(ok, hs, 0.0)
        multi_sum += np.where(ok, hs ** opponents, 0.0)
        count += ok
    count = np.maximum(count, 1)
    return multi_sum / count, hu_sum / count


def all_hand_inputs(o, holes, tables, rng):
    """Canonical cards (N, 2) and per-hand features (N, F_HAND) for many hands at `o`."""
    from .obs import opponents_in_hand
    opponents = max(1, len(opponents_in_hand(o)))
    eq_multi, eq_hu = all_hands_equity(holes, o.board, opponents, tables, rng)
    return canonical_hands(holes, o.board), hand_features(holes, o.board, eq_multi, eq_hu)


__all__ = ["F_PUBLIC", "F_HAND", "PUBLIC_IDX", "public_inputs", "hand_features",
           "all_hand_inputs", "all_hands_equity", "canonical_hands", "F_STATE"]
