# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The policy's action probabilities at one heads-up decision for every hand the decider could hold.

`Policy.evaluate` decides from the actual hole cards: equity features, a read of the
opponent's range (range model, calibration, the 4-bet prior, then the pot share against the
read, its concentration and a range summary), then the transformer. `hand_probs` runs that
pipeline for many candidate holes at once. Only the hole-dependent inputs change between
candidates: the card tokens (the suit labelling follows the hole), the equity features, the
made-hand class, the flush-draw flag and everything in the read. The rest comes from one
encoding of the decision.

Uses: Bayes ranges over a known strategy (our own, or a simulated opponent running the same
pipeline), as in `ranges.ExactRangeEstimator`.

The order of the two hole cards matters: `features.suit_map` labels suits in order of
appearance, so (A of hearts, K of spades) and (K of spades, A of hearts) give different card
tokens, and the policy can answer them differently. A combo's probability is therefore the
average over its two orders (`both_orders`), as for a hand dealt in either order.

Approximations, all small: the Monte Carlo deals behind the flop and turn equity features and
the pot share are drawn fresh (the bot seeds its own from the state), and preflop each
starting-hand class is scored once with one representative hole in each order (card removal
within a class is ignored). On the river both equities are exact.
"""

import numpy as np

from . import cards as C
from . import evaluator as E
from . import features as F
from .actions import apply_allin_rule
from .calibration import TEMPERATURES
from .obs import opponents_in_hand
from .range_model import target_inputs
from .raise_prior import MIN_DEPTH_BB, depth_bb, prior, raise_level, weight
from .reads import UNIFORM_SHARE
from .transformer import masked_softmax

_COMBOS = C.COMBOS.astype(np.int64)
_CLASS_REP = {}
for _i, (_a, _b) in enumerate(C.COMBOS):
    _CLASS_REP.setdefault(int(C.COMBO_CLASS[_i]), _i)


def blocked_by(holes):
    """(N, 1326) True where a combo shares a card with the hole in that row."""
    holes = np.asarray(holes, dtype=np.int64)
    a, b = _COMBOS[:, 0][None], _COMBOS[:, 1][None]
    h0, h1 = holes[:, :1], holes[:, 1:2]
    return (a == h0) | (a == h1) | (b == h0) | (b == h1)


def canonical_cards(holes, board):
    """(N, 7) card tokens as `features.encode` writes them for each hole."""
    out = np.full((len(holes), F.N_CARD_SLOTS), F.NO_CARD, dtype=np.int64)
    for j, hole in enumerate(holes):
        hole = (int(hole[0]), int(hole[1]))
        mapping = F.suit_map(hole, board)
        ordered = sorted(hole, key=lambda c: (c >> 2, mapping[c & 3]), reverse=True)
        for k, c in enumerate(ordered):
            out[j, k] = F.canonical(c, mapping)
        for k, c in enumerate(board):
            out[j, 2 + k] = F.canonical(c, mapping)
    return out


def canonical_index(holes, board):
    """(N, 1326) index of each real combo's canonical counterpart, per hole."""
    out = np.zeros((len(holes), C.N_COMBOS), dtype=np.int64)
    for j, hole in enumerate(holes):
        mapping = F.suit_map((int(hole[0]), int(hole[1])), board)
        canon = np.array([F.canonical(c, mapping) for c in range(52)], dtype=np.int64)
        out[j] = C.COMBO_INDEX[canon[_COMBOS[:, 0]], canon[_COMBOS[:, 1]]]
    return out


def equity_vs_random(holes, board, tables, rng, samples):
    """(N,) pot share against one random hand: preflop table, exact on the river, else Monte Carlo."""
    holes = np.asarray(holes, dtype=np.int64)
    if not board:
        return tables.preflop[[C.hand_class(int(h[0]), int(h[1])) for h in holes], 0].astype(np.float64)
    if len(board) == 5:
        values = E.combo_values(list(board))
        mine = E.evaluate(np.concatenate([holes, np.broadcast_to(np.array(board), (len(holes), 5))], axis=1))
        live = (values >= 0)[None] & ~blocked_by(holes)
        win = (values[None] < mine[:, None]) + 0.5 * (values[None] == mine[:, None])
        return (win * live).sum(axis=1) / live.sum(axis=1)
    boards = np.broadcast_to(np.array(board, dtype=np.int64), (len(holes), len(board)))
    return F._group_equity(holes, boards, 1, samples, rng)


def pot_share(holes, board, ranges, rng, samples):
    """(N,) pot share of each hole against the opponent range in the same row of `ranges` (N, 1326)."""
    holes = np.asarray(holes, dtype=np.int64)
    n = len(holes)
    if len(board) == 5:
        values = E.combo_values(list(board))
        mine = E.evaluate(np.concatenate([holes, np.broadcast_to(np.array(board), (n, 5))], axis=1))
        p = ranges * (values >= 0)[None]
        win = (values[None] < mine[:, None]) + 0.5 * (values[None] == mine[:, None])
        return (p * win).sum(axis=1) / np.maximum(p.sum(axis=1), 1e-300)
    cum = np.cumsum(ranges, axis=1)
    cum = cum / cum[:, -1:]
    flat = (cum + np.arange(n)[:, None]).ravel()
    u = rng.random((n, samples)) + np.arange(n)[:, None]
    draws = np.minimum(np.searchsorted(flat, u.ravel()).reshape(n, samples) - np.arange(n)[:, None] * C.N_COMBOS,
                       C.N_COMBOS - 1)
    opp = _COMBOS[draws]  # (n, S, 2)
    missing = 5 - len(board)
    known = np.concatenate([np.broadcast_to(holes[:, None, :], (n, samples, 2)),
                            np.broadcast_to(np.array(board, dtype=np.int64), (n, samples, len(board))), opp], axis=2)
    run = rng.integers(0, 52, size=(n, samples, missing))
    for _ in range(64):
        bad = (run[..., None] == known[..., None, :]).any(-1)
        for j in range(1, missing):
            bad[..., j] |= (run[..., :j] == run[..., j:j + 1]).any(-1)
        if not bad.any():
            break
        run[bad] = rng.integers(0, 52, size=int(bad.sum()))
    full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (n, samples, len(board))), run], axis=2)
    mine = E.evaluate(np.concatenate([np.broadcast_to(holes[:, None, :], (n, samples, 2)), full], axis=2))
    theirs = E.evaluate(np.concatenate([opp, full], axis=2))
    return (np.where(mine > theirs, 1.0, np.where(mine == theirs, 0.5, 0.0))).mean(axis=1)


def concentration_rows(p):
    """Row-wise `reads.concentration`: 1 - entropy / log(support size)."""
    out = np.ones(len(p))
    for j, row in enumerate(p):
        q = row[row > 0]
        if len(q) > 1:
            out[j] = 1.0 - float(-(q * np.log(q)).sum() / np.log(len(q)))
    return out


def seat_range_rows(o, holes, ranges, preflop_vs1):
    """(N, F_SEAT_RANGE): `features.seat_range_rows` for the one opponent, per hole."""
    holes = np.asarray(holes, dtype=np.int64)
    n = len(holes)
    p = ranges / ranges.sum(axis=1, keepdims=True)
    out = np.zeros((n, F.F_SEAT_RANGE), dtype=np.float32)
    board = list(o.board)
    if board:
        values = E.combo_values(board)
        mine = E.evaluate(np.concatenate([holes, np.broadcast_to(np.array(board), (n, len(board)))], axis=1))
        live = (values >= 0)[None] & ~blocked_by(holes)
        bucket = F.POSTFLOP_BUCKETS[np.maximum(values, 0) >> 20]
        ahead = values[None] > mine[:, None]
        tied = values[None] == mine[:, None]
        nut_line = np.array([np.quantile(values[row], 1.0 - F.NUT_SHARE) if row.any() else np.inf for row in live])
        nuts = values[None] >= nut_line[:, None]
    else:
        strength = preflop_vs1[C.COMBO_CLASS]
        mine = preflop_vs1[[C.hand_class(int(h[0]), int(h[1])) for h in holes]]
        bucket = np.searchsorted(F.PREFLOP_BANDS, strength, side="right")
        ahead = strength[None] > mine[:, None] + 1e-6
        tied = np.abs(strength[None] - mine[:, None]) <= 1e-6
        nuts = np.broadcast_to(strength >= F.PREFLOP_NUTS, (n, C.N_COMBOS))
    out[:, 0] = 1.0
    out[:, 1] = concentration_rows(p)
    out[:, 2] = (p * ahead).sum(axis=1)
    out[:, 3] = (p * tied).sum(axis=1)
    onehot = np.zeros((C.N_COMBOS, 7))
    onehot[np.arange(C.N_COMBOS), np.minimum(bucket, 6)] = 1.0
    out[:, 4:11] = p @ onehot
    out[:, 11] = (p * nuts).sum(axis=1)
    return out


def calibrated(p, w):
    """`ReadCalibrator.adjust` for rows of raw reads, given the calibrator's weights for the seat."""
    if w is None or w[0] > 0.999:
        return p
    live = p > 0
    out = np.zeros_like(p)
    for wk, t in zip(w, TEMPERATURES):
        if t == 0.0:
            q = live.astype(float)
        else:
            q = np.where(live, np.exp(t * np.log(np.where(live, p, 1.0))), 0.0)
        out += wk * q / q.sum(axis=1, keepdims=True)
    return out


def read_ranges(range_model, o, target, cards, numeric, actions, valid, holes, memory=None, calib_weights=None,
                fourbets=None):
    """(N, 1326) the read of `target` for each hole: `reads.predicted_ranges`, then calibration, then the
    4-bet prior when `fourbets` = (chances, 4-bets) is given (the bot's raise prior)."""
    n = len(holes)
    board = list(o.board)
    flags, facts = target_inputs(o, target)
    if memory is None:
        from .range_model import empty_memory
        memory = empty_memory()
    logits = range_model.forward(cards, numeric, actions, valid,
                                 np.broadcast_to(flags, (n,) + flags.shape), np.broadcast_to(facts, (n,) + facts.shape),
                                 np.broadcast_to(memory[0], (n,) + memory[0].shape),
                                 np.broadcast_to(memory[1], (n,) + memory[1].shape))
    real = np.take_along_axis(logits, canonical_index(holes, board), axis=1)
    live = ~blocked_by(holes) & ~C.blocked_mask(board)[None]
    real = np.where(live, real, -np.inf)
    p = np.exp(real - real.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p = (1 - UNIFORM_SHARE) * p + UNIFORM_SHARE * live / live.sum(axis=1, keepdims=True)
    p = calibrated(p, calib_weights)
    if fourbets is not None:
        level = raise_level(o, target)
        if level >= 3 and depth_bb(o, target) >= MIN_DEPTH_BB:
            w = weight(*fourbets)
            q = np.stack([prior(level, [int(h[0]), int(h[1])] + board) for h in holes])
            p = w * q + (1 - w) * p
            p = p / p.sum(axis=1, keepdims=True)
    return p


def hand_probs(policy, o, holes, opponent=None, seats=None, range_model=None, memory=None, calib_weights=None,
               fourbets=None, rng=None, samples=F.EQUITY_SAMPLES, both_orders=True):
    """(N, n_actions) the policy's action probabilities at heads-up decision `o` for each hole in `holes`.

    `opponent` and `seats` are the decider's tendency inputs (as passed to `Policy.evaluate`);
    `range_model`, `memory` ((tokens, valid) for the opponent), `calib_weights` (the calibrator's
    weights for the opponent) and `fourbets` ((chances, 4-bets) of the opponent, when the raise
    prior is on) reproduce the bot's read. Without a range model the read is left missing. With
    `both_orders`, each row is the average over the hole's two card orders; otherwise the order given."""
    opps = opponents_in_hand(o)
    if len(opps) != 1:
        raise ValueError("hand_probs supports heads-up decisions only")
    rng = np.random.default_rng() if rng is None else rng
    holes = np.asarray(holes, dtype=np.int64).reshape(-1, 2)
    board = list(o.board)
    back = None
    if not board:  # one representative hole per starting-hand class
        classes = np.array([C.hand_class(int(h[0]), int(h[1])) for h in holes])
        uniq, back = np.unique(classes, return_inverse=True)
        holes = _COMBOS[[_CLASS_REP[int(c)] for c in uniq]]
    n = len(holes)
    if both_orders:
        holes = np.concatenate([holes, holes[:, ::-1]])
    out = _probs(policy, o, holes, opponent, seats, range_model, memory, calib_weights, fourbets, rng, samples,
                 opps[0])
    if both_orders:
        out = 0.5 * (out[:n] + out[n:])
    return out if back is None else out[back]


def _probs(policy, o, holes, opponent, seats, range_model, memory, calib_weights, fourbets, rng, samples, target):
    n = len(holes)
    board = list(o.board)
    _, numeric0, actions0, valid0, mask0 = F.encode(o, 0.5, 0.5, opponent, seats=seats)
    cards = canonical_cards(holes, board)
    numeric = np.repeat(numeric0[None], n, axis=0)
    eq = equity_vs_random(holes, board, policy.tables, rng, samples)
    numeric[:, 26] = eq
    numeric[:, 27] = eq
    numeric[:, 28:37] = 0.0
    numeric[:, 40] = 0.0
    if board:
        values = E.evaluate(np.concatenate([holes, np.broadcast_to(np.array(board), (n, len(board)))], axis=1))
        numeric[np.arange(n), 28 + (values >> 20)] = 1.0
        numeric[:, 40] = [F.flush_draw((int(h[0]), int(h[1])), board) for h in holes]
    numeric[:, 52], numeric[:, 53], numeric[:, 54] = eq, 0.0, 0.0  # read missing, as the range model sees it
    actions = np.broadcast_to(actions0, (n,) + actions0.shape)
    valid = np.broadcast_to(valid0, (n,) + valid0.shape)
    if range_model is not None:
        p = read_ranges(range_model, o, target, cards, numeric, actions, valid, holes, memory, calib_weights,
                        fourbets)
        numeric[:, 52] = pot_share(holes, board, p, rng, samples)
        numeric[:, 53] = 1.0
        numeric[:, 54] = concentration_rows(p)
        slot = F.seat_order(o)[:F.SEAT_SLOTS].index(target)
        start = F.SEAT_RANGE_START + slot * F.F_SEAT_RANGE
        numeric[:, start:start + F.F_SEAT_RANGE] = seat_range_rows(o, holes, p, policy.tables.preflop[:, 0])
    logits, _ = policy.model.forward(cards, numeric, np.ascontiguousarray(actions), np.ascontiguousarray(valid))
    mask = apply_allin_rule(mask0, o, getattr(policy, "allin_rule", None), logits.shape[1])[:logits.shape[1]]
    return masked_softmax(logits, np.broadcast_to(mask, logits.shape))


def behavior(probs, prune):
    """The distribution `Policy.choose` samples from: actions under `prune` dropped, rows renormalized."""
    p = np.where(probs >= prune, probs, 0.0)
    empty = p.sum(axis=-1, keepdims=True) <= 0
    p = np.where(empty, probs, p)
    return p / p.sum(axis=-1, keepdims=True)
