# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Range reads: the range model's predictions turned into features the policy can use.

For every opponent still in the hand, the range model predicts a distribution over that
player's combos (5% mixed with uniform as a hedge against model error). The read for a
decision is our pot share against all of those ranges together, and how concentrated
they are. The bot and the trainer both call `read_batch`, so the policy sees the same
features in both.

Pot share: heads-up on the river it is exact (every combo evaluated, weighted).
Otherwise `EQUITY_SAMPLES` deals are drawn: one combo per opponent from their
predicted range (deals where two opponents' combos share a card are redrawn), then a
random runout.
"""

import numpy as np

from . import cards as C
from . import evaluator as E
from .features import EQUITY_SAMPLES
from .obs import opponents_in_hand
from .range_model import canonical_combo_index, target_inputs

UNIFORM_SHARE = 0.05


def predicted_ranges(model, rows):
    """rows: list of (obs, enc, target seat, (memory, memory_valid)).

    Returns (N, 1326) probabilities over real combos with our cards and the board
    removed and `UNIFORM_SHARE` of uniform mixed in."""
    if not rows:
        return np.zeros((0, C.N_COMBOS))
    targets = [target_inputs(o, t) for o, _, t, _ in rows]
    logits = model.forward(
        np.stack([r[1][0] for r in rows]), np.stack([r[1][1] for r in rows]),
        np.stack([r[1][2] for r in rows]), np.stack([r[1][3] for r in rows]),
        np.stack([t[0] for t in targets]), np.stack([t[1] for t in targets]),
        np.stack([r[3][0] for r in rows]), np.stack([r[3][1] for r in rows]))
    out = np.zeros((len(rows), C.N_COMBOS))
    for i, (o, _, _, _) in enumerate(rows):
        real = logits[i][canonical_combo_index(o.hole, o.board)]
        live = ~C.blocked_mask(list(o.hole) + list(o.board))
        real = np.where(live, real, -np.inf)
        p = np.exp(real - real.max())
        p /= p.sum()
        out[i] = (1 - UNIFORM_SHARE) * p + UNIFORM_SHARE * live / live.sum()
    return out


def concentration(p):
    """1 - entropy / log(support size): 0 for a uniform guess, 1 for a single combo."""
    q = p[p > 0]
    return 1.0 - float(-(q * np.log(q)).sum() / np.log(len(q))) if len(q) > 1 else 1.0


def _sample_combos(probs, u):
    cum = np.cumsum(probs)
    return np.minimum(np.searchsorted(cum, u * cum[-1]), C.N_COMBOS - 1)


def equity_vs_ranges(hole, board, ranges, rng, samples=EQUITY_SAMPLES):
    """Pot share of `hole` against opponents holding combos from `ranges` (list of (1326,))."""
    hole = [int(c) for c in hole]
    board = [int(c) for c in board]
    if len(ranges) == 1 and len(board) == 5:
        values = E.combo_values(board)
        mine = E.evaluate_one(hole + board)
        p = ranges[0] * (values >= 0)
        win = (values < mine) + 0.5 * (values == mine)
        return float((p * win).sum() / p.sum())
    k = len(ranges)
    draws = np.stack([_sample_combos(r, rng.random(samples)) for r in ranges], axis=1)  # (S, k)
    for _ in range(32):  # redraw deals where two opponents' combos share a card
        cards = C.COMBOS[draws].reshape(samples, 2 * k)
        clash = np.zeros(samples, dtype=bool)
        for a in range(2 * k):
            for b in range(a + 1, 2 * k):
                if a // 2 != b // 2:
                    clash |= cards[:, a] == cards[:, b]
        if not clash.any():
            break
        for j, r in enumerate(ranges):
            draws[clash, j] = _sample_combos(r, rng.random(int(clash.sum())))
    opp = C.COMBOS[draws].astype(np.int64)  # (S, k, 2)
    missing = 5 - len(board)
    known = np.concatenate([np.broadcast_to(np.array(hole + board), (samples, 2 + len(board))),
                            opp.reshape(samples, 2 * k)], axis=1)
    run = rng.integers(0, 52, size=(samples, missing))
    for _ in range(64):
        if missing == 0:
            break
        bad = (run[..., None] == known[:, None, :]).any(-1)
        for j in range(1, missing):
            bad[:, j] |= (run[:, :j] == run[:, j:j + 1]).any(-1)
        if not bad.any():
            break
        run[bad] = rng.integers(0, 52, size=int(bad.sum()))
    full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (samples, len(board))),
                           run], axis=1)
    mine = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole), (samples, 2)), full], axis=1))
    best = np.full(samples, -1, dtype=np.int64)
    ties = np.zeros(samples)
    for j in range(k):
        theirs = E.evaluate(np.concatenate([opp[:, j], full], axis=1))
        ties = np.where(theirs > best, 1, np.where(theirs == best, ties + 1, ties))
        best = np.maximum(best, theirs)
    share = np.where(mine > best, 1.0, np.where(mine == best, 1.0 / (ties + 1), 0.0))
    return float(share.mean())


def read_batch(model, items, rng, adjust=None, samples=EQUITY_SAMPLES):
    """items: list of (obs, enc, memory lookup: seat -> (memory, valid), calibrator or None).

    Returns, per decision, ({opponent seat: range}, (pot share vs those ranges,
    mean concentration)). With a `calibration.ReadCalibrator`, each raw prediction is
    recorded for later scoring and replaced by its calibrated version. `adjust(obs,
    seat, range)`, when given, returns the range to use (the live bot's 4-bet prior).
    `samples` sets the deals behind the pot share (the live bot uses more than training)."""
    rows, owner = [], []
    for i, item in enumerate(items):
        o, enc, memory_of = item[:3]
        for t in opponents_in_hand(o):
            rows.append((o, enc, t, memory_of(t)))
            owner.append((i, t))
    probs = predicted_ranges(model, rows)
    per = [dict() for _ in items]
    for (i, t), p in zip(owner, probs):
        calibrator = items[i][3] if len(items[i]) > 3 else None
        per[i][t] = calibrator.adjust(t, p) if calibrator is not None else p
        if adjust is not None:
            per[i][t] = adjust(items[i][0], t, per[i][t])
    out = []
    for item, ranges in zip(items, per):
        o = item[0]
        if not ranges:
            out.append((ranges, None))
            continue
        seats = sorted(ranges)
        eq = equity_vs_ranges(o.hole, o.board, [ranges[s] for s in seats], rng, samples)
        conc = float(np.mean([concentration(ranges[s]) for s in seats]))
        out.append((ranges, (eq, conc)))
    return out
