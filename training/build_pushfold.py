# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up jam-or-fold equilibrium by stack depth, for short-stack play.

At short stacks heads-up preflop play is close to a game with two decisions: the
small blind (the button) moves all in or folds, and the big blind calls or folds.
That game is small enough to solve exactly over the 169 starting-hand classes:

1. All-in equity of every class against every class, averaged over the combos in
   each class pair that share no card (`class_equity`). Random 5-card boards are
   drawn and every combo's hand value is computed once per board, then every pair
   of combos that share no card with each other or the board is compared at once.
   The number of card-disjoint combo pairs per class pair (`pair_counts`) gives the
   card-removal-correct chance of each matchup.
2. CFR+ on the jam/fold game at each depth (`solve`), with exploitability measured
   by exact best responses (`exploitability`).

Writes bot/models/pushfold.npz: depths (bb), jam[depth, class], call[depth, class],
the game value and exploitability per depth, and the equity table.

    python training/build_pushfold.py --boards 60000
"""

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402

N_CLASSES = 169
CLASS_ONEHOT = np.zeros((N_CLASSES, C.N_COMBOS))
CLASS_ONEHOT[C.COMBO_CLASS, np.arange(C.N_COMBOS)] = 1.0
DISJOINT = ~(C.CARD_IN_COMBO[C.COMBOS[:, 0]] | C.CARD_IN_COMBO[C.COMBOS[:, 1]])  # (1326, 1326)
DEPTHS = np.round(np.arange(1.0, 30.01, 0.5), 2)


def pair_counts():
    """(169, 169) number of ordered combo pairs (a in row class, b in column class) sharing no card."""
    return CLASS_ONEHOT @ DISJOINT.astype(np.float64) @ CLASS_ONEHOT.T


def _equity_sums(job):
    seed, boards = job
    rng = np.random.default_rng(seed)
    wins = np.zeros((C.N_COMBOS, C.N_COMBOS), dtype=np.float64)
    seen = np.zeros((C.N_COMBOS, C.N_COMBOS), dtype=np.float64)
    for _ in range(boards):
        board = rng.choice(52, 5, replace=False)
        v = E.combo_values(board)
        live = v >= 0
        ok = DISJOINT & live[:, None] & live[None, :]
        w = (v[:, None] > v[None, :]) + 0.5 * (v[:, None] == v[None, :])
        wins += np.where(ok, w, 0.0)
        seen += ok
    return wins, seen


def class_equity(boards, workers, seed):
    """(169, 169) all-in equity of the row class against the column class."""
    per = -(-boards // workers)
    jobs = [(seed + i, per) for i in range(workers)]
    if workers == 1:
        parts = [_equity_sums(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_equity_sums, jobs)
    wins = sum(p[0] for p in parts)
    seen = sum(p[1] for p in parts)
    eq_combo = np.where(seen > 0, wins / np.maximum(seen, 1), 0.0)
    counts = pair_counts()
    eq = (CLASS_ONEHOT @ (eq_combo * DISJOINT) @ CLASS_ONEHOT.T) / np.maximum(counts, 1)
    return eq, int(seen[DISJOINT].min())


def _payoffs(eq, depth, ante):
    """SB's net result in big blinds for (jam called, jam folded to, fold), per class pair."""
    called = (2.0 * eq - 1.0) * (depth + ante)
    return called, 1.0 + ante, -(0.5 + ante)


def values(jam, call, eq, counts, depth, ante=0.0):
    """Per-class expected results for each side's two options against the other's strategy.

    Returns (sb_jam, sb_fold, bb_call, bb_fold), each (169,), averaged over the
    opponent's class given ours (card removal included). The big blind's values are
    conditional on facing a jam."""
    called, stolen, folded = _payoffs(eq, depth, ante)
    p_b = counts / counts.sum(axis=1, keepdims=True)  # P(BB class | SB class)
    sb_jam = (p_b * (call[None, :] * called + (1 - call[None, :]) * stolen)).sum(axis=1)
    sb_fold = np.full(N_CLASSES, folded)
    reach = counts.T * jam[None, :]  # [bb class, sb class]: chance x SB jams
    tot = reach.sum(axis=1)
    safe = np.maximum(tot, 1e-12)
    bb_call = np.where(tot > 0, (reach * -called.T).sum(axis=1) / safe, 0.0)
    bb_fold = np.full(N_CLASSES, -stolen)
    return sb_jam, sb_fold, bb_call, bb_fold


def game_value(jam, call, eq, counts, depth, ante=0.0):
    """SB's expected result in big blinds."""
    called, stolen, folded = _payoffs(eq, depth, ante)
    joint = counts / counts.sum()
    per = jam[:, None] * (call[None, :] * called + (1 - call[None, :]) * stolen) + (1 - jam[:, None]) * folded
    return float((joint * per).sum())


def exploitability(jam, call, eq, counts, depth, ante=0.0):
    """(SB gain from best-responding to `call`, BB gain from best-responding to `jam`), in bb."""
    v = game_value(jam, call, eq, counts, depth, ante)
    sb_jam, sb_fold, _, _ = values(jam, call, eq, counts, depth, ante)
    best_jam = (sb_jam > sb_fold).astype(float)
    v_sb = game_value(best_jam, call, eq, counts, depth, ante)
    _, _, bb_call, bb_fold = values(jam, call, eq, counts, depth, ante)
    best_call = (bb_call > bb_fold).astype(float)
    v_bb = game_value(jam, best_call, eq, counts, depth, ante)
    return v_sb - v, v - v_bb


def solve(eq, counts, depth, ante=0.0, iterations=4000):
    """CFR+ with linear averaging. Returns average (jam, call) probabilities per class."""
    class_w = counts.sum(axis=1)
    r_sb = np.zeros((N_CLASSES, 2))
    r_bb = np.zeros((N_CLASSES, 2))
    avg_jam = np.zeros(N_CLASSES)
    avg_call = np.zeros(N_CLASSES)
    jam = np.full(N_CLASSES, 0.5)
    call = np.full(N_CLASSES, 0.5)
    total = 0.0
    for t in range(1, iterations + 1):
        sb_jam, sb_fold, _, _ = values(jam, call, eq, counts, depth, ante)
        ev = jam * sb_jam + (1 - jam) * sb_fold
        r_sb = np.maximum(r_sb + np.stack([sb_jam - ev, sb_fold - ev], 1) * class_w[:, None], 0)
        pos = r_sb.sum(1)
        jam = np.where(pos > 0, r_sb[:, 0] / np.maximum(pos, 1e-300), 0.5)
        _, _, bb_call, bb_fold = values(jam, call, eq, counts, depth, ante)
        reach = (counts.T * jam[None, :]).sum(axis=1)
        ev = call * bb_call + (1 - call) * bb_fold
        r_bb = np.maximum(r_bb + np.stack([bb_call - ev, bb_fold - ev], 1) * reach[:, None], 0)
        pos = r_bb.sum(1)
        call = np.where(pos > 0, r_bb[:, 0] / np.maximum(pos, 1e-300), 0.5)
        avg_jam += t * jam
        avg_call += t * call
        total += t
    return avg_jam / total, avg_call / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=4000)
    ap.add_argument("--ante", type=float, default=0.0, help="per-player ante in big blinds")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--equity", default=None, help="reuse the equity table from an earlier output")
    ap.add_argument("--out", default=str(HOLDEM / "bot" / "models" / "pushfold.npz"))
    args = ap.parse_args()
    t0 = time.time()
    counts = pair_counts()
    if args.equity:
        eq = np.load(args.equity)["equity"]
        min_seen = -1
    else:
        eq, min_seen = class_equity(args.boards, args.workers, args.seed)
        print(f"equity table from {args.boards} boards in {time.time() - t0:.0f} s "
              f"(fewest boards for any combo pair: {min_seen})", flush=True)
    jams, calls, vals, expl = [], [], [], []
    for d in DEPTHS:
        jam, call = solve(eq, counts, float(d), args.ante, args.iterations)
        e_sb, e_bb = exploitability(jam, call, eq, counts, float(d), args.ante)
        jams.append(jam)
        calls.append(call)
        vals.append(game_value(jam, call, eq, counts, float(d), args.ante))
        expl.append((e_sb, e_bb))
        w = counts.sum(axis=1) / counts.sum()
        print(f"{d:5.1f} bb: SB jams {100 * (w * jam).sum():5.1f}%, BB calls {100 * (w * call).sum():5.1f}%, "
              f"SB value {vals[-1]:+.4f} bb, exploitability {e_sb:.1e} / {e_bb:.1e} bb", flush=True)
    np.savez_compressed(args.out, depths=DEPTHS, jam=np.array(jams, dtype=np.float32),
                        call=np.array(calls, dtype=np.float32), value=np.array(vals),
                        exploitability=np.array(expl), equity=eq.astype(np.float32),
                        ante=np.float32(args.ante), boards=np.int64(args.boards))
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
