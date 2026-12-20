# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Preflop all-in equity of every hole combo against every other (v7's preflop equity table).

v7 computes our equity against a predicted range the same way in training and play: exact on
the turn and river, a fixed set of runouts on the flop and, before the flop, this table:
M[h, c] is hole combo h's pot share against combo c over random boards (NaN where they share a
card). Equity against a range p is then sum_c p_c M[h, c] / sum_c p_c over combos that do not
share a card with h.

Each row is estimated from `--boards` random boards drawn from the 50 cards h leaves; every
board scores h against all 1,326 combos at once (`evaluator.combo_values`), and a combo is
scored only on boards that miss its cards, which is the right conditional distribution. The
two estimates of each pair (h vs c and c vs h) are averaged.

    python training/build_v7_tables.py --out training/runs/v7_tables/preflop_pairs.npz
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


def rows_job(job):
    hs, boards, seed = job
    rng = np.random.default_rng(seed)
    out_sum = np.zeros((len(hs), C.N_COMBOS))
    out_n = np.zeros((len(hs), C.N_COMBOS))
    for i, h in enumerate(hs):
        a, b = (int(x) for x in C.COMBOS[h])
        rest = np.array([c for c in range(52) if c not in (a, b)])
        for _ in range(boards):
            board = [int(x) for x in rng.choice(rest, 5, replace=False)]
            v = E.combo_values(board)
            ours = v[h]
            ok = v >= 0
            out_sum[i] += np.where(ok, (ours > v) + 0.5 * (ours == v), 0.0)
            out_n[i] += ok
    return hs, out_sum, out_n


def build(boards, workers, seed):
    chunks = np.array_split(np.arange(C.N_COMBOS), workers * 8)
    jobs = [(list(map(int, ch)), boards, seed + i) for i, ch in enumerate(chunks)]
    s = np.zeros((C.N_COMBOS, C.N_COMBOS))
    n = np.zeros((C.N_COMBOS, C.N_COMBOS))
    with mp.get_context("spawn").Pool(workers) as pool:
        for hs, out_sum, out_n in pool.imap_unordered(rows_job, jobs):
            s[hs] = out_sum
            n[hs] = out_n
    m = s / np.maximum(n, 1)
    clash = C.CARD_IN_COMBO.T.astype(np.int64) @ C.CARD_IN_COMBO.astype(np.int64) > 0  # pairs sharing a card
    sym = 0.5 * (m + (1.0 - m.T))
    sym[clash] = np.nan
    return sym.astype(np.float32), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--boards", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t = time.time()
    m, n = build(args.boards, args.workers, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pairs=m.astype(np.float16), boards=np.int64(args.boards), seed=np.int64(args.seed))
    ok = ~np.isnan(m)
    print(f"{out}: {ok.sum():,} pairs from {args.boards} boards per row, min samples {int(n[ok].min())}, "
          f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
