# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Build models/tables.npz: preflop pot share of each starting-hand class vs 1-5 random hands.

Usage: python training/build_tables.py [--samples 40000]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOLDEM / "bot"))

from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--out", default=str(HOLDEM / "bot" / "models" / "tables.npz"))
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    table = np.zeros((169, 5), dtype=np.float32)
    representative = {}
    for a, b in C.COMBOS:
        representative.setdefault(C.hand_class(int(a), int(b)), (int(a), int(b)))
    for cls in range(169):
        hole = representative[cls]
        for opponents in range(1, 6):
            table[cls, opponents - 1] = E.equity_vs_random(hole, [], opponents, args.samples, rng)
    np.savez_compressed(args.out, preflop_equity=table, samples=np.int64(args.samples))
    order = np.argsort(-table[:, 0])
    print("best:", [C.class_name(i) for i in order[:5]], "worst:", [C.class_name(i) for i in order[-3:]])
    print("AA", table[12], "72o", table[13 + 78 + 5 * 4 // 2 + 0])


if __name__ == "__main__":
    main()
