# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit P(an opponent continues facing a preflop all-in) by logistic regression.

Input is the aggregated counts from `compile_jam_calls.py`; each row is weighted by how
many decisions it holds. Trained with Adam on binary cross-entropy (small L2), evaluated on
whole held-out tables against a constant-rate baseline.

Used live by `bot/pokerbot/preflop/responses.py::call_probability`.

Usage: python training/fit_jam_call_model.py COUNTS.json.gz [--out bot/models/jam_call_model.json]
"""

import argparse
import gzip
import json

import numpy as np

from common import MODELS, adam, binary_metrics, sigmoid, write_json


def arrays(rows):
    raw = np.array(rows, dtype=float)
    features, n, continues = raw[:, :-2], raw[:, -2], raw[:, -1]
    x = np.column_stack((np.ones(len(features)), features))
    return x, n, continues / n


def fit(train_rows, test_rows):
    x, n, y = arrays(train_rows)
    xt, nt, yt = arrays(test_rows)
    share = n / n.sum()

    def gradient(c, _step):
        return x.T @ (share * (sigmoid(x @ c) - y)) + 1e-4 * c

    weights = adam(gradient, np.zeros(x.shape[1]), steps=1600, lr=.025)
    base_rate = float(np.sum(n * y) / n.sum())
    return {
        "weights": weights.tolist(),
        "features": ["intercept", "call / stack", "pot odds", "log1p(stack / bb) / 5", "players alive / 8"],
        "train_observations": int(n.sum()),
        "heldout_observations": int(nt.sum()),
        "heldout": binary_metrics(sigmoid(xt @ weights), yt, nt),
        "heldout_constant": binary_metrics(np.full(len(yt), base_rate), yt, nt),
        "training_call_rate": base_rate,
        "optimizer": "Adam, binary cross-entropy, L2 1e-4, 1600 steps",
        "split": "whole tables, every fifth held out",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("counts")
    parser.add_argument("--out", default=str(MODELS / "jam_call_model.json"))
    args = parser.parse_args()
    with gzip.open(args.counts, "rt") as source:
        data = json.load(source)
    rows = data["rows"] if "rows" in data else data["call"]  # also reads the event-time format
    result = fit(rows[0], rows[1])
    print(json.dumps({k: v for k, v in result.items() if k != "weights"}, indent=2))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
