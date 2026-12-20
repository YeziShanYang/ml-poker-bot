# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Shared pieces of the training pipeline: hand-history reading, Adam, metrics.

Hand-history downloads are JSON lines (optionally gzipped, possibly several gzip members
concatenated): a header line `{"tournament_id", "you", "entries"}`, then two lines per
table: the public table record and our private `{"you": {...}}` record (seat and our
own cards each hand).
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "bot" / "models"
sys.path.insert(0, str(REPO / "bot"))  # the bot's own feature code is used for training


def read_tables(path, limit=None):
    """Yield (index, table, you) for each table in a hand-history download."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        next(source)  # header
        for index, line in enumerate(source):
            if limit is not None and index >= limit:
                break
            table = json.loads(line)
            you = json.loads(next(source))["you"]
            yield index, table, you


def is_heldout(table_index):
    """Whole tables are held out (every fifth), so no table leaks into both splits."""
    return table_index % 5 == 0


def adam(gradient, weights, steps, lr, project=None):
    """Adam (beta1 0.9, beta2 0.999) with an optional projection after each step.

    `gradient(weights, step)` returns the loss gradient. Projection enforces sign
    constraints, e.g. that a stronger hand never makes a call less likely.
    """
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for step in range(1, steps + 1):
        g = gradient(weights, step)
        m = .9 * m + .1 * g
        v = .999 * v + .001 * g * g
        weights = weights - lr * (m / (1 - .9 ** step)) / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        if project is not None:
            weights = project(weights)
    return weights


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def binary_metrics(p, y, weight=None):
    """Weighted log loss and Brier score of predicted probabilities p for outcome rates y."""
    weight = np.ones_like(p) if weight is None else weight
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return {
        "log_loss": float(np.sum(weight * (-y * np.log(p) - (1 - y) * np.log(1 - p))) / weight.sum()),
        "brier": float(np.sum(weight * (y * (1 - p) ** 2 + (1 - y) * p ** 2)) / weight.sum()),
    }


def write_json(path, data, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=indent, separators=None if indent else (",", ":")))
    print(f"wrote {path}")
