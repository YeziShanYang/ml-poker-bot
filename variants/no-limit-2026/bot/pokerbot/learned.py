# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Load the fitted models and precomputed tables from `bot/models/`.

Everything here is produced offline by `training/` and read once at import time; the bot
never trains or simulates while deciding.

| File | Produced by | Used for |
| --- | --- | --- |
| `preflop_equity.json` | `training/build_preflop_tables.py` | three-card hand percentiles, bucket-vs-bucket equity |
| `jam_call_model.json` | `training/fit_jam_call_model.py` | P(opponent calls a preflop all-in) |
| `open_fold_model.json` | `training/fit_open_fold_model.py` | P(everyone folds to our open), with calibrated bins |
| `response_model.json` | `training/fit_response_model.py` | P(fold / call / raise) postflop, given the opponent's cards |
"""

import itertools
import json
import math
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"


def _load(name):
    return json.loads((MODELS / name).read_text())


# Preflop tables: percentile of every one of the C(52, 3) = 22,100 starting hands, and a
# B x B matrix of equity between percentile buckets. A missing file degrades to a simple
# heuristic in `preflop.strength` rather than crashing the bot.
PERCENTILE = {}
BUCKETS = 1
BUCKET_EQUITY = [[0.5]]
try:
    _tables = _load("preflop_equity.json")
    PERCENTILE = dict(zip(itertools.combinations(range(52), 3), _tables["pct"]))
    BUCKETS = int(_tables["B"])
    BUCKET_EQUITY = _tables["M"]
    del _tables
except Exception:  # noqa: BLE001
    PERCENTILE = {}

# Suffix sums of each bucket row, so equity against "the top x of hands" is O(1).
BUCKET_EQUITY_SUFFIX = tuple(
    tuple(itertools.accumulate(reversed(row), initial=0.0)) for row in BUCKET_EQUITY
)

JAM_CALL = _load("jam_call_model.json")["weights"]
OPEN_FOLD = _load("open_fold_model.json")
RESPONSE = _load("response_model.json")["weights"]


def sigmoid(z):
    """Logistic function, clipped so extreme logits cannot overflow."""
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def dot(x, w):
    return sum(a * b for a, b in zip(x, w))
