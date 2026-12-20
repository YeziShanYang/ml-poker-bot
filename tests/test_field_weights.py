# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Adaptive field-bot weighting: the weight function, the moving average and the draw."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.selfplay import (DEFAULT_CFG, FIELD_NAMES, Session, adaptive_field_weights,  # noqa: E402
                               update_field_ema)


def test_weights():
    w = adaptive_field_weights({"nit": -200.0, "tag": 0.0, "lag": 500.0, "station": 1000.0, "sdk_call": 2500.0},
                               cap=1000.0, floor=0.25)
    assert w["nit"] == 1.0 and w["tag"] == 1.0          # not beaten: full weight
    assert w["lag"] == pytest.approx(0.5)
    assert w["station"] == 0.25 and w["sdk_call"] == 0.25  # at or past the cap: the floor
    assert w["maniac"] == 1.0                          # no result yet
    assert set(w) == set(FIELD_NAMES) and min(w.values()) >= 0.25


def test_moving_average():
    results = {"maniac/hu": {"hands": 300, "bb_per_100": 400.0, "se": 50.0},
               "maniac/multi": {"hands": 100, "bb_per_100": 0.0, "se": 50.0},
               "field/multi": {"hands": 500, "bb_per_100": 900.0, "se": 50.0},
               "pool/hu": {"hands": 500, "bb_per_100": -100.0, "se": 50.0}}
    ema = update_field_ema({}, results, decay=0.9)
    assert ema == {"maniac": pytest.approx(300.0)}     # hands-weighted; mixed tables are not attributed
    ema = update_field_ema(ema, {"maniac/hu": {"hands": 10, "bb_per_100": 1300.0, "se": 1.0}}, decay=0.9)
    assert ema["maniac"] == pytest.approx(0.9 * 300.0 + 0.1 * 1300.0)
    assert update_field_ema(ema, {}, decay=0.9) == ema  # no new hands: unchanged


def test_weighted_draw():
    cfg = dict(DEFAULT_CFG, p_self=0.0, p_pool=0.0, p_heads_up=1.0)
    rng = np.random.default_rng(0)
    uniform = {nm for i in range(60) for nm in Session(rng, cfg, 0, i).names if nm != "L"}
    assert len(uniform) > 3                            # without weights the draw is uniform
    only = dict.fromkeys(FIELD_NAMES, 0.0) | {"maniac": 1.0}
    cfg_w = dict(cfg, field_weights=only)
    names = {nm for i in range(30) for nm in Session(rng, cfg_w, 0, i).names if nm != "L"}
    assert names == {"maniac"}
