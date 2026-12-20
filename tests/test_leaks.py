# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Spot labels, action classes and first differences used by the leak analysis."""

import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe.engine import Hand  # noqa: E402
from sim.leaks import first_difference, walk  # noqa: E402


def _play(actions):
    hand = Hand([1000, 1000], 0, 5, 10, 0, list(range(52)), 1)  # seat 0 is the button
    for name, amount in actions:
        assert hand.act(hand.actor, name, amount)
    return hand.history


def test_labels_and_classes():
    hist = _play([("raise", 25), ("call", 0),           # open to 2.5 bb, called
                  ("check", 0), ("raise", 15), ("raise", 60), ("fold", 0)])  # flop: check, bet, raise, fold
    steps = [(label, cls) for _, label, cls in walk(hist, 0, 1000)]
    assert steps == [
        ("preflop BTN -", "Rm"),       # 15 more on a pot of 20 after calling: 0.75
        ("preflop BB R", "C"),
        ("flop BB opp -", "X"),
        ("flop BTN me X", "Rs"),       # 15 into 50: 0.3
        ("flop BB opp XR", "Rs"),      # raise to 60: 45 more on a pot of 80 after calling
        ("flop BTN me XRR", "F"),
    ]


def test_all_in_and_first_difference():
    a = _play([("raise", 1000), ("fold", 0)])
    b = _play([("raise", 1000), ("call", 0)])
    assert [cls for _, _, cls in walk(a, 0, 1000)] == ["A", "F"]
    assert first_difference(a, b) == 3   # two blinds, the shove, then the response
    assert first_difference(a, a) is None
