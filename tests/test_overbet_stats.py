# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""All-in sizing in sim/match_risk.py: chips added against the pot before the bet."""

from sim.match_risk import OVERBET, raise_sizes


def test_raise_sizes_and_overbets():
    history = [
        {"seat": 0, "action": "post_small_blind", "amount": 5, "phase": "preflop"},
        {"seat": 1, "action": "post_big_blind", "amount": 10, "phase": "preflop"},
        {"seat": 0, "action": "raise", "amount": 30, "phase": "preflop"},   # adds 25 into 15
        {"seat": 1, "action": "call", "amount": 20, "phase": "preflop"},
        {"seat": 1, "action": "check", "amount": 0, "phase": "flop"},
        {"seat": 0, "action": "raise", "amount": 470, "phase": "flop"},     # all in: adds 470 into 60
        {"seat": 1, "action": "fold", "amount": 0, "phase": "flop"},
    ]
    sizes = raise_sizes(history, 0, 500)
    assert sizes == [(25, 15, False), (470, 60, True)]
    allins = [s for s in sizes if s[2]]
    assert sum(1 for a, pot, _ in allins if a >= OVERBET * pot) == 1
    assert raise_sizes(history, 1, 500) == []
