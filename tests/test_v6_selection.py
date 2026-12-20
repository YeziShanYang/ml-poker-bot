# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""V6 specialists must earn recommendations on usable non-training opponents."""

from sim.v4_report import recommend_specialist


def test_missing_or_nonfinite_results_cannot_pass():
    assert recommend_specialist("6max", {})[0] == "Inconclusive"
    rows = {"rival freezeout": (0.05, 0.01, 400), "rival cash": (float("nan"), 5, 100)}
    assert recommend_specialist("hu", rows)[0] == "Inconclusive"
    rows["rival cash"] = (100, 0, 1)
    assert recommend_specialist("hu", rows)[0] == "Inconclusive"


def test_training_bot_gains_do_not_select_specialist():
    rows = {"station": (0.5, 0.01, 1000), "rival freezeout": (0, 0.01, 400),
            "rival cash": (0, 10, 1000)}
    assert recommend_specialist("hu", rows)[0] == "Inconclusive"


def test_noninferiority_requires_precision_and_one_improvement():
    rows = {"table A": (0.06, 0.02, 1000), "table B": (0, 0.05, 1000)}
    assert recommend_specialist("6max", rows)[0] == "Inconclusive"
    rows["table B"] = (0, 0.015, 1000)
    assert recommend_specialist("6max", rows)[0] == "Candidate for live testing"
    rows["table B"] = (-0.01, 0.005, 1000)
    assert recommend_specialist("6max", rows)[0].startswith("Keep the baseline")


def test_cash_margin_uses_bb_per_100_not_match_fraction():
    rows = {"rival freezeout": (0.04, 0.01, 400), "rival cash": (0, 15, 1000)}
    assert recommend_specialist("hu", rows)[0] == "Candidate for live testing"
    assert recommend_specialist("hu", rows, cash_margin=10)[0] == "Inconclusive"
