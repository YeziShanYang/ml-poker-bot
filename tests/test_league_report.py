# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""League and refine reports: round scores, candidate selection, confirmation and the gate."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
if str(HOLDEM) not in sys.path:
    sys.path.insert(0, str(HOLDEM))

from sim import league_report as R  # noqa: E402

OPPONENTS = ("rival",) + R.WEAK


def _eval(path, shift, rng, n=200):
    results = {o: {"per_pair_adjusted": (rng.normal(0, 5, n) + shift.get(o, 0.0)).tolist(),
                   "per_pair_chips": rng.normal(0, 5, n).tolist()} for o in OPPONENTS}
    path.write_text(json.dumps({"results": results}))


def _table(path, shift, rng, n=100):
    path.write_text(json.dumps({"per_deck_chips": (rng.normal(0, 5, n) + shift).tolist()}))


def test_gate():
    assert R.gate([("a", "", (5.0, 2.0), 1), ("b", "", (0.5, 3.0), 1)]) == "PASS"
    assert R.gate([("a", "", (5.0, 2.0), 1), ("b", "", (-4.0, 3.0), 1)]) == "FAIL"   # one entirely below
    assert R.gate([("a", "", (1.0, 2.0), 1), ("b", "", (-1.0, 3.0), 1)]) == "FAIL"   # none entirely above
    assert R.gate([("a", "", (5.0, 2.0), 1), ("b", "", None, 0)]) == "INCOMPLETE"


def test_rounds_and_select(tmp_path):
    rng = np.random.default_rng(0)
    _eval(tmp_path / "eval_start.json", {}, rng)
    _table(tmp_path / "t6_start.json", 0.0, rng)
    _eval(tmp_path / "eval_r1.json", {"rival": -2.0}, rng)          # worse against the rival
    _table(tmp_path / "t6_r1.json", 10.0, rng)
    _eval(tmp_path / "eval_r2.json", {o: 1.0 for o in OPPONENTS}, rng)  # better everywhere
    _table(tmp_path / "t6_r2.json", 2.0, rng)
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "leaks_exploiter.txt").write_text("12000 duplicate pairs: -50.3 ± 20.7 bb/100 luck-adjusted\n")
    rows = R.rounds(tmp_path)
    assert [r["round"] for r in rows] == [1, 2]
    # chips per hand x 10 = bb/100 at a big blind of 10
    assert rows[1]["rival"][0] == pytest.approx(10.0, abs=8.0)
    assert rows[0]["exploiter_full"] == (50.3, 20.7) and rows[0]["exploiter_policy"] is None
    expected = [r["rival"][0] + r["weak"][0] + R.TABLE_WEIGHT * r["table"][0] for r in rows]
    assert [r["score"] for r in rows] == pytest.approx(expected)
    assert R.select(rows) == int(np.argmax(expected)) + 1


def test_confirmation_and_refine_report(tmp_path):
    c = tmp_path / "confirm"
    c.mkdir()
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1, 300)
    for tag, shift in (("base", 0.0), ("start", 1.0), ("cand", 3.0)):
        (c / f"rival_{tag}.json").write_text(json.dumps({"results": {"rival": {"per_pair_adjusted": (base + shift).tolist()}}}))
        for t in ("t6s", "t6w"):
            (c / f"{t}_{tag}.json").write_text(json.dumps({"per_deck_chips": (base + shift).tolist()}))
        (c / f"fz_{tag}.json").write_text(json.dumps({"adjusted": (0.5 + shift / 100 + 0 * base).tolist()}))
        if tag != "base":
            (c / f"h2h_{tag}.json").write_text(json.dumps({"results": {"policy.npz": {"per_pair_adjusted": (base + shift).tolist()}}}))
    final = R.confirmation(tmp_path, "cand", "base")
    assert [m[0] for m in final] == [t[1] for t in R.TESTS]
    assert final[0][2][0] == pytest.approx(30.0)        # 3 chips per hand = 30 bb/100, exactly paired
    assert final[3][2][0] == pytest.approx(3.0)         # freezeouts in points of win rate
    gain = R.confirmation(tmp_path, "cand", "start")
    assert gain[4][2][0] == pytest.approx(20.0)         # head to head: difference of the two games
    assert R.refine_report(tmp_path) == "PASS"
    text = (tmp_path / "report.md").read_text()
    assert "Refined minus start" in text and "PASS" in text
    (c / "fz_cand.json").unlink()
    assert R.gate(R.confirmation(tmp_path, "cand", "base")) == "INCOMPLETE"
