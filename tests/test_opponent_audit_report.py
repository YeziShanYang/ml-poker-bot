# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""sim/opponent_audit_report.py: training-hand shares from run logs, and the sorted audit table."""

import json

import pytest

import sim.opponent_audit_report as R
from sim.match_risk import opponent_style


def write_run(path, cfg, rows):
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def results(**hands):
    return {f"{k}/hu" if k != "self" else k: {"hands": v, "bb_per_100": 0.0, "se": 0.0} for k, v in hands.items()}


def test_share_key():
    assert R.share_key("pop:reg") == "pop_reg"
    assert R.share_key("agent:cfr_bot") == "cfr_bot"
    assert R.share_key("train:tag") == "tag"
    assert R.share_key("policy:bot/models/policy.npz") == str((R.REPO / "bot/models/policy.npz").resolve())


def test_shares_with_anchors(tmp_path):
    a, b = "a.npz", "b.npz"
    write_run(tmp_path / "run", {"pool_anchors": f"{a},{b}"}, [
        {"iter": 0, "results": {**results(self=40, pool=40, cfr_bot=20), "seats:cfr_bot": {"hands": 20}},
         "anchor_picks": [a, b]},
        {"iter": 1, "results": results(self=50, pool=40, cfr_bot=10), "anchor_picks": [a]},
    ])
    s = R.run_shares(tmp_path / "run")
    assert s["self"] == pytest.approx(0.45) and s["cfr_bot"] == pytest.approx(0.15)
    assert s["pool (all)"] == pytest.approx(0.4)
    assert s[R.share_key(f"policy:{a}")] == pytest.approx(20 / 200)  # a quarter of the pool hands, twice
    assert s[R.share_key(f"policy:{b}")] == pytest.approx(10 / 200)


def test_shares_with_initial_pool_entries_evicted(tmp_path):
    init = ["x.npz", "y.npz"]
    rows = [{"iter": i, "results": results(self=10, pool=12)} for i in range(4)]
    write_run(tmp_path / "run", {"pool_init": ",".join(init), "snapshot": 1, "pool_size": 3}, rows)
    s = R.run_shares(tmp_path / "run")
    # pool sizes 2, 3, 3, 3; x is evicted from iteration 2 and y from iteration 3
    assert s[R.share_key(f"policy:{init[0]}")] == pytest.approx((12 / 2 + 12 / 3) / 88)
    assert s[R.share_key(f"policy:{init[1]}")] == pytest.approx((12 / 2 + 12 / 3 + 12 / 3) / 88)
    assert R.run_shares(tmp_path / "missing") == {}


def game(won, luck=0.0):
    style = opponent_style({"hand_records": []}, 0)
    style.update(hands=50, vpip=20, pfr=10)
    return {"won": won, "luck": luck, "hands": 50, "events": [], "opp_style": style, "opp_errors": 0,
            "bust": None if won else {"kind": "behind", "role": "called", "eq": 0.2, "street": "flop"},
            "depth": {"buckets": {lb: {"hands": 10, "net": 0, "shoves": 1, "allin_calls": 0, "checked": 0,
                                       "vetoes": 0} for _, lb in R.DEPTH_BUCKETS}, "bust": None}}


def test_report_sorts_by_luck_adjusted_win_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SHARE_RUNS", {"v6 HU": tmp_path / "none", "hu_fresh mix": tmp_path / "none"})
    for label, spec, wins in (("weak", "pop:station", [1, 1, 1, 0]), ("strong", "agent:cfr_bot", [0, 1, 0, 0])):
        pairs = [[game(wins[i]), game(wins[(i + 1) % 4])] for i in range(4)]
        (tmp_path / f"{label}.json").write_text(json.dumps({
            "seed": 27100, "opponent_specs": [{"kind": "train", "name": label, "spec": spec}],
            "results": [[label, p] for p in pairs]}))
    (tmp_path / "notes.md").write_text("## Notes\n\nA note.")
    text, rows = R.report(tmp_path)
    assert [r["label"] for r in rows] == ["weak", "strong"]
    assert rows[0]["adj"] == pytest.approx(0.75) and rows[0]["style"]["vpip"] == pytest.approx(0.4)
    assert text.index("| weak |") < text.index("| strong |") < text.index("rival (held out)")
    assert text.rstrip().endswith("A note.")
