# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copied Chipzen bots as training and evaluation opponents, and the live bot's read settings in training."""

import json

import numpy as np
import pytest

from field import styles
from field.clone_bot import POPULATION, CloneBot
from tests.test_chipzen_clone import random_model
from training import ppo
from training import selfplay as SP

HOLDEM = SP.HOLDEM


@pytest.fixture
def clone_env(tmp_path, monkeypatch):
    path = tmp_path / "clone.npz"
    random_model(path)
    monkeypatch.setenv("CLONE_MODEL", str(path))
    return path


def test_make_builds_copies_by_key(clone_env):
    bot = styles.make("clone:bot1", 3)
    assert isinstance(bot, CloneBot) and bot.key == "bot1"
    assert styles.make("clone:pop", 3).key == POPULATION
    with pytest.raises(ValueError):
        styles.make("clone:nobody", 3)


def test_check_clone_bots_rejects_unknown_keys(clone_env):
    assert ppo.check_clone_bots({"clone:bot0": 1.0, "cfr_bot": 1.0}, clone_env) == ["clone:bot0"]
    with pytest.raises(ValueError):
        ppo.check_clone_bots({"clone:typo": 1.0}, clone_env)


def test_rollout_seats_copies_with_live_read_settings(clone_env, monkeypatch):
    import nlhe.raise_prior as RP
    calls = []
    real_blend = RP.blend

    def counting_blend(*a):
        calls.append(1)
        return real_blend(*a)
    monkeypatch.setattr(RP, "blend", counting_blend)
    weights = (HOLDEM / "bot" / "models" / "policy.npz").read_bytes()
    cfg = {"tables": 4, "p_self": 0.0, "p_pool": 0.0, "p_heads_up": 1.0, "population": True,
           "agent_bots": {"clone:bot0": 1.0, "clone:bot1": 1.0}, "agent_share": 1.0, "freezeout": 1.0,
           "range_model": (HOLDEM / "bot" / "models" / "range.npz").read_bytes(),
           "equity_samples": 256, "raise_prior": True}
    SP._PERSISTED.clear()
    data, stats = SP.rollout((weights, [], 7, 150, cfg))
    assert len(data["act"]) >= 150 and np.all(np.isfinite(data["adv"]))
    seats = {k[len(SP.SEAT_HANDS):] for k in stats if k.startswith(SP.SEAT_HANDS)}
    assert seats <= {"clone:bot0", "clone:bot1"} and seats
    assert calls  # every heads-up read went through the 4-bet prior


def test_rollout_cfg_carries_read_settings():
    ap = __import__("argparse").ArgumentParser()
    ppo.add_rollout_args(ap)
    args = ap.parse_args(["--equity-samples", "2000", "--raise-prior"])
    cfg = ppo.rollout_cfg(args)
    assert cfg["equity_samples"] == 2000 and cfg["raise_prior"] is True
    cfg = ppo.rollout_cfg(ap.parse_args([]))
    assert cfg["equity_samples"] is None and cfg["raise_prior"] is False


def test_split_holds_out_forced_bots_and_half_the_best(tmp_path):
    from training.chipzen_clone import split_copies
    usable = [f"k{i:02d}" for i in range(23)]
    ratings = {k: 2000 - 10 * i for i, k in enumerate(usable)}
    best = usable[1:11]
    forced = ["k05", "k19", "k20", "k21", "nonusable"]
    out = split_copies(usable, ratings, best, forced, n_heldout=11)
    held, train = out["heldout"], out["train"]
    assert set(held) | set(train) == set(usable) and not set(held) & set(train)
    assert len(held) == 11 and {"k05", "k19", "k20", "k21"} <= set(held)
    assert sum(k in held for k in best) == 5
    assert out["forced_not_usable"] == ["nonusable"]
    json.dumps(out)


def _mr_file(path, rates, seeds):
    """A match_risk-style file: for each opponent, pairs whose luck-adjusted wins equal `rates[opponent][i]`."""
    results, all_seeds = [], []
    for name, values in rates.items():
        for sd, v in zip(seeds, values):
            results.append([name, [{"won": v, "luck": 0.0}, {"won": v, "luck": 0.0}]])
            all_seeds.append(sd)
    path.write_text(json.dumps({"results": results, "seeds": all_seeds}))


def test_report_scores_held_out_copies_against_v6(tmp_path, monkeypatch):
    from sim import hu_copies_report as R
    run = tmp_path
    (run / "eval").mkdir()
    (run / "split.json").write_text(json.dumps({"heldout": ["a", "b"], "train": ["c"],
                                                "names": {"a": "A", "b": "B", "c": "C"}}))
    (run / "primary.json").write_text(json.dumps({"primary": "ck0010", "last": "ck0010", "reached": "0010"}))
    seeds = [1, 2, 3, 4]
    for tag, base in (("v6", 0.5), ("ck0010", 0.8)):
        _mr_file(run / "eval" / f"dev_{tag}_copies.json", {"clone:a": [base] * 4, "clone:b": [base] * 4}, seeds)
        _mr_file(run / "eval" / f"dev_{tag}_ref.json", {"rival": [0.5] * 4}, seeds)
        _mr_file(run / "eval" / f"conf_{tag}_heldout.json",
                 {"clone:a": [base, base, base, base], "clone:b": [base - 0.1] * 4, "clone:pop": [base] * 4}, seeds)
        _mr_file(run / "eval" / f"conf_{tag}_train.json", {"clone:c": [base] * 4}, seeds)
        _mr_file(run / "eval" / f"conf_{tag}_ref.json", {"rival": [0.55] * 4, "phh": [0.6] * 4}, seeds)
    pp = R.merged([run / "eval" / "dev_ck0010_copies.json", run / "eval" / "dev_ck0010_ref.json"])
    assert abs(R.selection_score(pp, ["clone:a", "clone:b"]) - (0.8 + 0.8 + 0.5) / 3) < 1e-9
    monkeypatch.setattr("sys.argv", ["x", str(run), "--out", str(run / "report.md"), "--thresholds", "55,65"])
    R.main()
    text = (run / "report.md").read_text()
    assert "| A |" in text and "(population copy)" in text and "| C |" in text
    assert "held-out copies above 55%" in text
    row = next(line for line in text.splitlines() if line.startswith("| held-out copies above 65%"))
    assert row.split("|")[2].strip() == "0" and row.split("|")[3].strip() == "2"  # v6 none, ck0010 both
    mean = next(line for line in text.splitlines() if line.startswith("| **mean, held-out copies**"))
    assert "+30.0" in mean
