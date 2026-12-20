# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent model phase 1d: copies of recorded bots as simulated opponents (field/clone_bot.make,
train_opponent COPIES_MIX), mixing data at a share, test sessions kept out of training, and the
restated gates (ideal estimate for the paired test, replies against the running count)."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from field.clone_bot import HIST, HIST_F, N_CLASSES, N_NUM, POPULATION, CloneModel, SimCloneBot
from sim.harness import play_match

torch = pytest.importorskip("torch")

from training.train_opponent import Groups, drop_test_sessions, merge_share, split_sessions  # noqa: E402

TABLES = Path(__file__).resolve().parents[1] / "bot" / "models" / "tables.npz"
MODELS = TABLES.parent


def random_copies(path, n_bots=5, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda *s: rng.normal(0, 0.3, s).astype(np.float32)  # noqa: E731
    meta = {"bots": [f"bot{i}" for i in range(n_bots)], "sizes": {"bot0:1:4": [0.7], "?:0:3": [0.5]}}
    np.savez(path, cls_emb=w(169, 16), bot_emb=w(n_bots + 1, 16), hist_w=w(HIST * HIST_F, 64), hist_b=w(64),
             w1=w(N_NUM + 16 + 64 + 16, 32), b1=w(32), w2=w(32 + 16, 32), b2=w(32), w3=w(32, N_CLASSES),
             b3=w(N_CLASSES), num_mean=np.zeros(N_NUM, np.float32), num_std=np.ones(N_NUM, np.float32),
             meta=np.array(json.dumps(meta)))


def test_sim_copies_share_the_network_and_cache_and_play_legally(tmp_path):
    random_copies(tmp_path / "clone.npz")
    model = CloneModel(tmp_path / "clone.npz", TABLES)
    bot = SimCloneBot(model, "bot1", 3)
    twin = copy.deepcopy(bot)
    assert twin.model is bot.model and twin._cache is bot._cache and twin.rng is not bot.rng
    out = play_match([SimCloneBot(model, "bot0", 1), SimCloneBot(model, None, 2)], seed=4, starting_stack=1000,
                     max_hands=120, escalate_every=20, levels=(1, 1.5, 2, 3, 4, 6, 8))
    assert out["errors"] == [0, 0]


def test_make_draws_copied_bots_and_the_population(tmp_path, monkeypatch):
    from field import clone_bot as CB
    random_copies(tmp_path / "clone.npz")
    monkeypatch.setenv(CB.SIM_MODEL_ENV, str(tmp_path / "clone.npz"))
    monkeypatch.setenv(CB.SIM_POPULATION_ENV, "0.2")
    keys = [CB.make(seed=s).key for s in range(400)]
    share = np.mean([k == POPULATION for k in keys])
    assert 0.12 < share < 0.28
    assert {k for k in keys if k != POPULATION} == {f"bot{i}" for i in range(5)}


def test_copies_answer_counterfactuals_without_changing_the_games(tmp_path, monkeypatch):
    from field import clone_bot as CB
    from training import selfplay as SP
    random_copies(tmp_path / "clone.npz")
    monkeypatch.setenv(CB.SIM_MODEL_ENV, str(tmp_path / "clone.npz"))
    base = {"tables": 4, "p_self": 0.0, "p_pool": 0.0, "p_heads_up": 1.0, "record_range": True,
            "record_opponent": True, "population": True, "agent_bots": ["clone_bot"], "agent_share": 1.0,
            "range_model": (MODELS / "range.npz").read_bytes()}
    plain, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 9, 250, base))
    with_cf, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 9, 250, dict(base, record_counterfactual=True)))
    a, b = plain["range"], with_cf["range"]
    assert set(np.unique(b["opp_name"])) == {"clone_bot"}
    for k in ("our_action", "response", "opp_combo", "hand_number"):
        np.testing.assert_array_equal(a[k], b[k])
    cf = b["cf_reply"].astype(np.float32)
    sums = cf.sum(-1)
    assert np.all((np.abs(sums - 1) < 1e-2) | (sums == 0))
    bets = np.isin(b["our_action"], [2, 3, 4, 5, 6]) & (b["response"] >= 0)
    assert (sums[bets][:, 2:7] > 0).sum(1).mean() > 1.5  # several of our sizes answered per decision
    assert not b["opp_has_params"].any()  # copies have no population parameters: the parameter loss skips them


def _fake(sessions, rows_per, start_hand=1):
    s = np.repeat(np.asarray(sessions, np.int64), rows_per)
    n = len(s)
    rows = {"session": s, "observer": np.zeros(n, np.int8), "target_seat": np.ones(n, np.int8),
            "hand_number": np.tile(np.arange(start_hand, start_hand + rows_per), len(sessions)),
            "opp_name": np.array(["x"] * n), "only_here": np.zeros(n)}
    hands = {"session": s.copy(), "observer": np.zeros(n, np.int8), "target_seat": np.ones(n, np.int8),
             "hand_number": rows["hand_number"].copy()}
    return rows, hands


def test_merge_share_keeps_whole_sessions_and_renumbers_collisions():
    base = _fake(range(100), 10)
    extra = _fake(range(50, 150), 10)  # ids 50-99 collide
    rows, hands, s = merge_share(base, extra, 0.3, seed=1)
    assert abs(s["extra_rows"] / (s["base_rows"] + s["extra_rows"]) - 0.3) < 0.03
    assert s["base_rows"] == 1000 and not s["dropped_keys"]
    sess, counts = np.unique(rows["session"], return_counts=True)
    assert (counts == 10).all()  # whole sessions, no merged ids
    assert len(sess) == s["base_sessions"] + s["extra_sessions"]
    rows6, _, s6 = merge_share(base, extra, 0.6, seed=1)
    assert s6["extra_rows"] == 1000 and abs(s6["extra_rows"] / len(rows6["session"]) - 0.6) < 0.03


def test_drop_test_sessions_removes_exactly_the_split_test_sessions():
    rows, hands = _fake(range(200), 5)
    G = Groups(rows, hands)
    test = G.split(7)["test"]
    test_sessions = set(G.session_of[test].tolist())
    r2, h2 = drop_test_sessions(rows, hands, 7)
    assert test_sessions and not (set(r2["session"].tolist()) & test_sessions)
    assert set(r2["session"].tolist()) | test_sessions == set(range(200))
    _, t = split_sessions(rows["session"], 7)
    assert t == test_sessions


def _pairs_rows(rng, n_sessions=40, hands=60, p=(0.7, 0.4)):
    """Paired-test rows: session % 2 is the member; one large bet per hand, folded at rate p[member]."""
    rows = {"session": [], "observer": [], "target_seat": [], "hand_number": [], "our_action": [], "response": []}
    for s in range(n_sessions):
        for h in range(1, hands + 1):
            for a in (2, 4):  # a small and a large bet each hand
                rows["session"].append(s)
                rows["observer"].append(0)
                rows["target_seat"].append(1)
                rows["hand_number"].append(h)
                rows["our_action"].append(a)
                rows["response"].append(int(rng.random() >= p[s % 2]) if a == 4 else int(rng.random() >= 0.5))
    rows = {k: np.array(v) for k, v in rows.items()}
    rows["opp_name"] = np.array(["x"] * len(rows["session"]))
    hands_ = {k: rows[k][rows["our_action"] == 2] for k in ("session", "observer", "target_seat", "hand_number")}
    return rows, hands_


def test_earlier_reply_counts_use_only_earlier_hands():
    from training.opponent_compare import earlier_reply_counts
    rows, hands = _pairs_rows(np.random.default_rng(0), n_sessions=2, hands=5)
    G = Groups(rows, hands)
    cnt = earlier_reply_counts(rows, G)
    first = rows["hand_number"] == 1
    assert (cnt[first] == 0).all()
    h3 = (rows["hand_number"] == 3) & (rows["session"] == 0)
    assert (cnt[h3][:, 1] == 2).all() and (cnt[h3][:, 3] == 2).all()  # two earlier small and two large bets


def test_ideal_estimate_shrinks_toward_the_prior_and_separates_with_hands():
    from training.opponent_compare import fold_prior, ideal_pairs
    rows, hands = _pairs_rows(np.random.default_rng(1))
    G = Groups(rows, hands)
    member = (rows["session"] % 2).astype(int)
    prior = fold_prior(G)
    assert 0.5 < prior[0] < 0.6  # pooled large-bet fold rate of the two members
    post, acc, rates = ideal_pairs(rows, G, (0.55, 20.0, 0), np.ones(len(member), bool), member, (1, 20, 50))
    large = rows["our_action"] == 4
    early = large & (G.prior < 3)
    late = large & (G.prior >= 50)
    gap_early = post[early & (member == 0)].mean() - post[early & (member == 1)].mean()
    gap_late = post[late & (member == 0)].mean() - post[late & (member == 1)].mean()
    assert 0 <= gap_early < gap_late < 0.3  # shrunk below the true 0.3 gap, growing with evidence
    assert acc["50"] > acc["1"] and acc["50"] > 0.8
    assert abs(rates["0,1"] - 0.7) < 0.05 and abs(rates["1,1"] - 0.4) < 0.05


def test_reply_gate_needs_overall_and_every_counted_bin():
    from training.opponent_compare import reply_gate

    def model(overall, bins):
        return {"name": "M", "real_heldout": {"reply_log_loss": {"M": overall, "baseline_running": 1.0},
                                              "reply_vs_running_by_seen": {
                                                  k: {"rows": n, "baseline_running": 1.0, "M": v}
                                                  for k, (n, v) in bins.items()}}}

    g = reply_gate(model(0.95, {"0-4": (1000, 0.9), "5-19": (1000, 0.95), "20-49": (1000, 1.02),
                                "50-99": (100, 1.5)}))
    assert not g["pass"] and g["overall"] and g["worse_bins"] == ["20-49"] and g["crossover"] is None
    g = reply_gate(model(0.97, {"0-4": (1000, 1.1), "5-19": (1000, 0.9), "20-49": (1000, 0.95)}))
    assert not g["pass"] and g["crossover"] == "5-19"
    g = reply_gate(model(0.9, {"0-4": (1000, 0.8), "5-19": (1000, 0.9)}))
    assert g["pass"] and g["crossover"] == "0-4"
