# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""PPO training controls: hand-share balancing, pool anchors, 6-max sessions that stop at two players
the training reward unit and returns that run across hands."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("torch")

from training.ppo import draw_pool, parse_weights, update_balance  # noqa: E402
from training import selfplay as SP  # noqa: E402
from training.selfplay import DEFAULT_CFG, GAE_LAMBDA, Session, Store, reward_factor  # noqa: E402


def test_parse_weights():
    assert parse_weights("a=0.5,b,c=2") == {"a": 0.5, "b": 1.0, "c": 2.0}
    assert parse_weights("") is None and parse_weights(None) is None


def test_draw_pool_without_anchors_matches_the_old_draw():
    pool = [bytes([i]) for i in range(9)]
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(5):
        old = [pool[int(j)] for j in a.choice(len(pool), size=min(4, len(pool)), replace=False)]
        chosen, picked = draw_pool(b, pool, [], 2)
        assert chosen == old and picked == []
    assert draw_pool(np.random.default_rng(0), [], [], 2) == ([], [])


def test_draw_pool_keeps_anchors_and_their_share():
    anchors = [b"v3", b"v6", b"v5", b"old"]
    rng = np.random.default_rng(1)
    # no snapshots yet: anchors fill all four places
    chosen, picked = draw_pool(rng, [], anchors, 2)
    assert sorted(chosen) == sorted(anchors) and sorted(picked) == [0, 1, 2, 3]
    # one snapshot: three anchors and the snapshot
    chosen, picked = draw_pool(rng, [b"s1"], anchors, 2)
    assert len(picked) == 3 and b"s1" in chosen and len(set(chosen)) == 4
    # a full window: always two anchors and two distinct snapshots, every anchor reachable
    snaps = [bytes([100 + i]) for i in range(40)]
    seen = set()
    for _ in range(200):
        chosen, picked = draw_pool(rng, snaps, anchors, 2)
        assert len(picked) == 2 and all(chosen[k] == anchors[i] for k, i in enumerate(picked))
        assert len(set(chosen[2:])) == 2 and all(c in snaps for c in chosen[2:])
        seen.update(picked)
    assert seen == {0, 1, 2, 3}


def test_balance_moves_shares_toward_weights():
    """A toy table pool: sessions against nits last three times as long, and a session
    drawn now is seen in the counts for the next 20 iterations."""
    targets = [{"pop_nit": 1.0, "pop_maniac": 1.0}]
    length = {"pop_nit": 3.0, "pop_maniac": 1.0}
    factors, ema, recent = {}, {}, []
    for _ in range(600):
        draw = {k: w * factors.get(k, 1.0) for k, w in targets[0].items()}
        total = sum(draw.values())
        recent = (recent + [{k: v / total for k, v in draw.items()}])[-20:]
        results = {f"seats:{k}": {"hands": 400 * length[k] * np.mean([r[k] for r in recent])} for k in length}
        factors, ema = update_balance(factors, ema, results, targets)
    hands = {k: results[f"seats:{k}"]["hands"] for k in length}
    assert hands["pop_nit"] / sum(hands.values()) == pytest.approx(0.5, abs=0.03)
    assert factors["pop_nit"] < factors["pop_maniac"]


def test_six_max_session_ends_at_two_players():
    cfg = dict(DEFAULT_CFG, p_heads_up=0.0, p_self=1.0, p_six=1.0, end_at_heads_up=True)
    sess = Session(np.random.default_rng(0), cfg, 0, 1)
    assert sess.n == 6 and sess.alive()
    sess.stacks = [1000, 1000, 1000, 0, 0, 0]
    assert sess.alive()
    sess.stacks = [1000, 1000, 0, 0, 0, 0]
    assert not sess.alive()
    hu = Session(np.random.default_rng(0), dict(cfg, p_heads_up=1.0), 0, 2)
    assert hu.n == 2 and hu.alive()  # heads-up sessions are unaffected


def test_reward_factor_values_every_chip_alike_in_base_units():
    assert reward_factor("bb", 400, 10) == 1.0
    assert reward_factor("base_bb", 10, 10) == 1.0  # cash sessions and a freezeout's first level
    assert reward_factor("base_bb", 400, 10) == 40.0  # last Chipzen level: 40x the starting blinds
    # 1000 chips at the last level earn as much as 1000 chips at the first
    assert 1000 / 400 * reward_factor("base_bb", 400, 10) == 1000 / 10


def test_session_rejects_an_unknown_reward_unit():
    cfg = dict(DEFAULT_CFG, p_heads_up=1.0, p_self=1.0)
    assert Session(np.random.default_rng(0), dict(cfg, reward_unit="base_bb"), 0, 1).reward_unit == "base_bb"
    with pytest.raises(ValueError):
        Session(np.random.default_rng(0), dict(cfg, reward_unit="chips"), 0, 1)


def test_finish_run_continues_returns_across_hands():
    store = Store()
    values = [0.5, -0.2, 0.1]
    idxs = [store.add({}, np.ones(7, bool), 0, 0.0, v, 0) for v in values]
    after = [0.0, 1.0, -0.5]  # hand one ends after decision 1, hand two after decision 2
    store.finish_run(idxs, after, 0.3)
    deltas = [after[0] + values[1] - values[0], after[1] + values[2] - values[1], after[2] + 0.3 - values[2]]
    adv = [deltas[0] + GAE_LAMBDA * deltas[1] + GAE_LAMBDA ** 2 * deltas[2],
           deltas[1] + GAE_LAMBDA * deltas[2], deltas[2]]
    assert np.allclose([store.adv[i] for i in idxs], adv)
    assert np.allclose([store.ret[i] for i in idxs], np.array(adv) + values)
    assert store.done == 0  # counted at each hand's end, not here


def test_cross_hand_rollout_keeps_the_games_and_changes_the_returns():
    weights = (HOLDEM / "bot" / "models" / "policy.npz").read_bytes()
    cfg = {"tables": 4, "p_self": 0.5, "p_pool": 0.0, "p_heads_up": 1.0, "population": True,
           "persist": True, "freezeout": 1.0, "freezeout_level_hands": 3, "reward_unit": "base_bb"}
    out = {}
    for cross in (False, True):
        SP._PERSISTED.clear()
        data, _ = SP.rollout((weights, [], 5, 200, dict(cfg, cross_hand=cross)))
        sessions = SP._PERSISTED["sessions"]
        out[cross] = data
        assert len(data["adv"]) >= 200 and np.all(np.isfinite(data["adv"])) and np.all(np.isfinite(data["ret"]))
        assert all(not s.traj or not any(t[0] for t in s.traj.values()) for s in sessions)
    SP._PERSISTED.clear()
    n = min(len(out[False]["act"]), len(out[True]["act"])) // 2
    assert np.array_equal(out[False]["act"][:n], out[True]["act"][:n])  # same games: only credit differs
    assert not np.allclose(out[False]["adv"][:n], out[True]["adv"][:n])
