# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Pool seats in the PPO rollouts: per-seat opponent rows from their own point of view, and
each anchor's own range model (ppo.py --pool-anchors policy.npz@range.npz)."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from nlhe import features as F  # noqa: E402
from nlhe.transformer import Transformer  # noqa: E402
from training import selfplay as SP  # noqa: E402
from training.model_torch import PolicyTransformer, policy_bytes  # noqa: E402
from training.ppo import anchor_range_models, parse_anchors  # noqa: E402

MODELS = HOLDEM / "bot" / "models"
V3 = (MODELS / "policy.npz").read_bytes()  # 55 state inputs: no per-seat block, no seat tokens
CFG = {"tables": 4, "p_self": 0.0, "p_pool": 1.0, "p_heads_up": 1.0}  # every table: learner and one pool seat


def seat_token_policy():
    torch.manual_seed(3)
    return policy_bytes(PolicyTransformer(n_actions=7, seat_tokens=True, cand_head=True))


def other_range_model():
    """bot/models/range.npz with its weights scaled: a second, distinct range model."""
    data = dict(np.load(MODELS / "range.npz", allow_pickle=False))
    for k, v in data.items():
        if v.dtype.kind == "f":
            data[k] = (v * 1.1).astype(v.dtype)
    buf = io.BytesIO()
    np.savez(buf, **data)
    return buf.getvalue()


@pytest.fixture
def forwards(monkeypatch):
    """(state inputs of the model, its numeric rows) for every Transformer forward call."""
    calls = []
    original = Transformer.forward

    def forward(self, cards, numeric, actions, action_valid, priv=None):
        calls.append((self.w["state_w"].shape[1], np.array(numeric)))
        return original(self, cards, numeric, actions, action_valid, priv=priv)

    monkeypatch.setattr(Transformer, "forward", forward)
    SP._PERSISTED.clear()
    yield calls
    SP._PERSISTED.clear()


def test_seat_token_pool_policy_gets_per_seat_rows(forwards):
    pool = seat_token_policy()
    assert Transformer(io.BytesIO(pool)).w["state_w"].shape[1] == F.F_STATE
    SP.rollout((V3, [pool], 11, 150, CFG))
    rows = np.concatenate([n for width, n in forwards if width == F.F_STATE])
    assert len(rows)  # the pool policy played
    seats = rows[:, F.SEATS_START:F.SEAT_RANGE_START].reshape(len(rows), F.SEAT_SLOTS, F.F_SEAT)
    present = seats[:, :, 0] == 1
    assert present.sum(axis=1).min() == 1  # heads-up: one opponent row per decision
    stats = seats[present][:, F.SEAT_DYNAMIC:]
    # With no rows passed every opponent row holds the no-history values; with the
    # tracker's rows they change once the table has played a hand.
    differs = ~np.isclose(stats, F.DEFAULT_SEAT_STATS).all(axis=1)
    assert differs.mean() > 0.5


def test_pool_view_matches_the_learners_true_view():
    """A pool seat's rows are the tracker's rows for every other seat, as an undegraded learner's."""
    from chipzen import GameState
    from nlhe.obs import observe

    sess = SP.Session(np.random.default_rng(2), dict(SP.DEFAULT_CFG, **CFG), 1, 7)
    sess.stacks = [5000, 5000]  # limped hands cost a blind at most: nobody busts
    sess.start_hand(np.random.default_rng(0))
    for _ in range(3):  # play a few hands by calling or checking down
        while not sess.hand.done:
            o = observe(GameState.from_turn_request(sess.hand.request(sess.hand.actor), your_seat=sess.hand.actor,
                                                    dealer_seat=sess.hand.dealer), sess.bb)
            sess.hand.act(o.seat, "call" if "call" in o.valid else "check", 0)
        sess.finish_hand(np.random.default_rng(0), SP.Store())
        sess.start_hand(np.random.default_rng(1))
    pool_seat = next(s for s, (kind, _) in enumerate(sess.agents) if kind == "P")
    while sess.hand.actor != pool_seat:
        o = observe(GameState.from_turn_request(sess.hand.request(sess.hand.actor), your_seat=sess.hand.actor,
                                                dealer_seat=sess.hand.dealer), sess.bb)
        sess.hand.act(o.seat, "call" if "call" in o.valid else "check", 0)
    o = observe(GameState.from_turn_request(sess.hand.request(pool_seat), your_seat=pool_seat,
                                            dealer_seat=sess.hand.dealer), sess.bb)
    mean, rows = SP.learner_view(sess.tracker, o, sess.views.get(pool_seat))
    other = 1 - pool_seat
    assert set(rows) == {other}
    assert np.allclose(rows[other], sess.tracker.seat_row(other))
    assert not np.allclose(rows[other], F.DEFAULT_SEAT_STATS)


@pytest.fixture
def reads(monkeypatch):
    """Range models tagged with their source bytes, and (tag, items) for every read_batch call."""
    calls = []

    class Tagged(SP.RangeModel):
        def __init__(self, f):
            data = f.getvalue()
            super().__init__(io.BytesIO(data))
            self.tag = data

    original = SP.read_batch

    def read_batch(model, items, rng, *a, **kw):
        calls.append((model.tag, len(items)))
        return original(model, items, rng, *a, **kw)

    monkeypatch.setattr(SP, "RangeModel", Tagged)
    monkeypatch.setattr(SP, "read_batch", read_batch)
    return calls


def _counts(reads, forwards):
    by_tag = {}
    for tag, n in reads:
        by_tag[tag] = by_tag.get(tag, 0) + n
    learner = sum(len(n) for width, n in forwards if width != F.F_STATE)
    pool = sum(len(n) for width, n in forwards if width == F.F_STATE)
    return by_tag, learner, pool


def test_anchor_reads_with_its_own_range_model(reads, forwards):
    run, own = (MODELS / "range.npz").read_bytes(), other_range_model()
    pool = seat_token_policy()
    SP.rollout((V3, [pool], 13, 150, dict(CFG, range_model=run, pool_range_models=[own])))
    by_tag, learner, pool_rows = _counts(reads, forwards)
    assert learner > 0 and pool_rows > 0
    assert by_tag == {run: learner, own: pool_rows}  # learner decisions: the run's model; the anchor's: its own


def test_pool_entries_default_to_the_runs_range_model(reads, forwards):
    run = (MODELS / "range.npz").read_bytes()
    SP.rollout((V3, [seat_token_policy()], 13, 150, dict(CFG, range_model=run, pool_range_models=[None])))
    by_tag, learner, pool_rows = _counts(reads, forwards)
    assert by_tag == {run: learner + pool_rows}


def test_anchor_range_model_without_a_run_range_model(reads, forwards):
    """Only the anchor reads ranges; the tables keep the match memory its reads need."""
    own = other_range_model()
    SP.rollout((V3, [seat_token_policy()], 17, 150, dict(CFG, persist=True, pool_range_models=[own])))
    assert all(s.memory is not None for s in SP._PERSISTED["sessions"])
    by_tag, learner, pool_rows = _counts(reads, forwards)
    assert by_tag == {own: pool_rows} and learner > 0


def test_pool_range_models_resolves_entries():
    run = (MODELS / "range.npz").read_bytes()
    own = other_range_model()
    run_model = SP.RangeModel(io.BytesIO(run))
    cfg = {"range_model": run, "pool_range_models": [None, own, run, own]}
    models = SP.pool_range_models(cfg, 5, run_model)
    assert models[0] is run_model and models[2] is run_model and models[4] is run_model
    assert models[1] is models[3] and models[1] is not run_model  # loaded once
    assert SP.pool_range_models({"range_model": None}, 2, None) == [None, None]


def test_anchor_specs_and_their_range_models():
    assert parse_anchors("a.npz@ra.npz,b.npz,c.npz@rc.npz") == [("a.npz", "ra.npz"), ("b.npz", None),
                                                                ("c.npz", "rc.npz")]
    assert parse_anchors(None) == [] and parse_anchors("") == []
    ranges = [b"ra", None, b"rc"]
    # draw_pool puts the picked anchors first, then snapshots (which use the run's model)
    assert anchor_range_models([2, 1], 4, ranges) == [b"rc", None, None, None]
    assert anchor_range_models([1], 4, ranges) is None  # nobody has its own: the old config
    assert anchor_range_models([], 0, []) is None
