# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""6-max training on the daily event's tables (training/event6.py): table draws, seating, the
selfplay rollout with event tables and objective rewards, and ppo.py's value warm-up."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from field.clone6_bot import CloneBot6  # noqa: E402
from tests.test_clone6 import random_model  # noqa: E402
from training import event6 as E  # noqa: E402
from training import selfplay as SP  # noqa: E402
from training.model_torch import PolicyTransformer, policy_bytes  # noqa: E402
from training.objective import from_dict  # noqa: E402
from training.ppo import VALUE_PARAMS, ppo_update, to_device, input_names  # noqa: E402
from training.tourney import SixMaxTourney  # noqa: E402

KEYS = ("a", "b", "c", "d", "e", "f", "g")
TABLES = [
    {"round": 1, "final": False, "stop": 3, "level": 0, "field_chips": 120000, "keys": list("abcdef"),
     "stacks": [10000] * 6},
    {"round": 2, "final": False, "stop": 3, "level": 5, "field_chips": 120000, "keys": list("abcdef"),
     "stacks": [30000, 25000, 20000, 15000, 20000, 10000]},
    {"round": 3, "final": True, "stop": 1, "level": 8, "field_chips": 120000, "keys": list("abcdeg"),
     "stacks": [40000, 30000, 20000, 10000, 15000, 5000]},
]


def models(tmp_path):
    copies = random_model(tmp_path / "copies.npz", bots=KEYS)
    d = dict(np.load(copies, allow_pickle=False))
    d["meta"] = np.array(json.dumps({"bots": list(KEYS), "sizes": {}, "strong": ["b"]}))
    strong = tmp_path / "strong.npz"
    np.savez(strong, **d)
    return str(copies), str(strong)


def cfg_for(tmp_path, **kw):
    copies, strong = models(tmp_path)
    return dict(SP.DEFAULT_CFG, **{"format": "event6", "event_pool": TABLES, "copies6": copies,
                                   "copies6_strong": strong, "objective": SixMaxTourney().to_dict(),
                                   "single_share": 0.0, "cross_hand": True, "p_heads_up": 0.0, "tables": 4,
                                   "p_self": 0.0, "p_pool": 0.0, **kw})


def test_sample_table_kinds():
    rng = np.random.default_rng(0)
    seen = {}
    for _ in range(300):
        t = E.sample_table(rng, TABLES, single_share=0.2)
        seen.setdefault(t["kind"], t)
    assert set(seen) == {"first_round", "middle", "final", "single_table"}
    assert seen["first_round"]["advance"] == 3 and not seen["first_round"]["final"]
    assert seen["middle"]["advance"] == 3 and seen["middle"]["start_level"] == 5
    assert seen["final"]["advance"] == 2 and seen["final"]["final"]  # the heads-up policy plays on from two
    s = seen["single_table"]
    assert s["final"] and s["advance"] == 2 and s["stacks"] == [10000] * 6 and s["field_chips"] == 60000


def test_field_session_seats_copies_on_the_entrants_stacks(tmp_path):
    cfg = cfg_for(tmp_path)
    obj = from_dict(cfg["objective"])
    rng = np.random.default_rng(3)
    for i in range(12):
        sess = E.Event6Session(rng, cfg, 0, 100 + i, obj)
        live = [s for s in range(sess.n) if sess.stacks[s] > 0]
        learners = [s for s in live if sess.agents[s][0] == "L"]
        copies = [s for s in live if sess.agents[s][0] == "B"]
        assert len(learners) == 1 and len(copies) == len(live) - 1
        assert all(isinstance(sess.agents[s][1], CloneBot6) for s in copies)
        assert sorted(sess.stacks[s] for s in live) in [sorted(t["stacks"]) for t in TABLES]
        for s in copies:  # the fine-tuned copy plays its key, the copy network the rest
            bot = sess.agents[s][1]
            is_strong = bot.key == "b"
            assert (bot.model is E.copy_model(cfg["copies6_strong"])) == is_strong


def test_self_and_pool_sessions(tmp_path):
    cfg = cfg_for(tmp_path, p_self=1.0)
    obj = from_dict(cfg["objective"])
    sess = E.Event6Session(np.random.default_rng(5), cfg, 0, 7, obj)
    assert all(sess.agents[s][0] == "L" for s in range(sess.n) if sess.stacks[s] > 0)
    cfg = cfg_for(tmp_path, p_pool=1.0)
    sess = E.Event6Session(np.random.default_rng(5), cfg, 2, 7, obj)
    kinds = sorted(sess.agents[s][0] for s in range(sess.n) if sess.stacks[s] > 0)
    assert kinds.count("L") == 1 and set(kinds) <= {"L", "P"}


def test_rollout_on_event_tables(tmp_path):
    SP._PERSISTED.clear()
    torch.manual_seed(1)
    learner = policy_bytes(PolicyTransformer(n_actions=7, seat_tokens=True, cand_head=True))
    data, stats = SP.rollout((learner, [], 11, 120, cfg_for(tmp_path)))
    n = len(data["act"])
    assert n >= 120 and np.isfinite(data["adv"]).all() and np.isfinite(data["ret"]).all()
    assert (data["players"] >= 3).all()  # event tables stop at two: every learner hand has three or more
    assert any(k.startswith("field/") for k in stats)
    matches = {k: v for k, v in stats.items() if k.startswith("match:")}
    for count, total, _, _ in matches.values():  # a table's payoff is a chance of winning, in [0, 1]
        assert 0.0 <= total <= count


def test_final_tables_play_to_one_with_the_heads_up_policy(tmp_path):
    SP._PERSISTED.clear()
    torch.manual_seed(4)
    learner = policy_bytes(PolicyTransformer(n_actions=7, seat_tokens=True, cand_head=True))
    hu = policy_bytes(PolicyTransformer(n_actions=7, seat_tokens=True, cand_head=True))
    cfg = cfg_for(tmp_path, event_pool=[TABLES[0], TABLES[2], TABLES[2]], single_share=0.3, hu_model=hu, p_self=0.5)
    obj = from_dict(cfg["objective"])
    rng = np.random.default_rng(0)
    finals = [s for s in (E.Event6Session(rng, cfg, 0, i, obj) for i in range(20)) if s.tour["final"]]
    assert finals and all(s.tour["advance"] == 1 for s in finals)
    data, stats = SP.rollout((learner, [], 13, 400, cfg))
    assert (data["players"] >= 3).all()  # hands dealt to two go to the heads-up policy, unstored
    matches = [v for k, v in stats.items() if k.startswith("match:") and k.endswith(("/final", "/single_table"))]
    assert matches and sum(v[0] for v in matches) > 0
    for count, total, _, _ in matches:  # played to one: each match pays 0 or 1
        assert float(total).is_integer() and 0 <= total <= count


def test_carry_scale_values_chips_by_one_edge():
    obj = SixMaxTourney(carry_scale=1.4)
    assert obj.carry_value(10000, 240000, 100) == pytest.approx(obj.carry_value(10000, 240000, 2000))
    assert 1 / 24 < obj.carry_value(10000, 240000, 100) < 0.1
    assert from_dict(obj.to_dict()).carry_scale == pytest.approx(1.4)
    rows = [(0.02, 0.0), (0.1, 0.0), (0.3, 1.0), (0.05, 0.0), (0.4, 1.0), (0.2, 0.0)] * 20
    assert E.fit_carry_scale(rows) >= 0.0


def test_value_warmup_trains_only_the_value_heads(tmp_path):
    SP._PERSISTED.clear()
    torch.manual_seed(2)
    model = PolicyTransformer(n_actions=7, seat_tokens=True, cand_head=True)
    data, _ = SP.rollout((policy_bytes(model), [], 12, 80, cfg_for(tmp_path)))
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    args = SimpleNamespace(epochs=1, minibatch=64, micro_batches=1, clip=0.2, vf=0.5, grad_clip=0.5, target_kl=10.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ppo_update(model, opt, to_device(data, "cpu", input_names(model)), args, 0.01, value_only=True)
    for k, v in model.named_parameters():
        changed = not torch.equal(v.detach(), before[k])
        assert changed == k.startswith(VALUE_PARAMS), k


def test_ppo_cli_on_event_tables(tmp_path):
    copies, strong = models(tmp_path)
    pool = tmp_path / "tables.json"
    pool.write_text(json.dumps({"tables": TABLES}))
    objective = tmp_path / "tourney.json"
    objective.write_text(json.dumps(SixMaxTourney().to_dict()))
    out = tmp_path / "run"
    cmd = [sys.executable, str(HOLDEM / "training" / "ppo.py"), "--out", str(out), "--iters", "2", "--snapshot", "1",
           "--workers", "1", "--samples", "100", "--tables", "4", "--n-actions", "7", "--seat-tokens", "--cand-head",
           "--privileged-critic", "--p-self", "0.2", "--p-pool", "0.2", "--event6-pool", str(pool),
           "--copies6", copies, "--copies6-strong", strong, "--objective", str(objective), "--value-warmup", "1"]
    subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and log[0].get("value_only") and not log[1].get("value_only")
    assert any(k.startswith("match:") for k in log[1]["results"])
