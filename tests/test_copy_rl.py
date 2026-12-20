# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fine-tuning 6-max copies by PPO with a KL penalty (training/copy_rl.py): strong-bot selection,
reward assembly, advantages, the copy file round trip, and one rollout and update."""

from types import SimpleNamespace

import numpy as np
import pytest

from field.clone6_bot import load_model
from tests.test_clone6 import random_model
from training import copy_rl as R

TABLES = R.TABLES


def _counts(entries, advanced, share, final, won):
    return {"entries": entries, "first_round": entries, "advanced": advanced * entries,
            "r1_share_sum": share * entries, "final": final * entries, "won": won * entries,
            "place_sum": entries * 5.0, "field_sum": entries * 18}


def test_select_strong():
    real = {"big": _counts(9, 0.9, 0.45, 0.7, 0.5), "nit": _counts(9, 0.8, 0.1, 0.6, 0.0),
            "even": _counts(9, 0.6, 0.3, 0.45, 0.2), "few": _counts(2, 1.0, 0.6, 1.0, 1.0),
            "novec": _counts(9, 0.9, 0.45, 0.7, 0.5)}
    rep = {"big": _counts(100, 0.55, 0.3, 0.45, 0.15), "nit": _counts(100, 0.6, 0.05, 0.3, 0.0),
           "even": _counts(100, 0.6, 0.3, 0.45, 0.2), "few": _counts(100, 0.5, 0.2, 0.3, 0.1),
           "novec": _counts(100, 0.55, 0.3, 0.45, 0.15)}
    keys, rows = R.select_strong(real, rep, have={"big", "nit", "even", "few"})
    assert keys == ["big"]  # the nit builds no stack, "even" has no lead, "few" too few entries, "novec" no vector
    assert {r["key"] for r in rows} == {"big", "nit", "even"}


def test_assemble_attaches_hand_rewards_and_kl():
    def dec(rnd, hand, kl):
        return (rnd, hand, np.zeros(3, np.float32), 0, np.zeros((2, 2), np.float32), 1, np.ones(10, bool), 1, -0.5,
                kl, [0.0] * R.N_EXTRA, np.full(R.N_CLASSES, -1.0, np.float32))
    decisions = [dec(1, 1, 0.1), dec(1, 1, 0.0), dec(1, 3, 0.2), dec(2, 2, 0.0)]
    rewards = [(1, 0, 9.0),           # before the first decision: dropped
               (1, 1, 0.5), (1, 2, -0.25), (1, 3, 0.1), (1, 4, 0.05),
               (2, 1, 0.3), (2, 2, 0.2), (2, 5, -0.4)]
    t = R.assemble(decisions, rewards)
    assert np.allclose(t["task"], [0.0, 0.25, 0.45, -0.2])
    # the KL is not a reward: a penalty summed over the decisions left would pay a copy to bust out early
    assert np.allclose(t["reward"], t["task"])
    assert np.allclose(t["kl"], [0.1, 0.0, 0.2, 0.0]) and t["logq"].shape == (4, R.N_CLASSES)
    assert t["done"].tolist() == [False, False, False, True]


def test_gae_without_discount():
    reward = np.array([1.0, 0.0, 2.0, 0.5], np.float32)
    value = np.array([0.5, 0.2, 1.0, 0.0], np.float32)
    done = np.array([False, True, False, True])
    adv, ret = R.gae(reward, value, done, lam_gae=1.0)
    assert np.allclose(ret, [1.0, 0.0, 2.5, 0.5])  # lam 1: Monte Carlo returns within each episode
    adv0, _ = R.gae(reward, value, done, lam_gae=0.0)
    assert np.allclose(adv0, [1.0 + 0.2 - 0.5, -0.2, 2.0 + 0.0 - 1.0, 0.5])


def test_copy_file_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    path = random_model(tmp_path / "c.npz", bots=("a", "b"))
    net, mean, std, meta = R.policy_from_npz(path)
    np_model = load_model(path, TABLES)
    rng = np.random.default_rng(0)
    num = rng.standard_normal((5, len(mean))).astype(np.float32)
    hist = rng.standard_normal((5, 16, 13)).astype(np.float32)
    cls, bot = rng.integers(0, 169, 5), np.array([0, 1, 2, 0, 1])
    with torch.no_grad():
        t = net(torch.as_tensor((num - mean) / std), torch.as_tensor(cls), torch.as_tensor(hist),
                torch.as_tensor(bot)).numpy()
    assert np.allclose(t, np_model.logits(num, cls, hist, bot), atol=1e-4)
    out = tmp_path / "d.npz"
    R.save_policy(net, mean, std, dict(meta, strong=["a"]), out)
    a, b = np.load(path), np.load(out)
    for k in a.files:
        if k != "meta":
            assert np.allclose(a[k], b[k]), k
    assert load_model(out, TABLES).meta["strong"] == ["a"]


def test_rollout_and_one_update(tmp_path):
    torch = pytest.importorskip("torch")
    path = str(random_model(tmp_path / "c.npz", bots=("a", "b", "c")))
    job = {"seed": 4, "model": path, "learner": path, "version": 0, "strong": ["a", "b"],
           "attendance": {k: 1 for k in "abcdefgh"}, "structures": {"2:4,4": 1}, "names": {}}
    r = R.rollout(job)
    assert set(r["trans"]) == {"a", "b"}
    for k, tr in r["trans"].items():
        n = len(tr["act"])
        assert n > 0 and tr["num"].shape[0] == n and tr["mask"][np.arange(n), tr["act"]].all()
        assert np.allclose(tr["kl"], 0.0, atol=1e-6)  # the learner is the clone
        assert np.allclose(tr["logq"][np.arange(n), tr["act"]], tr["logp"], atol=1e-5)
        won = r["entrants"][k]["won"]
        assert tr["task"].sum() <= 1.0 + 1e-6 and (tr["task"].sum() > 0) == won
        assert r["style"][k]["vpip"][1] > 0
    net, mean, std, _meta = R.policy_from_npz(path)
    value = R.value_net(len(mean), net.hist.in_features)
    args = SimpleNamespace(gae=0.95, ppo_epochs=1, batch=64, clip=0.2, target_kl=10.0, lam=0.01)
    stats = R.ppo_update(net, value, torch.optim.Adam(net.parameters(), 1e-3), torch.optim.Adam(value.parameters(), 1e-3),
                         R.concat(list(r["trans"].values())), mean, std, args)
    assert all(np.isfinite(v) for v in stats.values())
    summ = R.window_summary([r], ["a", "b"])
    assert summ["a"]["events"] == 1


def test_kl_term_pulls_toward_the_clone(tmp_path):
    """With the task reward zero, the update lowers the KL from the cloned policy, and a larger
    lam lowers it more."""
    torch = pytest.importorskip("torch")
    path = str(random_model(tmp_path / "c.npz", bots=("a", "b", "c")))
    job = {"seed": 5, "model": path, "learner": path, "version": 0, "strong": ["a", "b"],
           "attendance": {k: 1 for k in "abcdefgh"}, "structures": {"2:4,4": 1}, "names": {}}
    batch = R.concat(list(R.rollout(job)["trans"].values()))
    batch["reward"] = np.zeros_like(batch["reward"])

    def kl_after(lam):
        torch.manual_seed(0)
        net, mean, std, _meta = R.policy_from_npz(path)
        with torch.no_grad():
            for prm in net.parameters():
                prm.add_(0.3 * torch.randn_like(prm))  # the learner drifted away from the clone

        def kl():
            with torch.no_grad():
                lg = net(torch.as_tensor((batch["num"] - mean) / std), torch.as_tensor(batch["cls"]),
                         torch.as_tensor(batch["hist"]), torch.as_tensor(batch["bot"]))
                lp = torch.log_softmax(lg.masked_fill(~torch.as_tensor(batch["mask"]), -1e9), 1)
                p = torch.exp(lp)
                return float(torch.where(torch.as_tensor(batch["mask"]), p * (lp - torch.as_tensor(batch["logq"])),
                                         torch.zeros_like(p)).sum(1).mean())
        before = kl()
        with torch.no_grad():  # the decisions as the drifted learner would have played them
            lg = net(torch.as_tensor((batch["num"] - mean) / std), torch.as_tensor(batch["cls"]),
                     torch.as_tensor(batch["hist"]), torch.as_tensor(batch["bot"]))
            lp = torch.log_softmax(lg.masked_fill(~torch.as_tensor(batch["mask"]), -1e9), 1)
            b = dict(batch, logp=lp.gather(1, torch.as_tensor(batch["act"])[:, None]).squeeze(1).numpy())
        value = R.value_net(len(mean), net.hist.in_features)
        args = SimpleNamespace(gae=0.95, ppo_epochs=4, batch=64, clip=0.2, target_kl=10.0, lam=lam)
        R.ppo_update(net, value, torch.optim.Adam(net.parameters(), 1e-3), torch.optim.Adam(value.parameters(), 0.0),
                     b, mean, std, args)
        return before, kl()

    before, small = kl_after(1e-4)
    _, large = kl_after(1.0)
    assert before > 0.05
    assert large < before and large < small
