# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up specialists: per-opponent weights for the heads-up policy, chosen by display name.

The heads-up folder here is a temporary copy with the shipped main policy as its heads-up policy,
and each specialist is that policy with perturbed weights."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS = HOLDEM / "bot" / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "policy.npz").exists(), reason="shipped weights not present")

FAST = dict(summary=False, solver=False, pushfold_bb=0, equity_samples=200, seed=1)


def _perturbed(src, dst, seed):
    data = dict(np.load(src))
    rng = np.random.default_rng(seed)
    for k, v in data.items():
        if not k.startswith("cfg_") and v.dtype.kind == "f":
            data[k] = (v + rng.normal(0.0, 0.05, v.shape)).astype(v.dtype)
    np.savez(dst, **data)


def _hu_folder(tmp_path, index=None, files=()):
    """models/hu with the heads-up policy, and specialists/ holding `index` and perturbed `files`."""
    hu = tmp_path / "hu"
    hu.mkdir()
    shutil.copy(MODELS / "policy.npz", hu / "policy.npz")
    if index is not None:
        spec = hu / "specialists"
        spec.mkdir()
        (spec / "index.json").write_text(index if isinstance(index, str) else json.dumps(index))
        for i, name in enumerate(files):
            _perturbed(hu / "policy.npz", spec / name, seed=10 + i)
    return hu


def _spy(bot):
    """Record (live seats, opponent seats, model) for each decision of either policy."""
    calls = []
    for policy in {id(bot.policy): bot.policy, id(bot.hu_policy): bot.hu_policy}.values():
        real = policy.evaluate

        def evaluate(o, *args, _real=real, _policy=policy, **kwargs):
            calls.append((len(o.live), tuple(s for s in o.live if s != o.seat), _policy.model, _policy))
            return _real(o, *args, **kwargs)

        policy.evaluate = evaluate
    return calls


def _hu_match(bot, seed=4, hands=30):
    from field.styles import make
    from sim.harness import play_match
    return play_match([bot, make("tag", 2)], seed=seed, starting_stack=1000, small_blind=5, big_blind=10,
                      max_hands=hands, record=True)


def _three_handed(bot, seed=4, hands=120):
    from field.styles import make
    from sim.harness import play_match
    return play_match([bot, make("tag", 2), make("station", 3)], seed=seed, starting_stack=1000, small_blind=5,
                      big_blind=10, max_hands=hands)


def _start(bot, opponent_name):
    bot.on_match_start({"seats": [{"seat": 0, "display_name": "Hero", "is_self": True},
                                  {"seat": 1, "display_name": opponent_name}],
                        "game_config": {"starting_stack": 1000, "small_blind": 5, "big_blind": 10}})


def test_listed_opponent_gets_its_specialist(tmp_path, monkeypatch):
    from bot import TransformerBot
    # the harness names seats "seat0", "seat1", ...; the second entry's file is never written
    hu = _hu_folder(tmp_path, {"seat1": "a1b2c3d4.npz", "Marigold": "0f0f0f0f.npz"}, files=["a1b2c3d4.npz"])
    bot = TransformerBot(hu_models=hu, **FAST)
    base = bot.hu_policy.model
    loads = []
    real_load = bot._load_specialist
    monkeypatch.setattr(bot, "_load_specialist", lambda f: loads.append(f) or real_load(f))
    calls = _spy(bot)
    out = _hu_match(bot)
    assert out["errors"][0] == 0 and bot.stats["errors"] == 0
    special = bot._specialist_cache["a1b2c3d4.npz"]
    assert special is not None and special is not base
    saved = np.load(hu / "specialists" / "a1b2c3d4.npz")
    assert all(np.array_equal(special.w[k], saved[k]) for k in special.w)
    # loaded once, at match start, and the unlisted file never
    assert loads == ["a1b2c3d4.npz"] and set(bot._specialist_cache) == {"a1b2c3d4.npz"}
    assert calls and all(model is special for _, _, model, _ in calls)
    assert bot.stats["hu_specialist"] == bot.stats["hu_policy"] == len(calls)
    # range model, deal count and all-in rule are still the heads-up folder's
    assert bot.hu_policy.allin_rule == base.allin_rule
    assert bot.hu_policy.equity_samples == bot.hu_equity_samples


def test_name_match_strips_whitespace_and_keeps_case(tmp_path):
    from bot import TransformerBot
    hu = _hu_folder(tmp_path, {" Marigold ": "a1b2c3d4.npz"}, files=["a1b2c3d4.npz"])
    bot = TransformerBot(hu_models=hu, **FAST)
    _start(bot, "  Marigold\n")
    assert bot._specialist(1) is bot._specialist_cache["a1b2c3d4.npz"] is not None
    for other in ("marigold", "Marigold2", ""):
        fresh = TransformerBot(hu_models=hu, **FAST)
        _start(fresh, other)
        assert fresh._specialist(1) is None and not fresh._specialist_cache


def test_unlisted_opponent_keeps_the_heads_up_policy(tmp_path):
    from bot import TransformerBot
    hu = _hu_folder(tmp_path, {"Marigold": "a1b2c3d4.npz"}, files=["a1b2c3d4.npz"])
    bot = TransformerBot(hu_models=hu, **FAST)
    base = bot.hu_policy.model
    calls = _spy(bot)
    _hu_match(bot)
    assert calls and all(model is base for _, _, model, _ in calls)
    assert bot.stats["hu_specialist"] == 0 and not bot._specialist_cache


def test_multiway_hands_never_use_a_specialist(tmp_path):
    from bot import TransformerBot
    hu = _hu_folder(tmp_path, {"seat1": "a1b2c3d4.npz", "seat2": "b2c3d4e5.npz"},
                    files=["a1b2c3d4.npz", "b2c3d4e5.npz"])
    bot = TransformerBot(hu_models=hu, **FAST)
    main_model, base = bot.policy.model, bot.hu_policy.model
    calls = _spy(bot)
    _three_handed(bot)
    multi = [c for c in calls if c[0] > 2]
    heads_up = [c for c in calls if c[0] == 2]
    assert multi and heads_up and bot.stats["errors"] == 0
    assert all(policy is bot.policy and model is main_model for _, _, model, policy in multi)
    by_seat = {1: bot._specialist_cache.get("a1b2c3d4.npz"), 2: bot._specialist_cache.get("b2c3d4e5.npz")}
    for _, opps, model, policy in heads_up:
        assert policy is bot.hu_policy and model is by_seat[opps[0]] is not None and model is not base
    assert bot.policy.model is main_model


def _plain_and_fallback(tmp_path, index, write=None):
    """The same heads-up match played without specialists and with `index`; returns both runs."""
    from bot import TransformerBot
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain = TransformerBot(hu_models=_hu_folder(plain_dir), **FAST)
    hu = _hu_folder(tmp_path, index)
    if write:
        for name, data in write.items():
            (hu / "specialists" / name).write_bytes(data)
    bot = TransformerBot(hu_models=hu, **FAST)
    return _hu_match(plain), plain, _hu_match(bot), bot


@pytest.mark.parametrize("case", ["no_folder", "bad_index", "index_not_object", "missing_file", "corrupt_file",
                                  "wrong_architecture", "path_escape"])
def test_failures_fall_back_to_the_heads_up_policy(tmp_path, capsys, case):
    good = tmp_path / "good.npz"
    shutil.copy(MODELS / "policy.npz", good)
    data = dict(np.load(good))
    data.pop("pol_b")
    small = tmp_path / "small.npz"
    np.savez(small, **data)
    index, write = {
        "no_folder": (None, None),
        "bad_index": ("{not json", None),
        "index_not_object": ('["seat1"]', None),
        "missing_file": ({"seat1": "deadbeef.npz"}, None),
        "corrupt_file": ({"seat1": "deadbeef.npz"}, {"deadbeef.npz": b"PK\x03\x04 not an archive"}),
        "wrong_architecture": ({"seat1": "deadbeef.npz"}, {"deadbeef.npz": small.read_bytes()}),
        "path_escape": ({"seat1": "../policy.npz"}, None),
    }[case]
    plain_out, plain, out, bot = _plain_and_fallback(tmp_path, index, write)
    err = capsys.readouterr().err
    # the same decisions as without specialists, and no decision lost to an error
    assert [r["history"] for r in out["hand_records"]] == [r["history"] for r in plain_out["hand_records"]]
    assert out["stacks"] == plain_out["stacks"]
    assert bot.stats["errors"] == 0 and bot.stats["hu_specialist"] == 0 and bot.stats["hu_policy"] > 0
    assert bot.hu_policy.model is bot.hu_model
    lines = [x for x in err.splitlines() if "specialist" in x]
    assert len(lines) == (0 if case == "no_folder" else 1)
    if case in ("missing_file", "corrupt_file", "wrong_architecture", "path_escape"):
        assert list(bot._specialist_cache.values()) == [None]


def test_specialists_can_be_turned_off(tmp_path):
    from bot import TransformerBot
    hu = _hu_folder(tmp_path, {"Marigold": "a1b2c3d4.npz"}, files=["a1b2c3d4.npz"])
    bot = TransformerBot(hu_models=hu, hu_specialists=False, **FAST)
    _start(bot, "Marigold")
    assert bot.hu_specialists == {} and bot._specialist(1) is None


def test_pack_writes_an_index_the_bot_reads(tmp_path):
    from bot import TransformerBot
    from training.specialists_pack import pack
    run = tmp_path / "run"
    (run / "abcd1234" / "policy").mkdir(parents=True)
    hu = _hu_folder(tmp_path)
    _perturbed(hu / "policy.npz", run / "abcd1234" / "policy" / "policy_0100.npz", seed=3)
    target = tmp_path / "bot"
    (target / "models").mkdir(parents=True)
    shutil.copytree(hu, target / "models" / "hu")
    index = pack(run, {" Marigold ": "abcd1234/policy/policy_0100.npz"}, target)
    assert list(index) == ["Marigold"]
    folder = target / "models" / "hu" / "specialists"
    assert json.loads((folder / "index.json").read_text()) == index
    assert (folder / index["Marigold"]).read_bytes() == (run / "abcd1234/policy/policy_0100.npz").read_bytes()
    bot = TransformerBot(hu_models=target / "models" / "hu", **FAST)
    _start(bot, "Marigold")
    assert bot._specialist(1) is not None
    # a weight file with another architecture is refused before anything is written
    data = dict(np.load(hu / "policy.npz"))
    data.pop("pol_b")
    np.savez(run / "other.npz", **data)
    with pytest.raises(ValueError):
        pack(run, {"Bluebird": "other.npz"}, target)
    assert json.loads((folder / "index.json").read_text()) == index
