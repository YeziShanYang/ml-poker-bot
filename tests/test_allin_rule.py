# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The optional all-in rule (nlhe.actions.allin_allowed): which spots offer the all-in, the
weight-file setting, and that the bot samples from the restricted action set."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe.obs import observe, opponents_in_hand  # noqa: E402
from nlhe.policy import Policy  # noqa: E402
from nlhe.transformer import Transformer  # noqa: E402
from sim.engine import Hand  # noqa: E402

MODELS = HOLDEM / "bot" / "models"
RULE = (2.5, 20.0)


def spot(stacks, actions=(), dealer=0, bb=10, seed=0):
    """The decision state of the seat to act after `actions` [(name, amount)] in a fresh hand."""
    hand = Hand(list(stacks), dealer, bb // 2, bb, 0, np.random.default_rng(seed).permutation(52), 1)
    for name, amount in actions:
        hand.act(hand.actor, name, amount)
    s = hand.actor
    return observe(GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer), bb)


def offered(o, rule=RULE, n_actions=A.N_ACTIONS):
    return bool(A.apply_allin_rule(A.legal_mask(o), o, rule, n_actions)[A.ALLIN])


def test_short_stacks_keep_the_all_in():
    o = spot([150, 150])  # 15 bb, the button opens
    assert A.legal_mask(o)[A.ALLIN] and offered(o)
    assert not offered(o, (2.5, 10.0))  # 140 into a pot of 20 after calling is 7 pots
    assert offered(spot([200, 200]))  # exactly 20 bb
    assert not offered(spot([210, 210]))


def test_deep_preflop_open_three_bet_and_four_bet():
    assert not offered(spot([1000, 1000]))  # open-shove at 100 bb
    assert not offered(spot([1000, 1000], [("raise", 25)]))  # 3-bet shove over a 2.5 bb open
    four = spot([1000, 1000], [("raise", 25), ("raise", 90)])  # 910 more into 180 after calling
    assert not offered(four)
    assert offered(four, (5.1, 20.0)) and not offered(four, (5.0, 20.0))  # the boundary is K pots
    five = spot([1000, 1000], [("raise", 25), ("raise", 90), ("raise", 220)])  # 780 into 440
    assert offered(five)
    # without a rule nothing changes
    for o in (four, five, spot([1000, 1000])):
        assert (A.apply_allin_rule(A.legal_mask(o), o, None) == A.legal_mask(o)).all()


def test_postflop_and_covering_a_short_stack():
    limped = spot([1000, 1000], [("call", 0), ("check", 0)])  # flop, pot 20, 990 behind
    assert not offered(limped)
    facing = spot([1000, 1000], [("call", 0), ("check", 0), ("raise", 20)])  # 970 more into 60
    assert not offered(facing)
    big_pot = spot([1000, 1000], [("raise", 300), ("call", 0)])  # flop, pot 600, 700 behind
    assert offered(big_pot)
    # 2,000 chips against 300: only the chips the opponent can match count
    assert not offered(spot([2000, 300]))  # 290 more into 20
    covered = spot([2000, 300], [("raise", 100), ("call", 0), ("check", 0)])  # flop: 1,900 behind, they have 200
    assert covered.seat == 0 and covered.max_raise == 1900
    assert offered(covered)


def test_facing_an_all_in_the_call_stays():
    o = spot([1000, 1000], [("raise", 1000)])
    mask = A.apply_allin_rule(A.legal_mask(o), o, RULE)
    assert mask[A.CALL] and mask[A.FOLD] and not mask[A.ALLIN]  # no raise is possible
    # three-handed: a short all-in, then the small blind may still call or raise
    o = spot([500, 1000, 1000], [("raise", 500)])
    mask = A.apply_allin_rule(A.legal_mask(o), o, RULE)
    assert "raise" in o.valid and mask[A.CALL] and mask[A.FOLD]


def test_a_size_that_reaches_the_stack_keeps_the_all_in():
    # pot 720 after a 5-bet to 500: the 3/4 size (1,250) is clamped to the 1,000-chip stack
    o = spot([1000, 1000], [("raise", 25), ("raise", 90), ("raise", 220), ("raise", 500)])
    totals = A.raise_totals(o)
    assert totals[1] == o.max_raise and not A.legal_mask(o)[A.MEDIUM]
    assert offered(o, (0.3, 0.0)) and offered(o, (0.3, 0.0), 6)
    # flop with 800 behind and a pot of 400: only the 2x size (800) reaches the stack
    o = spot([1000, 1000], [("raise", 200), ("call", 0)])
    totals = A.raise_totals(o)
    assert totals[3] == o.max_raise and totals[2] < o.max_raise
    assert offered(o, (1.5, 0.0))  # the 2x size is played as the all-in
    assert not offered(o, (1.5, 0.0), 6)  # a six-action model has no size that reaches it


def test_multiway_effective_stack_uses_opponents_still_in_the_hand():
    o = spot([1000, 1000, 150])  # button first: the big blind has 15 bb but the small blind 100
    assert len(opponents_in_hand(o)) == 2 and not offered(o)
    o = spot([1000, 1000, 150], [("fold", 0)])  # the small blind against the short big blind
    assert opponents_in_hand(o) == [2] and offered(o)
    assert not offered(o, (2.5, 10.0))  # 140 more into 20: 7 pots


def random_states(n, seed=0, deep=False):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        seats = int(rng.integers(2, 7))
        stacks = ([int(rng.integers(40, 250)) * 10 for _ in range(seats)] if deep
                  else [int(rng.integers(5, 300)) * 10 for _ in range(seats)])
        hand = Hand(stacks, 0, 5, 10, 0, rng.permutation(52), 1)
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
            o = observe(gs, 10)
            out.append((o, gs))
            a = int(rng.choice(np.flatnonzero(A.legal_mask(o))))
            hand.act(s, *A.to_chipzen(o, a))
    return out


def test_rule_only_ever_removes_the_all_in():
    removed = short = 0
    for o, _ in random_states(3000, seed=4):
        base = A.legal_mask(o)
        for n in (6, 7):
            mask = A.apply_allin_rule(base, o, RULE, n)
            assert mask.any() and (mask[:A.ALLIN] == base[:A.ALLIN]).all() and (mask[A.ALLIN + 1:] == base[A.ALLIN + 1:]).all()
            if mask[A.ALLIN] != base[A.ALLIN]:
                assert base[A.ALLIN] and "raise" in o.valid
                opps = opponents_in_hand(o)
                eff = min(o.start_stacks[o.seat], max(o.start_stacks[s] for s in opps))
                target = min(o.max_raise, max(o.stacks[s] + o.bets[s] for s in opps))
                assert eff > 20 * o.bb and target - o.current_bet > 2.5 * (o.pot + o.to_call)
                assert all(t < target for t in A.raise_totals(o)[:n - 3])
                removed += n == 7
                short += eff <= 20 * o.bb
    assert removed > 200 and short == 0


def test_parse_allin_rule():
    assert A.parse_allin_rule(None) is None and A.parse_allin_rule("off") is None
    assert A.parse_allin_rule(False) is None and A.parse_allin_rule("") is None
    assert A.parse_allin_rule("2.5,20") == (2.5, 20.0) and A.parse_allin_rule("on") == A.ALLIN_RULE_DEFAULT
    assert A.parse_allin_rule((3, 15)) == (3.0, 15.0)
    with pytest.raises(ValueError):
        A.parse_allin_rule("0,20")


def with_rule(src, dst, rule):
    """Copy of the weight file `src` with the all-in rule entry set to `rule`."""
    data = dict(np.load(src))
    data[A.ALLIN_RULE_KEY] = np.array(rule, dtype=np.float64)
    np.savez(dst, **data)
    return dst


def test_weight_file_setting_round_trip(tmp_path):
    assert Transformer(MODELS / "policy.npz").allin_rule is None  # older weights: no rule
    path = with_rule(MODELS / "policy.npz", tmp_path / "p.npz", (2.0, 15.0))
    assert Transformer(path).allin_rule == (2.0, 15.0)
    policy = Policy(path, MODELS / "tables.npz", seed=0)
    assert policy.allin_rule == (2.0, 15.0)
    plain, ruled = Transformer(MODELS / "policy.npz"), Transformer(path)
    assert all(np.array_equal(plain.w[k], ruled.w[k]) for k in plain.w) and plain.w.keys() == ruled.w.keys()


def bot_dir(tmp_path, name, policy_src, rule):
    d = tmp_path / name
    d.mkdir()
    shutil.copy(MODELS / "tables.npz", d / "tables.npz")
    if rule is None:
        shutil.copy(policy_src, d / "policy.npz")
    else:
        with_rule(policy_src, d / "policy.npz", rule)
    return d


def test_bot_follows_each_policy_and_can_override(tmp_path):
    from bot import TransformerBot
    main = bot_dir(tmp_path, "main", MODELS / "policy.npz", None)
    hu = bot_dir(tmp_path, "hu", MODELS / "policy.npz", RULE)
    kw = dict(range_model=False, query=False, tournament=False, tournament_table=False, summary=False)
    bot = TransformerBot(models=main, hu_models=hu, **kw)
    assert bot.policy.allin_rule is None and bot.hu_policy.allin_rule == RULE
    bot.set_allin_rule("off")
    assert bot.policy.allin_rule is None and bot.hu_policy.allin_rule is None
    bot.set_allin_rule("1.5,10")
    assert bot.policy.allin_rule == bot.hu_policy.allin_rule == (1.5, 10.0)
    bot.set_allin_rule(None)
    assert bot.policy.allin_rule is None and bot.hu_policy.allin_rule == RULE
    assert TransformerBot(models=main, allin_rule="on", **kw).policy.allin_rule == A.ALLIN_RULE_DEFAULT
    assert TransformerBot(models=hu, allin_rule=False, **kw).policy.allin_rule is None


def allin_policy(path, rule, n_actions=7):
    """A small random policy that strongly prefers the all-in, saved with `rule`."""
    torch = pytest.importorskip("torch")
    from training.model_torch import PolicyTransformer, export_npz
    torch.manual_seed(0)
    model = PolicyTransformer(d=32, heads=4, layers=1, ff=64, n_actions=n_actions)
    with torch.no_grad():
        model.pol.bias[A.ALLIN] += 12.0
    if rule is not None:
        model.cfg["allin_rule"] = rule
    export_npz(model, path)
    return model


@pytest.mark.parametrize("guards", [False, True])
def test_bot_never_moves_in_outside_the_rule(tmp_path, guards):
    from bot import TransformerBot
    rule = (1.5, 15.0)
    d = tmp_path / "models"
    d.mkdir()
    shutil.copy(MODELS / "tables.npz", d / "tables.npz")
    allin_policy(d / "policy.npz", rule)
    bot = TransformerBot(models=d, seed=1, range_model=False, query=False, tournament=False,
                         tournament_table=False, summary=False, guards=guards, equity_samples=64,
                         seeded_features=False)
    assert bot.policy.allin_rule == rule
    moved = blocked = 0
    for o, gs in random_states(600, seed=9):
        if "raise" not in o.valid:
            continue
        action = bot.decide(gs)
        shove = action.action == "raise" and action.amount == o.max_raise
        allowed = A.allin_allowed(o, rule, 7)
        assert shove == allowed, (o.pot, o.to_call, o.max_raise, action)
        moved += shove
        blocked += not allowed
    assert moved > 30 and blocked > 30 and bot.stats["errors"] == 0


# ---------------------------------------------------------------- training


def test_exports_carry_the_rule(tmp_path):
    torch = pytest.importorskip("torch")
    from training.model_torch import (HandQueryPolicy, PolicyTransformer, export_npz, export_query_npz,
                                      npz_state_dict, policy_bytes)
    from training.selfplay import load_model
    from nlhe.query_model import QueryModel
    torch.manual_seed(0)
    model = PolicyTransformer(d=32, heads=4, layers=1, ff=64)
    export_npz(model, tmp_path / "plain.npz")
    assert A.ALLIN_RULE_KEY not in np.load(tmp_path / "plain.npz").files
    assert Transformer(tmp_path / "plain.npz").allin_rule is None
    model.cfg["allin_rule"] = (2.5, 20.0)
    export_npz(model, tmp_path / "ruled.npz")
    assert Transformer(tmp_path / "ruled.npz").allin_rule == (2.5, 20.0)
    assert load_model(policy_bytes(model)).allin_rule == (2.5, 20.0)
    again = PolicyTransformer(d=32, heads=4, layers=1, ff=64)
    again.load_state_dict(npz_state_dict(tmp_path / "ruled.npz"))  # the entry is not a weight
    query = HandQueryPolicy(d=32, heads=4, ff=64)
    query.cfg["allin_rule"] = (3.0, 10.0)
    export_query_npz(query, tmp_path / "query.npz")
    assert QueryModel(tmp_path / "query.npz").allin_rule == (3.0, 10.0)
    assert load_model(policy_bytes(query)).allin_rule == (3.0, 10.0)


def test_ppo_flag_resolution(tmp_path):
    torch = pytest.importorskip("torch")
    from training.ppo import resolve_allin_rule, saved_allin_rule
    assert resolve_allin_rule(None) is None
    assert resolve_allin_rule(None, (2.5, 20.0)) == (2.5, 20.0)  # resumed or started from ruled weights
    assert resolve_allin_rule("off", (2.5, 20.0)) is None
    assert resolve_allin_rule("3,10") == (3.0, 10.0) and resolve_allin_rule("on") == A.ALLIN_RULE_DEFAULT
    allin_policy(tmp_path / "p.npz", (2.0, 12.0))
    assert saved_allin_rule(tmp_path / "p.npz") == (2.0, 12.0)
    assert saved_allin_rule(MODELS / "policy.npz") is None
    torch.save({"cfg": {"d": 32, "allin_rule": (2.0, 12.0)}}, tmp_path / "ck.pt")
    torch.save({"cfg": {"d": 32}}, tmp_path / "old.pt")
    assert saved_allin_rule(tmp_path / "ck.pt") == (2.0, 12.0) and saved_allin_rule(tmp_path / "old.pt") is None


ROLLOUT_CFG = {"tables": 6, "p_self": 0.4, "p_pool": 0.6, "p_heads_up": 0.6, "session_hands": (10, 30)}


def ruled_rollout(tmp_path, monkeypatch, rule, seed=3, target=300):
    """A rollout whose learner (an all-in-loving policy saved with `rule`) plays itself and a
    pool of v3 (no rule) and a snapshot of itself; records every group's masks."""
    from training import selfplay as SP
    model = allin_policy(tmp_path / "learner.npz", rule)
    weights = (tmp_path / "learner.npz").read_bytes()
    seen = []
    original = SP.allin_rule_masks

    def recording(m, obs_rows, masks):
        out = original(m, obs_rows, masks)
        seen.append((getattr(m, "allin_rule", None), list(obs_rows), masks.copy(), out.copy()))
        return out

    monkeypatch.setattr(SP, "allin_rule_masks", recording)
    SP._PERSISTED.clear()
    data, _ = SP.rollout((weights, [(MODELS / "policy.npz").read_bytes(), weights], seed, target, ROLLOUT_CFG))
    return model, data, seen


def test_rollout_masks_match_deployment_and_spare_other_policies(tmp_path, monkeypatch):
    rule = (2.0, 15.0)
    _, data, seen = ruled_rollout(tmp_path, monkeypatch, rule)
    policy = Policy(tmp_path / "learner.npz", MODELS / "tables.npz", seed=0)
    assert policy.allin_rule == rule
    plain_groups = removed = 0
    checked = 0
    for group_rule, obs_rows, before, after in seen:
        if group_rule is None:  # v3 from the pool plays the full action set
            plain_groups += 1
            assert np.array_equal(before, after)
            continue
        assert group_rule == rule
        for o, b, a in zip(obs_rows, before, after):
            assert np.array_equal(b, A.legal_mask(o))
            assert np.array_equal(a, policy.action_mask(o, A.legal_mask(o), 7))  # the deployed mask
            removed += bool(b[A.ALLIN] and not a[A.ALLIN])
            if checked < 60 and o.street == 0:  # deployment probabilities have the same support
                probs = policy.evaluate(o)[0]
                assert np.all((probs > 0) == a[:7])
                checked += 1
    assert plain_groups > 0 and removed > 50 and checked > 20
    mask, act = data["mask"], data["act"]
    assert mask[np.arange(len(act)), act].all()  # never an action outside the stored mask
    assert (~mask[:, A.ALLIN]).any()


def test_ppo_log_probabilities_use_the_sampled_mask(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from training.ppo import TRANSFORMER_INPUTS, ppo_update, to_device
    model, data, _ = ruled_rollout(tmp_path, monkeypatch, (2.0, 15.0), seed=5)
    batch = to_device(data, "cpu", TRANSFORMER_INPUTS)
    model.eval()
    with torch.no_grad():
        logits, _ = model(*(batch[k] for k in TRANSFORMER_INPUTS))
        logp_all = torch.log_softmax(logits.masked_fill(~batch["mask"], -1e9), dim=-1)
        new = logp_all.gather(1, batch["act"][:, None])[:, 0]
        # the same rows scored without the rule's restriction
        legal = batch["mask"].clone()
        restricted = ~legal[:, A.ALLIN] & (legal[:, A.SMALL:].any(dim=1))
        legal[restricted, A.ALLIN] = True
        free = torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1).gather(1, batch["act"][:, None])[:, 0]
    assert torch.allclose(new, batch["logp"], atol=2e-3)  # old and new log-probs under one mask: ratio 1
    assert restricted.sum() > 20 and (free[restricted] - batch["logp"][restricted]).abs().max() > 0.5
    assert torch.exp(logp_all[~batch["mask"]]).max() < 1e-6  # entropy and sampling ignore masked actions
    args = SimpleNamespace(epochs=1, minibatch=128, clip=0.2, vf=0.5, grad_clip=0.5, target_kl=1e9, micro_batches=2)
    model.train()
    stats = ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-4), batch, args, 0.01)
    assert all(np.isfinite(v) for v in stats.values()) and abs(stats["kl"]) < 0.05


def test_evaluation_specs_pass_the_rule(tmp_path):
    from types import SimpleNamespace
    from sim.evaluate import _bot_factory
    from sim.chipzen6 import hero_spec
    from sim.matches import _hero_spec, _opponent_spec
    ruled = with_rule(MODELS / "policy.npz", tmp_path / "ruled.npz", (2.0, 15.0))
    base = {"kind": "transformer", "solver": False, "range_model": False, "tournament": None}
    assert _bot_factory(dict(base, policy=str(ruled)), 1)().policy.allin_rule == (2.0, 15.0)
    assert _bot_factory(dict(base, policy=str(ruled), allin_rule="off"), 1)().policy.allin_rule is None
    assert _bot_factory(dict(base, policy=None, allin_rule="2.5,20"), 1)().policy.allin_rule == (2.5, 20.0)
    assert _bot_factory(dict(base, policy=None), 1)().policy.allin_rule is None  # the shipped weights
    args = SimpleNamespace(policy=None, tournament=0.02, tournament_model=None, tournament_table=None, guards=False,
                           no_raise_prior=False, raise_prior=True, equity_samples=0, models=None, hu_models=None,
                           allin_rule="on", baseline="b.npz", baseline_allin_rule="off", no_solver=True,
                           baseline_query_ranges=None, fixed_work=True, baseline_pushfold=0, query_policy=None,
                           query_ranges=None, pushfold=0, pushfold_spots="jam,call")
    assert hero_spec(args)["allin_rule"] == "on" and _hero_spec(args)["allin_rule"] == "on"
    assert _opponent_spec("baseline", args)["allin_rule"] == "off"
