# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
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

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe import v7  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.features import Tables  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponent_model import combo_features  # noqa: E402
from training import v7_net  # noqa: E402

PAIRS = HOLDEM / "training" / "runs" / "v7_tables" / "preflop_pairs.npz"


def decisions(n=12, seed=0):
    """Observations at heads-up decisions of random hands (random legal actions)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        h = Hand([1000, 1000], int(rng.integers(2)), 5, 10, 0, rng.permutation(52), 1)
        while not h.done and len(out) < n:
            seat = h.actor
            gs = GameState.from_turn_request(h.request(seat), your_seat=seat, dealer_seat=h.dealer)
            o = observe(gs, 10)
            out.append(o)
            legal = [a for a in o.valid if a != "fold" or o.to_call > 0]
            a = legal[int(rng.integers(len(legal)))]
            amt = 0
            if a == "raise":
                amt = int(rng.integers(min(o.min_raise, o.max_raise), o.max_raise + 1))
            h.act(seat, a, amt)
    return out


class FakeEquity:
    def against(self, hole, board, ranges):
        return [0.4 + 0.1 * i for i in range(len(ranges))] + [0.5]


def built(net, obs, equity):
    model = v7.V7Model(v7_net.v7_bytes(net))
    strength = v7.preflop_strength(Tables(HOLDEM / "bot" / "models" / "tables.npz"))
    rng = np.random.default_rng(1)
    decs = [v7.prepare(o, {1 - o.seat: rng.normal(size=net.d_state + 1).astype(np.float32)}, net.d_state)
            for o in obs]
    v7.public_pass(model, decs, strength)
    return model, decs, v7.finish(decs, equity)


def test_numpy_matches_torch():
    torch.manual_seed(0)
    net = v7_net.V7Net()
    net.eval()
    obs = decisions()
    model, decs, x = built(net, obs, FakeEquity())
    priv = np.random.default_rng(2).random((len(obs), 2)).astype(np.float32)
    seat_in = v7.seat_inputs(x["seat_dyn"], x["tslot"], x["opp_state"], x["z"], x["seat_eq"])
    lg_np, v_np, pv_np = model.policy(x["cards"], x["numeric"], x["actions"], x["action_valid"], x["extra"],
                                      seat_in, x["seat_valid"], priv=priv)
    t = {k: torch.as_tensor(x[k].astype(np.int64) if k in ("cards", "pub_cards", "tslot") else
                            (x[k].astype(np.float32) if x[k].dtype != bool else x[k])) for k in v7_net.INPUTS}
    with torch.no_grad():
        lg_t, v_t, pv_t = net(*(t[k] for k in v7_net.INPUTS), priv=torch.as_tensor(priv))
    assert np.allclose(lg_np, lg_t.numpy(), atol=2e-4)
    assert np.allclose(v_np, v_t.numpy(), atol=2e-4)
    assert np.allclose(pv_np, pv_t.numpy(), atol=2e-4)
    # the public trunk's z in the numpy pass equals pub_encode's
    k = 0
    zt = v7_net.pub_encode(net.pub, t["pub_cards"][k:k + 1], t["numeric"][k:k + 1], t["actions"][k:k + 1],
                           t["action_valid"][k:k + 1], t["tflags"][k:k + 1, 0], t["target"][k:k + 1, 0],
                           t["opp_state"][k:k + 1, 0])
    assert np.allclose(zt.detach().numpy()[0], x["z"][k, 0], atol=2e-4)


def test_pub_split_matches_opponent_net():
    torch.manual_seed(1)
    net = v7_net.V7Net()
    net.eval()
    obs = decisions(6, seed=3)
    _, decs, x = built(net, obs, FakeEquity())
    strength = v7.preflop_strength(Tables(HOLDEM / "bot" / "models" / "tables.npz"))
    cf = torch.as_tensor(combo_features(x["pub_cards"], x["buckets"], strength))
    cards = torch.as_tensor(x["pub_cards"].astype(np.int64))
    args = (cards, torch.as_tensor(x["numeric"]), torch.as_tensor(x["actions"].astype(np.float32)),
            torch.as_tensor(x["action_valid"]), torch.as_tensor(x["tflags"][:, 0]), torch.as_tensor(x["target"][:, 0]),
            torch.as_tensor(x["opp_state"][:, 0]))
    with torch.no_grad():
        full, z_full = net.pub(*args, cf)
        z = v7_net.pub_encode(net.pub, *args)
        lg = v7_net.pub_combo_logits(net.pub, z, cf)
        cf2 = v7_net.ComboFeatures(strength)(cards, torch.as_tensor(x["buckets"].astype(np.int64)))
    assert torch.allclose(z, z_full, atol=1e-5) and torch.allclose(lg, full, atol=1e-4)
    assert torch.allclose(cf2, cf, atol=1e-6)


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_equity_exact_cases():
    eq = v7.Equity(PAIRS)
    p = C.parse
    hole = [p("Ah"), p("Ad")]
    # river, opponent range = one combo we beat and one we lose to
    board = [p(c) for c in ("Ac", "Ks", "7d", "2c", "3h")]
    rng = np.zeros(C.N_COMBOS)
    rng[C.COMBO_INDEX[p("Kh"), p("Kd")]] = 1.0   # set of kings: we have trips aces, we win
    rng[C.COMBO_INDEX[p("5s"), p("4s")]] = 1.0   # wheel straight: we lose
    e, u = eq.against(hole, board, [rng])
    assert abs(e - 0.5) < 1e-9 and 0.0 < u <= 1.0
    # turn: exact over the 46 rivers against a single combo
    board = board[:4]
    single = np.zeros(C.N_COMBOS)
    single[C.COMBO_INDEX[p("Kh"), p("Kd")]] = 1.0
    e = eq.against(hole, board, [single])[0]
    assert 0.9 < e < 1.0
    # preflop: AA vs KK about 82%
    e = eq.against([p("As"), p("Ah")], [], [np.eye(C.N_COMBOS)[C.COMBO_INDEX[p("Ks"), p("Kh")]]])[0]
    assert 0.79 < e < 0.85
    # the flop runouts are fixed by the cards
    b3 = [p("Ac"), p("Ks"), p("7d")]
    assert np.array_equal(eq.runouts(hole, b3), eq.runouts(hole, b3))


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_rollout_rewards_follow_the_objective():
    from training import v7_rollout
    from training.objective import MatchWin
    torch.manual_seed(2)
    w = v7_net.v7_bytes(v7_net.V7Net())
    cfg = {"tables": 4, "p_self": 0.5, "p_pool": 0.0, "population": True, "privileged": True,
           "pairs_path": str(PAIRS), "objective": MatchWin(scale=0.0).to_dict()}
    data, stats, outcomes = v7_rollout.rollout((w, [], 5, 120, cfg))
    assert len(data["act"]) >= 120 and data["opp_state"].shape[1:] == (1, 65)
    assert set(v7_net.INPUTS) <= set(data)
    assert (data["combo_s"][:, 0] >= 0).all()  # the opponent's combo is always known in simulation
    matches = {k: v for k, v in stats.items() if k.startswith("match:")}
    assert sum(v[0] for v in matches.values()) > 0
    # a finished match's returns from its first hand add up to scale x (payoff - Phi(start))
    assert np.isfinite(data["ret"]).all() and np.abs(data["ret"]).max() <= 2 * 10.0 + 1e-6


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_v7_bot_plays_a_match(tmp_path):
    import shutil
    from sim.harness import play_match
    from v7_bot import V7Bot
    from field.styles import make
    torch.manual_seed(3)
    v7_net.export_v7(v7_net.V7Net(), tmp_path / "v7.npz")
    shutil.copy(PAIRS, tmp_path / "preflop_pairs.npz")
    bot = V7Bot(models=tmp_path, seed=1, summary=False)
    m = play_match([bot, make("tag", 2)], seed=4, starting_stack=1000, max_hands=40, first_dealer=0)
    assert m["errors"][0] == 0 and bot.stats["errors"] == 0 and bot.stats["decisions"] > 0
    sums = bot.sums[id(bot.model)]  # the opponent's hands were encoded into the heads-up model's running state
    assert sums and max(n for _, n in sums.values()) >= 1


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_joint_equity_matches_exact_cases():
    eq = v7.Equity(PAIRS)
    p = C.parse
    hole = [p("Ah"), p("Ad")]
    rng = np.random.default_rng(5)
    # one opponent: the joint estimate is the head-to-head pot share after the flop (exact on the river;
    # on the turn it averages per runout rather than per combo, a difference of the order of 1e-5)
    for board, tol in (([p(c) for c in ("Ac", "Ks", "7d", "2c")], 1e-3), ([p(c) for c in ("Ac", "Ks", "7d", "2c", "3h")], 1e-9)):
        r = rng.dirichlet(np.ones(C.N_COMBOS))
        assert abs(eq.joint(hole, board, [r])[0] - eq.against(hole, board, [r])[0]) < tol
    # river, two opponents with one combo each: we lose to the wheel whatever the other holds
    board = [p(c) for c in ("Ac", "Ks", "7d", "2c", "3h")]
    kings = np.eye(C.N_COMBOS)[C.COMBO_INDEX[p("Kh"), p("Kd")]]
    wheel = np.eye(C.N_COMBOS)[C.COMBO_INDEX[p("5s"), p("4s")]]
    assert eq.joint(hole, board, [kings, wheel])[0] == 0.0
    assert eq.joint(hole, board, [kings, kings])[0] == 1.0
    # fixed by the state, and more opponents never raise our share against uniform ranges
    flop = board[:3]
    two = [rng.dirichlet(np.ones(C.N_COMBOS)) for _ in range(2)]
    assert eq.joint(hole, flop, two) == eq.joint(hole, flop, two)
    shares = [eq.joint([p("As"), p("Kd")], [], [None] * m)[1] for m in (2, 3, 5)]
    assert 0.4 < shares[0] < 0.55 and shares[0] > shares[1] > shares[2] > 0.2


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_sixmax_rollout_plays_tournament_tables():
    from training import tourney, v7_rollout
    from training.v7_ppo import outcome_samples
    torch.manual_seed(4)
    w = v7_net.v7_bytes(v7_net.V7Net())
    cfg = {"tables": 6, "p_self": 0.5, "p_pool": 0.0, "population": True, "privileged": True, "format": "6max",
           "max_targets": 5, "p_heads_up": 0.0, "pairs_path": str(PAIRS),
           "objective": tourney.SixMaxTourney().to_dict()}
    data, stats, outcomes = v7_rollout.rollout((w, [], 7, 150, cfg))
    assert len(data["act"]) >= 150 and data["tslot"].shape[1] == 5
    assert data["players"].min() >= 3  # the 6-max model never plays a hand dealt heads-up
    assert (data["tslot"] >= 0).sum(1).max() >= 2  # several opponents read at once
    multi = (data["tslot"] >= 0).sum(1) >= 2
    assert np.any(data["numeric"][multi, 26] < data["numeric"][multi, 27])  # equity against all < against one
    samples = outcome_samples(outcomes)
    assert samples and all(0.0 <= y <= 1.0 for _, _, y in samples)
    assert all(st.advance in (2, 3) and "field_chips" in st.extra for st, _, _ in samples)
    assert np.isfinite(data["ret"]).all()


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_sixmax_session_seats_the_episode():
    from training import tourney, v7_rollout
    from training.selfplay import DEFAULT_CFG
    cfg = {**DEFAULT_CFG, **v7_rollout.V7_DEFAULTS, "format": "6max", "p_self": 0.0, "p_pool": 0.0,
           "population": True}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        sess = v7_rollout.V7Session(rng, cfg, 0, seed, tourney.SixMaxTourney())
        live = [s for s, x in enumerate(sess.stacks) if x > 0]
        assert sess.n == 6 and len(live) == len(sess.tour["stacks"]) and sess.dealer in live
        learner = [s for s in range(6) if sess.agents[s][0] == "L"]
        assert learner and all(sess.stacks[s] > 0 for s in learner)
        sess.start_hand(rng)
        assert (sess.sb, sess.bb) == tourney.blinds(sess.tour["start_level"])
        assert sess.alive() == (len(live) > sess.tour["advance"])


@pytest.mark.skipif(not PAIRS.exists(), reason="preflop pair table not built")
def test_v7_bot_routes_heads_up_and_multiway(tmp_path):
    import shutil
    from training import tourney
    from v7_bot import V7Bot
    from field.styles import make
    torch.manual_seed(5)
    v7_net.export_v7(v7_net.V7Net(), tmp_path / "v7.npz")
    v7_net.export_v7(v7_net.V7Net(), tmp_path / "v7_6max.npz")
    shutil.copy(PAIRS, tmp_path / "preflop_pairs.npz")
    bot = V7Bot(models=tmp_path, seed=1, summary=False)
    assert bot.model is not None and bot.model6 is not None and bot.model is not bot.model6
    rec = tourney.play_table([bot, make("station", 2), make("station", 3)], [3000] * 3, 6, 1, seed=8)
    s = bot.stats
    assert rec["errors"][0] == 0 and s["errors"] == 0 and s["fallback"] == 0
    assert s["multiway"] > 0  # three-handed decisions went to the 6-max model
    assert set(bot.sums) == {id(bot.model), id(bot.model6)}  # each model keeps its own opponent states
    assert bot.tour6 == {"advance": 3, "final": False}  # equal stacks at the first hand: a first-round table
    # without a heads-up model, hands dealt heads-up check or fold (no fallback given)
    (tmp_path / "v7.npz").unlink()
    solo = V7Bot(models=tmp_path, seed=2, summary=False)
    assert solo.model is None and solo.model6 is not None
