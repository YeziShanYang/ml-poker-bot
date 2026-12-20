# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent model (nlhe/opponent_model.py): NumPy and PyTorch agree, the opponent state uses
only earlier hands with equal weights, hand records hide cards that were not shown, and the
rollout records replies and hand records."""

import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.features import F_ACTION, F_STATE, MAX_ACTIONS, NO_CARD  # noqa: E402
from nlhe.opponent_model import (F_ACT, F_HAND, N_ACTIONS, OpponentModel, candidate_block,  # noqa: E402
                                 combo_features, hand_record)
from training.opponent_torch import OpponentNet, export_opponent_npz  # noqa: E402
from training.train_opponent import Batcher, Groups  # noqa: E402

MODELS = HOLDEM / "bot" / "models"


def random_hands(rng, n):
    cards = np.full((n, 7), NO_CARD, dtype=np.int64)
    for i in range(n):
        k = int(rng.integers(0, 6))
        cards[i, :k] = rng.choice(52, k, replace=False)
        if rng.random() < 0.3:
            cards[i, 5:7] = rng.choice([c for c in range(52) if c not in cards[i]], 2, replace=False)
    valid = np.zeros((n, MAX_ACTIONS), bool)
    for i in range(n):
        valid[i, :int(rng.integers(2, MAX_ACTIONS))] = True
    actions = rng.normal(size=(n, MAX_ACTIONS, F_ACT)).astype(np.float32) * valid[..., None]
    return cards, rng.normal(size=(n, F_HAND)).astype(np.float32), actions, valid


def random_decisions(rng, n):
    cards = np.full((n, 7), NO_CARD, dtype=np.int64)
    for i in range(n):
        k = 2 + int(rng.choice([0, 3, 4, 5]))
        cards[i, :k] = rng.choice(52, k, replace=False)
    valid = np.zeros((n, MAX_ACTIONS), bool)
    for i in range(n):
        valid[i, :int(rng.integers(2, MAX_ACTIONS))] = True
    actions = rng.normal(size=(n, MAX_ACTIONS, F_ACTION)).astype(np.float32) * valid[..., None]
    flags = (rng.random((n, MAX_ACTIONS)) < 0.5) & valid
    return (cards, rng.normal(size=(n, F_STATE)).astype(np.float32), actions, valid, flags,
            rng.normal(size=(n, 8)).astype(np.float32))


def test_numpy_matches_torch(tmp_path):
    torch.manual_seed(0)
    net = OpponentNet().eval()
    path = tmp_path / "opp.npz"
    export_opponent_npz(net, path)
    model = OpponentModel(path)
    rng = np.random.default_rng(1)
    hc, hn, ha, hv = random_hands(rng, 5)
    with torch.no_grad():
        ref = net.encode_hands(torch.as_tensor(hc), torch.as_tensor(hn), torch.as_tensor(ha),
                               torch.as_tensor(hv)).numpy()
    np.testing.assert_allclose(model.encode_hands(hc, hn, ha, hv), ref, atol=2e-4)
    cards, numeric, actions, valid, flags, target = random_decisions(rng, 4)
    state = np.concatenate([model.encode_hands(hc, hn, ha, hv)[:4], rng.random((4, 1)).astype(np.float32)], 1)
    buckets = rng.choice([0, 1, 2, 3, 255], size=(4, C.N_COMBOS))
    strength = rng.random(C.N_COMBOS)
    cf = combo_features(cards, buckets, strength)
    batcher = Batcher.__new__(Batcher)
    batcher.strength = torch.as_tensor(strength.astype(np.float32))
    batcher.combo_cards = torch.as_tensor(C.COMBOS.astype(np.int64))
    np.testing.assert_allclose(batcher.combo_feats(torch.as_tensor(cards), torch.as_tensor(buckets)).numpy(), cf)
    with torch.no_grad():
        logits_t, z_t = net(torch.as_tensor(cards), torch.as_tensor(numeric), torch.as_tensor(actions),
                            torch.as_tensor(valid), torch.as_tensor(flags), torch.as_tensor(target),
                            torch.as_tensor(state), torch.as_tensor(cf))
    logits, z = model.forward(cards, numeric, actions, valid, flags, target, state, cf)
    np.testing.assert_allclose(logits, logits_t.numpy(), atol=3e-4)
    np.testing.assert_allclose(z, z_t.numpy(), atol=2e-4)
    combos = np.array([0, 17, 500, 1325])
    feats = cf[:, combos]
    cand = candidate_block(numeric)
    out = model.response(z, cand, feats, combos)
    assert out.shape == (4, len(combos), N_ACTIONS, N_ACTIONS)
    with torch.no_grad():
        for a in range(N_ACTIONS):
            ref = net.response(z_t, torch.as_tensor(cand), torch.as_tensor(feats),
                               torch.as_tensor(np.broadcast_to(combos, (4, len(combos))).copy()),
                               torch.full((4, len(combos)), a, dtype=torch.long)).numpy()
            np.testing.assert_allclose(out[:, :, a], ref, atol=2e-4)


def synthetic_groups(rng, hands=6):
    """One opponent seen for `hands` finished hands, with a decision row in each hand and
    one more in the next."""
    hc, hn, ha, hv = random_hands(rng, hands)
    H = {"session": np.full(hands, 7), "observer": np.zeros(hands, int), "target_seat": np.ones(hands, int),
         "hand_number": np.arange(1, hands + 1), "cards": hc.astype(np.int8), "numeric": hn,
         "actions": ha.astype(np.float16), "valid": hv, "shown": np.zeros(hands, bool)}
    n = hands + 1
    cards, numeric, actions, valid, flags, target = random_decisions(rng, n)
    R = {"session": np.full(n, 7), "observer": np.zeros(n, int), "target_seat": np.ones(n, int),
         "hand_number": np.arange(1, n + 1), "cards": cards.astype(np.int8), "numeric": numeric,
         "actions": actions.astype(np.float16), "action_valid": valid, "target_flags": flags, "target": target,
         "opp_combo": np.zeros(n, int), "buckets": np.full((n, C.N_COMBOS), 255, np.uint8),
         "our_action": np.ones(n, int), "response": -np.ones(n, int), "opp_name": np.array(["L"] * n),
         "street": np.zeros(n, int)}
    return R, H


def test_opponent_state_is_causal_and_equally_weighted():
    rng = np.random.default_rng(2)
    R, H = synthetic_groups(rng)
    G = Groups(R, H)
    np.testing.assert_array_equal(G.prior, R["hand_number"] - 1)
    torch.manual_seed(0)
    net = OpponentNet().eval()
    batcher = Batcher(G, torch.device("cpu"), np.zeros(C.N_COMBOS))
    with torch.no_grad():
        rec, keep, rows, start, end, hid = batcher.build([0])
        state, n = batcher.states(net, rec, keep, start, end, hid)
        vec = net.encode_hands(*batcher.hand_tensors(G.hand_order)).numpy()
    for i, r in enumerate(rows):
        t = int(R["hand_number"][r])
        expect = vec[:t - 1].mean(0) if t > 1 else np.zeros(vec.shape[1])
        np.testing.assert_allclose(state[i, :-1].numpy(), expect, atol=1e-5)
        assert state[i, -1].item() == pytest.approx(np.log1p(t - 1) / 5.0)
    # changing hand 4 and later leaves the states of rows in hands 1-4 unchanged
    H2 = {k: v.copy() for k, v in H.items()}
    H2["numeric"][3:] += 5.0
    G2 = Groups(R, H2)
    b2 = Batcher(G2, torch.device("cpu"), np.zeros(C.N_COMBOS))
    with torch.no_grad():
        rec2, keep2, rows2, s2, e2, h2 = b2.build([0])
        state2, _ = b2.states(net, rec2, keep2, s2, e2, h2)
    early = R["hand_number"][rows] <= 4
    np.testing.assert_allclose(state2[early].numpy(), state[early].numpy(), atol=1e-6)
    assert not np.allclose(state2[~early].numpy(), state[~early].numpy())


def play(hand, script):
    for action, amount in script:
        hand.act(hand.actor, action, amount)
    return hand


def test_hand_record_hides_cards_not_shown():
    deck = list(range(52))
    hand = play(Hand([1000, 1000], 0, 5, 10, 0, deck), [("raise", 30), ("fold", 0)])
    assert hand.done and not hand.result["showdown"]
    cards, numeric, actions, valid = hand_record(hand.history, hand.start_stacks, hand.dealer, 10,
                                                 list(hand.board), 1, 0, None, hand.stacks[0] - 1000)
    assert (cards == NO_CARD).all()  # no board and the target's cards were not shown
    assert numeric[6] == 0.0 and numeric[8] == 0.0 and numeric[7] > 0
    seats = [h["seat"] for h in hand.history]
    np.testing.assert_array_equal(actions[:valid.sum(), -1], [float(s == 0) for s in seats])
    # checked down to showdown: the board and the target's cards appear
    hand = play(Hand([1000, 1000], 0, 5, 10, 0, deck), [("call", 0), ("check", 0)] + [("check", 0)] * 6)
    assert hand.done and hand.result["showdown"]
    cards, numeric, _, _ = hand_record(hand.history, hand.start_stacks, hand.dealer, 10, list(hand.board),
                                       1, 0, hand.hole[0], hand.stacks[0] - 1000)
    assert (cards != NO_CARD).all() and numeric[6] == 1.0 and numeric[5] == 1.0


def test_rollout_records_replies_and_hand_records():
    from training import selfplay as SP
    cfg = {"tables": 6, "p_self": 0.5, "p_pool": 0.0, "p_heads_up": 1.0, "record_range": True,
           "record_opponent": True, "population": True, "range_model": (MODELS / "range.npz").read_bytes()}
    data, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 5, 400, cfg))
    rows, hands = data["range"], data["opp_hands"]
    bets = np.isin(rows["our_action"], [2, 3, 4, 5, 6])
    assert bets.any() and (rows["response"][bets] >= 0).mean() > 0.8  # a bet is always answered
    assert (rows["response"][rows["our_action"] == 0] == -1).all()  # nothing answers a fold
    assert set(np.unique(rows["response"][rows["our_action"] == 5])) <= {-1, 0, 1}  # only fold or call an all-in
    assert len(hands["session"]) > 0 and hands["shown"].any() and not hands["shown"].all()
    G = Groups(rows, hands)
    np.testing.assert_array_equal(G.prior, rows["hand_number"] - 1)  # every earlier hand has a record


def test_spectator_inputs_hide_our_cards_and_mask_them():
    from nlhe.opponent_model import mask_logits, spectator_buckets, spectator_cards
    from nlhe.features import canonical, suit_map
    rng = np.random.default_rng(4)
    for _ in range(20):
        cards = rng.choice(52, 9, replace=False)
        hole, board, opp = list(cards[:2]), list(cards[2:2 + int(rng.choice([0, 3, 4, 5]))]), cards[7:9]
        s_cards, hero, canon = spectator_cards(board, hole)
        assert (s_cards[:2] == NO_CARD).all()
        mapping = suit_map((), board)
        assert [int(c) for c in s_cards[2:2 + len(board)]] == [canonical(c, mapping) for c in board]
        assert sorted(hero.tolist()) == sorted(canonical(c, mapping) for c in hole)
        y = canon[C.COMBO_INDEX[opp[0], opp[1]]]
        assert sorted(C.COMBOS[y].tolist()) == sorted(canonical(int(c), mapping) for c in opp)
        masked = mask_logits(np.zeros(C.N_COMBOS), s_cards, hero)
        used = [int(c) for c in list(s_cards) + list(hero) if c < 52]
        assert np.isinf(masked[C.blocked_mask(used)]).all() and np.isfinite(masked[~C.blocked_mask(used)]).all()
        assert np.isfinite(masked[y])
        b = spectator_buckets(s_cards)
        if len(board) >= 3:
            assert (b[C.blocked_mask([int(c) for c in s_cards[2:] if c < 52])] == 255).all()
            assert (b[~C.blocked_mask([int(c) for c in s_cards[2:] if c < 52])] < 7).all()
        else:
            assert (b == 255).all()


def test_mixed_population_bots_draw_each_parameter_from_some_archetype():
    from field.population import RANGES, PopBot, sample_mixed_params
    rng = np.random.default_rng(5)
    for _ in range(50):
        p = sample_mixed_params(rng)
        for name, value in vars(p).items():
            specs = [RANGES[a][name] for a in RANGES]
            if isinstance(value, bool):
                continue
            assert any(lo - 1e-9 <= value <= hi + 1e-9 for lo, hi in specs), name
    assert PopBot.sample(rng, 1, mixed=True).archetype == "mixed"


def test_counterfactual_replies_leave_the_games_unchanged():
    from training import selfplay as SP
    base = {"tables": 6, "p_self": 0.5, "p_pool": 0.0, "p_heads_up": 1.0, "record_range": True,
            "record_opponent": True, "population": True, "pop_mixed": 0.5, "agent_bots": ["ehs_bot", "sim_bot"],
            "agent_share": 0.3, "range_model": (MODELS / "range.npz").read_bytes()}
    plain, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 9, 300, base))
    with_cf, _ = SP.rollout(((MODELS / "policy.npz").read_bytes(), [], 9, 300, dict(base, record_counterfactual=True)))
    a, b = plain["range"], with_cf["range"]
    for k in ("our_action", "response", "opp_combo", "combo_s", "hand_number"):
        np.testing.assert_array_equal(a[k], b[k])
    cf = b["cf_reply"].astype(np.float32)
    sums = cf.sum(-1)
    assert np.all((np.abs(sums - 1) < 1e-2) | (sums == 0))
    assert (sums[:, 0] == 0).all()  # nothing answers a fold
    has = (b["response"] >= 0)
    rows = np.nonzero(has)[0]
    assert (sums[rows, b["our_action"][rows]] > 0).mean() > 0.95  # the action taken has a counterfactual too
    bets = np.isin(b["our_action"], [2, 3, 4, 5, 6])
    assert (sums[bets][:, [2, 3, 4]] > 0).any()


def _replay_json(hands):
    """Engine hands as Chipzen replay JSON (amounts are chips added; cards shown at showdown)."""
    out = []
    for h in hands:
        streets, bets, phase = [], {}, None
        for e in h.history:
            if e["phase"] != phase:
                phase = e["phase"]
                streets.append({"street": phase, "actions": []})
                bets = {}
            amount = int(e["amount"])
            if e["action"] == "raise":
                added = amount - bets.get(e["seat"], 0)
            else:
                added = amount
            if e["action"] in ("post_small_blind", "post_big_blind", "call", "raise"):
                bets[e["seat"]] = bets.get(e["seat"], 0) + added
            streets[-1]["actions"].append({"seat": e["seat"], "action_type": e["action"], "amount": added})
        sd = h.result["showdown"]
        out.append({"hand_number": h.hand_number, "community_cards": [C.name(c) for c in h.board],
                    "hole_cards": {str(e["seat"]): list(e["hole_cards"]) for e in sd} if sd else {},
                    "hole_cards_hidden": True, "showdown": [dict(e) for e in sd] if sd else None,
                    "streets": streets, "blinds": {"small_blind": h.sb, "big_blind": h.bb},
                    "starting_stacks": [{"seat": s, "starting_stack": h.start_stacks[s]} for s in range(2)],
                    "stacks_after": {str(s): h.stacks[s] for s in range(2)}})
    return {"metadata": {"players": [{"seat": 0, "name": "a"}, {"seat": 1, "name": "b"}]}, "hands": out}


def test_real_parser_replays_and_labels_hands(tmp_path):
    import gzip
    import json
    from training.chipzen_real import parse_match
    rng = np.random.default_rng(6)
    stacks, hands = [1000, 1000], []
    scripts = [[("raise", 30), ("call", 0), ("check", 0), ("raise", 40), ("fold", 0)],
               [("call", 0), ("check", 0)] + [("check", 0)] * 6,
               [("raise", 25), ("raise", 80), ("call", 0), ("raise", 60), ("call", 0), ("check", 0), ("check", 0),
                ("check", 0), ("check", 0)]]
    for i, script in enumerate(scripts):
        h = Hand(stacks, i % 2, 5, 10, 0, list(rng.permutation(52)), i + 1)
        for action, amount in script:
            h.act(h.actor, action, amount)
        assert h.done
        hands.append(h)
        stacks = list(h.stacks)
    data = _replay_json(hands)
    path = tmp_path / "m.json.gz"
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    rows, recs, counts = parse_match((str(path), 0, {1: (3, "b")}, 0))
    assert counts["hands"] == 3 and counts["dropped"] == 0
    assert len(recs) == 3 and [r["shown"] for r in recs] == [False, True, True]
    assert all(r["target_seat"] == 1 and r["observer"] == 0 for r in rows)
    first = [r for r in rows if r["hand_number"] == 1]
    assert first[0]["our_action"] != -1 and first[0]["response"] == 1  # the raise was called
    assert all(r["combo_s"] == -1 for r in first)  # folded: cards never shown
    from nlhe.features import canonical, suit_map
    shown_rows = [r for r in rows if r["hand_number"] == 2]
    assert shown_rows
    for r in shown_rows:  # the label is the target's real hand in the row's board-only labelling
        n = int((r["cards_s"][2:] < 52).sum())
        mapping = suit_map((), hands[1].board[:n])
        assert sorted(C.COMBOS[r["combo_s"]].tolist()) == sorted(canonical(c, mapping) for c in hands[1].hole[1])
    # a hand whose record disagrees with the engine is dropped
    data["hands"][0]["streets"][0]["actions"][2]["seat"] = 1
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    _, _, counts = parse_match((str(path), 0, {1: (3, "b")}, 0))
    assert counts["dropped"] == 1 and counts["out_of_turn"] == 1


def test_real_parser_uses_every_card_from_a_full_record(tmp_path):
    import gzip
    import json
    from training.chipzen_real import parse_match
    rng = np.random.default_rng(7)
    stacks, hands = [1000, 1000], []
    for i, script in enumerate([[("raise", 30), ("fold", 0)], [("call", 0), ("check", 0)] + [("check", 0)] * 6]):
        h = Hand(stacks, i % 2, 5, 10, 0, list(rng.permutation(52)), i + 1)
        for action, amount in script:
            h.act(h.actor, action, amount)
        hands.append(h)
        stacks = list(h.stacks)
    data = _replay_json(hands)
    for hj, h in zip(data["hands"], hands):  # a logged-in record: every seat's cards
        hj["hole_cards"] = {str(s): [C.name(c) for c in h.hole[s]] for s in range(2)}
        hj["hole_cards_hidden"] = False
        if not hj["showdown"]:  # it lists the remaining player's cards after a fold, unranked
            w = h.result["winner_seats"][0]
            hj["showdown"] = [{"seat": w, "hole_cards": [C.name(c) for c in h.hole[w]], "hand_rank": "",
                               "best_hand": []}]
    for drop_showdown in (False, True):
        if drop_showdown:
            for hj in data["hands"]:
                hj.pop("showdown", None)
        path = tmp_path / "m.json.gz"
        path.write_bytes(gzip.compress(json.dumps(data).encode()))
        rows, recs, counts = parse_match((str(path), 0, {0: (1, "a"), 1: (2, "b")}, 0))
        assert counts["dropped"] == 0 and rows
        assert all(r["direct"] and r["combo_s"] >= 0 and r["hero_known"] for r in rows)
        assert {r["hand_number"]: r["shown_public"] for r in rows} == {1: False, 2: True}
        assert [r["shown"] for r in recs if r["hand_number"] == 1] == [False, False]  # folded: not seen live
        assert all(r["shown"] for r in recs if r["hand_number"] == 2)


def test_attention_state_ignores_order_and_counts_evidence():
    torch.manual_seed(1)
    net = OpponentNet(pool="attn", aux=True).eval()
    num = torch.randn(1, net.state_in.in_features)
    vec = torch.randn(1, 6, net.d_state)
    mask = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        a = net.attend(num, vec, mask)
        b = net.attend(num, vec[:, torch.randperm(6)], mask)  # same hands, another order
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        empty = net.attend(num, vec, torch.zeros_like(mask))
        assert torch.all(empty == 0)  # no hands: no evidence, nothing pooled
        one = net.attend(num, vec[:, :1], mask[:, :1])
        many = net.attend(num, vec[:, :1].repeat(1, 50, 1), torch.ones(1, 50, dtype=torch.bool))
        d = net.d_state
        torch.testing.assert_close(one[:, :d], many[:, :d], atol=1e-5, rtol=1e-5)  # same pooled vector
        assert torch.all(many[:, d:-1] > one[:, d:-1]) and many[0, -1] > one[0, -1]  # but more evidence
        assert net.aux(a).shape[1] == 24
