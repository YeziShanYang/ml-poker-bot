# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copied Chipzen bots: the replay parser labels every decision as played, and copies play legally."""

import gzip
import json

import numpy as np

from field.clone_bot import ALLIN, FIRST_RAISE, FOLD, HIST, HIST_F, N_CLASSES, N_NUM, PASSIVE, CloneBot, CloneModel
from field.styles import make
from nlhe import cards as C
from sim.harness import play_match
from training import chipzen_clone as CC

PHASES = ("preflop", "flop", "turn", "river")
BOARD = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


def to_replay(match):
    """A recorded harness match in the shape of a logged-in Chipzen replay (amount = chips added)."""
    hands = []
    for r in match["hand_records"]:
        streets = {p: [] for p in PHASES}
        bets, phase, last, folded = {0: 0, 1: 0}, "preflop", "preflop", False
        sb = r["bb"] // 2
        for e in r["history"]:
            if e["phase"] != phase:
                phase, bets = e["phase"], {0: 0, 1: 0}
            kind, amount, s = e["action"], int(e["amount"]), e["seat"]
            if kind == "raise":
                added = amount - bets[s]
                bets[s] = amount
            elif kind in ("call", "post_small_blind", "post_big_blind"):
                added = amount
                bets[s] += amount
            else:
                added = 0
            if kind == "post_small_blind":
                sb = amount
            folded |= kind == "fold"
            last = phase
            streets[phase].append({"seat": s, "action_type": kind, "amount": added})
        n_board = BOARD[last] if folded else 5
        hands.append({
            "hand_number": r["n"], "blinds": {"small_blind": sb, "big_blind": r["bb"]},
            "starting_stacks": [{"seat": s, "starting_stack": r["start"][s]} for s in (0, 1)],
            "hole_cards": {str(s): [C.name(c) for c in r["hole"][s]] for s in (0, 1)}, "hole_cards_hidden": False,
            "community_cards": [C.name(c) for c in r["full_board"][:n_board]],
            "streets": [{"name": p, "actions": streets[p]} for p in PHASES if streets[p]],
            "stacks_after": {str(s): r["end"][s] for s in (0, 1)}})
    return {"metadata": {"players": [{"seat": 0, "name": "a"}, {"seat": 1, "name": "b"}]}, "hands": hands}


def test_parser_labels_every_decision(tmp_path):
    m = play_match([make("lag", 1), make("tag", 2)], seed=4, starting_stack=1000, max_hands=60, record=True,
                   escalate_every=20, levels=(1, 1.5, 2, 3, 4, 6, 8))
    path = tmp_path / "m.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(to_replay(m), f)
    rows, records, counts = CC.parse_match((str(path), 0, {0: 0, 1: 1}, 0))
    assert counts.get("dropped", 0) == 0
    assert len(records) == m["hands"]
    expected = [(r["n"], e["seat"], e["action"]) for r in m["hand_records"] for e in r["history"]
                if not e["action"].startswith("post_")]
    assert len(rows) == len(expected)
    for row, (n, seat, kind) in zip(rows, expected):
        assert row["hand"] == n and row["seat"] == seat and row["bot"] == seat
        assert row["mask"][row["label"]]
        if kind == "fold":
            assert row["label"] == FOLD
        elif kind in ("check", "call"):
            assert row["label"] == PASSIVE
        else:
            assert row["label"] >= FIRST_RAISE
            assert np.isnan(row["frac"]) == (row["label"] == ALLIN)
        assert row["num"].shape == (N_NUM,) and row["hist"].shape == (HIST, HIST_F)
        assert 0.0 <= row["num"][CC.EQ_COL] <= 1.0
    # style statistics read the same records the harness writes
    total = {k: [0.0, 0] for k in CC.STYLE}
    for r in records:
        CC.add_counts(total, CC.style_counts(r, 0))
    assert total["vpip"][1] == m["hands"]


def random_model(path, n_bots=2, seed=0):
    rng = np.random.default_rng(seed)
    w = lambda *s: rng.normal(0, 0.3, s).astype(np.float32)  # noqa: E731
    meta = {"bots": [f"bot{i}" for i in range(n_bots)], "sizes": {"bot0:1:4": [0.7], "?:0:3": [0.5]}}
    np.savez(path, cls_emb=w(169, 16), bot_emb=w(n_bots + 1, 16), hist_w=w(HIST * HIST_F, 64), hist_b=w(64),
             w1=w(N_NUM + 16 + 64 + 16, 32), b1=w(32), w2=w(32 + 16, 32), b2=w(32), w3=w(32, N_CLASSES),
             b3=w(N_CLASSES), num_mean=np.zeros(N_NUM, np.float32), num_std=np.ones(N_NUM, np.float32),
             meta=np.array(json.dumps(meta)))


def test_copies_play_legally(tmp_path):
    random_model(tmp_path / "clone.npz")
    model = CloneModel(tmp_path / "clone.npz", CC.TABLES)
    for opp in (lambda s: make("maniac", s), lambda s: CloneBot(model, None, s)):
        for seed in range(3):
            out = play_match([CloneBot(model, "bot0", seed), opp(seed + 9)], seed=seed, starting_stack=1000,
                             max_hands=150, escalate_every=20, levels=(1, 1.5, 2, 3, 4, 6, 8))
            assert out["errors"] == [0, 0]
    assert CloneBot(model, "missing", 0).key == "?"


def test_heads_up_view_renumbers_the_last_two_seats():
    hj = {"starting_stacks": [{"seat": 1, "starting_stack": 0}, {"seat": 2, "starting_stack": 900},
                              {"seat": 5, "starting_stack": 1100}],
          "streets": [{"street": "preflop", "actions": [{"seat": 5, "action_type": "post_small_blind", "amount": 10},
                                                        {"seat": 2, "action_type": "post_big_blind", "amount": 20},
                                                        {"seat": 5, "action_type": "fold", "amount": 0}]}],
          "hole_cards": {"2": ["As", "Kd"], "5": ["7c", "2h"]}, "stacks_after": {"1": 0, "2": 910, "5": 1090}}
    view, bots = CC._heads_up_view(hj, [2, 5], {1: 7, 2: 8, 5: 9})
    assert [(s["seat"], s["starting_stack"]) for s in view["starting_stacks"]] == [(0, 900), (1, 1100)]
    assert [a["seat"] for a in view["streets"][0]["actions"]] == [1, 0, 1]
    assert view["hole_cards"] == {"0": ["As", "Kd"], "1": ["7c", "2h"]}
    assert view["stacks_after"] == {"0": 910, "1": 1090}
    assert bots == {0: 8, 1: 9}
    assert hj["streets"][0]["actions"][0]["seat"] == 5  # the original is left alone
    same, same_bots = CC._heads_up_view(hj, [0, 1], {0: 3, 1: 4})
    assert same is hj and same_bots == {0: 3, 1: 4}


def test_deploy_split_halves_are_disjoint_by_match():
    d = {"bot": np.array([0, 0, 0, 0, 1, 1, 1]), "match": np.array([0, 1, 2, 3, 1, 2, 4])}
    full, held = CC.deploy_split(d)
    assert held == [] and set(full.tolist()) <= {0, 1}
    a, _ = CC.deploy_split(d, "A")
    b, _ = CC.deploy_split(d, "B")
    kept_a, kept_b = a != 4, b != 4
    assert not (kept_a & kept_b).any() and (kept_a | kept_b).all()
    assert d["match"][kept_a & (d["bot"] == 0)].tolist() == [0, 2]
    assert d["match"][kept_b & (d["bot"] == 1)].tolist() == [2]
