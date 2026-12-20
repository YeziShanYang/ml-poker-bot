# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""6-max copies and the event replica: the replay parser labels every multi-player decision as
played, copies play legally at a full table, and the replica's tables and rounds follow the
recorded event's rules."""

import gzip
import json

import numpy as np

from field.clone6_bot import (HIST6, HIST_F6, N_NUM6, RATES_COL6, REQ_COL6, CloneBot6, act_order, load_model,
                              opponent_weights, preflop_rank, range_equity)
from nlhe import evaluator as E
from nlhe.opponents import Tracker
from field.styles import make
from nlhe import cards as C
from sim import chipzen_event as EV
from training import chipzen_clone6 as C6

TABLES = C6.TABLES
PHASES = ("preflop", "flop", "turn", "river")
BOARD = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


def random_model(path, bots=("a", "b"), n_num=N_NUM6, hist_in=HIST6 * HIST_F6, width=16, emb=4, seed=0):
    """A copy network with random weights in the trained file's layout."""
    rng = np.random.default_rng(seed)
    r = lambda *s: (0.3 * rng.standard_normal(s)).astype(np.float32)  # noqa: E731
    np.savez(path, cls_emb=r(169, 16), bot_emb=r(len(bots) + 1, emb), hist_w=r(hist_in, 64), hist_b=r(64),
             w1=r(n_num + 16 + 64 + emb, width), b1=r(width), w2=r(width + emb, width), b2=r(width), w3=r(width, 10),
             b3=r(10), num_mean=np.zeros(n_num, np.float32), num_std=np.ones(n_num, np.float32),
             meta=np.array(json.dumps({"bots": list(bots), "sizes": {}})))
    return path


def to_replay(records, n):
    """Recorded `chipzen_event.play_table` hands in the shape of a logged-in Chipzen replay
    (an amount is the chips that action added)."""
    hands = []
    for r in records:
        streets = {p: [] for p in PHASES}
        bets, phase, last = {s: 0 for s in range(n)}, "preflop", "preflop"
        sb = r["bb"] // 2
        folded = set()
        for e in r["history"]:
            if e["phase"] != phase:
                phase, bets = e["phase"], {s: 0 for s in range(n)}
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
            if kind == "fold":
                folded.add(s)
            last = phase
            streets[phase].append({"seat": s, "action_type": kind, "amount": added})
        dealt = [s for s in range(n) if r["start"][s] > 0]
        n_board = BOARD[last] if len(dealt) - len(folded) <= 1 else 5
        hands.append({
            "hand_number": r["n"], "blinds": {"small_blind": sb, "big_blind": r["bb"]},
            "starting_stacks": [{"seat": s, "starting_stack": r["start"][s]} for s in range(n)],
            "hole_cards": {str(s): [C.name(c) for c in r["hole"][s]] for s in dealt}, "hole_cards_hidden": False,
            "community_cards": [C.name(c) for c in r["full_board"][:n_board]],
            "streets": [{"street": p, "actions": streets[p]} for p in PHASES if streets[p]],
            "stacks_after": {str(s): r["end"][s] for s in range(n)}})
    return {"metadata": {"players": [{"seat": s, "name": f"p{s}"} for s in range(n)]}, "hands": hands}


def test_parser_labels_every_multi_player_decision(tmp_path):
    bots = [make(nm, 1 + i) for i, nm in enumerate(("lag", "tag", "lag", "tag", "lag", "tag"))]
    t = EV.play_table(bots, [1000] * 6, 0, 2, seed=3, record=True, max_hands=40)
    path = tmp_path / "m.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(to_replay(t["records"], 6), f)
    seat_bots = {s: s for s in range(6)}
    rows, records, counts = C6.parse_match6((str(path), 0, seat_bots, 0, True, set(range(6))))
    assert counts.get("dropped", 0) == 0
    expected = [(r["n"], e["seat"], e["action"]) for r in t["records"] for e in r["history"]
                if not e["action"].startswith("post_")]
    assert len(rows) == len(expected)
    for row, (n, seat, kind) in zip(rows, expected):
        assert row["hand"] == n and row["seat"] == seat and row["bot"] == seat
        assert row["mask"][row["label"]]
        assert (row["label"] == 0) == (kind == "fold")
        assert row["num"].shape == (N_NUM6,) and row["hist"].shape == (HIST6, HIST_F6)
        assert 0.0 <= row["num"][C6.EQ_COL6] <= 1.0 and 0.0 <= row["num"][C6.EQM_COL6] <= 1.0
        assert row["multi"] == (row["live"] >= 3)
    assert len(records) == sum(1 for r in t["records"] if sum(1 for x in r["start"] if x > 0) >= 3)
    # tracked rates start at the prior and move once hands complete; the range equity is a share
    prior = Tracker().rates(-1)
    assert all(np.allclose(r["num"][RATES_COL6:RATES_COL6 + 6], prior) for r in rows if r["hand"] == 1)
    assert any(not np.allclose(r["num"][RATES_COL6:RATES_COL6 + 6], prior) for r in rows if r["hand"] > 10)
    assert all(0.0 <= r["num"][REQ_COL6] <= 1.0 for r in rows)
    # style statistics read the parser's records and the replica's alike
    for recs in (records, t["records"]):
        total = {k: [0.0, 0] for k in C6.STYLE6}
        for r in recs:
            for s in range(6):
                C6.CC.add_counts(total, C6.style6(r, s))
        assert total["vpip"][1] > 0 and 0 <= total["vpip"][0] <= total["vpip"][1]


def test_style_counts_one_hand():
    # seat 3 opens, seat 4 folds, the blinds fold: an open for seat 3, a fold to a raise for seat 4
    hist = [{"seat": 1, "action": "post_small_blind", "amount": 5, "phase": "preflop"},
            {"seat": 2, "action": "post_big_blind", "amount": 10, "phase": "preflop"},
            {"seat": 3, "action": "raise", "amount": 25, "phase": "preflop"},
            {"seat": 4, "action": "fold", "amount": 0, "phase": "preflop"},
            {"seat": 0, "action": "fold", "amount": 0, "phase": "preflop"},
            {"seat": 1, "action": "fold", "amount": 0, "phase": "preflop"},
            {"seat": 2, "action": "fold", "amount": 0, "phase": "preflop"}]
    rec = {"start": [100] * 5, "end": [100, 95, 90, 115, 100], "history": hist}
    c3, c4 = C6.style6(rec, 3), C6.style6(rec, 4)
    assert c3["open"] == [1, 1] and c3["pfr"] == [1, 1] and c3["vpip"] == [1, 1]
    assert c4["open"] == [0, 0] and c4["fold_to_raise"] == [1, 1] and c4["vpip"] == [0, 1]


def test_copies_play_legally_at_a_full_table(tmp_path):
    model = load_model(random_model(tmp_path / "c.npz"), TABLES)
    bots = [CloneBot6(model, k, 10 + i) for i, k in enumerate(("a", "b", "?", "a", "b", "zz"))]
    t = EV.play_table(bots, [10000] * 6, 0, 1, seed=5, max_hands=300)
    assert sum(t["errors"]) == 0
    assert sum(t["end"]) == 60000
    assert sorted(t["place"].values()) == list(range(1, 7))


def test_acting_order():
    from chipzen import GameState
    from nlhe.engine import Hand
    from nlhe.obs import observe
    hand = Hand([1000] * 6, 0, 5, 10, 0, list(range(52)), 1)
    o = observe(GameState.from_turn_request(hand.request(hand.actor), your_seat=hand.actor, dealer_seat=0), 0)
    assert hand.actor == 3 and act_order(o, 3) == 0 and act_order(o, 2) == 5 and act_order(o, 0) == 3


def test_play_table_stops_at_the_advance_count_and_continues_the_level():
    bots = [make("lag", i) for i in range(6)]
    t = EV.play_table(bots, [1000] * 6, 2, 3, seed=11)
    assert sum(1 for x in t["end"] if x > 0) <= 3 and sum(t["end"]) == 6000
    assert t["level"] == 2 + (t["hands"] - 1) // 20


def test_event_plan():
    assert [EV.advance_count(k) for k in (1, 2, 3, 4)] == [1, 3, 2, 3]
    assert EV.table_sizes(12, 2) == [6, 6] and EV.table_sizes(10, 2) == [5, 5] and EV.table_sizes(7, 2) == [4, 3]
    rng = np.random.default_rng(0)
    ent = EV.draw_entrants(rng, 6, {"x": 5, "y": 1, "z": 1, "w": 1, "v": 1, "u": 1}, "f", True)
    assert ent[:2] == [EV.HERO, "f"] and len(set(ent)) == 6
    assert EV.draw_structure(rng, {"1:4": 100, "2:6,6": 1}) == [6, 6]


def test_event_runs_rounds_to_one_winner(tmp_path):
    path = random_model(tmp_path / "c.npz", bots=("a", "b", "c"))
    job = {"seed": 3, "spec": None, "model": str(path), "attendance": {k: 1 for k in "abcdefghijklmnopqrstuvwx"},
           "structures": {"4:6,6,6,6": 1}, "fixed": "a", "names": {}, "format": "event"}
    out = EV.run_event(job)
    res = out["entrants"]
    assert len(res) == 24 and "a" in res
    # a table stops at three, or below when two players go out in one hand
    n_final = sum(r["final"] for r in res.values())
    assert sum(r["won"] for r in res.values()) == 1 and 2 <= n_final <= 6
    assert sum(r["advanced"] for r in res.values()) <= 12
    finals = sorted(r["place"] for r in res.values() if r["final"])
    assert finals == list(range(1, n_final + 1))
    assert all(r["place"] > n_final for r in res.values() if not r["final"])
    summary = EV.summarize([out], "a")
    assert summary["events"] == 1


def test_protocol_history_feeds_the_tracker_like_the_engine():
    bots = [make(nm, 1 + i) for i, nm in enumerate(("lag", "tag", "lag", "tag"))]
    t = EV.play_table(bots, [1000] * 4, 0, 1, seed=8, record=True, max_hands=30)
    replay = to_replay(t["records"], 4)
    a, b = Tracker(), Tracker()
    for r, hj in zip(t["records"], replay["hands"]):
        a.update(r["history"])
        b.update(C6.protocol_history(hj))
    for s in range(4):
        assert np.allclose(a.seat_row(s), b.seat_row(s))


def test_ranges_and_range_equity():
    pre = np.load(TABLES)["preflop_equity"]
    rank = preflop_rank(pre[:, 0])
    aa = C.COMBO_INDEX[C.parse("As"), C.parse("Ah")]
    assert rank[aa] < 0.01 and rank.max() < 1.0
    rng = np.random.default_rng(0)
    hole = [C.parse("Ah"), C.parse("Kh")]
    flat = range_equity(hole, [], [np.ones(1326)], 3000, rng)
    assert abs(flat - E.equity_vs_random(hole, [], 1, 3000, rng)) < 0.03
    top = 1.0 / (1.0 + np.exp(-(0.05 - rank) / 0.03))
    assert range_equity(hole, [], [top], 3000, rng) < flat - 0.08
    # an opener's range is narrower than a caller's at the same tracked rates
    from chipzen import GameState
    from nlhe.engine import Hand
    from nlhe.obs import observe
    hand = Hand([1000] * 6, 0, 5, 10, 0, list(range(52)), 1)
    hand.act(3, "raise", 30)
    hand.act(4, "call", 0)
    o = observe(GameState.from_turn_request(hand.request(hand.actor), your_seat=hand.actor, dealer_seat=0), 0)
    rates = Tracker().rates(-1)
    w_open, w_call = opponent_weights(o, 3, rates, rank), opponent_weights(o, 4, rates, rank)
    assert w_open.sum() < w_call.sum()
    assert w_open[aa] > 0.9 and w_call[aa] > 0.9


def test_copies_track_opponents_over_a_match(tmp_path):
    model = load_model(random_model(tmp_path / "c.npz"), TABLES)
    bots = [CloneBot6(model, k, 10 + i) for i, k in enumerate(("a", "b", "?"))]
    EV.play_table(bots, [1000] * 3, 0, 1, seed=2, max_hands=40)
    assert all(b.tracker.counts for b in bots)
    assert bots[0].tracker.counts.keys() == bots[1].tracker.counts.keys()
