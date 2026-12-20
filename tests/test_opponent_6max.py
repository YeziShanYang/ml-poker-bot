# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The opponent model on tables of three to six players: the recorded-match parser's 6-max
format (training/chipzen_real.py) and the 6-max simulated mix (training/train_opponent.py)."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("torch")

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand, next_dealer  # noqa: E402


def _replay(hands, n, full=False):
    """Engine hands of an n-seat table as Chipzen replay JSON (amounts are chips added)."""
    out = []
    for h in hands:
        streets, bets, phase = [], {}, None
        for e in h.history:
            if e["phase"] != phase:
                phase = e["phase"]
                streets.append({"street": phase, "actions": []})
                bets = {}
            amount = int(e["amount"])
            added = amount - bets.get(e["seat"], 0) if e["action"] == "raise" else amount
            if e["action"] in ("post_small_blind", "post_big_blind", "call", "raise"):
                bets[e["seat"]] = bets.get(e["seat"], 0) + added
            streets[-1]["actions"].append({"seat": e["seat"], "action_type": e["action"], "amount": added})
        sd = h.result["showdown"]
        hole = ({str(s): [C.name(c) for c in h.hole[s]] for s in h.live} if full
                else {str(e["seat"]): list(e["hole_cards"]) for e in sd} if sd else {})
        out.append({"hand_number": h.hand_number, "community_cards": [C.name(c) for c in h.board],
                    "hole_cards": hole, "hole_cards_hidden": not full,
                    "showdown": [dict(e) for e in sd] if sd else None, "streets": streets,
                    "blinds": {"small_blind": h.sb, "big_blind": h.bb},
                    "starting_stacks": [{"seat": s, "starting_stack": h.start_stacks[s]} for s in range(n)],
                    "stacks_after": {str(s): h.stacks[s] for s in range(n)}})
    return {"metadata": {"players": [{"seat": s, "name": f"p{s}"} for s in range(n)]}, "hands": out}


def _play(scripts, stacks, seed):
    rng = np.random.default_rng(seed)
    hands, dealer = [], 0
    for i, script in enumerate(scripts):
        h = Hand(stacks, dealer, 5, 10, 0, list(rng.permutation(52)), i + 1)
        for action, amount in script:
            h.act(h.actor, action, amount)
        assert h.done
        hands.append(h)
        stacks = list(h.stacks)
        dealer = next_dealer(stacks, dealer)
    return hands


def test_six_max_parser_rows_and_records(tmp_path):
    from training.chipzen_real import parse_match
    # four seats: a raise, two calls and a fold, then checks to showdown; then a hand folded preflop
    scripts = [[("raise", 30), ("call", 0), ("call", 0), ("fold", 0)] + [("check", 0)] * 9,
               [("raise", 40), ("fold", 0), ("fold", 0), ("fold", 0)]]
    hands = _play(scripts, [1000] * 4, 3)
    path = tmp_path / "m.json.gz"
    path.write_bytes(gzip.compress(json.dumps(_replay(hands, 4)).encode()))
    targets = {1: (5, "b"), 2: (6, "c")}
    rows, recs, counts = parse_match((str(path), 0, targets, 0, "6max"))
    assert counts["hands"] == 2 and counts["dropped"] == 0
    # one hand record per target and other dealt seat
    assert len(recs) == 2 * 2 * 3
    assert {(r["observer"], r["target_seat"]) for r in recs} == {(o, t) for t in (1, 2) for o in range(4) if o != t}
    # rows only about target seats still in the hand, never from the target's own seat
    assert rows and all(r["target_seat"] in (1, 2) and r["observer"] != r["target_seat"] for r in rows)
    h1 = hands[0]
    folded_first = h1.history[[e["action"] for e in h1.history].index("fold")]["seat"]
    for r in rows:
        if r["hand_number"] == 1 and r["target_seat"] == folded_first:
            assert r["street"] == 0  # no rows about a seat after it folded
    # a reply is recorded only when the target is the next to act on the street
    for r in rows:
        if r["response"] >= 0:
            assert r["our_action"] >= 0
    shown = {r["target_seat"] for r in rows if r["hand_number"] == 1 and r["shown_public"]}
    assert shown <= {1, 2}


def test_six_max_parser_skips_two_player_hands_and_reads_full_records(tmp_path):
    from training.chipzen_real import parse_match
    # three seats; the first hand busts nobody; then a heads-up hand after a seat leaves
    scripts = [[("raise", 30), ("call", 0), ("call", 0)] + [("check", 0)] * 9]
    hands = _play(scripts, [1000, 1000, 1000], 4)
    hu = Hand([0, hands[0].stacks[1], hands[0].stacks[2]], 1, 5, 10, 0,
              list(np.random.default_rng(5).permutation(52)), 2)
    hu.act(hu.actor, "raise", 30)
    hu.act(hu.actor, "fold", 0)
    hands.append(hu)
    path = tmp_path / "m.json.gz"
    path.write_bytes(gzip.compress(json.dumps(_replay(hands, 3, full=True)).encode()))
    rows, recs, counts = parse_match((str(path), 0, {0: (1, "a"), 2: (2, "c")}, 0, "6max"))
    assert counts["hands"] == 1 and counts["heads_up_skipped"] == 1 and counts["dropped"] == 0
    assert rows and all(r["direct"] and r["combo_s"] >= 0 for r in rows)
    # the heads-up format would take the two-player hand
    rows_hu, _, counts_hu = parse_match((str(path), 0, {0: (1, "a"), 2: (2, "c")}, 0))
    assert counts_hu["heads_up_skipped"] == 0 and counts_hu["hands"] == 2


def test_six_max_mix_generates_rows_for_every_opponent():
    from training.train_opponent import POOL, SIXMAX_HELD_OUT_MIX, SIXMAX_MIX, FORMAT_DEFAULTS, generate
    policy, range_model, baseline = FORMAT_DEFAULTS["6max"]
    if not (policy.exists() and range_model.exists()):
        pytest.skip("v6 6-max weights not present")
    rows, hands = generate(policy, range_model, POOL[:1], 400, 1, 3, SIXMAX_MIX)
    assert len(rows["session"]) > 0 and len(hands["session"]) > 0
    groups = rows["session"].astype(np.int64) * 64 + rows["observer"] * 8 + rows["target_seat"]
    per_obs = {}
    for g, s, o in zip(groups, rows["session"], rows["observer"]):
        per_obs.setdefault((int(s), int(o)), set()).add(int(g))
    assert max(len(v) for v in per_obs.values()) >= 2  # several opponents per observer: one state each
    assert "cf_reply" not in rows  # no counterfactual replies at 6-max
    hrows, _ = generate(policy, range_model, [], 300, 1, 4, SIXMAX_HELD_OUT_MIX)
    assert set(np.unique(hrows["opp_name"])) <= {"L", "rival", "znit", "zreg", "zstation"}
