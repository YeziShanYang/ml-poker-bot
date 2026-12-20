# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""End-of-match log lines."""

import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field.styles import make  # noqa: E402
from nlhe.match_log import big_pot_lines, big_pot_record, position_names, result_line, stack_line  # noqa: E402
from sim.harness import play_match  # noqa: E402


def test_result_line_transport_shape():
    msg = {"reason": "complete", "mode": "elimination", "total_hands_played": 48,
           "results": [{"seat": 0, "name": "A", "net_chips": -1000, "hands_won": 21, "final_stack": 0},
                       {"seat": 1, "name": "B", "net_chips": 1000, "hands_won": 27, "final_stack": 2000,
                        "bot_errors": [], "decision_latency_samples_ms": [3.2, 41.0, 2.9]}],
           "finishing_order": [{"place": 1, "seat": 1}, {"place": 2, "seat": 0}]}
    line = result_line(msg, 1)
    assert line == ("match result: complete, mode elimination, place 1 of 2, net chips 1000, "
                    "final stack 2000, hands won 27, server-measured latency max 41 ms, 48 hands")


def test_result_line_conformance_shape_and_missing_fields():
    msg = {"reason": "complete", "results": [{"seat": 0, "rank": 2, "score": 980},
                                             {"seat": 1, "rank": 1, "score": 1020}]}
    assert result_line(msg, 0) == "match result: complete, place 2 of 2, score 980"
    assert result_line({}, None) == "match result: no reason given"


def test_stack_line_samples_history():
    history = [(h, 1000 + h, 10) for h in range(1, 101)]
    line = stack_line(history)
    assert line.startswith("our stack after hand (big blind): 1: 1001 (10), ")
    assert line.endswith("100: 1100 (10)")
    assert line.count("(10)") == 20
    assert stack_line([]) is None


def test_bot_writes_match_log(capsys):
    from bot import TransformerBot
    bot = TransformerBot(seed=0, solver=False)
    out = play_match([bot, make("station", 1)], seed=3, max_hands=12)
    assert out["errors"] == [0, 0]
    err = capsys.readouterr().err
    assert "match summary: " in err and "skipped (opponent unbalanced)" in err
    assert "match result: " in err
    assert "opponent seat 1 'seat1': " in err and "VPIP " in err
    assert f"our stack after hand (big blind): 1: " in err
    assert "match log error" not in err


def _allin_result(our_cards_win):
    """Six seats, hand of 50/100: UTG (seat 4) opens, we (seat 2, BB) jam, UTG calls; seat 1 folds the SB."""
    history = [
        {"seat": 1, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
        {"seat": 2, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
        {"seat": 3, "action": "fold", "amount": 0, "phase": "preflop"},
        {"seat": 4, "action": "raise", "amount": 250, "phase": "preflop"},
        {"seat": 5, "action": "fold", "amount": 0, "phase": "preflop"},
        {"seat": 0, "action": "fold", "amount": 0, "phase": "preflop"},
        {"seat": 1, "action": "fold", "amount": 0, "phase": "preflop"},
        {"seat": 2, "action": "raise", "amount": 5000, "phase": "preflop"},
        {"seat": 4, "action": "call", "amount": 4750, "phase": "preflop"},
    ]
    stacks = [10000, 9950, 0, 10000, 15050, 10000] if not our_cards_win else [10000, 9950, 10050, 10000, 4950, 10000]
    return {"action_history": history, "stacks": stacks,
            "showdown": [{"seat": 2, "hole_cards": ["Kh", "Kd"]}, {"seat": 4, "hole_cards": ["Ah", "As"]}]}


def test_position_names():
    assert position_names([0, 1, 2, 3, 4, 5], 0) == {0: "BTN", 1: "SB", 2: "BB", 3: "UTG", 4: "HJ", 5: "CO"}
    assert position_names([1, 3, 5], 5) == {5: "BTN", 1: "SB", 3: "BB"}
    assert position_names([2, 4], 4) == {4: "BTN", 2: "BB"}


def test_big_pot_record_allin_with_equity():
    start = [10000, 10000, 5000, 10000, 10000, 10000]
    rec = big_pot_record(_allin_result(False), 2, 7, 100, 0, start, ["Kh", "Kd"], ["2c", "7d", "9s", "Jc", "3h"])
    assert rec["net_bb"] == -50 and rec["position"] == "BB" and rec["players"] == 6
    assert rec["actions"] == "P: UTG f, HJ r2.5, CO f, BTN f, SB f, us r50 ai, HJ c"
    assert rec["shown"] == "HJ AhAs"
    assert 0.15 < rec["equity"] < 0.22 and rec["street"] == "preflop"  # KK vs AA preflop: about 18%
    line = big_pot_lines([rec])[1]
    assert line.startswith("hand 7 (bb 100, 6 players): us BB KhKd, board 2c7d9sJc3h, -50.0 bb; P: ")
    assert line.endswith(f"; shown HJ AhAs; our equity {rec['equity']:.2f} when the chips went in (preflop)")


def test_big_pot_record_skips_small_hands_and_keeps_won_allins():
    start = [10000, 10000, 5000, 10000, 10000, 10000]
    won = big_pot_record(_allin_result(True), 2, 7, 100, 0, start, ["Kh", "Kd"], [])
    assert won is not None and won["net_bb"] == 50.5  # all in and called, so recorded even though it won
    uncalled = dict(_allin_result(True), showdown=[], stacks=[10000, 9950, 5400, 10000, 9750, 10000])
    uncalled["action_history"] = uncalled["action_history"][:-1] + [
        {"seat": 4, "action": "fold", "amount": 0, "phase": "preflop"}]
    assert big_pot_record(uncalled, 2, 7, 100, 0, start, ["Kh", "Kd"], []) is None
    small = {"action_history": [{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
                                {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
                                {"seat": 0, "action": "fold", "amount": 0, "phase": "preflop"}],
             "stacks": [9950, 10050], "showdown": []}
    assert big_pot_record(small, 0, 1, 100, 0, [10000, 10000], ["2c", "7d"], []) is None
    assert big_pot_record({}, 0, 1, 100, 0, [], [], []) is None


def test_big_pot_lines_keep_the_largest_losses_in_hand_order():
    recs = [{"hand": h, "bb": 10, "position": "BTN", "players": 2, "hole": "AhKh", "board": "", "net_bb": -h,
             "actions": "P: us r2.5", "shown": "", "equity": None, "street": None} for h in range(1, 21)]
    lines = big_pot_lines(recs, limit=3)
    assert lines[0] == "big pots (lost 20+ bb, or all in and called): 20 hands, the 3 largest losses"
    assert [ln.split(" (")[0] for ln in lines[1:]] == ["hand 18", "hand 19", "hand 20"]
    assert big_pot_lines([]) == []


def test_bot_logs_big_pots(capsys):
    from bot import TransformerBot
    bot = TransformerBot(seed=0, solver=False)
    out = play_match([bot, make("maniac", 1)], seed=5, max_hands=60)
    assert out["errors"] == [0, 0]
    assert bot.big_pots, "a match against the maniac has big pots"
    err = capsys.readouterr().err
    assert "big pots (lost 20+ bb, or all in and called): " in err
    assert "match log error" not in err
    # every record's result agrees with the stack history
    after = {h: s for h, s, _ in bot.stack_history}
    for r in bot.big_pots:
        before = after.get(r["hand"] - 1, 1000)
        assert abs((after[r["hand"]] - before) / r["bb"] - r["net_bb"]) < 1e-9
