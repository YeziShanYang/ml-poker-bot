"""End-of-match log lines."""

import sys
from pathlib import Path

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field.styles import make  # noqa: E402
from nlhe.match_log import result_line, stack_line  # noqa: E402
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
