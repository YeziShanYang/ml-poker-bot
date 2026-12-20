# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The bot end to end on the SDK's conformance fixtures, with a full rule set."""

from __future__ import annotations

import json
from importlib import resources

from bot import B3Bot
from chipzen.bigbadbots import parse_bigbadbots_turn_request
from conftest import RULE_SET, match_start


def _fixture_pairs(call):
    path = resources.files("chipzen") / "fixtures" / "bigbadbots" / f"{call}.json"
    return json.loads(path.read_text())["pairs"]


def _answer(bot, request):
    state = parse_bigbadbots_turn_request(request)
    return bot.decide(state)


def test_every_fixture_request_gets_a_legal_answer_with_a_full_rule_set(capsys):
    bot = B3Bot()
    bot.on_match_start(match_start())
    assert capsys.readouterr().out.startswith("B3CFG ")
    for call in ("choose_body", "bid", "fit", "act"):
        for pair in _fixture_pairs(call):
            request = pair["request"]
            action = _answer(bot, request)
            assert action.action in request["valid_actions"]
            state = request["state"]
            if call == "choose_body":
                assert action.params["body"] in state["me"]["offer"]
            elif call == "bid":
                amount = action.params["amount"]
                assert isinstance(amount, int) and 0 <= amount <= state["me"]["credits"]
                assert amount <= state["opp"]["credits"] + 1
            elif call == "fit":
                owned = {p["id"]: p for p in state["owned"]}
                used = list(action.params["fit"].values())
                assert len(used) == len(set(used))
                for slot, part_id in action.params["fit"].items():
                    assert owned[part_id]["slot"] == state["slots"][int(slot)]


def test_last_useful_lot_goes_all_in():
    bot = B3Bot()
    bot.on_match_start(match_start())
    request = next(p["request"] for p in _fixture_pairs("bid") if p["request"]["state"]["lot_index"] == 5)
    state = request["state"]
    action = _answer(bot, request)
    cap = min(state["me"]["credits"], state["opp"]["credits"] + 1)
    lot_slot = state["lot"]["slot"]
    bodies = RULE_SET["bodies"]
    mine = bodies.get(state["me"]["body"], {}).get("slots")
    theirs = bodies.get(state["opp"]["body"], {}).get("slots")
    # A body missing from the table counts as able to use the lot.
    if mine is None or lot_slot in mine or (theirs is not None and lot_slot in theirs):
        assert action.params["amount"] == cap
    else:
        assert action.params["amount"] == 0


def test_match_end_prints_summary(capsys):
    bot = B3Bot()
    bot.on_match_start(match_start())
    for pair in _fixture_pairs("act")[:10]:
        _answer(bot, pair["request"])
    capsys.readouterr()
    bot.on_match_end({})
    out = capsys.readouterr().out
    assert out.startswith("B3END ")
    summary = json.loads(out[len("B3END ") :])
    assert "fight" in summary and "cases" in summary
