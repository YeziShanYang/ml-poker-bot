# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Messages that are damaged, or from a rule set the bot has not met, and slow hosts.

A call that raises or answers late gets the platform's default (idle, a bid of
0, the first body), so every request here must get the bot's own legal answer.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import io
import shutil
import sys
import time
from pathlib import Path

import pytest
from b3 import fight, gearup
from b3 import policy as fight_policy
from bot import B3Bot
from chipzen.bigbadbots import parse_bigbadbots_turn_request
from sim import match, players
from sim.rules import RULE_SET


class Recorder(players.Player):
    """Plays as usual and keeps every message."""

    def match_start(self, message):
        self.start, self.requests = copy.deepcopy(message), []
        super().match_start(message)

    def ask(self, request):
        self.requests.append(copy.deepcopy(request))
        return super().ask(request)


@pytest.fixture(scope="module")
def recorded():
    me = Recorder("b3")
    match.play_match(RULE_SET, ("b3", "rusher"), 1, players=[me, players.Player("rusher")])
    fight = [r for r in me.requests if r["state"]["phase"] == "fight"]
    return me.start, [r for r in me.requests if r["state"]["phase"] != "fight"] + fight[:120]


def run(recorded, state=None, config=None, prepare=None):
    """Answer the recorded match with ``state``/``config`` changed. Returns the bot, answers and log."""
    start, requests = copy.deepcopy(recorded)
    if config:
        config(start["game_config"])
    bot, answers, log = B3Bot(), [], io.StringIO()
    with contextlib.redirect_stdout(log):
        bot.on_match_start(start)
        if prepare:
            prepare(bot)
        for request in requests:
            if state:
                state(request["state"])
            answer = bot.decide(parse_bigbadbots_turn_request(request))
            assert answer.action in request["valid_actions"]
            if answer.action == "bid":
                assert 0 <= answer.params["amount"] <= request["state"]["me"]["credits"]
            answers.append((request["state"], answer))
        bot.on_match_end({})
    return bot, answers, log.getvalue()


def fighter(side, **changes):
    def change(s):
        if s["phase"] == "fight":
            s[side].update(changes)

    return change


def without_attribute(side, name):
    def change(s):
        if s["phase"] == "fight":
            s[side]["attrs"].pop(name)

    return change


def moved(answers):
    return sum(a.action != "idle" for s, a in answers if s["phase"] == "fight" and s["me"]["phase"] is None)


@pytest.mark.parametrize(
    "state",
    [
        fighter("me", special="laser"),
        fighter("opp", special="laser"),
        fighter("opp", body="newbody"),
        fighter("opp", action="laser"),
        fighter("opp", last_attack="laser"),
        fighter("opp", phase="grabbed"),
        fighter("opp", max_hp=0),
        fighter("me", buffs={"newbuff": 3}),
        without_attribute("me", "speed"),
        without_attribute("opp", "guard"),
    ],
)
def test_the_policy_plays_on_through_what_it_does_not_know(recorded, state):
    bot, answers, log = run(recorded, state)
    assert bot.brain.policy is not None and "B3ERR policy" not in log
    assert moved(answers) > 10


def drop(*names):
    return lambda config: [config["rule_set"].pop(n) for n in names]


@pytest.mark.parametrize(
    "config",
    [
        lambda c: c.update(rule_set={}),
        lambda c: c.update(rule_set=None),
        lambda c: c.update(response_clock={"deadline_ms": None}),
        lambda c: c.update(response_clock=None, variant=None),
        drop("moves"),
        drop("bodies"),
        drop("parts"),
        drop("specials"),
        drop("fighter", "combat", "rounds", "arena"),
    ],
)
def test_a_match_start_with_parts_missing(recorded, config):
    bot, answers, _ = run(recorded, config=config)
    assert bot.brain.policy is not None and bot.match_id and moved(answers) > 10


def test_each_layer_of_the_fight_can_fail_alone(recorded):
    def fail(*_, **__):
        raise RuntimeError("broken")

    def tracker(bot):
        bot.brain.track.observe = bot.brain._sync_world = fail

    bot, answers, log = run(recorded, prepare=tracker)
    assert bot.brain.policy is not None and moved(answers) > 10
    assert log.count("B3ERR") <= 14  # the log is capped, so errors must not fill it

    def policy(bot):
        bot.brain.policy.view = fail

    bot, answers, _ = run(recorded, prepare=policy)
    assert bot.brain.policy is None and moved(answers) > 10

    def everything(bot):
        tracker(bot)
        policy(bot)
        bot.brain._decide = fail

    _, answers, _ = run(recorded, prepare=everything)
    assert moved(answers) > 10


def test_one_bad_tick_does_not_end_the_policy(recorded):
    calls = []

    def prepare(bot):
        view = bot.brain.policy.view

        def flaky(*args):
            calls.append(1)
            if len(calls) == 20:
                raise ValueError("one bad tick")
            return view(*args)

        bot.brain.policy.view = flaky

    bot, _, _ = run(recorded, prepare=prepare)
    assert bot.brain.policy is not None and bot.brain.errors["policy"] == 1


def test_gear_up_without_time_or_a_plan_is_still_sensible(recorded, monkeypatch):
    monkeypatch.setattr(B3Bot, "_plan_seconds", lambda self, state: 0.0)
    _, answers, log = run(recorded)
    assert "PlanLate" in log
    bids = [(s, a.params["amount"]) for s, a in answers if a.action == "bid"]
    assert any(amount > 0 for _, amount in bids)

    def fail(*_, **__):
        raise RuntimeError("broken")

    for name in ("choose_body", "timed_bid", "best_fitting"):
        monkeypatch.setattr(gearup, name, fail)
    _, answers, _ = run(recorded)
    body = next(a.params["body"] for _, a in answers if a.action == "choose_body")
    offer = next(s["offer"] for s, _ in answers if s["phase"] == "body_shop")
    assert body == max((b for b in offer if b["cost"] <= 1000), key=lambda b: b["stats"]["speed"])["id"]


def test_the_planner_keeps_to_its_time():
    with pytest.raises(gearup.PlanLate):
        gearup.AuctionPlan([("legs", 1.0, 0.5, 0.5, 1)], 4, 600, gearup.BidModel(), ["legs"], until=0.0).value(0, 600, (1,))


def test_a_fresh_process_can_join_a_match(recorded):
    start, requests = recorded
    bot = B3Bot()
    bot.on_reconnected({"type": "reconnected", "match_id": start["match_id"], "game_config": start["game_config"]})
    assert bot.tables.complete and bot.match_id == start["match_id"]
    fight = [r for r in requests if r["state"]["phase"] == "fight"][40:80]
    assert all(bot.decide(parse_bigbadbots_turn_request(r)).action for r in fight)
    brain = bot.brain
    bot.on_reconnected({"type": "reconnected", "match_id": start["match_id"], "game_config": start["game_config"]})
    assert bot.brain is brain  # what it learned stays


def test_moved_walls_change_only_the_room_behind(recorded):
    """Some rule sets close the walls in. The policy then sees less room, and nothing else changes."""
    request = next(r for r in recorded[1] if r["state"]["phase"] == "fight")

    def inputs(walls):
        p = fight_policy.load()
        p.view(parse_bigbadbots_turn_request(dict(request, state=dict(request["state"], walls=walls))), ({}, {}))
        out = (ctypes.c_float * p.lib.b3_inputs())()
        p.lib.b3_features(p.handle, out)
        return list(out)

    wide, narrow = inputs([0.0, 12.0]), inputs([1.5, 10.5])
    changed = [i for i in range(len(wide)) if abs(wide[i] - narrow[i]) > 1e-6]
    assert changed and len(changed) <= 6
    assert any(abs(wide[i] - narrow[i] - 1.5 / 6) < 1e-5 for i in changed)


def test_the_arena_keeps_two_versions_apart(tmp_path):
    """Two folders with a ``b3`` package each: neither may play with the other's code."""
    folder = tmp_path / "other"
    shutil.copytree(Path(players.ROOT) / "bot", folder, ignore=shutil.ignore_patterns("__pycache__"))
    gear = folder / "b3" / "gearup.py"
    gear.write_text(gear.read_text() + "\nMARK = 'other'\n")
    ours, other = players.load_class("b3"), players.load_class(f"{folder / 'bot.py'}:B3Bot")

    def module(cls):
        return sys.modules[cls.__module__].gearup if cls.__module__ in sys.modules else None

    assert getattr(module(other), "MARK", None) == "other" and not hasattr(module(ours), "MARK")
    assert sys.modules["b3.gearup"] is gearup


def test_the_look_ahead_plays_and_can_fail_alone(recorded, monkeypatch):
    """It is on in a normal match; a failure or a stalling host leaves the network's own mix."""
    bot, _, log = run(recorded)
    assert bot.brain.looks[0] > 20 and bot.brain.looks[1] >= 6 * bot.brain.looks[0] and "B3ERR" not in log

    def broken(bot):
        def look(*_):
            raise RuntimeError("broken")

        bot.brain.policy.look = look

    bot, answers, log = run(recorded, prepare=broken)
    assert bot.brain.policy is not None and bot.brain.look_ms == 0 and log.count("B3ERR") == 1 and moved(answers) > 10

    def stalling(bot):
        look = bot.brain.policy.look

        def slow(*args):
            time.sleep(0.11)
            return look(*args)

        bot.brain.policy.look = slow

    bot, answers, _ = run(recorded, prepare=stalling)
    assert bot.brain.look_ms < fight.LOOK_MS_LEAST and moved(answers) > 10


def test_no_look_ahead_where_the_simulator_is_wrong(recorded):
    """Moved walls and unknown specials are not in the simulator."""
    for state in (lambda s: s.update(walls=[1.0, 11.0]), fighter("opp", special="laser")):
        bot, answers, _ = run(recorded, state)
        assert bot.brain.looks == [0, 0] and bot.brain.policy is not None and moved(answers) > 10


def test_damaged_opponent_models_are_left_out(tmp_path):
    folder = Path(fight_policy.FOLDER)
    for name in ("libb3policy.so", "fight.bin", "foes.bin"):
        shutil.copy(folder / name, tmp_path / name)
    assert fight_policy.load(tmp_path).foes > 5
    (tmp_path / "foes.bin").write_bytes((folder / "foes.bin").read_bytes()[:5000])
    assert fight_policy.load(tmp_path).foes == 0
    (tmp_path / "foes.bin").unlink()
    assert fight_policy.load(tmp_path).foes == 0
