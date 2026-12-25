# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Shared helpers: a synthetic full rule set and fight-state builders.

The real rule set's moves, bodies and parts reach a bot only in
``match_start``, so the tests use a made-up table with the documented shape
(``docs/RULESETS.md`` section 4). Its numbers are test values, not the game's.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BOT_DIR = Path(__file__).resolve().parents[1] / "bot"
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from chipzen.bigbadbots import parse_bigbadbots_turn_request  # noqa: E402

RULE_SET = {
    "attributes": ["health", "power", "speed", "reach", "guard", "stamina"],
    "slot_types": ["legs", "arms", "core", "head"],
    "gearup": {"budget": 1000, "body_offer_size": 4, "auction_lots": 6},
    "arena": {"width": 12.0, "start_x": [4.0, 8.0], "start_jitter": 1.0, "min_separation": 1.15},
    "rounds": {
        "ticks_per_second": 10,
        "round_ticks": 600,
        "rounds_to_win": 2,
        "max_rounds": 5,
        "timeout_tiebreak": "damage",
    },
    "forfeit": {"grace_seconds": 5, "rounds_for_match": 2},
    "deadline": {
        "deadline_ms": 250,
        "time_bank_ms": 3000,
        "default_action_policy": "repeat_block_or_move",
        "late_answer": "drop",
        "miss_counts_toward_forfeit": True,
    },
    "moves": {
        "punch_high": {"startup": 3, "active": 2, "recovery": 3, "stamina": 5, "damage": 6, "reach": 1.0},
        "kick_low": {"startup": 4, "active": 2, "recovery": 4, "stamina": 8, "damage": 8, "reach": 1.1},
        "kick_high": {"startup": 6, "active": 3, "recovery": 5, "stamina": 14, "damage": 12, "reach": 1.25},
        "uppercut": {"startup": 8, "active": 3, "recovery": 6, "stamina": 14, "damage": 16, "reach": 0.8},
        "throw": {"startup": 4, "active": 1, "recovery": 6, "stamina": 10, "damage": 12, "range": 1.5},
    },
    "specials": {
        "counter": {"kind": "utility", "startup": 1, "active": 8, "recovery": 4, "stamina": 20, "damage": 0},
        "dash_strike": {"kind": "strike", "startup": 3, "active": 2, "recovery": 6, "stamina": 30, "damage": 18, "reach": 1.6},
    },
    "bodies": {
        "warden": {"cost": 560, "stats": {"health": 40, "power": 35, "speed": 35, "reach": 35, "guard": 45, "stamina": 45}, "slots": ["arms", "core", "head"], "special": "counter"},
        "scrapper": {"cost": 330, "stats": {"health": 35, "power": 35, "speed": 35, "reach": 35, "guard": 35, "stamina": 45}, "slots": ["legs", "legs", "arms", "arms", "core"], "special": "dash_strike"},
        "golem": {"cost": 580, "stats": {"health": 80, "power": 50, "speed": 22, "reach": 35, "guard": 52, "stamina": 42}, "slots": ["core", "arms"], "special": "counter"},
        "kite": {"cost": 450, "stats": {"health": 30, "power": 40, "speed": 65, "reach": 70, "guard": 25, "stamina": 52}, "slots": ["legs", "arms", "head"], "special": "dash_strike"},
    },
    "parts": {
        "spring": {"slot": "legs", "bonus": {"speed": 25, "stamina": -10}, "effects": {}},
        "anchor": {"slot": "legs", "bonus": {"guard": 15}, "effects": {}},
        "long_arm": {"slot": "arms", "bonus": {"reach": 16}, "effects": {}},
        "shield_arm": {"slot": "arms", "bonus": {"guard": 15, "power": 5}, "effects": {}},
        "capacitor": {"slot": "core", "bonus": {"stamina": 20}, "effects": {}},
        "hammer": {"slot": "arms", "bonus": {"power": 20, "speed": -5}, "effects": {}},
        "tactical": {"slot": "head", "bonus": {}, "effects": {"block_chip": 0.1}},
        "stabilizer": {"slot": "core", "bonus": {}, "effects": {"recovery": -1}},
    },
    "fighter": {},
    "combat": {"damage_scale": 2.3, "block_chip": 0.4, "intent_reveal": "after_hit"},
    "special_effects": {},
}


def game_config(rule_set=None):
    return {
        "variant": "bigbadbots",
        "rule_set_id": "bigbadbots-1.3",
        "num_players": 2,
        "rule_set": copy.deepcopy(rule_set or RULE_SET),
        "engine_version": "1.3.0",
        "response_clock": {"deadline_ms": 250, "time_bank_ms": 3000, "bank_scope": "match"},
        "seed_commitment": "0" * 64,
    }


def match_start(rule_set=None):
    return {"type": "match_start", "match_id": "test-match", "seats": [], "game_config": game_config(rule_set), "turn_timeout_ms": 1000}


def fighter(**kw):
    base = {
        "body": "kite",
        "special": "dash_strike",
        "x": 4.0,
        "hp": 166.0,
        "max_hp": 166.0,
        "stamina": 100.0,
        "max_stamina": 100.0,
        "action": None,
        "phase": None,
        "frames_left": 0,
        "special_used": False,
        "last_attack": None,
        "repeats": 0,
        "strike_range": 1.7,
        "move_rate": 0.3,
        "attrs": {"health": 30, "power": 40, "speed": 65, "reach": 50, "guard": 25, "stamina": 52},
        "buffs": {},
    }
    base.update(kw)
    return base


def fight_state(me=None, opp=None, tick=10, round_=1, seq=100, walls=(0.0, 12.0)):
    me = me or fighter(x=4.0)
    opp = opp or fighter(x=5.5)
    distance = abs(opp["x"] - me["x"])
    message = {
        "type": "turn_request",
        "match_id": "test-match",
        "seq": seq,
        "server_ts": "2026-12-04T00:00:00.000Z",
        "seat": 0,
        "request_id": f"req_{seq:05d}",
        "timeout_ms": 3250,
        "valid_actions": ["idle", "move_in", "move_out", "block", "punch_high", "uppercut", "kick_high", "kick_low", "throw", "special"],
        "state": {
            "phase": "fight",
            "board": [],
            "your_hole_cards": [],
            "pot": 0,
            "to_call": 0,
            "min_raise": 0,
            "max_raise": 0,
            "your_stack": 0,
            "opponent_stacks": [0],
            "tick": tick,
            "round": round_,
            "rounds_won": [0, 0],
            "me": me,
            "opp": opp,
            "distance": round(distance, 3),
            "facing": 1 if opp["x"] > me["x"] else -1,
            "walls": list(walls),
        },
    }
    return parse_bigbadbots_turn_request(message)


@pytest.fixture
def tables():
    from b3.tables import Tables

    return Tables(copy.deepcopy(RULE_SET))


def pytest_configure(config):
    # Built before any test loads it: a process keeps the first copy it opens.
    if shutil.which("g++"):
        subprocess.run([str(Path(__file__).resolve().parents[1] / "bot" / "native" / "build.sh")], check=True)
