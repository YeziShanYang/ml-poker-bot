# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The arena's rule set, as the bots see it in ``match_start``.

``RULE_SET`` has the shape of a real ``game_config.rule_set``. The gear-up,
arena, rounds, forfeit and deadline sections are the published ones for
``bigbadbots-1.3``. The bodies and parts were solved from recorded 1.3 matches
(body + fitted parts reproduce the recorded attributes of all 462 seats, and
the body costs follow from the credits left). The move and special tables use
the frame data, stamina costs, base damage and reach measured from the same
replays; the field names are this repo's guess, since the real table only
reaches a bot in ``match_start``. ``load_rule_set()`` reads a real table (a
``B3CFG`` line from a platform match) when one is given.

How the numbers are turned into a fight lives in ``sim/engine.py``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

LEGS, ARMS, CORE, HEAD = "legs", "arms", "core", "head"

# id: (cost, stats, slots, special)
BODIES = {
    "anvil": (530, {"health": 66, "power": 55, "speed": 22, "reach": 30, "guard": 48, "stamina": 42}, [ARMS, CORE, HEAD], "quake"),
    "bastion": (440, {"health": 58, "power": 34, "speed": 22, "reach": 30, "guard": 70, "stamina": 52}, [CORE, LEGS, HEAD], "bulwark"),
    "brawler": (360, {"health": 42, "power": 44, "speed": 40, "reach": 28, "guard": 30, "stamina": 52}, [ARMS, HEAD], "frenzy"),
    "golem": (580, {"health": 80, "power": 50, "speed": 22, "reach": 35, "guard": 52, "stamina": 42}, [LEGS, ARMS, CORE, HEAD], "stone_skin"),
    "kite": (440, {"health": 30, "power": 30, "speed": 55, "reach": 50, "guard": 25, "stamina": 52}, [LEGS, ARMS, HEAD], "dash_strike"),
    "mantis": (530, {"health": 32, "power": 42, "speed": 40, "reach": 52, "guard": 20, "stamina": 45}, [LEGS, ARMS, CORE, HEAD], "lance"),
    "scrapper": (330, {"health": 35, "power": 35, "speed": 35, "reach": 35, "guard": 35, "stamina": 45}, [LEGS, ARMS, CORE, HEAD, ARMS], "overdrive"),
    "viper": (340, {"health": 30, "power": 45, "speed": 60, "reach": 40, "guard": 18, "stamina": 50}, [LEGS, ARMS, HEAD], "venom"),
    "warden": (560, {"health": 40, "power": 35, "speed": 35, "reach": 35, "guard": 45, "stamina": 45}, [ARMS, CORE, HEAD], "counter"),
    "wisp": (260, {"health": 44, "power": 38, "speed": 70, "reach": 35, "guard": 26, "stamina": 62}, [LEGS, HEAD], "blink"),
}

# id: (slot, bonus, effects)
PARTS = {
    "anchor": (LEGS, {"guard": 15}, {}),
    "long_legs": (LEGS, {"speed": 12, "reach": 8}, {}),
    "piston": (LEGS, {"power": 10, "speed": 10}, {}),
    "spring": (LEGS, {"speed": 25, "stamina": -10}, {}),
    "sprinter": (LEGS, {"speed": 20}, {}),
    "tread": (LEGS, {"health": 10, "guard": 10}, {}),
    "balanced": (ARMS, {"power": 10, "reach": 10}, {}),
    "blade": (ARMS, {"power": 25, "guard": -10}, {}),
    "hammer": (ARMS, {"power": 20}, {}),
    "long_arm": (ARMS, {"reach": 16}, {}),
    "shield_arm": (ARMS, {"power": 5, "guard": 15}, {}),
    "whip": (ARMS, {"power": -10, "reach": 20}, {}),
    "capacitor": (CORE, {"stamina": 20}, {}),
    "juggernaut": (CORE, {"health": 30, "speed": -6}, {}),
    "overclock": (CORE, {"power": 10, "speed": 15, "stamina": -10}, {}),
    "plated": (CORE, {"health": 10, "guard": 15}, {}),
    "reactor": (CORE, {"health": 20}, {}),
    "regenerator": (CORE, {}, {"regen_mult": 0.35}),
    "fury": (HEAD, {"health": -5, "power": 20}, {}),
    "reflex": (HEAD, {"speed": 15, "guard": 5}, {}),
    "sensor": (HEAD, {"reach": 10, "guard": 10}, {}),
    "stabilizer": (HEAD, {}, {"recovery": -1}),
    "tactical": (HEAD, {}, {"block_chip": 0.1}),
    "targeting": (HEAD, {"power": 5, "reach": 12}, {}),
}

# Recovery is the value at speed 22-43; it loses a tick per 22 points of speed
# above that (sim/engine.py). Damage is the base before the 2.3 scale, power
# and guard. Reach is a multiple of strike_range; the throw has a fixed range.
MOVES = {
    "punch_high": {"startup": 2, "active": 1, "recovery": 2, "stamina": 5, "damage": 5, "reach": 1.0},
    "kick_low": {"startup": 3, "active": 1, "recovery": 3, "stamina": 8, "damage": 6, "reach": 1.12},
    "kick_high": {"startup": 5, "active": 1, "recovery": 5, "stamina": 14, "damage": 12, "reach": 1.2},
    "uppercut": {"startup": 4, "active": 2, "recovery": 5, "stamina": 14, "damage": 13, "reach": 0.95},
    "throw": {"startup": 3, "active": 1, "recovery": 4, "stamina": 10, "damage": 10, "range": 1.3},
}

SPECIALS = {
    "venom": {"kind": "strike", "startup": 3, "active": 1, "recovery": 3, "stamina": 40, "damage": 4, "reach": 1.0},
    "lance": {"kind": "strike", "startup": 6, "active": 1, "recovery": 5, "stamina": 40, "damage": 12, "reach": 2.0},
    "dash_strike": {"kind": "strike", "startup": 2, "active": 1, "recovery": 3, "stamina": 40, "damage": 10, "reach": 1.0},
    "quake": {"kind": "strike", "startup": 8, "active": 1, "recovery": 7, "stamina": 40, "damage": 18, "reach": 1.8},
    "frenzy": {"kind": "utility", "startup": 0, "active": 1, "recovery": 0, "stamina": 40, "damage": 0},
    "overdrive": {"kind": "utility", "startup": 0, "active": 1, "recovery": 0, "stamina": 40, "damage": 0},
    "stone_skin": {"kind": "utility", "startup": 0, "active": 1, "recovery": 0, "stamina": 40, "damage": 0},
    "bulwark": {"kind": "utility", "startup": 0, "active": 15, "recovery": 0, "stamina": 40, "damage": 0},
    "blink": {"kind": "utility", "startup": 1, "active": 1, "recovery": 1, "stamina": 25, "damage": 0},
    "counter": {"kind": "utility", "startup": 0, "active": 10, "recovery": 2, "stamina": 40, "damage": 0},
}

RULE_SET = {
    "attributes": ["health", "power", "speed", "reach", "guard", "stamina"],
    "slot_types": ["legs", "arms", "core", "head"],
    "gearup": {"budget": 1000, "body_offer_size": 4, "auction_lots": 6},
    "arena": {"width": 12.0, "start_x": [4.0, 8.0], "start_jitter": 1.0, "min_separation": 1.15},
    "rounds": {"ticks_per_second": 10, "round_ticks": 600, "rounds_to_win": 2, "max_rounds": 5, "timeout_tiebreak": "damage"},
    "forfeit": {"grace_seconds": 5, "rounds_for_match": 2},
    "deadline": {
        "deadline_ms": 250,
        "time_bank_ms": 3000,
        "default_action_policy": "repeat_block_or_move",
        "late_answer": "drop",
        "miss_counts_toward_forfeit": True,
    },
    "bodies": {k: {"cost": c, "stats": s, "slots": sl, "special": sp} for k, (c, s, sl, sp) in BODIES.items()},
    "parts": {k: {"slot": sl, "bonus": b, "effects": e} for k, (sl, b, e) in PARTS.items()},
    "moves": MOVES,
    "specials": SPECIALS,
    "fighter": {},
    "combat": {"damage_scale": 2.3, "block_chip": 0.4, "intent_reveal": "after_hit"},
    "special_effects": {},
}


def load_rule_set(path: str | None = None) -> dict:
    """The arena's rule set, or a real one from a file.

    The file may be a bare rule set, a ``game_config``, or a ``B3CFG`` log line.
    Sections the real table lacks fall back to the arena's.
    """
    rules = copy.deepcopy(RULE_SET)
    if path is None:
        return rules
    text = Path(path).read_text().strip()
    if text.startswith("B3CFG "):
        text = text[len("B3CFG ") :]
    data = json.loads(text)
    data = data.get("game_config", data)
    data = data.get("rule_set", data)
    for key, value in data.items():
        rules[key] = value
    return rules
