# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Frame data and rule constants read from ``match_start.game_config.rule_set``.

The full rule set (moves, specials, bodies, parts, fighter and combat sections)
reaches the bot only in ``match_start``; the SDK bundles the published sections
alone. Every lookup here reads the match's table first and falls back to the
values below only when a key is missing, which happens under ``chipzen
validate`` (it sends the abridged protocol example) and would happen if a
future rule set renamed a key.

The fallbacks are estimates from the SDK's conformance fixtures (recorded
``fighter-1.0`` matches): stamina costs from the stamina drop on the tick a
move starts, derived-stat slopes from fighters with known attributes. They are
there so the bot plays sensibly without the table, not as a source of truth.
"""

from __future__ import annotations

ATTACKS = ("punch_high", "uppercut", "kick_high", "kick_low", "throw")
FIGHT_ACTIONS = (
    "idle",
    "move_in",
    "move_out",
    "block",
    "punch_high",
    "uppercut",
    "kick_high",
    "kick_low",
    "throw",
    "special",
)
ATTRIBUTES = ("health", "power", "speed", "reach", "guard", "stamina")

# startup/active/recovery in ticks, stamina cost, listed damage, reach as a
# multiple of strike_range (or a fixed range for the throw).
FALLBACK_MOVES = {
    "punch_high": {"startup": 3, "active": 2, "recovery": 3, "stamina": 5, "damage": 6, "reach": 1.0},
    "kick_low": {"startup": 4, "active": 2, "recovery": 4, "stamina": 8, "damage": 8, "reach": 1.1},
    "kick_high": {"startup": 6, "active": 3, "recovery": 5, "stamina": 14, "damage": 12, "reach": 1.25},
    "uppercut": {"startup": 8, "active": 3, "recovery": 6, "stamina": 14, "damage": 15, "reach": 0.8},
    "throw": {"startup": 4, "active": 1, "recovery": 6, "stamina": 10, "damage": 12, "range": 1.5},
}
FALLBACK_COMBAT = {"damage_scale": 2.3, "block_chip": 0.4, "intent_reveal": "after_hit"}

# A special with at least this many active ticks is a stance (a counter or a
# shield), raised against a swing; a shorter utility special is a power-up.
STANCE_ACTIVE_TICKS = 5


class Move:
    """One attack or special, with every number the fight model uses."""

    __slots__ = (
        "id",
        "startup",
        "active",
        "recovery",
        "stamina",
        "damage",
        "reach_mult",
        "fixed_range",
        "is_throw",
        "kind",
    )

    def __init__(self, move_id: str, data: dict, fallback: dict | None = None):
        fb = fallback or {}

        def num(key: str, default: float) -> float:
            value = data.get(key, fb.get(key, default))
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(default)

        self.id = move_id
        self.startup = max(0, int(round(num("startup", 5))))
        self.active = max(1, int(round(num("active", 2))))
        self.recovery = max(0, int(round(num("recovery", 4))))
        self.stamina = num("stamina", 0.0)
        self.damage = num("damage", 5.0)
        rng = data.get("range", fb.get("range"))
        self.fixed_range = float(rng) if isinstance(rng, (int, float)) else None
        self.reach_mult = num("reach", 1.0)
        kind = data.get("kind")
        self.is_throw = move_id == "throw" or kind == "throw"
        self.kind = str(kind) if kind else ("throw" if self.is_throw else "strike")

    def reach(self, strike_range: float) -> float:
        if self.fixed_range is not None:
            return self.fixed_range
        return self.reach_mult * strike_range

    @property
    def is_strike(self) -> bool:
        return not self.is_throw and self.kind != "utility"

    @property
    def is_stance(self) -> bool:
        return self.kind == "utility" and self.active >= STANCE_ACTIVE_TICKS

    @property
    def total(self) -> int:
        return self.startup + self.active + self.recovery


class Tables:
    """The match's rule set, as lookups with fallbacks."""

    def __init__(self, rule_set: dict | None):
        raw = dict(rule_set or {})
        self.raw = raw
        self.complete = isinstance(raw.get("moves"), dict) and bool(raw.get("moves"))
        moves = raw.get("moves") if isinstance(raw.get("moves"), dict) else {}
        specials = raw.get("specials") if isinstance(raw.get("specials"), dict) else {}
        self.moves: dict[str, Move] = {}
        for move_id in ATTACKS:
            self.moves[move_id] = Move(move_id, dict(moves.get(move_id) or {}), FALLBACK_MOVES[move_id])
        self.specials: dict[str, Move] = {}
        for special_id, data in specials.items():
            if isinstance(data, dict):
                self.specials[special_id] = Move(special_id, dict(data))
        combat = raw.get("combat") if isinstance(raw.get("combat"), dict) else {}
        self.combat = combat
        self.damage_scale = _num(combat.get("damage_scale"), FALLBACK_COMBAT["damage_scale"])
        self.block_chip = _num(combat.get("block_chip"), FALLBACK_COMBAT["block_chip"])
        # The platform masks the first active row in 1.3: replaying the bot's
        # live matches, its recorded inputs match an after_hit view on 99.6%
        # of ticks and an on_active one on 94.6%. The engine defaults the same way.
        self.intent_reveal = str(combat.get("intent_reveal", "after_hit"))
        self.repeat_penalty = _first_num(combat, ("repeat_penalty", "repeat_damage_penalty", "repeat_mult"), 0.15)
        rounds = raw.get("rounds") if isinstance(raw.get("rounds"), dict) else {}
        self.round_ticks = int(_num(rounds.get("round_ticks"), 600))
        self.timeout_tiebreak = str(rounds.get("timeout_tiebreak", "hp_pct"))
        self.rounds_to_win = int(_num(rounds.get("rounds_to_win"), 2))
        arena = raw.get("arena") if isinstance(raw.get("arena"), dict) else {}
        self.min_separation = _num(arena.get("min_separation"), 1.15)
        self.arena_width = _num(arena.get("width"), 12.0)
        gearup = raw.get("gearup") if isinstance(raw.get("gearup"), dict) else {}
        self.budget = int(_num(gearup.get("budget"), 1000))
        self.bodies = raw.get("bodies") if isinstance(raw.get("bodies"), dict) else {}
        self.parts = raw.get("parts") if isinstance(raw.get("parts"), dict) else {}
        self.attr_range = _attribute_range(raw.get("attributes"))

    def move(self, move_id: str | None) -> Move | None:
        if move_id is None:
            return None
        return self.moves.get(move_id) or self.specials.get(move_id)

    def special(self, special_id: str | None) -> Move | None:
        return self.specials.get(special_id or "")

    def body_slots(self, body_id: str | None) -> list[str]:
        body = self.bodies.get(body_id or "")
        if isinstance(body, dict):
            return [str(s) for s in body.get("slots", [])]
        return []

    def body_stats(self, body_id: str | None) -> dict[str, float] | None:
        body = self.bodies.get(body_id or "")
        if isinstance(body, dict) and isinstance(body.get("stats"), dict):
            return {k: float(v) for k, v in body["stats"].items() if isinstance(v, (int, float))}
        return None

    def part(self, part_id: str) -> dict | None:
        data = self.parts.get(part_id)
        if not isinstance(data, dict):
            return None
        return {
            "id": part_id,
            "slot": str(data.get("slot", "")),
            "bonus": {k: float(v) for k, v in (data.get("bonus") or {}).items() if isinstance(v, (int, float))},
            "effects": {k: float(v) for k, v in (data.get("effects") or {}).items() if isinstance(v, (int, float))},
        }


def _num(value, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    return float(value)


def _first_num(section: dict, keys: tuple[str, ...], default: float) -> float:
    for key in keys:
        if isinstance(section.get(key), (int, float)):
            return float(section[key])
    return default


def _attribute_range(section) -> tuple[float, float]:
    """The attribute cap, if the table states one; 0..100 otherwise."""
    if isinstance(section, dict):
        lo = section.get("min", 0)
        hi = section.get("max", 100)
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi > lo:
            return float(lo), float(hi)
    return 0.0, 100.0
