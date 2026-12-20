# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copies of platform bots, fitted from their public replays.

A clone plays what the real bot chose in the same situation, sampled from the
counts in its profile (``field/clones/<name>.json``, written by
``tools/clone_profile.py``). A situation is the opponent's visible state, the
distance as a multiple of the clone's own strike range, how long the
opponent has been stuck or winding up, the clone's stamina and the room
behind it. When the fine key has too few samples it backs off to coarser
ones. Gear-up copies the bot's body picks and its bids per part.

These are statistical copies: they reproduce a bot's habits, not its exact
rules, so treat their arena results as a guide.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from chipzen import Action, BigBadBotsBot

PROFILES = Path(__file__).resolve().parent / "clones"
REL_EDGES = (0.75, 0.85, 0.95, 1.0, 1.06, 1.12, 1.2, 1.35, 1.6, 2.0, 3.0)
MIN_COUNT = 5
ATTRIBUTES = ("health", "power", "speed", "reach", "guard", "stamina")


def rel_bucket(distance: float, strike_range: float) -> int:
    rel = distance / max(1e-6, strike_range)
    for i, edge in enumerate(REL_EDGES):
        if rel <= edge:
            return i
    return len(REL_EDGES)


def opp_class(action, phase) -> str:
    if phase is None:
        return "free"
    if action == "attack":
        return "windup"
    if phase in ("hitstun", "dazed"):
        return phase
    if action in ("counter", "bulwark") and phase == "active":
        return "stance"
    return "busy"


def keys(cls: str, left: int, rel: int, stamina: int, corner: int) -> list[str]:
    """Fine to coarse."""
    return [
        f"{cls}|{left}|{rel}|{stamina}|{corner}",
        f"{cls}|{left}|{rel}",
        f"{cls}|{rel}",
        f"{cls}|{min(rel, 6) // 2}",
        f"{cls}",
    ]


def stamina_bucket(stamina: float) -> int:
    return 0 if stamina < 15 else 1 if stamina < 40 else 2


def left_bucket(n) -> int:
    return min(3, max(0, int(n or 0)))


def situation(state, windup_ticks: int) -> list[str]:
    """The keys (fine to coarse) for a fight state, given how many states in a
    row the opponent has shown a wind-up. ``tools/clone_profile.py`` builds
    the profile from the same function, fed the same view."""
    me, opp = state.me, state.opp
    cls = opp_class(opp.action, opp.phase)
    left = left_bucket(windup_ticks if cls == "windup" else opp.frames_left)
    rel = rel_bucket(state.distance, me.strike_range)
    room = me.x - state.walls[0] if opp.x > me.x else state.walls[-1] - me.x
    return keys(cls, left, rel, stamina_bucket(me.stamina), int(room < 1.0))


class CloneBot(BigBadBotsBot):
    PROFILE = ""
    # "mode": play the bot's most frequent choice in the situation; "sample":
    # draw from its choices.
    PLAY = "mode"

    def __init__(self) -> None:
        super().__init__()
        self.profile = json.loads((PROFILES / f"{self.PROFILE}.json").read_text())
        self.rng = random.Random(hash(self.PROFILE) & 0xFFFF)
        self.windup_ticks = 0

    def on_match_start(self, match_info: dict) -> None:
        super().on_match_start(match_info)
        self.rng = random.Random(str(match_info.get("match_id", "")) + self.PROFILE)
        self.windup_ticks = 0

    # Gear-up.
    def choose_body(self, state) -> Action:
        rates = self.profile["body_rate"]
        affordable = [b for b in state.offer if b.cost <= state.me.credits] or list(state.offer)
        best = max(affordable, key=lambda b: rates.get(b.id, 0.0))
        return Action.choose_body(best.id)

    def bid(self, state) -> Action:
        share = self.profile["bid_share"].get(state.lot.id, self.profile["bid_share_default"])
        amount = int(round(share * state.me.credits))
        return Action.bid(max(0, min(int(state.me.credits), amount)))

    def fit(self, state) -> Action:
        # Fill each slot with the owned part of that type the bot fitted most.
        taste = self.profile["fit_rate"]
        used: set[str] = set()
        fit = {}
        for index, slot in enumerate(state.slots):
            options = [p for p in state.owned if p.slot == slot and p.id not in used]
            if not options:
                continue
            part = max(options, key=lambda p: taste.get(p.id, 0.5))
            if taste.get(part.id, 0.5) <= 0.0:
                continue
            fit[index] = part.id
            used.add(part.id)
        return Action.fit(fit)

    # Fight.
    def act(self, state) -> Action:
        me, opp = state.me, state.opp
        cls = opp_class(opp.action, opp.phase)
        self.windup_ticks = self.windup_ticks + 1 if cls == "windup" else 0
        if me.phase is not None:
            return Action.act("idle")
        table = self.profile["policy"]
        counts = None
        for key in situation(state, self.windup_ticks):
            c = table.get(key)
            if c and sum(c.values()) >= MIN_COUNT:
                counts = c
                break
        if counts is None:
            return Action.act("idle")
        actions = list(counts)
        weights = [counts[a] for a in actions]
        if self.PLAY == "mode":
            choice = max(actions, key=counts.get)
        else:
            choice = self.rng.choices(actions, weights)[0]
        if choice == "special" and me.special_used:
            choice = "idle"
        return Action.act(choice)


class TheLibrarian(CloneBot):
    PROFILE = "TheLibrarian"


class ShadowBoxer(CloneBot):
    PROFILE = "ShadowBoxer"


class NoBrakes(CloneBot):
    PROFILE = "no_brakes"


class Overthinker(CloneBot):
    PROFILE = "0verthinker"


class TheLibrarianSampled(CloneBot):
    PROFILE = "TheLibrarian"
    PLAY = "sample"


class ShadowBoxerSampled(CloneBot):
    PROFILE = "ShadowBoxer"
    PLAY = "sample"
