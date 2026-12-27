# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The trained fight policy: a small network that answers each fight tick.

``native/policy.cpp`` holds the network and everything it reads
(``native/observe.h``); this module turns the server's fight state into the
numbers it takes. The library is ``libb3policy.so`` and the weights
``fight.bin``, both beside this file. ``load()`` returns None when either is
missing or does not fit, and the fight then runs on ``search`` alone.

``look()`` improves the network's mix by playing the next ticks on in the
simulator (``native/look.h``) against the opponent models in ``foes.bin``.
Without that file, or the builds, the network answers alone.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

INPUTS = ("idle", "move_in", "move_out", "block", "punch_high", "kick_low", "kick_high", "uppercut", "throw", "special")
ACTIONS = {
    name: i
    for i, name in enumerate(
        ("punch_high", "kick_low", "kick_high", "uppercut", "throw", "lance", "venom", "dash_strike", "quake",
         "blink", "counter", "bulwark", "stone_skin", "overdrive", "frenzy", "hitstun", "dazed", "attack")
    )
}
# Stands for a special or a phase the policy never met: a used-up special does
# nothing in its eyes, and a fighter held in some new way is in hitstun.
UNKNOWN_SPECIAL = ACTIONS["stone_skin"]
UNKNOWN_PHASE = 4
PHASES = {None: 0, "startup": 1, "active": 2, "recovery": 3, "hitstun": 4, "dazed": 5}
FOLDER = Path(__file__).resolve().parent
BUILD_ATTRIBUTES = ("health", "power", "speed", "reach", "guard", "stamina")


class Policy:
    def __init__(self, lib, handle):
        self.lib = lib
        self.handle = handle
        self.probs = (ctypes.c_float * len(INPUTS))()
        self.value = ctypes.c_float()
        self.numbers = (ctypes.c_double * 45)()
        self.speed: list[int | None] = [None, None]
        self.foes = 0
        self.ready = False  # the look-ahead knows both builds

    def __del__(self):
        self.lib.b3_close(self.handle)

    def new_match(self, seed: int = 1) -> None:
        self.speed = [None, None]
        self.ready = False
        self.lib.b3_match(self.handle, seed & 0xFFFFFFFF)

    def _set_builds(self, sides, effects) -> None:
        """Tells the look-ahead both builds, from the first view of the match."""
        if any(k not in side.attrs for side in sides for k in BUILD_ATTRIBUTES) or any(side.buffs for side in sides):
            return
        numbers = []
        for side, extra in zip(sides, effects):
            special = ACTIONS.get(side.special)
            if special is None:
                return
            numbers += [special, *(side.attrs[k] for k in BUILD_ATTRIBUTES)]
            numbers += [extra.get("regen_mult", 0.0), extra.get("block_chip", 0.0), extra.get("recovery", 0)]
        self.lib.b3_builds(self.handle, (ctypes.c_double * 20)(*map(float, numbers)))
        self.ready = True

    def look(self, samples: int, milliseconds: float) -> tuple[list[float] | None, int]:
        """After ``view()`` gave a mix: the mix improved by looking ahead, or
        None when there was no time or no way to, and the looks made."""
        if not (self.ready and self.foes):
            return None, 0
        made = self.lib.b3_look(self.handle, samples, float(milliseconds), self.probs)
        return (self._mix(), made) if made else (None, 0)

    def _mix(self) -> list[float]:
        probs = list(self.probs)
        if not all(math.isfinite(p) and p >= 0.0 for p in probs) or not 0.99 < sum(probs) < 1.01:
            raise ValueError("the policy's mix is not a distribution")
        return probs

    def view(self, s, effects) -> list[float] | None:
        """The policy's mix over ``INPUTS`` for state ``s``, or None on a tick
        whose answer is ignored. ``effects``: my and the opponent's part
        effects. Every fight state must pass through here, in order."""
        if not self.ready and self.foes:
            self._set_builds((s.me, s.opp), effects)
        numbers = [float(s.tick)]
        walls = getattr(s, "walls", None)
        if walls and len(walls) == 2:
            self.lib.b3_walls(self.handle, float(walls[0]), float(walls[1]))
        for i, (side, extra) in enumerate(zip((s.me, s.opp), effects)):
            buffs = side.buffs or {}
            attrs = side.attrs
            phase = PHASES.get(side.phase, UNKNOWN_PHASE)
            special = ACTIONS.get(side.special)
            used = side.special_used if special is not None else True
            # Shown attributes include a running overdrive; recovery follows
            # the build's own speed, seen before any buff.
            speed = self.speed[i] = self.speed[i] if self.speed[i] is not None else int(attrs.get("speed", 50))
            numbers += [
                side.x, side.hp, max(side.max_hp, 1.0), side.stamina, side.max_stamina, side.strike_range, side.move_rate,
                attrs.get("power", 50), attrs.get("guard", 50), side.max_stamina / 100.0 * (1.0 + extra.get("regen_mult", 0.0)),
                extra.get("block_chip", 0.0), ACTIONS.get(side.action, -1) if phase else -1, phase,
                side.frames_left or 0, used, ACTIONS.get(side.last_attack, -1), side.repeats,
                buffs.get("blink", 0) + buffs.get("frenzy", 0), buffs.get("overdrive", 0) + buffs.get("stone_skin", 0),
                speed, UNKNOWN_SPECIAL if special is None else special, extra.get("recovery", 0),
            ]
        self.numbers[:] = [float(n) for n in numbers]
        if not self.lib.b3_view(self.handle, self.numbers, self.probs, ctypes.byref(self.value)):
            return None
        return self._mix()

    def sent(self, action: str) -> None:
        self.lib.b3_sent(self.handle, INPUTS.index(action))


def load(folder: Path = FOLDER) -> Policy | None:
    weights = Path(os.environ.get("B3_FIGHT_WEIGHTS") or folder / "fight.bin")
    try:
        lib = ctypes.CDLL(str(folder / "libb3policy.so"))
        lib.b3_open.restype = ctypes.c_void_p
        lib.b3_open.argtypes = [ctypes.c_char_p]
        lib.b3_close.argtypes = [ctypes.c_void_p]
        lib.b3_match.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.b3_foes.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.b3_builds.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.b3_look.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
        lib.b3_view.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.b3_walls.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.b3_sent.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.b3_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    except (OSError, AttributeError):  # missing, or built from other sources
        return None
    handle = lib.b3_open(str(weights).encode())
    if not handle:
        return None
    loaded = Policy(lib, handle)
    loaded.foes = lib.b3_foes(handle, str(folder / "foes.bin").encode())
    return loaded
