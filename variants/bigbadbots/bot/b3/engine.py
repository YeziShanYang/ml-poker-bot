# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The fight engine, fitted to recorded platform matches.

The bot searches with it (``b3/search.py``) and the arena plays matches with
it (``sim/``). The real engine is private. Every rule below was fitted to the per-tick replay
logs the platform publishes (rule set ``bigbadbots-1.3``, engine 1.3.0, about
200 matches and 500 rounds). The counts after each group say how many recorded
events the rule reproduces. ``sim/fidelity.py`` replays the recorded inputs
through this engine and compares it with the recorded frames row by row. It
imports nothing outside the standard library, so it ships inside the bot.

Row ``t`` of a round is the state after tick ``t`` resolves. A fighter that is
free at tick ``t`` (nothing left of its last move, hitstun or daze) acts on
its input; a busy fighter moves to the next row of what it is doing.

Order within a tick:

1. Free fighters start moves (stamina is spent at once), raise a block (0.3
   stamina) or step. Busy fighters advance one row; dazed ones regenerate.
2. Movement in seat order: a step, or the dash of a ``dash_strike`` starting
   this tick; then separation and walls, then a ``blink`` landing this tick.
3. Hit checks for both fighters on the same distances. Moves whose first
   active row is this tick resolve, and two of them trade.
4. Stamina drains; fighters still free regenerate (idle full rate, stepping
   half); venom ticks, the overdrive crash, daze; then pushback, separation
   and walls.
"""

from __future__ import annotations

import math
import random

ATTACKS = ("punch_high", "kick_low", "kick_high", "uppercut", "throw")
STRIKE_SPECIALS = ("lance", "venom", "dash_strike", "quake")
UTILITY_SPECIALS = ("blink", "counter", "bulwark", "stone_skin", "overdrive", "frenzy")
ATTRIBUTES = ("health", "power", "speed", "reach", "guard", "stamina")

# Derived stats (994 of 994 seats).
HP_BASE, HP_PER_HEALTH = 130.0, 1.2
STAMINA_BASE, STAMINA_PER_POINT = 60.0, 0.8
STRIKE_RANGE_BASE, STRIKE_RANGE_PER_REACH = 1.3, 0.007
MOVE_RATE_BASE, MOVE_RATE_PER_SPEED = 0.1, 0.004
ATTR_CAP = 100

# Damage: base x 2.3 x (1 + power/100) x (1 - guard/350) x repeat factor
# (7617 of 7617 hits to the cent).
DAMAGE_SCALE = 2.3
GUARD_DIVISOR = 350.0
BASE_DAMAGE = {
    "punch_high": 5, "kick_low": 6, "kick_high": 12, "uppercut": 13, "throw": 10,
    "lance": 12, "dash_strike": 10, "venom": 4, "quake": 18,
}
REPEAT_STEP, REPEAT_MAX = 0.15, 3

# Frames in rows (20265 of 20266 complete moves). Recovery shrinks by one row
# per 22 points of build speed, from REC_AT_22 at speed 22 to 43, never below
# one row; the stabilizer part (recovery -1) and an active overdrive take one
# more row off.
STARTUP = {
    "punch_high": 2, "kick_low": 3, "kick_high": 5, "uppercut": 4, "throw": 3,
    "lance": 6, "venom": 3, "quake": 8, "dash_strike": 2,
    "blink": 1, "counter": 0, "bulwark": 0, "stone_skin": 0, "overdrive": 0, "frenzy": 0,
}
ACTIVE = {
    "punch_high": 1, "kick_low": 1, "kick_high": 1, "uppercut": 2, "throw": 1,
    "lance": 1, "venom": 1, "quake": 1, "dash_strike": 1,
    "blink": 1, "counter": 10, "bulwark": 15, "stone_skin": 1, "overdrive": 1, "frenzy": 1,
}
REC_AT_22 = {
    "punch_high": 2, "kick_low": 3, "kick_high": 5, "uppercut": 5, "throw": 4,
    "lance": 5, "quake": 7, "dash_strike": 3, "venom": 3,
}
FIXED_RECOVERY = {"blink": 1, "counter": 2, "bulwark": 0, "stone_skin": 0, "overdrive": 0, "frenzy": 0}
COST = {"punch_high": 5, "kick_low": 8, "kick_high": 14, "uppercut": 14, "throw": 10, "blink": 25}
SPECIAL_COST = 40
# blink and frenzy make the next 1 or 3 strike starts (not throws) one row long.
QUICK_CHARGES = {"blink": 1, "frenzy": 3}
QUICK_MOVES = ("punch_high", "kick_low", "kick_high", "uppercut")

# Reach (every hit and whiff event, up to position rounding): a strike lands
# when the distance on its first active row is at most multiple x strike range.
REACH_MULTIPLE = {
    "punch_high": 1.0, "kick_low": 1.12, "kick_high": 1.2, "uppercut": 0.95,
    "lance": 2.0, "venom": 1.0, "dash_strike": 1.0, "quake": 1.8,
}
THROW_RANGE = 1.30

# Hits and blocks.
HITSTUN_ROWS = {
    "punch_high": 2, "kick_low": 2, "throw": 2,
    "kick_high": 3, "uppercut": 3, "lance": 3, "dash_strike": 3, "venom": 3, "quake": 3,
}
PUSH_HIT = {
    "punch_high": 0.15, "kick_low": 0.15, "throw": 0.15,
    "kick_high": 0.4, "lance": 0.4, "dash_strike": 0.4, "venom": 0.4, "quake": 0.4,
    "uppercut": 1.9,
}
PUSH_BLOCK = 0.15
CHIP_SHARE = 0.40  # plus the attacker's block_chip effect (2294 of 2294)
BLOCK_HOLD = 0.3  # stamina per tick holding block, no regeneration
HIT_DRAIN = 4.0  # x (1 - guard/350), on hits, guard breaks and counter returns
BLOCK_DRAIN = {"kick_low": 16.0}
BLOCK_DRAIN_DEFAULT = 8.0
DAZE_ROWS = 14
DAZE_COOLDOWN = 150
DAZE_REGEN = 2.0  # times the idle rate
STEP_REGEN = 0.5

# Specials.
BUFFS = {
    "overdrive": ({"power": 25, "guard": 25, "reach": 25, "speed": 25}, 50),
    "stone_skin": ({"guard": 40}, 40),
}
OVERDRIVE_CRASH = 20.0  # stamina lost on the buff's last tick
VENOM_TICKS, VENOM_PER_TICK = 40, 1.0
COUNTER_RETURN = 1.0
BULWARK_REFLECT = 0.5
DASH_MAX = 3.0
BLINK_OFFSET = 1.0


class Build:
    """A fitted robot: body, special, attributes and part effects."""

    def __init__(self, body: str, special: str, attrs: dict, effects: dict | None = None):
        self.body = body
        self.special = special
        self.attrs = attrs
        self.effects = dict(effects or {})


class Fighter:
    def __init__(self, seat: int, build: Build):
        self.seat = seat
        self.build = build
        self.body = build.body
        self.special = build.special
        self.base = {k: float(build.attrs.get(k, 0)) for k in ATTRIBUTES}
        self.effects = dict(build.effects or {})
        self.max_hp = HP_BASE + HP_PER_HEALTH * self.base["health"]
        self.max_stamina = STAMINA_BASE + STAMINA_PER_POINT * self.base["stamina"]
        self.regen = self.max_stamina / 100.0 * (1.0 + self.effects.get("regen_mult", 0.0))
        self.reset(0.0)

    def reset(self, x: float) -> None:
        self.x = x
        self.hp = self.max_hp
        self.stamina = self.max_stamina
        self.action: str | None = None
        self.phase: str | None = None
        self.queue: list[tuple[str, str]] = []
        self.move: str | None = None
        self.move_repeat = 1.0
        self.special_used = False
        self.last_attack: str | None = None
        self.repeats = 0
        self.charges = 0
        self.charge_source: str | None = None
        self.buff_until: dict[str, int] = {}
        self.crash_at: int | None = None
        self.venom_left = 0
        self.venom_from: int | None = None
        self.last_daze: int | None = None
        self.blocking = False
        self.first_active = False
        self.dealt = 0.0
        self.now = -1
        self.snapshot = self._snap()

    # Live numbers.
    def live(self, t: int) -> dict[str, float]:
        attrs = dict(self.base)
        for name, until in self.buff_until.items():
            if t < until:
                for k, v in BUFFS[name][0].items():
                    attrs[k] += v
        return {k: min(ATTR_CAP, v) for k, v in attrs.items()}

    def buff_on(self, name: str, t: int) -> bool:
        return t < self.buff_until.get(name, -1)

    def strike_range_at(self, t: int) -> float:
        return STRIKE_RANGE_BASE + STRIKE_RANGE_PER_REACH * self.live(t)["reach"]

    def move_rate_at(self, t: int) -> float:
        if self.buff_on("stone_skin", t):
            return 0.0
        return MOVE_RATE_BASE + MOVE_RATE_PER_SPEED * self.live(t)["speed"]

    # The view's fields (sim/view.py).
    @property
    def attrs(self) -> dict:
        return {k: int(v) for k, v in self.live(self.now).items()}

    @property
    def strike_range(self) -> float:
        return self.strike_range_at(self.now)

    @property
    def move_rate(self) -> float:
        return self.move_rate_at(self.now)

    @property
    def buffs(self) -> dict:
        out = {name: until - self.now - 1 for name, until in self.buff_until.items() if self.now + 1 < until}
        if self.charges and self.charge_source:
            out[self.charge_source] = self.charges
        return out

    @property
    def frames_left(self) -> int:
        n = 1
        for row in self.queue:
            if row != (self.action, self.phase):
                break
            n += 1
        return n

    def _snap(self) -> dict:
        return {
            "stamina": self.stamina,
            "special_used": self.special_used,
            "last_attack": self.last_attack,
            "repeats": self.repeats,
            "buffs": dict(self.buffs) if hasattr(self, "now") else {},
        }

    def free(self) -> bool:
        return not self.queue

    def clone(self) -> "Fighter":
        c = Fighter.__new__(Fighter)
        c.__dict__.update(self.__dict__)
        c.queue = list(self.queue)
        c.buff_until = dict(self.buff_until)
        return c

    def recovery(self, move: str, t: int) -> int:
        if move in FIXED_RECOVERY:
            return FIXED_RECOVERY[move]
        speed = int(self.base["speed"])
        rows = REC_AT_22[move] + 1 - speed // 22 + int(self.effects.get("recovery", 0))
        if self.buff_on("overdrive", t):
            rows -= 1
        return max(1, rows)

    def cost(self, move: str) -> float:
        return COST.get(move, SPECIAL_COST)

    def begin(self, move: str, t: int) -> None:
        self.snapshot = self._snap()
        self.stamina -= self.cost(move)
        if move in ATTACKS or move in STRIKE_SPECIALS:
            self.repeats = self.repeats + 1 if self.last_attack == move else 0
            self.last_attack = move
        self.move_repeat = 1.0 - REPEAT_STEP * min(self.repeats, REPEAT_MAX) if move in ATTACKS else 1.0
        if move not in ATTACKS:
            self.special_used = True
        startup = STARTUP[move]
        if move in QUICK_MOVES and self.charges > 0:
            startup = 1
            self.charges -= 1
            if not self.charges:
                self.charge_source = None
        rows = [(move, "startup")] * startup + [(move, "active")] * ACTIVE[move] + [(move, "recovery")] * self.recovery(move, t)
        self.move = move
        (self.action, self.phase), self.queue = rows[0], rows[1:]
        self.first_active = self.phase == "active"

    def advance(self) -> None:
        was_active = self.phase == "active" and self.action == self.move
        (self.action, self.phase), self.queue = self.queue[0], self.queue[1:]
        self.first_active = self.phase == "active" and not was_active and self.action == self.move

    def stun(self, rows: int) -> None:
        self.action, self.phase = "hitstun", "hitstun"
        self.queue = [("hitstun", "hitstun")] * (rows - 1)
        self.first_active = False
        self.move = None


def _separate(x: list[float], sep: float, width: float) -> None:
    if abs(x[1] - x[0]) < sep - 1e-12:
        mid = (x[0] + x[1]) / 2
        sgn = 1 if x[1] >= x[0] else -1
        x[0], x[1] = mid - sgn * sep / 2, mid + sgn * sep / 2
    for q in (0, 1):
        x[q] = min(width, max(0.0, x[q]))
    if abs(x[1] - x[0]) < sep - 1e-9:
        for q in (0, 1):
            o = 1 - q
            if x[q] in (0.0, width):
                sgn = 1 if x[o] > x[q] else -1
                x[o] = x[q] + sgn * sep


class Engine:
    def __init__(self, rules: dict, builds: list[Build], seed: int = 0, match_id: str = "arena"):
        self.rules = rules
        self.match_id = match_id
        self.rng = random.Random(seed * 7919 + 17)
        arena = rules.get("arena", {})
        rounds = rules.get("rounds", {})
        self.width = float(arena.get("width", 12.0))
        self.start_x = list(arena.get("start_x", [4.0, 8.0]))
        self.jitter = float(arena.get("start_jitter", 1.0))
        self.sep = float(arena.get("min_separation", 1.15))
        self.lead = 0  # which fighter has the platform's seat 0
        self.round_ticks = int(rounds.get("round_ticks", 600))
        self.rounds_to_win = int(rounds.get("rounds_to_win", 2))
        self.max_rounds = int(rounds.get("max_rounds", 5))
        self.tiebreak = rounds.get("timeout_tiebreak", "damage")
        self.intent_reveal = rules.get("combat", {}).get("intent_reveal", "after_hit")
        self.walls = [0.0, self.width]
        self.fighters = [Fighter(s, b) for s, b in enumerate(builds)]
        self.round = 0
        self.rounds_played = 0
        self.rounds_won = [0, 0]
        self.tick = 0
        self.done = True
        self.winner: int | None = None
        self.events: list[dict] = []

    def clone(self) -> "Engine":
        """A copy for search: fighters are copied, rules and builds shared."""
        c = Engine.__new__(Engine)
        c.__dict__.update(self.__dict__)
        c.fighters = [f.clone() for f in self.fighters]
        c.events = []
        c.rounds_won = list(self.rounds_won)
        return c

    # Match flow.
    def match_over(self) -> bool:
        return max(self.rounds_won) >= self.rounds_to_win or self.rounds_played >= self.max_rounds

    def match_winner(self) -> int | None:
        if self.rounds_won[0] == self.rounds_won[1]:
            return None
        return 0 if self.rounds_won[0] > self.rounds_won[1] else 1

    def start_round(self, positions: tuple[float, float] | None = None) -> None:
        self.round += 1
        self.tick = 0
        if positions is None:
            shift = self.rng.uniform(-self.jitter, self.jitter)
            positions = (self.start_x[0] + shift, self.start_x[1] + shift)
        for f, x in zip(self.fighters, positions):
            f.reset(float(x))
        self.done = False
        self.winner = None
        self.events = []

    def round_over(self) -> bool:
        return self.done

    def finish_round(self) -> dict:
        self.rounds_played += 1
        if self.winner is not None:
            self.rounds_won[self.winner] += 1
        f0, f1 = self.fighters
        return {
            "round": self.round,
            "winner": self.winner,
            "ticks": self.tick,
            "hp": [round(f0.hp, 2), round(f1.hp, 2)],
            "dealt": [round(f0.dealt, 2), round(f1.dealt, 2)],
            "hits": sum(1 for e in self.events if e.get("result") == "hit"),
        }

    # One tick.
    def step(self, inputs: list[str]) -> None:
        t = self.tick
        F = self.fighters
        face = [1 if F[1].x > F[0].x else -1, 1 if F[0].x > F[1].x else -1]
        dx = [0.0, 0.0]
        started: list[str | None] = [None, None]
        regen_after = [0.0, 0.0]
        for s, f in enumerate(F):
            f.now = t
            f.blocking = False
            inp = inputs[s]
            if f.free():
                f.action = f.phase = None
                f.first_active = False
                f.move = None
                move = None
                if inp in ATTACKS:
                    move = inp
                elif inp == "special" and not f.special_used:
                    move = f.special
                if move is not None and f.stamina >= f.cost(move):
                    f.begin(move, t)
                    started[s] = move
                elif inp == "block":
                    f.blocking = True
                    f.stamina = max(0.0, f.stamina - BLOCK_HOLD)
                elif inp in ("move_in", "move_out"):
                    dx[s] = f.move_rate_at(t) * face[s] * (1 if inp == "move_in" else -1)
                    regen_after[s] = STEP_REGEN * f.regen
                else:
                    regen_after[s] = f.regen
            else:
                f.advance()
                if f.action == "dazed":
                    f.stamina = min(f.max_stamina, f.stamina + DAZE_REGEN * f.regen)

        # Movement, in seat order: a dash from seat 0 covers the gap as it was
        # before seat 1's step, a dash from seat 1 the gap after seat 0's.
        x = [F[0].x, F[1].x]
        for s in (self.lead, 1 - self.lead):
            x[s] += dx[s]
            if started[s] == "dash_strike":
                gap = abs(x[1 - s] - x[s])
                x[s] += face[s] * max(0.0, min(DASH_MAX, gap - self.sep))
        _separate(x, self.sep, self.width)
        # Blinks land in seat order, each past where the other stands now
        # (one recorded double blink).
        for s in (self.lead, 1 - self.lead):
            f = F[s]
            if f.action == "blink" and f.first_active:
                x[s] = x[1 - s] + (1 if x[1 - s] > x[s] else -1) * BLINK_OFFSET

        # Utility specials take effect on their first active row.
        for s, f in enumerate(F):
            if f.first_active and f.action in UTILITY_SPECIALS:
                self.events.append({"t": t, "who": s, "special": f.action})
                if f.action in QUICK_CHARGES:
                    f.charges = QUICK_CHARGES[f.action]
                    f.charge_source = f.action
                if f.action in BUFFS:
                    f.buff_until[f.action] = t + BUFFS[f.action][1]
                    if f.action == "overdrive":
                        f.crash_at = t + BUFFS["overdrive"][1] - 1
            elif f.first_active and f.action in STRIKE_SPECIALS:
                self.events.append({"t": t, "who": s, "special": f.action})

        # Hit checks on the same distances for both fighters.
        d = abs(x[1] - x[0])
        outcomes = []
        for s, f in enumerate(F):
            if not (f.first_active and (f.action in ATTACKS or f.action in STRIKE_SPECIALS)):
                continue
            m = f.action
            # Range checks are inclusive; a strike exactly at its reach lands.
            reach = THROW_RANGE if m == "throw" else REACH_MULTIPLE[m] * f.strike_range_at(t)
            if d > reach:
                self.events.append({"t": t, "who": s, "whiff": m})
                continue
            outcomes.append(self._resolve(s, m, t))

        drained = [False, False]
        stun = [0, 0]
        push = [0.0, 0.0]
        for o in outcomes:
            a, g = o["who"], o["target"]
            A, G = F[a], F[g]
            res = o["result"]
            if res in ("countered", "reflected"):
                A.hp -= o["back"]
                G.dealt += o["back"]
                if res == "countered":
                    A.stamina -= HIT_DRAIN * (1 - A.live(t)["guard"] / GUARD_DIVISOR)
                    drained[a] = True
                continue
            G.hp -= o["dmg"]
            A.dealt += o["dmg"]
            gf = 1 - G.live(t)["guard"] / GUARD_DIVISOR
            if res == "blocked":
                G.stamina -= BLOCK_DRAIN.get(o["move"], BLOCK_DRAIN_DEFAULT) * gf
                push[g] += (1 if x[g] > x[a] else -1) * PUSH_BLOCK
            else:
                G.stamina -= HIT_DRAIN * gf
                push[g] += (1 if x[g] > x[a] else -1) * PUSH_HIT[o["move"]]
                if o["stun"]:
                    stun[g] = max(stun[g], HITSTUN_ROWS[o["move"]])
                if o["move"] == "venom":
                    G.venom_left = VENOM_TICKS
                    G.venom_from = a
            drained[g] = True
        for s in (0, 1):
            if stun[s]:
                F[s].stun(stun[s])
            if F[s].action is None and regen_after[s]:
                F[s].stamina = min(F[s].max_stamina, F[s].stamina + regen_after[s])

        for s, f in enumerate(F):
            if f.venom_left > 0:
                f.hp -= VENOM_PER_TICK
                F[f.venom_from].dealt += VENOM_PER_TICK
                f.venom_left -= 1
            if f.crash_at == t:
                f.stamina -= OVERDRIVE_CRASH
            zero = f.stamina <= 1e-9
            f.stamina = max(0.0, f.stamina)
            if drained[s] and zero and (f.last_daze is None or t - f.last_daze >= DAZE_COOLDOWN):
                f.last_daze = t
                f.queue = [("dazed", "dazed")] * DAZE_ROWS
                f.stamina = min(f.max_stamina, DAZE_REGEN * f.regen)
                self.events.append({"t": t, "who": s, "dazed": True})

        for s in (0, 1):
            x[s] += push[s]
        _separate(x, self.sep, self.width)
        for s, f in enumerate(F):
            f.x = x[s]

        # Round end.
        self.tick = t + 1
        dead = [f.hp <= 1e-9 for f in F]
        if any(dead):
            self.done = True
            self.winner = None if all(dead) else (1 if dead[0] else 0)
        elif self.tick >= self.round_ticks:
            self.done = True
            if self.tiebreak == "damage":
                a, b = F[0].dealt, F[1].dealt
            else:
                a, b = F[0].hp / F[0].max_hp, F[1].hp / F[1].max_hp
            self.winner = None if math.isclose(a, b, abs_tol=1e-9) else (0 if a > b else 1)

    def _resolve(self, a: int, m: str, t: int) -> dict:
        A, G = self.fighters[a], self.fighters[1 - a]
        power = A.live(t)["power"]
        raw = BASE_DAMAGE[m] * DAMAGE_SCALE * (1 + power / 100.0) * A.move_repeat
        full = raw * (1 - G.live(t)["guard"] / GUARD_DIVISOR)
        out = {"t": t, "who": a, "target": 1 - a, "move": m}
        strike = m != "throw"
        if strike and G.action == "counter" and G.phase == "active":
            out.update(result="countered", dmg=0.0, back=raw * COUNTER_RETURN)
        elif strike and G.action == "bulwark" and G.phase == "active":
            out.update(result="reflected", dmg=0.0, back=raw * BULWARK_REFLECT)
        elif strike and G.blocking and G.stamina > 1e-9:
            out.update(result="blocked", dmg=full * (CHIP_SHARE + A.effects.get("block_chip", 0.0)), stun=False)
        else:
            # Free, blocking with no stamina, or winding up: hitstun. A
            # fighter already in its active or recovery rows, or dazed, takes
            # the hit and carries on.
            busy = G.phase in ("active", "recovery") or G.action == "dazed"
            result = "guard_break" if (strike and G.blocking) else "hit"
            out.update(result=result, dmg=full, stun=not busy)
        self.events.append(dict(out))
        return out
