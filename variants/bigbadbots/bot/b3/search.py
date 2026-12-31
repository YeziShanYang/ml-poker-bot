# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Searching exchanges with the fitted engine.

``World`` rebuilds the fight as an engine state from the bot's view each tick:
my fighter exactly, the opponent exactly unless it is winding up a hidden
move, in which case there is one state per move it could be making (weighted
by a posterior the caller supplies).

``rollout`` plays one exchange forward: both fighters' inputs on the first
tick, then both follow ``reflex`` (punish a stuck opponent, step away from or
block a wind-up, otherwise wait) until both are free again or ``HORIZON``
ticks pass. An opponent that has counter-struck my hidden wind-ups this match
is the exception: on each view of a wind-up of mine it counter-strikes at the
rate it has shown for that view, and the rollout averages the two branches.
``evaluate`` scores the end state for one side in hit points: damage dealt
minus taken (venom still to tick included), a round win or loss, stamina,
spacing, and quick charges and buffs that outlast the rollout.
"""

from __future__ import annotations

import math

from .engine import (
    ACTIVE,
    ATTACKS,
    BASE_DAMAGE,
    BUFFS,
    DAMAGE_SCALE,
    GUARD_DIVISOR,
    OVERDRIVE_CRASH,
    QUICK_MOVES,
    REACH_MULTIPLE,
    REPEAT_MAX,
    REPEAT_STEP,
    STARTUP,
    STRIKE_SPECIALS,
    THROW_RANGE,
    VENOM_PER_TICK,
    VENOM_TICKS,
    Build,
    Engine,
)

INPUTS = ("idle", "move_in", "move_out", "block", "punch_high", "kick_low", "kick_high", "uppercut", "throw", "special")

# Evaluation, in hit points.
KO_VALUE = 60.0  # winning (or losing) the round inside the rollout
# Per point of stamina. At 0.1 the bot started strikes that could not reach
# because they cost it next to nothing. At 0.3 it won 80.8% and 75.8% of two
# 120-game sets against the 0.1 version (50.8% and 50.0% with both seats
# playing 15% random inputs). 0.6 won 75.8% plain but 35.8% noisy.
STAMINA_LINEAR = 0.3
STAMINA_LOW = 1.0  # extra per point below STAMINA_FLOOR, where a daze threatens
STAMINA_FLOOR = 16.0
SPACING_VALUE = 2.0  # standing where my quick moves reach and the opponent's do not
# Room behind a fighter is how it escapes a wind-up; with less than
# WALL_ROOM behind it, each unit short costs WALL_VALUE.
WALL_ROOM = 2.0
WALL_VALUE = 2.0
# Mine only: per unit I stand beyond my own reach. Without it the bot waits
# forever against a patient opponent, and a 0-0 time-out is a drawn round.
ENGAGE_VALUE = 0.4
HORIZON = 20
# A quick charge (blink, frenzy) starts the next strike in one row, too fast
# to answer. In recorded 1.3 matches a high kick or uppercut started from
# neutral with a charge netted 25 to 27 HP more than one started normally
# (65 strikes); a charged punch netted about 4 more. A held charge is worth
# half the heavy-strike gain, so it is kept for a heavy strike rather than
# spent on a punch, and it fades over the last CHARGE_FADE ticks of a round.
CHARGE_VALUE = 12.0
CHARGE_FADE = 100
# Buffs that outlast the rollout are worth the damage their power and guard
# change at the recorded average rate (HP lost per fighter per tick, all 1.3
# rounds). Speed and reach are not counted.
DAMAGE_RATE = 0.46

# Counter-strikes. A free opponent that sees my wind-up hidden (``attack``)
# can step away, block or wait, or strike first with its fastest move that
# reaches. Recorded 1.3 bots struck at a hidden wind-up in reach on 18% of
# first views and 4 to 5% of later ones (about 21,000 views). The bot counts,
# for each view of a wind-up of mine (first, second, third, fourth and later)
# and whether the counter would reach, how often this opponent struck. The
# rate starts at 0 with COUNTER_PRIOR_WEIGHT views seen, so the bot expects
# counter-strikes only from an opponent that has shown them. Rollouts that
# started from the recorded bots' answers instead lost head-to-head games to
# the bot that assumed none.
COUNTER_VIEWS = 4
COUNTER_PRIOR_WEIGHT = 3.0
COUNTER_MIN = 0.02
COUNTER_MOVES = ("punch_high", "kick_low", "kick_high")


def counter_cell(views: int, in_reach: bool) -> int:
    """Index into the counter-strike rates: view of the wind-up, and reach."""
    return 2 * (min(views, COUNTER_VIEWS) - 1) + int(in_reach)


def counter_reach(f, t: int) -> float:
    return max(reach(f, m, t) for m in COUNTER_MOVES)


def move_of(f, inp: str) -> str:
    return f.special if inp == "special" else inp


def can_start(f, inp: str) -> bool:
    if inp in ATTACKS:
        return f.stamina >= f.cost(inp)
    if inp == "special":
        # A special the engine does not model would raise in begin().
        return (not f.special_used) and f.special in STARTUP and f.stamina >= f.cost(f.special)
    return True


def options(f) -> list[str]:
    return [i for i in INPUTS if can_start(f, i)]


def startup_rows(f, move: str) -> int:
    return 1 if move in QUICK_MOVES and f.charges > 0 else STARTUP[move]


def reach(f, move: str, t: int) -> float:
    if move == "throw":
        return THROW_RANGE
    return REACH_MULTIPLE.get(move, 0.0) * f.strike_range_at(t)


def expected_damage(a, g, move: str, t: int) -> float:
    reps = a.repeats + 1 if a.last_attack == move else 0
    factor = 1.0 - REPEAT_STEP * min(reps, REPEAT_MAX) if move in ATTACKS else 1.0
    return BASE_DAMAGE[move] * DAMAGE_SCALE * (1 + a.live(t)["power"] / 100.0) * (1 - g.live(t)["guard"] / GUARD_DIVISOR) * factor


def next_row(f) -> tuple[str | None, str | None]:
    """The row ``f`` plays next, which is what the other fighter is shown."""
    return f.queue[0] if f.queue else (None, None)


def masked(e, f) -> bool:
    """Whether ``f``'s move is hidden from the other fighter right now: its
    next row is a startup row, or (under ``after_hit``) its first active row."""
    action, phase = next_row(f)
    if phase == "startup":
        return True
    if phase != "active" or e.intent_reveal != "after_hit" or action != f.move:
        return False
    return not (f.phase == "active" and f.action == action)


def room_behind(e, f, other) -> float:
    return f.x - e.walls[0] if other.x > f.x else e.walls[1] - f.x


def reflex(e, s: int) -> str:
    """A short-sighted, competent reply: what both fighters do inside a rollout."""
    X, Y = e.fighters[s], e.fighters[1 - s]
    if X.queue:
        return "idle"
    t = e.tick
    d = abs(Y.x - X.x)
    if not Y.queue:
        return "idle"
    if masked(e, Y):
        threat = max(THROW_RANGE, max(reach(Y, m, t) for m in ("punch_high", "kick_low", "kick_high")))
        if d > threat:
            return "idle"
        rate = X.move_rate_at(t)
        if room_behind(e, X, Y) < rate or d + 2 * rate <= reach(Y, "punch_high", t):
            return "block"
        return "move_out"
    if next_row(Y)[1] == "active" and next_row(Y)[0] in ("counter", "bulwark"):
        return "throw" if d <= THROW_RANGE and can_start(X, "throw") else "idle"
    window = len(Y.queue)
    best, best_value = None, 0.0
    candidates = list(ATTACKS)
    if X.special in STRIKE_SPECIALS and can_start(X, "special"):
        candidates.append("special")
    for inp in candidates:
        m = move_of(X, inp)
        if not can_start(X, inp) or startup_rows(X, m) > window - 1 or d > reach(X, m, t):
            continue
        v = expected_damage(X, Y, m, t)
        if v > best_value:
            best, best_value = inp, v
    if best is not None:
        return best
    rate = X.move_rate_at(t)
    gap = d - reach(X, "punch_high", t)
    if rate > 0 and gap > 0 and math.ceil(gap / rate) + startup_rows(X, "punch_high") <= window - 1:
        return "move_in"
    return "idle"


def counter_strike(e, s: int) -> str | None:
    """Fighter ``s``'s counter to a wind-up: its fastest affordable strike that
    reaches, else the one that reaches farthest."""
    X, Y = e.fighters[s], e.fighters[1 - s]
    t = e.tick
    d = abs(Y.x - X.x)
    moves = [m for m in COUNTER_MOVES if can_start(X, m)]
    if not moves:
        return None
    reaching = [m for m in moves if d <= reach(X, m, t)]
    if reaching:
        return min(reaching, key=lambda m: startup_rows(X, m))
    return max(moves, key=lambda m: reach(X, m, t))


def held_value(e, f, left: int) -> float:
    """What ``f``'s unspent charges and running buffs are still worth."""
    v = CHARGE_VALUE * f.charges * min(1.0, left / CHARGE_FADE) if f.charges else 0.0
    t = e.tick
    for name, until in f.buff_until.items():
        ticks = min(until - t, left)
        if ticks <= 0 or name not in BUFFS:
            continue
        bonus = BUFFS[name][0]
        dealt = bonus.get("power", 0.0) / (100.0 + f.base["power"])
        taken = bonus.get("guard", 0.0) / max(1.0, GUARD_DIVISOR - f.base["guard"])
        v += DAMAGE_RATE * (dealt + taken) * ticks
    if f.crash_at is not None and f.crash_at >= t:
        v -= STAMINA_LINEAR * OVERDRIVE_CRASH
    return v


def stamina_value(f) -> float:
    return STAMINA_LINEAR * f.stamina + STAMINA_LOW * min(f.stamina, STAMINA_FLOOR)


def position_value(e, X, Y) -> float:
    t = e.tick
    d = abs(Y.x - X.x)
    rx = max(reach(X, "punch_high", t), reach(X, "kick_low", t))
    ry = max(reach(Y, "punch_high", t), reach(Y, "kick_low", t))
    v = 0.0
    if ry < d <= rx:
        v += SPACING_VALUE
    elif rx < d <= ry:
        v -= SPACING_VALUE
    v -= WALL_VALUE * max(0.0, WALL_ROOM - room_behind(e, X, Y))
    v += WALL_VALUE * max(0.0, WALL_ROOM - room_behind(e, Y, X))
    return v


def evaluate(e, me: int, hp_me: float, hp_opp: float) -> float:
    X, Y = e.fighters[me], e.fighters[1 - me]
    v = (hp_opp - Y.hp) - (hp_me - X.hp)
    if e.done:
        if e.winner == me:
            v += KO_VALUE
        elif e.winner is not None:
            v -= KO_VALUE
    # Venom keeps ticking after the rollout ends.
    left = max(0, e.round_ticks - e.tick)
    v += VENOM_PER_TICK * (min(Y.venom_left, left) - min(X.venom_left, left))
    v += stamina_value(X) - stamina_value(Y)
    v += held_value(e, X, left) - held_value(e, Y, left)
    v += position_value(e, X, Y)
    if me == 0:
        gap = abs(Y.x - X.x) - max(reach(X, "punch_high", e.tick), reach(X, "kick_low", e.tick))
        v -= ENGAGE_VALUE * max(0.0, gap)
    return v


def rollout(e0, inputs: list[str], me: int = 0, horizon: int = HORIZON, counter=None) -> float:
    """Score of the exchange ``inputs`` start. ``counter``: fighter 1's rate
    of counter-striking a hidden wind-up of fighter 0, per ``counter_cell``
    (None: it follows ``reflex``)."""
    e = e0.clone()
    hp_me, hp_opp = e.fighters[me].hp, e.fighters[1 - me].hp
    e.step(inputs)
    return _play_out(e, me, hp_me, hp_opp, horizon, counter)


def _play_out(e, me: int, hp_me: float, hp_opp: float, ticks: int, counter) -> float:
    n = 0
    views = 0
    mass, value = 1.0, 0.0
    while not e.done and n < ticks:
        A, B = e.fighters
        if not A.queue and not B.queue:
            break
        if counter is not None:
            if masked(e, A):
                views += 1
                if not B.queue:
                    h = counter[counter_cell(views, abs(B.x - A.x) <= counter_reach(B, e.tick))]
                    answer = counter_strike(e, 1) if h >= COUNTER_MIN else None
                    if answer is not None:
                        branch = e.clone()
                        branch.step([reflex(branch, 0), answer])
                        value += mass * h * _play_out(branch, me, hp_me, hp_opp, ticks - n - 1, None)
                        mass *= 1.0 - h
            else:
                views = 0
        e.step([reflex(e, 0), reflex(e, 1)])
        n += 1
    return value + mass * evaluate(e, me, hp_me, hp_opp)


class World:
    """The fight as an engine state, rebuilt from each view. I am fighter 0."""

    def __init__(self, rules: dict, mine: Build, theirs: Build):
        self.e = Engine(rules, [mine, theirs])
        self.e.start_round((0.0, 1.0))
        # The view shows each fighter's next row; frames_left - offset is the
        # number of rows it has left until it is free, across all its
        # remaining phases (the SDK's conformance fixtures and the platform
        # matches agree, with offset 0). The offsets are still measured during
        # the match (``fight.FightBrain``): mine from my own move starts, the
        # opponent's from its last recovery row. Until the opponent's is
        # measured, mine stands in for it.
        self.offset_votes: list[dict[int, int]] = [{}, {}]
        self.last_daze: list[int | None] = [None, None]
        # The tick each fighter's venom stops (the view does not show it).
        self.venom_until: list[int | None] = [None, None]

    def frames_offset(self, side: int = 0) -> int:
        votes = self.offset_votes[side] or self.offset_votes[0]
        if not votes:
            return 0
        return max(votes, key=votes.get)

    def vote_offset(self, offset: int, side: int = 0) -> None:
        votes = self.offset_votes[side]
        votes[offset] = votes.get(offset, 0) + 1

    def new_round(self) -> None:
        self.last_daze = [None, None]
        self.venom_until = [None, None]

    def _load(self, f, v, tick: int, dealt: float, last_daze, age: int = 0, venom_until=None, venom_from: int = 0, side: int = 0) -> None:
        f.x = float(v.x)
        f.hp = float(v.hp)
        f.max_hp = float(v.max_hp)
        f.stamina = float(v.stamina)
        f.max_stamina = float(v.max_stamina)
        f.special_used = bool(v.special_used)
        f.last_attack = v.last_attack
        f.repeats = int(v.repeats)
        f.now = tick - 1
        f.dealt = dealt
        f.last_daze = last_daze
        f.blocking = v.action == "block"
        f.buff_until = {}
        f.crash_at = None
        f.charges, f.charge_source = 0, None
        # ``age``: ticks since the shown buffs were frozen (a masked wind-up).
        for name, left in (v.buffs or {}).items():
            if name in ("overdrive", "stone_skin"):
                if int(round(left)) - age <= 0:
                    continue
                f.buff_until[name] = tick + int(round(left)) - age
                if name == "overdrive":
                    f.crash_at = f.buff_until[name] - 1
            elif name in ("blink", "frenzy"):
                f.charges, f.charge_source = int(round(left)), name
        f.venom_left = max(0, venom_until - tick) if venom_until is not None else 0
        f.venom_from = venom_from if f.venom_left else None
        self._load_rows(f, v.action, v.phase, v.frames_left, tick, side)

    def _load_rows(self, f, action, phase, frames_left, tick: int, side: int = 0) -> None:
        f.first_active = False
        if phase is None:
            f.action = f.phase = f.move = None
            f.queue = []
            return
        # The view shows the row played next, so all ``left`` rows go in the
        # queue. The row just played is set to the same phase, except before a
        # first active row, where it was the last startup row (so the engine
        # checks the hit on the coming tick).
        left = max(1, int(frames_left if frames_left is not None else 1) - self.frames_offset(side))
        if phase in ("hitstun", "dazed"):
            f.action, f.phase, f.move = phase, phase, None
            f.queue = [(phase, phase)] * left
            return
        m = action
        if m not in STARTUP:
            f.action = f.phase = f.move = None
            f.queue = []
            return
        rec = f.recovery(m, tick)
        f.action, f.phase, f.move = m, phase, m
        f.move_repeat = 1.0 - REPEAT_STEP * min(f.repeats, REPEAT_MAX) if m in ATTACKS else 1.0
        # ``left`` covers the remaining phases. Split it with the move's active
        # and recovery lengths, keeping the total as shown (the recovery
        # estimate can be off, say from a part I did not see fitted).
        if phase == "startup":
            active = ACTIVE[m]
            su = max(1, left - active - rec)
            f.queue = [(m, "startup")] * su + [(m, "active")] * active + [(m, "recovery")] * max(0, left - su - active)
        elif phase == "active":
            active = min(ACTIVE[m], max(1, left - rec))
            if active >= ACTIVE[m] and STARTUP[m] > 0:
                f.phase = "startup"
            f.queue = [(m, "active")] * active + [(m, "recovery")] * (left - active)
        else:
            f.queue = [(m, "recovery")] * left

    def base(self, s, dealt: float, taken: float, opp_age: int = 0) -> Engine:
        """The engine state for view ``s``. ``opp_age``: views the opponent's
        frozen (masked) buffs have aged by."""
        e = self.e
        e.tick = int(s.tick)
        e.done = False
        e.winner = None
        if e.tick == 0:  # the platform's seat 0 starts on the left
            e.lead = int(s.me.x > s.opp.x)
        self._load(e.fighters[0], s.me, e.tick, dealt, self.last_daze[0], venom_until=self.venom_until[0], venom_from=1)
        self._load(e.fighters[1], s.opp, e.tick, taken, self.last_daze[1], age=opp_age, venom_until=self.venom_until[1], venom_from=0, side=1)
        return e

    def with_windup(self, base: Engine, s, move: str, elapsed: int) -> Engine | None:
        """``base`` with the opponent ``elapsed`` rows into a hidden ``move``,
        or None if that move would have been revealed by now."""
        e = base.clone()
        f = e.fighters[1]
        snap = s.opp
        reps = int(snap.repeats) + 1 if snap.last_attack == move else 0
        su = 1 if move in QUICK_MOVES and f.charges > 0 else STARTUP[move]
        rec = f.recovery(move, e.tick)
        # The view shows the next row, so a move with ``su`` startup rows is
        # masked for su - 1 views (startup rows 2..su), plus one (its first
        # active row) under after_hit. ``elapsed`` is how many have shown.
        reveal = 1 if e.intent_reveal == "after_hit" else 0
        if elapsed > su - 1 + reveal:
            return None
        f.stamina = max(0.0, float(snap.stamina) - f.cost(move))
        if move in ATTACKS or move in STRIKE_SPECIALS:
            f.repeats = reps
            f.last_attack = move
        if move not in ATTACKS:
            f.special_used = True
        if move in QUICK_MOVES and f.charges > 0 and su == 1:
            f.charges -= 1
        f.move = move
        f.move_repeat = 1.0 - REPEAT_STEP * min(reps, REPEAT_MAX) if move in ATTACKS else 1.0
        # ``elapsed`` startup rows have been played; the rest are queued.
        f.action, f.phase = move, "startup"
        f.queue = [(move, "startup")] * max(0, su - elapsed) + [(move, "active")] * ACTIVE[move] + [(move, "recovery")] * rec
        f.first_active = False
        return e
