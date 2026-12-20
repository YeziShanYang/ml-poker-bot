# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The fight: one decision per tick.

Each tick falls in one of four cases, checked in order:

1. My fighter is busy. The server ignores the answer, so send ``idle``.
2. The opponent is stuck (recovery, hitstun, dazed, or a revealed move past
   its hit). Punish with the most damaging move that lands before it is free.
3. The opponent is winding up a hidden move. Its move is already chosen, so
   this is a best response to a posterior over its move: the prior is the
   opponent's own history of wind-ups at this distance, and moves whose
   startup has already run out without a reveal are ruled out. Each answer
   (block, step out, strike first, throw, ...) is scored against every move
   it could be, by timing and range.
4. Both fighters are free. Both choose at once, so this is a simultaneous
   zero-sum matrix game over the ten actions. The matrix is built from frame
   data and ranges, solved by regret matching+, and the bot then shifts from
   the equilibrium mix toward a best response to the opponent's observed
   habits as evidence accumulates.

All values are in hit points (damage dealt minus damage taken, with small
terms for spacing, stamina and the round clock).
"""

from __future__ import annotations

import math
import random

from . import solver
from .tables import ATTACKS, Move, Tables
from .tracker import NEUTRAL_ACTIONS, Tracker, bucket_of

# Spacing value, as a share of a typical hit: standing where I can hit and the
# opponent cannot.
SPACING_SHARE = 0.18
# Cost of standing out of my own range, per reach-length of gap, in typical hits.
ENGAGE_SHARE = 0.1
# Share of a typical hit a fighter gains by landing one (the follow-up).
HITSTUN_SHARE = 0.25
# How likely the opponent is to punish a whiff it could punish.
PUNISH_RATE = 0.6
# A KO is worth this share of the target's max HP on top of the damage.
KO_SHARE = 0.3
# Stamina: value of one point, and the floor under which a fighter risks a daze.
STAMINA_VALUE = 0.15
STAMINA_FLOOR_SHARE = 0.15
# Cost of a whiff per second of the move's duration, in typical hits.
WHIFF_SHARE = 0.5
# Share of the special's value kept in reserve: using it now forgoes using it later.
SPECIAL_RESERVE = 0.5
# Cost of a block against nothing (a tick of stamina regeneration), in typical hits.
BLOCK_IDLE_SHARE = 0.03
# Value of a power-up special, in typical hits.
POWER_UP_HITS = 0.8
# Exploitation: prior weight of the equilibrium in the opponent model, and the
# cap on how much of the play follows the best response.
OPP_PRIOR_WEIGHT = 8.0
EXPLOIT_CAP = 0.75
EXPLOIT_HALF = 15.0
BR_TEMPERATURE = 0.6
SOLVER_ITERATIONS = 120
WINDUP_PRIOR = 1.0


class Side:
    """One fighter as the model sees it."""

    __slots__ = ("f", "room", "startup", "dmg_mult", "special")

    def __init__(self, fighter, room: float, startup: dict, dmg_mult: float, special: Move | None):
        self.f = fighter
        self.room = room
        self.startup = startup
        self.dmg_mult = dmg_mult
        self.special = special

    def hit_time(self, move: Move) -> int:
        stat = self.startup.get(move.id)
        s = stat.mean if stat is not None else move.startup
        return max(1, int(round(s)) + 1)

    def damage(self, move: Move, t: Tables) -> float:
        repeat = 1.0
        if self.f.last_attack == move.id and self.f.repeats:
            repeat = max(0.3, 1.0 - t.repeat_penalty * self.f.repeats)
        return move.damage * self.dmg_mult * repeat

    def affordable(self, move: Move) -> bool:
        return self.f.stamina >= move.stamina

    def options(self, t: Tables) -> list[str]:
        acts = ["idle", "move_in", "move_out", "block"]
        for m in ATTACKS:
            if self.affordable(t.moves[m]):
                acts.append(m)
        if self.special is not None and not self.f.special_used and self.affordable(self.special):
            acts.append("special")
        return acts

    def move_for(self, action: str, t: Tables) -> Move | None:
        if action == "special":
            return self.special
        return t.moves.get(action)

    def max_reach(self, t: Tables) -> float:
        reaches = [t.moves[m].reach(self.f.strike_range) for m in ATTACKS if self.affordable(t.moves[m])]
        return max(reaches) if reaches else 0.0


class FightBrain:
    def __init__(self, tables: Tables, seed: int = 0):
        self.t = tables
        self.track = Tracker(tables)
        self.rng = random.Random(seed)
        typical = [m.damage for m in tables.moves.values()]
        self.typical_listed = sum(typical) / len(typical)
        self.last_choice = "idle"
        self.stats = {"busy": 0, "punish": 0, "read": 0, "neutral": 0, "exploit": 0}

    # ------------------------------------------------------------------
    def decide(self, s) -> str:
        self.track.observe(s)
        action = self._decide(s)
        self.last_choice = action
        return action

    def _decide(self, s) -> str:
        me, opp = s.me, s.opp
        if me.phase is not None:
            self.stats["busy"] += 1
            return "idle"
        A = self._side(s, mine=True)
        B = self._side(s, mine=False)
        ctx = self._context(s, A, B)
        if opp.phase in ("recovery", "hitstun", "dazed") or (opp.phase == "active" and opp.action != "attack"):
            choice = self._punish(s, A, B, ctx)
            if choice is not None:
                self.stats["punish"] += 1
                return choice
        if opp.phase == "startup":
            self.stats["read"] += 1
            return self._read_windup(s, A, B, ctx)
        self.stats["neutral"] += 1
        return self._neutral(s, A, B, ctx)

    # ------------------------------------------------------------------
    def _side(self, s, mine: bool) -> Side:
        f = s.me if mine else s.opp
        left, right = s.walls[0], s.walls[-1]
        # facing is from my point of view: 1 means the opponent is to my right.
        my_back_left = s.facing > 0
        if mine:
            room = f.x - left if my_back_left else right - f.x
        else:
            room = right - f.x if my_back_left else f.x - left
        startup = self.track.my_startup if mine else self.track.opp_startup
        mult = self.track.my_dmg.mean if mine else self.track.opp_dmg.mean
        return Side(f, max(0.0, room), startup, mult, self.t.special(f.special))

    def _context(self, s, A: Side, B: Side) -> dict:
        typical = self.typical_listed * 0.5 * (A.dmg_mult + B.dmg_mult)
        ticks_left = max(1, self.t.round_ticks - s.tick)
        if self.t.timeout_tiebreak == "damage":
            lead = self.track.dealt - self.track.taken
        else:
            lead = (s.me.hp / max(1.0, s.me.max_hp) - s.opp.hp / max(1.0, s.opp.max_hp)) * 0.5 * (
                s.me.max_hp + s.opp.max_hp
            )
        w_off, w_def, urgency = 1.0, 1.0, 0.0
        if ticks_left < 150:
            if lead > 0:
                w_def = 1.0 + min(0.8, lead / max(1.0, typical) * 0.2)
            elif lead < 0:
                w_off = 1.0 + min(0.8, -lead / max(1.0, typical) * 0.2)
                urgency = min(2.0, -lead / max(1.0, typical) * 30.0 / ticks_left) * typical * 0.3
        return {"typical": typical, "w_off": w_off, "w_def": w_def, "urgency": urgency}

    def _dealt(self, attacker: Side, target: Side, move: Move, ctx: dict) -> float:
        dmg = attacker.damage(move, self.t)
        if dmg >= target.f.hp:
            dmg = target.f.hp + KO_SHARE * target.f.max_hp
        return dmg

    def _stamina_cost(self, side: Side, move: Move | None) -> float:
        if move is None:
            return 0.0
        left = side.f.stamina - move.stamina
        cost = move.stamina * STAMINA_VALUE
        if left < STAMINA_FLOOR_SHARE * side.f.max_stamina:
            cost += move.stamina * STAMINA_VALUE * 2.0
        return cost

    def _punish_value(self, attacker: Side, target: Side, window: int, distance: float, ctx: dict) -> float:
        """Damage ``attacker`` can land on a target stuck for ``window`` resolutions."""
        best = 0.0
        for m_id in ATTACKS:
            m = self.t.moves[m_id]
            if not attacker.affordable(m):
                continue
            if distance <= m.reach(attacker.f.strike_range) and attacker.hit_time(m) <= window:
                best = max(best, self._dealt(attacker, target, m, ctx))
        return best

    # ------------------------------------------------------------------
    # Case 2: punish
    def _punish(self, s, A: Side, B: Side, ctx: dict) -> str | None:
        opp = s.opp
        window = int(opp.frames_left or 0)
        opp_move = self.t.move(opp.action)
        if opp.phase == "active" and opp_move is not None:
            if opp_move.is_stance:
                # A counter or shield is up: do not strike into it.
                throw = self.t.moves["throw"]
                if A.affordable(throw) and s.distance <= throw.reach(A.f.strike_range):
                    return "throw"
                return "move_out" if A.room > A.f.move_rate else "block"
            window += opp_move.recovery
        if window <= 0:
            return None
        best, best_value = None, 0.0
        options = list(ATTACKS)
        if A.special is not None and A.special.is_strike and not A.f.special_used:
            options.append("special")
        for action in options:
            m = A.move_for(action, self.t)
            if m is None or not A.affordable(m):
                continue
            if s.distance > m.reach(A.f.strike_range) or A.hit_time(m) > window:
                continue
            value = self._dealt(A, B, m, ctx) - self._stamina_cost(A, m)
            if value > best_value:
                best, best_value = action, value
        if best is not None:
            return best
        # Nothing lands from here: walk in if a kick still lands in time.
        if A.f.move_rate > 0:
            for m_id in ("kick_low", "punch_high", "kick_high"):
                m = self.t.moves[m_id]
                gap = s.distance - m.reach(A.f.strike_range)
                if gap <= 0 or not A.affordable(m):
                    continue
                steps = math.ceil(gap / A.f.move_rate)
                if steps + A.hit_time(m) <= window:
                    return "move_in"
        return None

    # ------------------------------------------------------------------
    # Case 3: read a hidden wind-up
    def windup_posterior(self, s, B: Side) -> dict[str, float]:
        tr = self.track
        e = tr.windup_elapsed(s)
        counts = tr.windup_counts[tr.opp_windup_bucket]
        stamina = tr.opp_windup_stamina if tr.opp_windup_start is not None else s.opp.stamina
        special_used = tr.opp_windup_special_used if tr.opp_windup_start is not None else s.opp.special_used
        candidates = list(ATTACKS)
        if B.special is not None and not special_used:
            candidates.append(B.special.id)
        post: dict[str, float] = {}
        for m_id in candidates:
            m = self.t.move(m_id)
            if m is None:
                continue
            weight = counts.get(m_id, 0.0) + WINDUP_PRIOR
            if stamina < m.stamina:
                weight *= 0.05
            # Ruled out if its startup has already run out without a reveal.
            expected = B.startup[m_id].mean if m_id in B.startup else m.startup
            if e > expected + tr.reveal_offset + 1.5:
                weight *= 0.02
            post[m_id] = weight
        total = sum(post.values())
        if total <= 0:
            return {m: 1.0 / len(ATTACKS) for m in ATTACKS}
        return {k: v / total for k, v in post.items()}

    def _read_windup(self, s, A: Side, B: Side, ctx: dict) -> str:
        post = self.windup_posterior(s, B)
        e = self.track.windup_elapsed(s)
        d = s.distance
        best, best_value = "block", -math.inf
        for action in A.options(self.t):
            value = 0.0
            for m_id, p in post.items():
                m = self.t.move(m_id)
                if m is None:
                    continue
                stat = B.startup.get(m_id)
                true_startup = stat.mean if stat is not None else m.startup
                t_hit = max(1, int(round(true_startup - e + 1)))
                value += p * self._answer_value(action, m, t_hit, d, A, B, ctx)
            value -= self._stamina_cost(A, A.move_for(action, self.t))
            if value > best_value + 1e-9:
                best, best_value = action, value
        return best

    def _answer_value(self, action: str, m: Move, t_hit: int, d: float, A: Side, B: Side, ctx: dict) -> float:
        """My value from ``action`` against a committed opponent move ``m`` that hits in ``t_hit``."""
        w_off, w_def = ctx["w_off"], ctx["w_def"]
        reach_b = m.reach(B.f.strike_range)
        if m.kind == "utility" and not m.is_throw:
            # A power-up or a stance: nothing hits me. Striking into a stance is bad.
            if m.is_stance:
                return -0.5 * ctx["typical"] if action in ATTACKS and action != "throw" else 0.0
            return -POWER_UP_HITS * ctx["typical"] * 0.5
        their_hit = B.damage(m, self.t)
        whiff_window = m.active + m.recovery
        if action == "block":
            if m.is_throw:
                return -w_def * their_hit if d <= reach_b else w_off * PUNISH_RATE * self._punish_value(A, B, whiff_window, d, ctx)
            if d <= reach_b:
                chip = their_hit * self.track.chip.mean
                return -w_def * chip + w_off * PUNISH_RATE * self._punish_value(A, B, m.recovery, d, ctx)
            return w_off * PUNISH_RATE * self._punish_value(A, B, whiff_window, d, ctx)
        if action in ("idle", "move_in", "move_out"):
            if action == "move_out":
                d_t = d + min(A.f.move_rate * t_hit, A.room)
            elif action == "move_in":
                d_t = max(self.t.min_separation, d - A.f.move_rate * t_hit)
            else:
                d_t = d
            if d_t <= reach_b:
                return -w_def * their_hit
            return w_off * PUNISH_RATE * self._punish_value(A, B, whiff_window, d_t, ctx)
        mine = A.move_for(action, self.t)
        if mine is None:
            return -w_def * their_hit if d <= reach_b else 0.0
        if mine.kind == "utility":
            if mine.is_stance:
                if m.is_throw:
                    return -w_def * their_hit if d <= reach_b else 0.0
                return w_off * 0.5 * their_hit if d <= reach_b else 0.0
            return POWER_UP_HITS * ctx["typical"] * 0.5 - (w_def * their_hit if d <= reach_b else 0.0)
        h = A.hit_time(mine)
        my_lands = d <= mine.reach(A.f.strike_range)
        their_lands = d <= reach_b
        my_hit = self._dealt(A, B, mine, ctx)
        if my_lands and (h < t_hit or not their_lands):
            return w_off * (my_hit + HITSTUN_SHARE * ctx["typical"])
        if their_lands and (t_hit < h or not my_lands):
            return -w_def * (their_hit + HITSTUN_SHARE * ctx["typical"])
        if my_lands and their_lands:  # same tick
            if mine.is_throw and not m.is_throw:
                return -w_def * their_hit
            if m.is_throw and not mine.is_throw:
                return w_off * my_hit
            if mine.is_throw and m.is_throw:
                return 0.0
            return w_off * my_hit - w_def * their_hit
        return 0.0

    # ------------------------------------------------------------------
    # Case 4: neutral, a simultaneous matrix game
    def neutral_matrix(self, s, A: Side, B: Side, ctx: dict) -> tuple[list[str], list[str], list[list[float]]]:
        rows = A.options(self.t)
        cols = B.options(self.t)
        matrix = [[self._exchange(a, b, s.distance, A, B, ctx) for b in cols] for a in rows]
        return rows, cols, matrix

    def _neutral(self, s, A: Side, B: Side, ctx: dict) -> str:
        rows, cols, matrix = self.neutral_matrix(s, A, B, ctx)
        sr, sc, _ = solver.solve(matrix, SOLVER_ITERATIONS)
        q, n = self._opponent_mix(s, B, cols, sc)
        beta = min(EXPLOIT_CAP, n / (n + EXPLOIT_HALF))
        if self.rng.random() < beta:
            self.stats["exploit"] += 1
            values = solver.best_response(matrix, q)
            top = max(values)
            weights = [math.exp((v - top) / BR_TEMPERATURE) for v in values]
            return rows[_sample(weights, self.rng)]
        return rows[_sample(sr, self.rng)]

    def _opponent_mix(self, s, B: Side, cols: list[str], equilibrium: list[float]) -> tuple[list[float], float]:
        """The opponent's predicted mix over ``cols``: its observed neutral habits,
        shrunk toward the equilibrium column strategy."""
        tr = self.track
        b = bucket_of(s.distance, max(1e-6, B.max_reach(self.t)))
        counts = tr.neutral_counts[b]
        n = sum(counts.values())
        if n <= 0:
            return equilibrium, 0.0
        attack_cols = [i for i, c in enumerate(cols) if c not in ("idle", "move_in", "move_out", "block")]
        windups = tr.windup_counts[b]
        observed = [0.0] * len(cols)
        for i, c in enumerate(cols):
            if c in ("idle", "move_in", "move_out", "block"):
                observed[i] = counts.get(c, 0.0)
        if attack_cols:
            weights = []
            for i in attack_cols:
                move_id = B.special.id if cols[i] == "special" and B.special else cols[i]
                weights.append(windups.get(move_id, 0.0) + 0.5)
            total_w = sum(weights)
            for i, w in zip(attack_cols, weights):
                observed[i] = counts.get("attack", 0.0) * w / total_w
        total = sum(observed)
        if total <= 0:
            return equilibrium, 0.0
        mix = [(observed[i] + OPP_PRIOR_WEIGHT * equilibrium[i]) / (total + OPP_PRIOR_WEIGHT) for i in range(len(cols))]
        return mix, total

    def _exchange(self, a: str, b: str, d: float, A: Side, B: Side, ctx: dict) -> float:
        """My value when I start ``a`` and the opponent starts ``b`` on the same tick."""
        t = self.t
        ma, mb = A.move_for(a, t), B.move_for(b, t)
        atk_a = ma is not None and ma.kind != "utility"
        atk_b = mb is not None and mb.kind != "utility"
        value = -self._stamina_cost(A, ma) + self._stamina_cost(B, mb)
        value -= self._special_cost(A, a, ctx) - self._special_cost(B, b, ctx)
        value += self._utility_value(ma, mb, d, A, B, ctx) - self._utility_value(mb, ma, d, B, A, ctx)
        value += self._spacing(self._step(d, a, b, A, B, 1), A, B, ctx)
        if not atk_a and not atk_b:
            if a in ("idle", "block", "move_out") and b in ("idle", "block", "move_out"):
                value -= ctx["urgency"]
            # Blocking with nothing to block costs the stamina an idle tick regains.
            value -= BLOCK_IDLE_SHARE * ctx["typical"] * ((a == "block") - (b == "block"))
            return value
        if atk_a and not atk_b:
            return value + self._one_attacks(ma, b, a, d, A, B, ctx, sign=1.0)
        if atk_b and not atk_a:
            return value - self._one_attacks(mb, a, b, d, B, A, ctx, sign=-1.0)
        return value + self._both_attack(ma, mb, d, A, B, ctx)

    def _special_cost(self, side: Side, action: str, ctx: dict) -> float:
        """The special is once per round: spending it gives up its later use."""
        if action != "special" or side.special is None:
            return 0.0
        if side.special.kind == "utility":
            return SPECIAL_RESERVE * POWER_UP_HITS * ctx["typical"]
        return SPECIAL_RESERVE * side.damage(side.special, self.t)

    def _utility_value(self, mine, theirs, d, X: Side, Y: Side, ctx) -> float:
        if mine is None or mine.kind != "utility":
            return 0.0
        if mine.is_stance:
            if theirs is not None and theirs.is_strike and d <= theirs.reach(Y.f.strike_range):
                return 0.5 * Y.damage(theirs, self.t) + Y.damage(theirs, self.t)  # reflect, and no hit taken
            return -0.2 * ctx["typical"]
        return POWER_UP_HITS * ctx["typical"] * 0.5

    def _step(self, d: float, a: str, b: str, A: Side, B: Side, ticks: int) -> float:
        delta = 0.0
        for action, side in ((a, A), (b, B)):
            if action == "move_in":
                delta -= side.f.move_rate * ticks
            elif action == "move_out":
                delta += min(side.f.move_rate * ticks, side.room)
        return min(self.t.arena_width, max(self.t.min_separation, d + delta))

    def _spacing(self, d: float, A: Side, B: Side, ctx: dict) -> float:
        ra, rb = A.max_reach(self.t), B.max_reach(self.t)
        k = SPACING_SHARE * ctx["typical"]
        value = 0.0
        if ra > rb + 0.05:
            if rb < d <= ra:
                value += k
            elif d <= rb:
                value -= 0.3 * k
            else:
                value -= 0.2 * k
        elif rb > ra + 0.05:
            if ra < d <= rb:
                value -= k
            elif d <= ra:
                value += 0.3 * k
        # Engagement: standing out of my own range wins nothing on the clock.
        # This term is mine only (the matrix is my utility), so it makes me
        # walk in rather than wait for a draw.
        if ra > 0 and d > ra:
            value -= ENGAGE_SHARE * ctx["typical"] * min(3.0, (d - ra) / ra)
        if A.room < A.f.move_rate * 2:
            value -= 0.2 * k
        if B.room < B.f.move_rate * 2:
            value += 0.2 * k
        return value

    def _one_attacks(self, m: Move, other: str, own: str, d: float, X: Side, Y: Side, ctx: dict, sign: float) -> float:
        """X attacks with ``m`` while Y does ``other`` (a movement, block or idle).
        Returns X's value; the caller flips the sign for the opponent."""
        w_hit = ctx["w_off"] if sign > 0 else ctx["w_def"]
        w_taken = ctx["w_def"] if sign > 0 else ctx["w_off"]
        h = X.hit_time(m)
        if other == "move_in":
            d_h = max(self.t.min_separation, d - Y.f.move_rate * h)
        elif other == "move_out":
            d_h = d + min(Y.f.move_rate * h, Y.room)
        else:
            d_h = d
        reach = m.reach(X.f.strike_range)
        hit = self._dealt(X, Y, m, ctx)
        if d_h <= reach:
            if other == "block" and not m.is_throw:
                chip = X.damage(m, self.t) * self.track.chip.mean
                # Blocked: chip for X, and Y may punish X's recovery.
                return w_hit * chip - w_taken * PUNISH_RATE * 0.5 * self._punish_value(Y, X, m.recovery, d_h, ctx)
            return w_hit * (hit + HITSTUN_SHARE * ctx["typical"])
        # Whiff: Y may punish X's active and recovery ticks, and X has spent
        # the move's whole duration doing nothing useful.
        punish = PUNISH_RATE * self._punish_value(Y, X, m.active + m.recovery, d_h, ctx)
        return -w_taken * punish - WHIFF_SHARE * ctx["typical"] * m.total / 10.0

    def _both_attack(self, ma: Move, mb: Move, d: float, A: Side, B: Side, ctx: dict) -> float:
        ha, hb = A.hit_time(ma), B.hit_time(mb)
        la = d <= ma.reach(A.f.strike_range)
        lb = d <= mb.reach(B.f.strike_range)
        hit_a = self._dealt(A, B, ma, ctx)
        hit_b = self._dealt(B, A, mb, ctx)
        bonus = HITSTUN_SHARE * ctx["typical"]
        if la and (not lb or ha < hb):
            return ctx["w_off"] * (hit_a + bonus)
        if lb and (not la or hb < ha):
            return -ctx["w_def"] * (hit_b + bonus)
        if la and lb:
            if ma.is_throw and not mb.is_throw:
                return -ctx["w_def"] * hit_b
            if mb.is_throw and not ma.is_throw:
                return ctx["w_off"] * hit_a
            if ma.is_throw and mb.is_throw:
                return 0.0
            return ctx["w_off"] * hit_a - ctx["w_def"] * hit_b
        # Both whiff: whoever recovers first gets a small edge.
        return 0.2 * ctx["typical"] * (1 if ma.total < mb.total else -1 if mb.total < ma.total else 0)


def _sample(weights: list[float], rng: random.Random) -> int:
    total = sum(weights)
    if total <= 0:
        return 0
    r = rng.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if r <= acc:
            return i
    return len(weights) - 1


__all__ = ["FightBrain", "NEUTRAL_ACTIONS"]
