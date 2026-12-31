# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The fight: one decision per tick.

The trained policy (``policy.py``) answers when it is there. The rest of this
module is the search it replaced, which plays when the policy cannot be
loaded or fails. If the search fails too, ``plain`` answers from the view
alone. Each layer is guarded by itself, so ``decide`` never raises.

Each tick the bot rebuilds the fight as an engine state (``search.World``)
and scores its answers by simulating the exchange each one starts
(``search.rollout``). Four cases:

1. My fighter is busy. The server ignores the answer, so send ``idle``.
2. Both fighters are free. Both choose at once, so this is a simultaneous
   zero-sum matrix game over the two fighters' inputs. Every cell is a
   rollout; the game is solved by regret matching+, and the bot shifts from
   the equilibrium mix toward a best response to the opponent's observed
   habits as evidence accumulates.
3. The opponent is winding up a hidden move. Its move is already chosen, so
   the answer is a best response to a posterior over the move: the
   opponent's own history of wind-ups at this distance, with moves it cannot
   afford, or whose startup has already run out, removed.
4. The opponent is busy with a move I can see (recovery, hitstun, a daze, a
   stance). One column: the best rollout.
"""

from __future__ import annotations

import math
import random
import time

from . import gearup, policy, search, solver
from .engine import ACTIVE, ATTACKS, QUICK_MOVES, STARTUP, VENOM_TICKS, Build
from .tables import Tables
from .tracker import NEUTRAL_ACTIONS, Tracker, bucket_of

# Exploitation: prior weight of the equilibrium in the opponent model, and the
# cap on how much of the play follows the best response.
OPP_PRIOR_WEIGHT = 8.0
EXPLOIT_CAP = 0.75
EXPLOIT_HALF = 15.0
BR_TEMPERATURE = 1.0
SOLVER_ITERATIONS = 150
WINDUP_PRIOR = 1.0
CACHE_SIZE = 4000
# Past this share of the deadline a decision stops adding options to its
# search. Decisions take under 60 ms on one laptop core; the guard is for a
# slower or shared host.
TIME_SHARE = 0.4
# The look-ahead: this many looks a tick, within this many ms, or this share of
# the tick's window if that is less. An answer that took LOOK_STALL_MS longer
# halves the time, and under LOOK_MS_LEAST the network plays alone.
LOOKS = 24
LOOK_MS = 60.0
LOOK_SHARE = 0.25
LOOK_STALL_MS = 40.0
LOOK_MS_LEAST = 5.0
# The policy is given up for the match after this many failures in a row.
POLICY_FAILURES = 5
# Error lines printed per match.
ERROR_LINES = 12


def plain(s, rng: random.Random) -> str:
    """An answer from the view alone, for when everything else has failed:
    walk in, strike when in reach, and block some of the strikes."""
    if s.me.phase is not None:
        return "idle"
    if s.distance > 0.98 * s.me.strike_range:
        return "move_in"
    if s.opp.action == "attack" and rng.random() < 0.5:
        return "block"
    moves = [m for m, cost in (("punch_high", 5), ("kick_low", 8), ("kick_low", 8), ("throw", 10)) if s.me.stamina >= cost]
    return rng.choice(moves) if moves else "move_out"


class FightBrain:
    def __init__(self, tables: Tables, seed: int = 0, deadline_ms: float = 250.0, use_policy: bool = True):
        self.t = tables
        self.budget = TIME_SHARE * deadline_ms / 1000.0
        self.started = 0.0
        self.stats_late = 0
        self.track = Tracker(tables)
        self.rng = random.Random(seed)
        self.last_choice = "idle"
        self.stats = {"busy": 0, "punish": 0, "read": 0, "neutral": 0, "exploit": 0, "policy": 0}
        self.my_effects: dict[str, float] = {}
        self.opp_effects: dict[str, float] = {}
        # (base stats, slots, parts won) of the opponent, set at fitting, to
        # find which parts it fitted from the attributes it shows.
        self.opp_gear: tuple | None = None
        self.world: search.World | None = None
        self.round = None
        self.cache: dict = {}
        # My next row as the next view should show it, after a move start:
        # (phase, rows left in the move), for measuring the frames_left offset.
        self.pending_row: tuple[str, int] | None = None
        self.prev = None
        self.counter = None
        self.policy = policy.load() if use_policy else None
        self.policy_failures = 0
        if self.policy is not None:
            self.policy.new_match(seed)
        self.look_ms = min(LOOK_MS, LOOK_SHARE * deadline_ms)
        self.looks = [0, 0]  # answers with a look-ahead, looks made
        self.errors: dict[str, int] = {}
        if use_policy and self.policy is None:
            self._error("policy", "not loaded")

    def _error(self, layer: str, what) -> None:
        """Count a failure of ``layer`` and print the first few of the match."""
        self.errors[layer] = self.errors.get(layer, 0) + 1
        if sum(self.errors.values()) <= ERROR_LINES:
            print(f"B3ERR {layer}: {what!r}")

    # ------------------------------------------------------------------
    def decide(self, s) -> str:
        self.started = time.perf_counter()
        try:
            self.track.observe(s)
        except Exception as exc:  # habits and damage totals: the policy keeps its own
            self._error("tracker", exc)
            self.track.prev = s
        try:
            self._sync_world(s)
        except Exception as exc:  # the engine state only the search needs
            self._error("world", exc)
        action = self._ask_policy(s) if self.policy is not None else None
        if action is None:
            try:
                action = self._decide(s)
            except Exception as exc:
                self._error("search", exc)
                action = plain(s, self.rng)
        try:
            self._note_choice(s, action)
        except Exception as exc:
            self._error("note", exc)
        self.last_choice = action
        self.prev = s
        return action

    def _ask_policy(self, s) -> str | None:
        """The trained policy's answer, or None to search instead for this
        tick. Several errors in a row turn the policy off for the match."""
        try:
            mix = self.policy.view(s, (self.my_effects, self.opp_effects))
            if mix is None:
                self.stats["busy"] += 1
                self.policy_failures = 0
                return "idle"
            mix = self._look_ahead() or mix
            action = policy.INPUTS[_sample(mix, self.rng)]
            self.policy.sent(action)
        except Exception as exc:  # the fight must go on
            self._error("policy", exc)
            self.policy_failures += 1
            if self.policy_failures >= POLICY_FAILURES:
                self.policy = None
            return None
        self.policy_failures = 0
        self.stats["policy"] += 1
        return action

    def _look_ahead(self) -> list[float] | None:
        """The policy's mix after playing the next ticks on, or None to keep
        it. On a host that stalls, the time for it halves until it is given up."""
        if self.look_ms < LOOK_MS_LEAST:
            return None
        start = time.perf_counter()
        try:
            mix, made = self.policy.look(LOOKS, self.look_ms)
        except Exception as exc:  # the network's own mix is there
            self._error("look", exc)
            self.look_ms = 0.0
            return None
        if 1000.0 * (time.perf_counter() - start) > self.look_ms + LOOK_STALL_MS:
            self.look_ms /= 2
        if made:
            self.looks[0] += 1
            self.looks[1] += made
        return mix

    def _sync_world(self, s) -> None:
        if self.world is None:
            if self.opp_gear is not None:
                stats, slots, parts = self.opp_gear
                fitted = gearup.infer_fitting(stats, slots, parts, dict(s.opp.attrs), self.t.attr_range)
                if fitted is not None:
                    self.opp_effects = _effects(fitted)
            mine = Build(s.me.body, s.me.special, dict(s.me.attrs), dict(self.my_effects))
            theirs = Build(s.opp.body, s.opp.special, dict(s.opp.attrs), dict(self.opp_effects))
            self.world = search.World(self.t.raw, mine, theirs)
        p = self.prev
        if p is None or s.round != p.round or s.tick < p.tick:
            self.world.new_round()
            self.cache.clear()
            p = None
        if p is not None:
            # Calibrate what frames_left counts, from my own move starts.
            pending = self.pending_row
            if pending is not None and p.me.phase is None and s.me.phase == pending[0] and s.me.frames_left is not None:
                self.world.vote_offset(int(s.me.frames_left) - pending[1])
            # And the opponent's, from its last recovery row: the view before
            # it is free shows one row left.
            if p.opp.phase == "recovery" and s.opp.phase is None and p.opp.frames_left is not None and s.tick == p.tick + 1:
                self.world.vote_offset(int(p.opp.frames_left) - 1, side=1)
            # A daze set on tick t fills rows t+1.., so it first shows (as
            # the next row) in the view for tick t+1.
            for i, (now, before) in enumerate(((s.me, p.me), (s.opp, p.opp))):
                if now.phase == "dazed" and before.phase != "dazed":
                    self.world.last_daze[i] = s.tick - 1
            # Venom lands unless blocked (whoever was or is busy with a move did
            # not block) and ticks from that tick for VENOM_TICKS; the view does
            # not show it.
            for i, (now, before, attacker) in enumerate(((s.me, p.me, s.opp), (s.opp, p.opp, s.me))):
                if (
                    attacker.special == "venom"
                    and attacker.last_attack == "venom"
                    and before.hp - now.hp > 1.05
                    and (
                        (attacker.action == "venom" and (before.phase is not None or now.phase in ("hitstun", "active", "recovery")))
                        or (attacker.action == "hitstun" and now.phase == "hitstun")
                    )
                ):
                    self.world.venom_until[i] = s.tick - 1 + VENOM_TICKS
        self.pending_row = None

    def _note_choice(self, s, action: str) -> None:
        if s.me.phase is not None:
            return
        move = s.me.special if action == "special" else action
        if move in STARTUP:
            buffs = s.me.buffs or {}
            charges = int(round(buffs.get("blink", 0) or buffs.get("frenzy", 0)))
            su = 1 if move in QUICK_MOVES and charges > 0 else STARTUP[move]
            rec = self.world.e.fighters[0].recovery(move, int(s.tick))
            rows = ["startup"] * su + ["active"] * ACTIVE[move] + ["recovery"] * rec
            # rows[0] is played on this tick; the next view shows rows[1], with
            # the rest of the move left.
            if len(rows) > 1:
                self.pending_row = (rows[1], len(rows) - 1)

    def _decide(self, s) -> str:
        if s.me.phase is not None:
            self.stats["busy"] += 1
            return "idle"
        self.counter = self._counters()
        masked = s.opp.action == "attack"
        age = self.track.windup_elapsed(s) if masked else 0
        base = self.world.base(s, self.track.dealt, self.track.taken, opp_age=age)
        opp = s.opp
        if opp.phase is None:
            self.stats["neutral"] += 1
            return self._neutral(s, base)
        if opp.action == "attack":
            self.stats["read"] += 1
            return self._read_windup(s, base)
        self.stats["punish"] += 1
        return self._best(base, [(1.0, base)])

    # ------------------------------------------------------------------
    def _counters(self) -> tuple | None:
        """The opponent's counter-strike rate per ``search.counter_cell``, or
        None until it has struck at a hidden wind-up of mine."""
        cells = self.track.counter_counts
        if not any(a for a, _ in cells):
            return None
        return tuple(round(a / (n + search.COUNTER_PRIOR_WEIGHT), 2) for a, n in cells)

    def _late(self) -> bool:
        if time.perf_counter() - self.started > self.budget:
            self.stats_late += 1
            return True
        return False

    def _best(self, base, worlds) -> str:
        rows = search.options(base.fighters[0])
        best, best_value = "idle", -math.inf
        for i, a in enumerate(rows):
            if i and self._late():
                break
            value = sum(w * search.rollout(e, [a, "idle"], counter=self.counter) for w, e in worlds)
            if value > best_value + 1e-9:
                best, best_value = a, value
        return best

    def windup_posterior(self, s) -> dict[str, float]:
        tr = self.track
        e = tr.windup_elapsed(s)
        counts = tr.windup_counts[tr.opp_windup_bucket]
        opp = s.opp
        f = self.world.e.fighters[1]
        candidates = list(ATTACKS)
        if not opp.special_used:
            candidates.append(opp.special)
        post: dict[str, float] = {}
        for m in candidates:
            if m not in STARTUP or opp.stamina < f.cost(m):
                continue
            post[m] = counts.get(m, 0.0) + WINDUP_PRIOR
        total = sum(post.values())
        return {k: v / total for k, v in post.items()} if total > 0 else {}

    def _read_windup(self, s, base) -> str:
        post = self.windup_posterior(s)
        elapsed = self.track.windup_elapsed(s)
        worlds = []
        for m, p in post.items():
            e = self.world.with_windup(base, s, m, elapsed)
            if e is not None:
                worlds.append((p, e))
        if not worlds:
            return self._best(base, [(1.0, base)])
        total = sum(w for w, _ in worlds)
        return self._best(base, [(w / total, e) for w, e in worlds])

    # ------------------------------------------------------------------
    def neutral_matrix(self, base) -> tuple[list[str], list[str], list[list[float]]]:
        rows = search.options(base.fighters[0])
        cols = search.options(base.fighters[1])
        matrix = []
        for a in rows:
            if matrix and self._late():
                break
            matrix.append([search.rollout(base, [a, b], counter=self.counter) for b in cols])
        return rows[: len(matrix)], cols, matrix

    def _signature(self, base) -> tuple:
        # Near the end of the round a rollout can reach the time-out, which
        # the damage totals decide, so the key holds both.
        left = base.round_ticks - base.tick
        near = left <= search.HORIZON + 2
        out = [left if near else -1, self.counter]
        if near:
            out.extend(round(f.dealt, 1) for f in base.fighters)
        for f in base.fighters:
            out.extend(
                (
                    round(f.x, 3),
                    round(f.hp, 1),
                    round(f.stamina, 1),
                    f.special_used,
                    f.last_attack,
                    min(f.repeats, 3),
                    f.charges,
                    tuple(sorted((k, v - base.tick) for k, v in f.buff_until.items() if v > base.tick)),
                    f.last_daze is not None and base.tick - f.last_daze < 150,
                    f.venom_left,
                )
            )
        return tuple(out)

    def _neutral(self, s, base) -> str:
        key = self._signature(base)
        hit = self.cache.get(key)
        if hit is None:
            rows, cols, matrix = self.neutral_matrix(base)
            sr, sc, _ = solver.solve(matrix, SOLVER_ITERATIONS)
            hit = (rows, cols, matrix, sr, sc)
            # A matrix cut short by the time guard is not kept.
            if len(self.cache) < CACHE_SIZE and len(rows) == len(search.options(base.fighters[0])):
                self.cache[key] = hit
        rows, cols, matrix, sr, sc = hit
        q, n = self._opponent_mix(s, cols, sc)
        beta = min(EXPLOIT_CAP, n / (n + EXPLOIT_HALF))
        if self.rng.random() < beta:
            self.stats["exploit"] += 1
            values = solver.best_response(matrix, q)
            top = max(values)
            weights = [math.exp((v - top) / BR_TEMPERATURE) for v in values]
            return rows[_sample(weights, self.rng)]
        return rows[_sample(sr, self.rng)]

    def _opponent_mix(self, s, cols: list[str], equilibrium: list[float]) -> tuple[list[float], float]:
        """The opponent's predicted mix over ``cols``: its observed neutral habits,
        shrunk toward the equilibrium column strategy."""
        tr = self.track
        reach = max(m.reach(s.opp.strike_range) for m in self.t.moves.values())
        b = bucket_of(s.distance, max(1e-6, reach))
        counts = tr.neutral_counts[b]
        n = sum(counts.values())
        if n <= 0:
            return equilibrium, 0.0
        attack_cols = [i for i, c in enumerate(cols) if c not in NEUTRAL_ACTIONS]
        windups = tr.windup_counts[tr.windup_band(s.distance, s.opp.strike_range)]
        observed = [0.0] * len(cols)
        for i, c in enumerate(cols):
            if c in ("idle", "move_in", "move_out", "block"):
                observed[i] = counts.get(c, 0.0)
        if attack_cols:
            weights = []
            for i in attack_cols:
                move_id = s.opp.special if cols[i] == "special" else cols[i]
                weights.append(windups.get(move_id, 0.0) + 0.5)
            total_w = sum(weights)
            for i, w in zip(attack_cols, weights):
                observed[i] = counts.get("attack", 0.0) * w / total_w
        total = sum(observed)
        if total <= 0:
            return equilibrium, 0.0
        mix = [(observed[i] + OPP_PRIOR_WEIGHT * equilibrium[i]) / (total + OPP_PRIOR_WEIGHT) for i in range(len(cols))]
        return mix, total


def _effects(parts) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in parts:
        for key, amount in (part.get("effects") or {}).items():
            out[key] = out.get(key, 0.0) + float(amount)
    return out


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
