# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""What the bot learns during a match, from one fight state to the next.

Nothing here reads hidden information: every update compares the state just
received with the one before it.

- Timing. How many states a move spends in startup, for each side, measured
  rather than trusted from the table (frame counts may scale with speed, and
  the reveal rule shifts what the opponent's wind-up looks like).
- Damage. Realised damage per listed damage point, for each side, from HP
  drops on the tick a move is active.
- The opponent's habits. Which move it winds up at each distance, and what it
  does from neutral (idle, step in, step out, block, attack).
- The round score. Damage dealt and taken, for the time-out tiebreak.
"""

from __future__ import annotations

from .search import COUNTER_MOVES, COUNTER_VIEWS, counter_cell
from .tables import ATTACKS, Tables

# Moves whose wind-up the other fighter sees hidden. The stances (counter,
# bulwark) start active and are not hidden.
STRIKE_IDS = ("punch_high", "kick_low", "kick_high", "uppercut", "throw", "lance", "venom", "dash_strike", "quake")
REACT_EDGES = (0.95, 1.06, 1.2, 1.6)
REACTIONS = ("attack", "move_out", "block", "idle", "move_in")
# An HP drop this small is a venom tick, not a strike.
VENOM_TICK_DROP = 1.05

NEUTRAL_ACTIONS = ("idle", "move_in", "move_out", "block", "attack")
BUCKETS = 3  # close, mid, far
EPS_MOVE = 1e-3
# A free fighter's stamina drop that means it held a block (0.3 a tick); a
# larger drop is a special's cost.
BLOCK_DROP = (0.05, 1.0)


def bucket_of(distance: float, reach: float) -> int:
    if distance <= reach * 1.05:
        return 0
    if distance <= reach * 1.8:
        return 1
    return 2


# Wind-ups are counted in finer bands: one per strike's reach (as a multiple
# of strike_range), so the counts separate "a punch reaches" from "only the
# kicks do". On recorded 1.3 matches a fighter starting a strike from neutral
# picks the one that reaches from there most of the time (80-86% punches
# inside punch reach, 71-77% low kicks out to the low kick's reach, 73% high
# kicks out to the high kick's), where the old close bucket mixed all three.
# Reach multiples closer than this are one band.
WINDUP_BAND_MERGE = 0.06
# Beyond this multiple nothing reaches without walking in.
WINDUP_FAR = 1.6


def windup_edges(tables: Tables) -> tuple[float, ...]:
    mults = sorted(
        m.reach_mult for mid, m in tables.moves.items() if mid in ATTACKS and m.fixed_range is None and m.reach_mult > 0
    )
    edges: list[float] = []
    for r in mults:
        if edges and r - edges[-1] < WINDUP_BAND_MERGE:
            edges[-1] = r
        else:
            edges.append(r)
    if not edges or edges[-1] < WINDUP_FAR:
        edges.append(WINDUP_FAR)
    return tuple(edges)


def windup_band(distance: float, strike_range: float, edges: tuple[float, ...]) -> int:
    rel = distance / max(1e-6, strike_range)
    for i, e in enumerate(edges):
        if rel <= e + 1e-9:
            return i
    return len(edges)


class Stat:
    """A running mean with a prior, as (prior_mean, prior_weight)."""

    __slots__ = ("total", "weight")

    def __init__(self, prior_mean: float, prior_weight: float = 1.0):
        self.total = prior_mean * prior_weight
        self.weight = prior_weight

    def add(self, value: float, weight: float = 1.0) -> None:
        self.total += value * weight
        self.weight += weight

    @property
    def mean(self) -> float:
        return self.total / self.weight if self.weight > 0 else 0.0


class Tracker:
    def __init__(self, tables: Tables):
        self.t = tables
        reveal_offset = 1 if tables.intent_reveal == "after_hit" else 0
        self.reveal_offset = reveal_offset
        ids = list(ATTACKS) + list(tables.specials)
        # States spent in startup, own fighter and opponent (opponent counts are
        # stored net of the reveal offset, so both mean "true startup states").
        self.my_startup = {m: Stat(float(self._startup_prior(m)), 1.0) for m in ids}
        self.opp_startup = {m: Stat(float(self._startup_prior(m)), 1.0) for m in ids}
        # Realised damage per listed damage point, unblocked and blocked.
        self.my_dmg = Stat(tables.damage_scale, 2.0)
        self.opp_dmg = Stat(tables.damage_scale, 2.0)
        self.chip = Stat(tables.block_chip, 2.0)
        # Opponent habits.
        self.windup_edges = windup_edges(tables)
        self.windup_counts = [dict.fromkeys(ids, 0.0) for _ in range(len(self.windup_edges) + 1)]
        self.neutral_counts = [dict.fromkeys(NEUTRAL_ACTIONS, 0.0) for _ in range(BUCKETS)]
        # The opponent's first answer to a wind-up of mine, by distance over
        # its strike range (REACT_EDGES). These answers go to the end-of-match
        # log and are kept out of its neutral habits.
        self.react_counts = [dict.fromkeys(REACTIONS, 0.0) for _ in range(len(REACT_EDGES) + 1)]
        self.react_pending: int | None = None
        # [counter-strikes, views] per ``search.counter_cell``: how often the
        # opponent struck when it saw a wind-up of mine hidden.
        self.counter_counts = [[0.0, 0.0] for _ in range(2 * COUNTER_VIEWS)]
        self.counter_pending: int | None = None
        self.my_masked_views = 0
        self.my_last_action: str | None = None
        self.match_stats = {"rounds": [], "windups": 0, "neutral_obs": 0}
        self._new_round()
        self.prev = None

    def _startup_prior(self, move_id: str) -> int:
        m = self.t.move(move_id)
        return m.startup if m else 5

    def _new_round(self) -> None:
        self.dealt = 0.0
        self.taken = 0.0
        self.opp_windup_start: int | None = None
        self.opp_windup_bucket = 0
        self.opp_windup_stamina = 0.0
        self.opp_windup_special_used = True
        self.my_move: str | None = None
        self.my_move_startup_states = 0
        self.quiet_ticks = 0
        self.react_pending = None
        self.counter_pending = None
        self.my_masked_views = 0

    # ------------------------------------------------------------------
    def observe(self, s) -> None:
        p = self.prev
        if p is not None and (s.round != p.round or s.tick < p.tick):
            self.match_stats["rounds"].append(self.round_summary(p))
            self._new_round()
            p = None
        if p is not None:
            self._observe_pair(p, s)
        else:
            if s.opp.phase == "startup":
                self._start_windup(s, s)
        self.prev = s

    def _observe_pair(self, p, s) -> None:
        me, opp = s.me, s.opp
        # Damage this tick.
        drop_opp = max(0.0, p.opp.hp - opp.hp)
        drop_me = max(0.0, p.me.hp - me.hp)
        self.dealt += drop_opp
        self.taken += drop_me
        # Venom ticks (1 HP) do not count as hits.
        hit_opp = drop_opp > VENOM_TICK_DROP
        hit_me = drop_me > VENOM_TICK_DROP
        self.quiet_ticks = 0 if (hit_opp or hit_me) else self.quiet_ticks + 1
        self._calibrate_damage(p, s, drop_opp, drop_me)

        # My own startup length. The view shows my next row, so a move with n
        # startup rows shows in startup n - 1 times.
        if me.phase == "startup" and me.action in self.my_startup:
            if p.me.phase != "startup" or p.me.action != me.action:
                self.my_move = me.action
                self.my_move_startup_states = 1
            else:
                self.my_move_startup_states += 1
        elif self.my_move is not None and p.me.phase == "startup":
            if me.phase in ("active", "recovery"):
                self.my_startup[self.my_move].add(float(self.my_move_startup_states + 1))
            self.my_move = None

        # Opponent wind-ups.
        if opp.phase == "startup" and p.opp.phase != "startup":
            self._start_windup(p, s)
        elif p.opp.phase == "startup" and opp.phase != "startup":
            if opp.phase in ("active", "recovery") and opp.action in self.opp_startup:
                # Masked for n - 1 startup views plus the reveal offset.
                shown = s.tick - (self.opp_windup_start if self.opp_windup_start is not None else s.tick)
                self.opp_startup[opp.action].add(float(max(0, shown - self.reveal_offset + 1)))
                self.windup_counts[self.opp_windup_bucket][opp.action] += 1.0
                self.match_stats["windups"] += 1
            elif opp.phase == "hitstun" and opp.last_attack in self.opp_startup:
                # Interrupted: the attempted move is named in last_attack.
                self.windup_counts[self.opp_windup_bucket][opp.last_attack] += 1.0
            self.opp_windup_start = None

        # Opponent's neutral choice: it was free in p, so what it did shows in s.
        if p.opp.phase is None and not hit_me and not hit_opp:
            choice = self._infer_neutral(p, s)
            if self.react_pending is not None:
                # Its first answer to the wind-up of mine it saw in p.
                self.react_counts[self.react_pending][choice] += 1.0
            else:
                reach = max(m.reach(p.opp.strike_range) for m in self.t.moves.values())
                b = bucket_of(p.distance, reach)
                self.neutral_counts[b][choice] += 1.0
                self.match_stats["neutral_obs"] += 1
        self.react_pending = None
        # A wind-up of mine that started on p's tick shows (masked) to the
        # opponent in s; its answer shows in the next state.
        if p.me.phase is None and me.phase in ("startup", "active") and me.action in STRIKE_IDS and opp.phase is None:
            rel = s.distance / max(1e-6, opp.strike_range)
            self.react_pending = next((i for i, edge in enumerate(REACT_EDGES) if rel <= edge), len(REACT_EDGES))

        # Counter-strikes: the opponent saw my wind-up hidden in p, and a
        # move it started then shows in s.
        if self.counter_pending is not None:
            cell = self.counter_counts[self.counter_pending]
            cell[1] += 1.0
            if opp.phase not in (None, "hitstun", "dazed"):
                cell[0] += 1.0
        self.counter_pending = None
        first_active = me.phase == "active" and p.me.phase == "startup" and self.reveal_offset > 0
        if me.action in STRIKE_IDS and (me.phase == "startup" or first_active):
            self.my_masked_views += 1
            if opp.phase is None:
                reach = max(self.t.moves[m].reach(opp.strike_range) for m in COUNTER_MOVES if m in self.t.moves)
                self.counter_pending = counter_cell(self.my_masked_views, s.distance <= reach)
        else:
            self.my_masked_views = 0

    def _start_windup(self, p, s) -> None:
        self.opp_windup_start = s.tick
        self.opp_windup_bucket = self.windup_band(p.distance, p.opp.strike_range)
        self.opp_windup_stamina = s.opp.stamina
        self.opp_windup_special_used = s.opp.special_used

    def _infer_neutral(self, p, s) -> str:
        if s.opp.phase is not None:
            return "attack"
        toward = -(s.opp.x - p.opp.x) * p.facing
        if toward > EPS_MOVE:
            return "move_in"
        if toward < -EPS_MOVE:
            return "move_out"
        # The view has no blocking flag, but holding a block costs stamina
        # (0.3 a tick) where standing still regenerates it.
        drop = p.opp.stamina - s.opp.stamina
        if BLOCK_DROP[0] < drop < BLOCK_DROP[1]:
            return "block"
        return "idle"

    def _calibrate_damage(self, p, s, drop_opp: float, drop_me: float) -> None:
        # My hit: my move is active now or was active on the previous state.
        for f_prev, f_now, drop, target_prev, stat in (
            (p.me, s.me, drop_opp, p.opp, self.my_dmg),
            (p.opp, s.opp, drop_me, p.me, self.opp_dmg),
        ):
            if drop <= VENOM_TICK_DROP:
                continue
            move_id = f_now.action if f_now.phase == "active" else (f_prev.action if f_prev.phase == "active" else None)
            move = self.t.move(move_id)
            if move is None or move.damage <= 0:
                continue
            if target_prev.action == "block":
                self.chip.add(min(1.0, drop / max(1e-6, move.damage * stat.mean)), 0.5)
            else:
                ratio = drop / move.damage
                if 0.1 < ratio < 20.0:
                    stat.add(ratio, 0.5)

    # ------------------------------------------------------------------
    def windup_band(self, distance: float, strike_range: float) -> int:
        return windup_band(distance, strike_range, self.windup_edges)

    def windup_elapsed(self, s) -> int:
        """States the opponent's current wind-up has shown, this one included."""
        if self.opp_windup_start is None:
            return 1
        return s.tick - self.opp_windup_start + 1

    def round_summary(self, s) -> dict:
        return {
            "round": s.round,
            "tick": s.tick,
            "dealt": round(self.dealt, 1),
            "taken": round(self.taken, 1),
            "my_hp": round(s.me.hp, 1),
            "opp_hp": round(s.opp.hp, 1),
        }

    def summary(self) -> dict:
        return {
            "my_startup": {k: round(v.mean, 2) for k, v in self.my_startup.items() if v.weight > 1},
            "opp_startup": {k: round(v.mean, 2) for k, v in self.opp_startup.items() if v.weight > 1},
            "my_dmg_per_point": round(self.my_dmg.mean, 3),
            "opp_dmg_per_point": round(self.opp_dmg.mean, 3),
            "chip": round(self.chip.mean, 3),
            "windups": [{k: v for k, v in b.items() if v} for b in self.windup_counts],
            "reactions": [{k: v for k, v in b.items() if v} for b in self.react_counts],
            "counters": [[int(a), int(n)] for a, n in self.counter_counts],
            "neutral": [{k: v for k, v in b.items() if v} for b in self.neutral_counts],
            "rounds": self.match_stats["rounds"],
        }
