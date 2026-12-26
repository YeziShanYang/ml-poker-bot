# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Gear-up: valuing builds, choosing a body, bidding, fitting.

A build is scored by ``rating()``: its log-odds of winning a round, fitted to
the fight policy's own rounds. Speed is worth by far the most, then reach.

Bidding is a first-price sealed-bid auction against a model of the opponent's
bids, taken from its earlier bids. Credits left after the auction are worth
nothing, so a credit is worth what it can still buy: ``AuctionPlan`` values
the lots still to come by dynamic programming over my credits and my empty
slots, drawing each future lot from the parts not yet shown. A lot is worth
what it adds to my build, plus what it would add to the opponent's when the
opponent would otherwise win it; the bid maximises that plus the value of
the credits left over.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import Counter

from .tables import ATTRIBUTES, Tables

# A build's rating: its log-odds of winning a round against another build,
# fitted by train/fit_builds.py to 56,000 rounds of the fight policy against
# itself on random builds (held-out log loss 0.200, against 0.693 for a coin
# and 0.371 for the bodies alone). Between two good fighters speed decides:
# the faster one chooses the distance, walks the other into the wall and
# cannot be caught. The recorded matches agree in direction: speed is the
# strongest attribute there, and the faster fighter won 77% of 392 rounds with
# a gap of 35 points or more. ATTRIBUTE_CURVE multiplies (value - 50) squared.
ATTRIBUTE_LOGODDS = {"health": 0.005, "power": 0.0111, "speed": 0.2234, "reach": 0.0738, "guard": 0.0121, "stamina": 0.018}
ATTRIBUTE_CURVE = {"health": -0.000145, "power": -7e-06, "speed": 0.001047, "reach": 0.000343, "guard": -3e-06, "stamina": -0.000449}
# Log-odds per unit of a part's rule effect.
EFFECT_RATING = {"recovery": -0.282, "regen_mult": 0.605, "block_chip": 1.488}
# What a body is worth beyond its stats, which is mostly its special.
SPECIAL_LOGODDS = {
    "quake": -0.19, "bulwark": -0.44, "frenzy": 1.65, "stone_skin": 0.13, "dash_strike": -1.04,
    "lance": -0.39, "overdrive": 0.58, "venom": -1.05, "counter": -0.37, "blink": 1.14,
}
UNKNOWN_EFFECT_RATING = 0.1

# How much a part the opponent wants is worth to deny, relative to its value
# to me. A round is decided by the difference of the two builds, so 1.0 is
# the zero-sum value; denial only counts when the opponent would otherwise
# win the lot (``AuctionPlan``), and the credits it costs are priced there.
DENIAL_WEIGHT = 1.0
# The later a lot, the likelier the opponent has filled its slot of that type,
# and a second part for it adds little: denial fades by this per lot.
DENIAL_FADE = 0.85
# Credits are planned in steps of this many, and parts whose gains agree to
# this many decimals (rating units) are planned as one. Finer settings
# (steps of 10, two decimals, nine bid levels) bought the same builds on
# recorded gear-ups at three times the time.
CREDIT_STEP = 25
GROUP_ROUND = 1
# Choosing a body only ranks four plans, so it plans in coarser steps.
BODY_CREDIT_STEP = 50
# On a slow host the plan is made again in coarser steps, then given up.
SLOW_STEPS = (100, 250)
# The opponent's body cost when planning before it has chosen one.
OPP_BODY_COST_GUESS = 450

# A part's rough price, used before the auction to count how many slots the
# leftover credits can fill.
PART_PRICE_GUESS = 110.0
# Rating of a typical part when the table lists none.
TYPICAL_PART_RATING = 0.25

# Opponent bid model. Bids are multiples of the bidder's fair share (credits
# / lots left). The prior is the platform's: deciles of the bids in half of
# 534 recorded 1.3 matches, by how much the lot adds to the bidder's build (the
# first row, lots of no use to it, is v3's, which forecast the other half better).
# WANT_EDGES are the rating gains that separate the rows, from no use at all
# to a part like spring on a slow body. Bots bid far more on the last kind;
# with one row for every useful lot, v3 lost such lots to bids it thought
# unlikely (tools/auction_replay.py, RESEARCH.md).
PRIOR = (
    (0.0, 0.0, 0.0, 0.01, 0.28, 0.3, 0.35, 0.83, 1.08),
    (0.24, 0.56, 0.85, 1.12, 1.35, 1.6, 1.83, 2.1, 2.51),
    (0.25, 0.76, 1.04, 1.29, 1.57, 1.81, 2.04, 2.37, 3.0),
    (0.61, 1.01, 1.54, 1.8, 1.99, 2.12, 2.61, 3.18, 3.93),
)
WANT_EDGES = (0.0, 2.0, 4.0)
# The prior counts as this many observed bids.
PRIOR_WEIGHT = 3.0
# Each bid stands for a log-normal spread of this sd around it: one bot's
# bids on lots it can use vary with a log sd of about 0.9.
KERNEL_SD = 0.5
# Bids planned, as multiples of the opponent's fair share (plus its credits
# + 1, which cannot lose).
BID_GRID = (0.4, 0.8, 1.2, 1.7, 2.4, 3.4, 4.6)


def rating(attrs: dict[str, float], effects: dict[str, float] | None = None) -> float:
    """A build's strength in log-odds of winning a round, up to a constant."""
    value = 0.0
    for k in ATTRIBUTES:
        v = float(attrs.get(k, 0.0))
        value += ATTRIBUTE_LOGODDS.get(k, 0.0) * v + ATTRIBUTE_CURVE.get(k, 0.0) * (v - 50.0) ** 2
    for key, amount in (effects or {}).items():
        # An effect the table does not know counts a little, more being better.
        value += EFFECT_RATING.get(key, UNKNOWN_EFFECT_RATING) * amount
    return value


def bare_body_rating(body) -> float:
    return rating({k: float(v) for k, v in body.stats.items()}) + SPECIAL_LOGODDS.get(getattr(body, "special", None), 0.0)


def apply_parts(stats: dict[str, float], parts: list[dict], cap: tuple[float, float]) -> tuple[dict, dict]:
    attrs = {k: float(stats.get(k, 0.0)) for k in ATTRIBUTES}
    effects: dict[str, float] = {}
    for part in parts:
        for key, amount in part.get("bonus", {}).items():
            attrs[key] = attrs.get(key, 0.0) + amount
        for key, amount in part.get("effects", {}).items():
            effects[key] = effects.get(key, 0.0) + amount
    lo, hi = cap
    attrs = {k: min(hi, max(lo, v)) for k, v in attrs.items()}
    return attrs, effects


def best_fitting(
    stats: dict[str, float], slots: list[str], parts: list[dict], cap: tuple[float, float]
) -> tuple[dict[int, dict], float]:
    """The fitting that maximises ``rating()``, searched exhaustively.

    Parts only fit slots of their own type, so the search is a product over
    slot types of "which subset of this type's parts goes in". With six lots
    the product is tiny. Within a type, which slot of that type a part takes
    does not matter.
    """
    by_type: dict[str, list[int]] = {}
    for index, slot in enumerate(slots):
        by_type.setdefault(slot, []).append(index)
    choices_per_type = []
    for slot_type, indexes in by_type.items():
        candidates = [p for p in parts if p.get("slot") == slot_type]
        options = []
        for k in range(0, min(len(indexes), len(candidates)) + 1):
            options.extend(itertools.combinations(range(len(candidates)), k))
        choices_per_type.append((indexes, candidates, options))
    best_fit: dict[int, dict] = {}
    best_value = rating(*apply_parts(stats, [], cap))
    best_count = 0
    for combo in itertools.product(*(opts for _, _, opts in choices_per_type)):
        chosen: list[dict] = []
        fit: dict[int, dict] = {}
        for (indexes, candidates, _), picks in zip(choices_per_type, combo):
            for slot_index, pick in zip(indexes, picks):
                fit[slot_index] = candidates[pick]
                chosen.append(candidates[pick])
        value = rating(*apply_parts(stats, chosen, cap))
        # Ties go to the fitting with more parts: a part the rating scores at
        # zero (health) still helps in the fight.
        if value > best_value + 1e-12 or (value > best_value - 1e-12 and len(chosen) > best_count):
            best_value, best_fit, best_count = value, fit, len(chosen)
    return best_fit, best_value


def infer_fitting(stats: dict[str, float], slots: list[str], parts: list[dict], attrs: dict, cap) -> list[dict] | None:
    """The parts the opponent fitted, from its shown attributes: the fitting of
    ``parts`` (one per slot of its type) whose capped bonuses reproduce
    ``attrs``, preferring more parts. None when none does."""
    by_type: dict[str, int] = {}
    for slot in slots:
        by_type[slot] = by_type.get(slot, 0) + 1
    per_type = []
    for slot_type, n in by_type.items():
        candidates = [p for p in parts if p.get("slot") == slot_type]
        options = []
        for k in range(0, min(n, len(candidates)) + 1):
            options.extend(itertools.combinations(candidates, k))
        per_type.append(options)
    best = None
    for combo in itertools.product(*per_type):
        chosen = [p for group in combo for p in group]
        shown, _ = apply_parts(stats, chosen, cap)
        if all(abs(round(shown[k]) - float(attrs.get(k, shown[k]))) < 0.5 for k in ATTRIBUTES):
            if best is None or len(chosen) > len(best):
                best = chosen
    return best


def want(gain: float) -> int:
    """How much a bidder wants a lot, from what it adds to its build: 0 not at
    all, up to 3. Indexes ``PRIOR``."""
    return sum(gain > edge for edge in WANT_EDGES)


def build_gain(stats: dict[str, float] | None, slots: list[str], owned: list[dict], lot: dict, cap) -> float:
    """What ``lot`` adds to the best fitting of ``owned``."""
    if stats is None:
        return part_rating_alone(lot) if lot.get("slot") in slots or not slots else 0.0
    _, before = best_fitting(stats, slots, owned, cap)
    _, after = best_fitting(stats, slots, owned + [lot], cap)
    return max(0.0, after - before)


def part_rating_alone(part: dict) -> float:
    neutral = {k: 50.0 for k in ATTRIBUTES}
    base = rating(neutral)
    attrs, effects = apply_parts(neutral, [part], (0.0, 100.0))
    return max(0.0, rating(attrs, effects) - base)


def typical_part_rating(tables: Tables, slot_types: list[str] | None = None) -> float:
    """Mean stand-alone rating of the table's parts (those fitting ``slot_types``)."""
    values = []
    for part_id in tables.parts:
        part = tables.part(part_id)
        if part is None:
            continue
        if slot_types is not None and part["slot"] not in slot_types:
            continue
        values.append(part_rating_alone(part))
    if not values:
        return TYPICAL_PART_RATING
    return sum(values) / len(values)


def slot_type_share(tables: Tables, slots: list[str]) -> float:
    """Share of the table's parts that fit one of these slot types."""
    parts = [tables.part(pid) for pid in tables.parts]
    parts = [p for p in parts if p is not None]
    if not parts:
        distinct = {"legs", "arms", "core", "head"}
        return min(1.0, len(set(slots) & distinct) / len(distinct))
    return sum(1 for p in parts if p["slot"] in slots) / len(parts)


def body_score(body, credits: int, lots: int, tables: Tables) -> float:
    """Rating of a body with the parts its leftover credits can plausibly buy."""
    base = bare_body_rating(body)
    left = credits - body.cost
    if left < 0:
        return -math.inf
    share = slot_type_share(tables, list(body.slots))
    expected_parts = min(len(body.slots), lots * share * 0.5, left / PART_PRICE_GUESS)
    return base + expected_parts * typical_part_rating(tables, list(body.slots))


def choose_body(offer, credits: int, lots: int, tables: Tables, until: float = math.inf) -> str:
    """The body whose stats plus planned auction are rated highest. Past
    ``until`` the parts are valued by a rough count instead of a plan."""
    scored = []
    try:
        for b in offer if tables.parts else ():
            if b.cost > credits:
                scored.append((-math.inf, b.id))
                continue
            scored.append((bare_body_rating(b) + planned_body_value(b, credits, lots, tables, until=until), b.id))
    except PlanLate:
        scored = []
    if not scored:
        scored = [(body_score(b, credits, lots, tables), b.id) for b in offer]
    affordable = [s for s in scored if s[0] > -math.inf]
    if not affordable:
        return min(offer, key=lambda b: b.cost).id
    return max(affordable)[1]


class BidModel:
    """The opponent's bids, as multiples of its fair share at the time.

    ``useful`` is how much it wants the lot (``want()``; True counts as 1).
    """

    def __init__(self) -> None:
        self.seen: list[tuple[float, int]] = []

    def observe(self, ratio: float, useful: int) -> None:
        self.seen.append((max(0.0, ratio), int(useful)))

    def samples(self, useful: int) -> list[tuple[float, float]]:
        """(ratio, weight) for the prior and the observed bids. A bid on a lot
        it wanted more or less than this one counts scaled by the prior's
        medians; bids on lots it had no use for say nothing about the others."""
        useful = int(useful)
        prior = PRIOR[useful]
        w = PRIOR_WEIGHT / len(prior)
        out = [(r, w) for r in prior]
        for r, k in self.seen:
            if (k > 0) == (useful > 0):
                out.append((r * prior[4] / PRIOR[k][4] if k else r, 1.0))
        return out

    def win_probability(self, bid: int, fair_share: float, useful: int, opp_credits: float | None = None) -> float:
        """P(my bid beats the opponent's). It cannot bid more than it has."""
        if bid <= 0:
            return 0.0
        if opp_credits is not None and bid > opp_credits:
            return 1.0
        samples = self.samples(useful)
        total = sum(w for _, w in samples)
        return sum(w * _below(bid, r * fair_share) for r, w in samples) / total

    def bids_something(self, fair_share: float, useful: int) -> float:
        """P(the opponent bids more than 0)."""
        samples = self.samples(useful)
        total = sum(w for _, w in samples)
        return sum(w for r, w in samples if int(round(r * fair_share)) > 0) / total


def _below(bid: float, center: float) -> float:
    """P(a bid spread log-normally around ``center`` is below ``bid``)."""
    if center < 0.5:
        return 1.0
    z = (math.log(bid) - math.log(center)) / KERNEL_SD
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def choose_bid(
    reservation: float, credits: int, opp_credits: int, fair_share_opp: float, useful_to_opp: int, model: BidModel
) -> int:
    """The bid maximising expected surplus (reservation - bid) x P(win)."""
    cap = min(credits, opp_credits + 1)
    if cap <= 0 or reservation <= 0:
        return 0
    top = int(min(cap, reservation))
    candidates = {top} | {int(round(g * fair_share_opp)) for g in BID_GRID}
    best_bid, best_value = 0, 0.0
    for b in sorted(c for c in candidates if 0 < c <= top):
        value = (reservation - b) * model.win_probability(b, fair_share_opp, useful_to_opp, opp_credits)
        if value > best_value + 1e-9:
            best_bid, best_value = b, value
    return best_bid


def empty_slots(stats: dict[str, float], slots: list[str], owned: list[dict], cap) -> dict[str, int]:
    """Slots of each type that the best fitting of ``owned`` leaves empty."""
    fit, _ = best_fitting(stats, slots, owned, cap)
    empties = Counter(slots)
    for index in fit:
        empties[slots[index]] -= 1
    return dict(empties)


class PlanLate(Exception):
    """The auction plan ran past its time."""


class AuctionPlan:
    """What the lots still to come are worth to me, given my credits and which
    of my slots are still empty.

    Each future lot is drawn from the parts not yet shown. For each, the bid
    maximises P(win) x (its value + what the rest of my credits buy) plus
    P(lose) x (what all of them buy), minus its denial value when the
    opponent wins it. Values are in rating units (log-odds of a round).
    """

    def __init__(
        self,
        future: list[tuple[str, float, float, float, int]],
        lots: int,
        opp_credits: float,
        model: "BidModel",
        types: list[str],
        step: int = 0,
        until: float = math.inf,
    ):
        self.until = until  # on time.perf_counter()
        self.step = step or CREDIT_STEP
        # future: (slot type, gain into an empty slot, gain when that type is
        # full, denial value, how much the opponent wants it) per unseen part. Parts
        # within GROUP_ROUND of each other are planned as one.
        groups: Counter = Counter()
        for slot, g_empty, g_full, denial, useful in future:
            if g_empty <= 0 and g_full <= 0 and denial <= 0:
                groups[None] += 1
                continue
            key = (types.index(slot) if slot in types else -1, round(g_empty, GROUP_ROUND), round(g_full, GROUP_ROUND), round(denial, GROUP_ROUND), useful)
            groups[key] += 1
        total = sum(groups.values())
        self.idle_weight = groups.pop(None, 0) / total if total else 1.0
        self.groups = [(n / total, *key) for key, n in groups.items()] if total else []
        self.lots = lots
        self.opp_credits = max(0.0, float(opp_credits))
        self.model = model
        self.memo: dict = {}
        self.bid_tables: dict = {}

    def bid_table(self, fair: float, useful: int) -> tuple[list[tuple[int, float]], float]:
        """For one lot: [(candidate bid, P(win))] ascending, and P(the
        opponent bids more than 0), cached per fair share."""
        key = (round(fair, 6), useful)
        hit = self.bid_tables.get(key)
        if hit is not None:
            return hit
        bids = sorted({int(round(g * fair)) for g in BID_GRID if int(round(g * fair)) > 0} | {int(self.opp_credits) + 1})
        table = [(b, self.model.win_probability(b, fair, useful, self.opp_credits)) for b in bids]
        hit = (table, self.model.bids_something(fair, useful))
        self.bid_tables[key] = hit
        return hit

    def best(self, g: float, denial: float, fair: float, useful: int, credits: int, stay: float, after) -> tuple[float, int]:
        """The best bid's value and amount for one lot. ``after(b)`` is what the
        later lots are worth after winning this one at ``b``; ``stay`` after
        not winning it."""
        table, opp_positive = self.bid_table(fair, useful)
        best_value, best_bid = stay - opp_positive * denial, 0
        if g <= 0 and denial <= 0:
            return best_value, best_bid
        cap = int(min(credits, self.opp_credits + 1))
        options = [(b, p) for b, p in table if b <= cap]
        if cap > 0 and (not options or options[-1][0] < cap):
            options.append((cap, self.model.win_probability(cap, fair, useful, self.opp_credits)))
        for b, p in options:
            value = p * (g + after(b)) + (1 - p) * (stay - denial)
            if value > best_value + 1e-12:
                best_value, best_bid = value, b
        return best_value, best_bid

    def value(self, j: int, credits: int, empties: tuple) -> float:
        """What lots j.. of the plan are worth with ``credits`` and ``empties``."""
        if j >= self.lots or not self.groups:
            return 0.0
        credits = int(credits) - int(credits) % self.step
        key = (j, credits, empties)
        hit = self.memo.get(key)
        if hit is not None:
            return hit
        if time.perf_counter() > self.until:
            raise PlanLate
        fair = self.opp_credits / max(1, self.lots - j)
        stay = self.value(j + 1, credits, empties)
        total = self.idle_weight * stay
        nxt = j + 1
        fade = DENIAL_FADE**j
        for weight, i, g_empty, g_full, denial, useful in self.groups:
            denial *= fade
            has_empty = i >= 0 and empties[i] > 0
            g = g_empty if has_empty else g_full
            if g <= 0 and denial <= 0:
                total += weight * stay
                continue
            filled = empties[:i] + (empties[i] - 1,) + empties[i + 1 :] if has_empty and g > 0 else empties
            v, _ = self.best(g, denial, fair, useful, credits, stay, lambda b, f=filled: self.value(nxt, credits - b, f))
            total += weight * v
        self.memo[key] = total
        return total


def future_parts(
    unseen: list[dict], my_stats, my_slots, my_owned, opp_stats, opp_slots, opp_owned, cap
) -> list[tuple[str, float, float, float, int]]:
    """(slot, gain if a slot of its type is empty, gain if not, denial value,
    how much the opponent wants it) for each part that could still come up."""
    empties = empty_slots(my_stats, my_slots, my_owned, cap)
    rows = []
    for part in unseen:
        g = build_gain(my_stats, my_slots, my_owned, part, cap)
        rows.append([part["slot"], g, g])
    # A type with an empty slot now may be filled by an earlier future lot;
    # a later part of that type then only adds what it beats the filler by.
    for slot in empties:
        if empties[slot] <= 0:
            continue
        gains = sorted(r[1] for r in rows if r[0] == slot and r[1] > 0)
        filler = gains[len(gains) // 2] if gains else 0.0
        for r in rows:
            if r[0] == slot:
                r[2] = max(0.0, r[1] - filler)
    out = []
    for part, (slot, g_empty, g_full) in zip(unseen, rows):
        if opp_stats is not None and opp_slots:
            opp_gain = build_gain(opp_stats, opp_slots, opp_owned, part, cap)
            useful = want(opp_gain)
        else:
            fits = (not opp_slots) or part["slot"] in opp_slots
            opp_gain, useful = 0.0, max(1, want(part_rating_alone(part))) if fits else 0
        out.append((slot, g_empty, g_full, DENIAL_WEIGHT * opp_gain, useful))
    return out


def plan_bid(
    lot: dict,
    credits: int,
    opp_credits: int,
    lots_left: int,
    unseen: list[dict],
    my_stats,
    my_slots: list[str],
    my_owned: list[dict],
    opp_stats,
    opp_slots: list[str],
    opp_owned: list[dict],
    model: "BidModel",
    cap,
    step: int = 0,
    until: float = math.inf,
) -> int:
    """The bid on ``lot`` (one of ``lots_left``, this one included). Raises
    ``PlanLate`` at ``until``."""
    empties = empty_slots(my_stats, my_slots, my_owned, cap)
    types = sorted(empties)
    e0 = tuple(empties[t] for t in types)
    future = future_parts(unseen, my_stats, my_slots, my_owned, opp_stats, opp_slots, opp_owned, cap)
    plan = AuctionPlan(future, lots_left - 1, opp_credits, model, types, step, until)
    g = build_gain(my_stats, my_slots, my_owned, lot, cap)
    if opp_stats is not None and opp_slots:
        opp_gain = build_gain(opp_stats, opp_slots, opp_owned, lot, cap)
        useful = want(opp_gain)
    else:
        opp_gain, useful = 0.0, int((not opp_slots) or lot.get("slot") in opp_slots)
    slot = lot.get("slot")
    filled = e0
    if slot in types and empties[slot] > 0 and g > 0:
        i = types.index(slot)
        filled = e0[:i] + (e0[i] - 1,) + e0[i + 1 :]
    stay = plan.value(0, credits, e0)
    fair = opp_credits / max(1, lots_left)
    _, bid = plan.best(g, DENIAL_WEIGHT * opp_gain, fair, useful, int(credits), stay, lambda b: plan.value(0, credits - b, filled))
    return int(bid)


def timed_bid(budget: float, *args) -> int:
    """``plan_bid`` within ``budget`` seconds: in ever coarser steps while the
    clock runs out, each try with half of what is left. Raises ``PlanLate``
    when the coarsest is late too."""
    end = time.perf_counter() + budget
    for step in (0, *SLOW_STEPS):
        now = time.perf_counter()
        try:
            return plan_bid(*args, step=step, until=now + (end - now) / 2)
        except PlanLate:
            continue
    raise PlanLate


def planned_body_value(
    body, credits: int, lots: int, tables: Tables, model: "BidModel | None" = None, until: float = math.inf
) -> float:
    """What the auction is worth to a body bought now: its parts' expected
    gain from ``lots`` lots with the credits left after it."""
    left = credits - body.cost
    stats = {k: float(v) for k, v in body.stats.items()}
    slots = list(body.slots)
    parts = [dict(tables.part(pid), id=pid) for pid in tables.parts if tables.part(pid) is not None]
    if not parts or not slots:
        return 0.0
    empties = empty_slots(stats, slots, [], tables.attr_range)
    types = sorted(empties)
    future = future_parts(parts, stats, slots, [], None, [], [], tables.attr_range)
    budget = float(tables.raw.get("gearup", {}).get("budget", 1000))
    plan = AuctionPlan(future, lots, budget - OPP_BODY_COST_GUESS, model or BidModel(), types, BODY_CREDIT_STEP, until)
    return plan.value(0, left, tuple(empties[t] for t in types))
