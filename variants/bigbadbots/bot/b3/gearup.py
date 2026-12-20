# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Gear-up: valuing builds, choosing a body, bidding, fitting.

A build is scored by ``rating()``: its log-odds of winning a round, linear in
the attributes. A part's worth uses weights that are each the median of three
measurements assuming different opponents (``ATTRIBUTE_LOGODDS``): speed and
reach are worth the most, then power and health. A body's own stats use the
platform regression's weights (``BODY_LOGODDS``), which favour speed.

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
from collections import Counter

from .tables import ATTRIBUTES, Tables

# Log-odds of winning a round per attribute point. Each weight is the median
# of three measurements:
#
#   attribute  copy   noisy copy  platform   weight
#   health     0.021  0.015       -0.004     0.015
#   power      0.019  0.023        0.010     0.019
#   speed      0.002  0.025        0.036     0.025
#   reach      0.025  0.072        0.020     0.025
#   guard      0.016  0.011        0.004     0.011
#   stamina   -0.013  0.007        0.019     0.007
#
# "copy" is the bot against a copy of itself on the same base body, one seat
# given extra of one stat (``tools/attribute_value.py``: +30 health, power,
# guard and speed, +16 reach, +20 stamina; about 390 rounds each, standard
# error about 0.1 log-odds a run). "noisy copy" is the same with both seats
# playing a random input on 15% of their free ticks. "platform" is a logistic
# regression of 527 recorded rounds on the two fighters' attribute
# differences, with a skill term per bot (standard error about 0.01 a point).
# A careful copy leaves few openings, so speed buys almost nothing there and
# a flat edge in health or power converts directly into wins. The noisy copy
# leaves openings that speed and reach punish. The platform rounds cannot
# separate health, power and guard from 0. Each source is the outlier on
# some stat, and the median ignores whichever one it is. The copy's stamina
# value is negative in two independent runs, so the bot misuses a larger
# stamina pool.
ATTRIBUTE_LOGODDS = {
    "health": 0.015,
    "power": 0.019,
    "speed": 0.025,
    "reach": 0.025,
    "guard": 0.011,
    "stamina": 0.007,
}

# A body's own stats are scored with these instead. Bodies differ in every
# stat at once and by large amounts, and one stat's worth on a fixed body does
# not carry over: rated with the weights above, a golem's health and power
# made up for its speed of 22 and reach of 35, and against long-reach builds
# it lost 9 of 14 arena games. These are the platform regression's weights
# (490 rounds), which were fitted on differences between whole builds.
BODY_LOGODDS = {
    "health": 0.0,
    "power": 0.006,
    "speed": 0.035,
    "reach": 0.016,
    "guard": 0.0066,
    "stamina": 0.020,
}

# Log-odds per unit of a part's rule effect (not in the regression, which saw
# too few such parts). recovery -1 takes a tick off every recovery, which is
# about what 22 points of speed do to recovery.
EFFECT_RATING = {"recovery": -0.6, "regen_mult": 0.5, "block_chip": 0.5}
UNKNOWN_EFFECT_RATING = 0.1

# How much a part the opponent wants is worth to deny, relative to its value
# to me. A round is decided by the difference of the two builds, so 1.0 is
# the zero-sum value; denial only counts when the opponent would otherwise
# win the lot (``AuctionPlan``), and the credits it costs are priced there.
DENIAL_WEIGHT = 1.0
# Credits are planned in steps of this many, and parts whose gains agree to
# this many decimals (rating units) are planned as one. Finer settings
# (steps of 10, two decimals, nine bid levels) bought the same builds on
# recorded gear-ups at three times the time.
CREDIT_STEP = 25
GROUP_ROUND = 1
# Choosing a body only ranks four plans, so it plans in coarser steps.
BODY_CREDIT_STEP = 50
# The opponent's body cost when planning before it has chosen one.
OPP_BODY_COST_GUESS = 450

# A part's rough price, used before the auction to count how many slots the
# leftover credits can fill.
PART_PRICE_GUESS = 110.0
# Rating of a typical part when the table lists none.
TYPICAL_PART_RATING = 0.25

# Opponent bid model. Bids are multiples of the bidder's fair share (credits
# / lots left). The prior is the platform's: deciles of every bid in 233
# recorded 1.3 matches (2765 bids), for lots that would improve the bidder's
# build and lots that would not.
PRIOR_USEFUL = (0.24, 0.59, 0.96, 1.08, 1.4, 1.67, 1.89, 2.15, 2.59)
PRIOR_USELESS = (0.0, 0.0, 0.0, 0.01, 0.28, 0.3, 0.35, 0.83, 1.08)
# The prior counts as this many observed bids.
PRIOR_WEIGHT = 3.0
# Each bid stands for a log-normal spread of this sd around it: one bot's
# bids on lots it can use vary with a log sd of about 0.9.
KERNEL_SD = 0.5
# Bids planned, as multiples of the opponent's fair share (plus its credits
# + 1, which cannot lose).
BID_GRID = (0.4, 0.8, 1.2, 1.7, 2.4, 3.4)


def rating(attrs: dict[str, float], effects: dict[str, float] | None = None, weights: dict[str, float] | None = None) -> float:
    """A build's strength in log-odds of winning a round, up to a constant."""
    weights = weights or ATTRIBUTE_LOGODDS
    value = sum(weights.get(k, 0.0) * float(attrs.get(k, 0.0)) for k in ATTRIBUTES)
    for key, amount in (effects or {}).items():
        # An effect the table does not know counts a little, more being better.
        value += EFFECT_RATING.get(key, UNKNOWN_EFFECT_RATING) * amount
    return value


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
    stats = {k: float(v) for k, v in body.stats.items()}
    base = rating(stats, weights=BODY_LOGODDS)
    left = credits - body.cost
    if left < 0:
        return -math.inf
    share = slot_type_share(tables, list(body.slots))
    expected_parts = min(len(body.slots), lots * share * 0.5, left / PART_PRICE_GUESS)
    return base + expected_parts * typical_part_rating(tables, list(body.slots))


def choose_body(offer, credits: int, lots: int, tables: Tables) -> str:
    """The body whose stats plus planned auction are rated highest."""
    if tables.parts:
        scored = []
        for b in offer:
            if b.cost > credits:
                scored.append((-math.inf, b.id))
                continue
            stats = {k: float(v) for k, v in b.stats.items()}
            scored.append((rating(stats, weights=BODY_LOGODDS) + planned_body_value(b, credits, lots, tables), b.id))
    else:
        scored = [(body_score(b, credits, lots, tables), b.id) for b in offer]
    affordable = [s for s in scored if s[0] > -math.inf]
    if not affordable:
        return min(offer, key=lambda b: b.cost).id
    return max(affordable)[1]


class BidModel:
    """The opponent's bids, as multiples of its fair share at the time."""

    def __init__(self) -> None:
        self.useful: list[float] = []
        self.useless: list[float] = []

    def observe(self, ratio: float, useful: bool) -> None:
        (self.useful if useful else self.useless).append(max(0.0, ratio))

    def samples(self, useful: bool) -> list[tuple[float, float]]:
        """(ratio, weight) for the prior and the observed bids."""
        prior = PRIOR_USEFUL if useful else PRIOR_USELESS
        w = PRIOR_WEIGHT / len(prior)
        return [(r, w) for r in prior] + [(r, 1.0) for r in (self.useful if useful else self.useless)]

    def win_probability(self, bid: int, fair_share: float, useful: bool, opp_credits: float | None = None) -> float:
        """P(my bid beats the opponent's). It cannot bid more than it has."""
        if bid <= 0:
            return 0.0
        if opp_credits is not None and bid > opp_credits:
            return 1.0
        samples = self.samples(useful)
        total = sum(w for _, w in samples)
        return sum(w * _below(bid, r * fair_share) for r, w in samples) / total

    def bids_something(self, fair_share: float, useful: bool) -> float:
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
    reservation: float, credits: int, opp_credits: int, fair_share_opp: float, useful_to_opp: bool, model: BidModel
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
        future: list[tuple[str, float, float, float, bool]],
        lots: int,
        opp_credits: float,
        model: "BidModel",
        types: list[str],
        step: int = 0,
    ):
        self.step = step or CREDIT_STEP
        # future: (slot type, gain into an empty slot, gain when that type is
        # full, denial value, useful to the opponent) per unseen part. Parts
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

    def bid_table(self, fair: float, useful: bool) -> tuple[list[tuple[int, float]], float]:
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

    def best(self, g: float, denial: float, fair: float, useful: bool, credits: int, stay: float, after) -> tuple[float, int]:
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
        fair = self.opp_credits / max(1, self.lots - j)
        stay = self.value(j + 1, credits, empties)
        total = self.idle_weight * stay
        nxt = j + 1
        for weight, i, g_empty, g_full, denial, useful in self.groups:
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
) -> list[tuple[str, float, float, float, bool]]:
    """(slot, gain if a slot of its type is empty, gain if not, denial value,
    useful to the opponent) for each part that could still come up."""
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
            useful = opp_gain > 0
        else:
            opp_gain, useful = 0.0, (not opp_slots) or part["slot"] in opp_slots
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
) -> int:
    """The bid on ``lot`` (one of ``lots_left``, this one included)."""
    empties = empty_slots(my_stats, my_slots, my_owned, cap)
    types = sorted(empties)
    e0 = tuple(empties[t] for t in types)
    future = future_parts(unseen, my_stats, my_slots, my_owned, opp_stats, opp_slots, opp_owned, cap)
    plan = AuctionPlan(future, lots_left - 1, opp_credits, model, types)
    g = build_gain(my_stats, my_slots, my_owned, lot, cap)
    if opp_stats is not None and opp_slots:
        opp_gain = build_gain(opp_stats, opp_slots, opp_owned, lot, cap)
        useful = opp_gain > 0
    else:
        opp_gain, useful = 0.0, (not opp_slots) or lot.get("slot") in opp_slots
    slot = lot.get("slot")
    filled = e0
    if slot in types and empties[slot] > 0 and g > 0:
        i = types.index(slot)
        filled = e0[:i] + (e0[i] - 1,) + e0[i + 1 :]
    stay = plan.value(0, credits, e0)
    fair = opp_credits / max(1, lots_left)
    _, bid = plan.best(g, DENIAL_WEIGHT * opp_gain, fair, useful, int(credits), stay, lambda b: plan.value(0, credits - b, filled))
    return int(bid)


def planned_body_value(body, credits: int, lots: int, tables: Tables, model: "BidModel | None" = None) -> float:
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
    plan = AuctionPlan(future, lots, budget - OPP_BODY_COST_GUESS, model or BidModel(), types, step=BODY_CREDIT_STEP)
    return plan.value(0, left, tuple(empties[t] for t in types))
