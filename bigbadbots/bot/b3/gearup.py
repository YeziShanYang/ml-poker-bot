"""Gear-up: valuing builds, choosing a body, bidding, fitting.

A build is scored by ``rating()``, a sum of log factors, one per way an
attribute helps in a duel (hit points, damage, damage taken, stamina, speed,
reach). In a duel what matters is the product of my damage rate and my
effective hit points against the opponent's, so the log of each factor adds,
and the rating difference between two builds is an approximate log-odds edge.
The factor shapes are guesses until the fighter and combat formulas are
known; the hit-point and stamina slopes are fitted from the SDK fixtures.

Bidding is a first-price sealed-bid auction against a model of the opponent's
bids. Each lot gets a reservation price in credits (what it adds to my build
plus half of what it would add to the opponent's, divided by the shadow price
of a credit), and the bid maximises (reservation - bid) x P(opponent bids
less), with the opponent's bid distribution taken from its earlier bids.
"""

from __future__ import annotations

import itertools
import math

from .tables import ATTRIBUTES, Tables

# Log-factor slopes per attribute point. Hit points are 130 + 1.2 x health in
# the fixtures, so one health point is about 1.2/180 of a fighter's hit points.
HP_BASE, HP_PER_HEALTH = 130.0, 1.2
STAMINA_BASE, STAMINA_PER_POINT = 60.0, 0.8
POWER_SCALE = 100.0  # damage taken as proportional to (POWER_SCALE + power)
GUARD_SCALE = 110.0  # damage taken as proportional to GUARD_SCALE / (GUARD_SCALE + guard)
SPEED_WEIGHT = 0.35
REACH_WEIGHT = 0.40
STAMINA_WEIGHT = 0.30

# Rating per unit of a part's rule effect. recovery -1 is a tick off every
# move's recovery, worth about as much as eight points of power.
EFFECT_RATING = {"recovery": -0.05, "regen_mult": 0.06, "block_chip": 0.12}
UNKNOWN_EFFECT_RATING = 0.02

# How much a part the opponent wants is worth to deny, relative to its value
# to me. 1.0 would treat the auction as purely zero-sum; credits I spend on a
# denial are credits I cannot spend on my own build, so it is discounted.
DENIAL_WEIGHT = 0.5

# A part's rough price, used before the auction to count how many slots the
# leftover credits can fill.
PART_PRICE_GUESS = 110.0
# Rating of a typical part when the table lists none.
TYPICAL_PART_RATING = 0.06

# Opponent bid model prior: bids as multiples of the opponent's fair share
# (credits / lots left), for a lot it can use and one it cannot.
PRIOR_USEFUL = (0.0, 0.5, 0.9, 1.3, 1.8)
PRIOR_USELESS = (0.0, 0.0, 0.0, 0.3, 0.8)
PRIOR_WEIGHT = 1.0


def rating(attrs: dict[str, float], effects: dict[str, float] | None = None) -> float:
    """A build's duel strength as a sum of log factors."""
    a = {k: float(attrs.get(k, 0.0)) for k in ATTRIBUTES}
    hp = HP_BASE + HP_PER_HEALTH * a["health"]
    value = math.log(hp)
    value += math.log(POWER_SCALE + a["power"]) - math.log(POWER_SCALE)
    value += math.log(GUARD_SCALE + a["guard"]) - math.log(GUARD_SCALE)
    value += STAMINA_WEIGHT * math.log((STAMINA_BASE + STAMINA_PER_POINT * a["stamina"]) / STAMINA_BASE)
    value += SPEED_WEIGHT * math.log((100.0 + a["speed"]) / 100.0)
    value += REACH_WEIGHT * math.log((100.0 + a["reach"]) / 100.0)
    for key, amount in (effects or {}).items():
        value += EFFECT_RATING.get(key, UNKNOWN_EFFECT_RATING if amount > 0 else -UNKNOWN_EFFECT_RATING) * amount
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
    for combo in itertools.product(*(opts for _, _, opts in choices_per_type)):
        chosen: list[dict] = []
        fit: dict[int, dict] = {}
        for (indexes, candidates, _), picks in zip(choices_per_type, combo):
            for slot_index, pick in zip(indexes, picks):
                fit[slot_index] = candidates[pick]
                chosen.append(candidates[pick])
        value = rating(*apply_parts(stats, chosen, cap))
        if value > best_value + 1e-12:
            best_value, best_fit = value, fit
    return best_fit, best_value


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
    base = rating(stats)
    left = credits - body.cost
    if left < 0:
        return -math.inf
    share = slot_type_share(tables, list(body.slots))
    expected_parts = min(len(body.slots), lots * share * 0.5, left / PART_PRICE_GUESS)
    return base + expected_parts * typical_part_rating(tables, list(body.slots))


def choose_body(offer, credits: int, lots: int, tables: Tables) -> str:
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

    def win_probability(self, bid: int, fair_share: float, useful: bool) -> float:
        """P(my bid beats the opponent's), counting a tie as half."""
        samples = self.useful if useful else self.useless
        prior = PRIOR_USEFUL if useful else PRIOR_USELESS
        weight_prior = PRIOR_WEIGHT / len(prior)
        total = weight_prior * len(prior) + len(samples)
        won = 0.0
        for ratio, w in [(r, weight_prior) for r in prior] + [(r, 1.0) for r in samples]:
            opp_bid = int(round(ratio * fair_share))
            if bid > opp_bid:
                won += w
            elif bid == opp_bid and bid > 0:
                won += 0.5 * w
        return won / total


def choose_bid(
    reservation: float, credits: int, opp_credits: int, fair_share_opp: float, useful_to_opp: bool, model: BidModel
) -> int:
    """The bid maximising expected surplus (reservation - bid) x P(win)."""
    cap = min(credits, opp_credits + 1)
    if cap <= 0 or reservation <= 0:
        return 0
    top = int(min(cap, reservation))
    candidates = {0, top}
    samples = model.useful if useful_to_opp else model.useless
    prior = PRIOR_USEFUL if useful_to_opp else PRIOR_USELESS
    for ratio in list(prior) + samples:
        b = int(round(ratio * fair_share_opp)) + 1
        if 0 < b <= top:
            candidates.add(b)
    best_bid, best_value = 0, 0.0
    for b in sorted(candidates):
        value = (reservation - b) * model.win_probability(b, fair_share_opp, useful_to_opp)
        if value > best_value + 1e-9:
            best_bid, best_value = b, value
    return best_bid
