"""Gear-up: body choice, bids and fittings."""

from __future__ import annotations

import itertools

from b3 import gearup
from chipzen.bigbadbots import Body
from conftest import RULE_SET


def _part(pid):
    data = RULE_SET["parts"][pid]
    return {"id": pid, "slot": data["slot"], "bonus": dict(data["bonus"]), "effects": dict(data["effects"])}


def test_rating_never_falls_with_an_attribute_and_speed_counts_most():
    base = {k: 50.0 for k in ("health", "power", "speed", "reach", "guard", "stamina")}
    r0 = gearup.rating(base)
    gains = {key: gearup.rating(dict(base, **{key: 60.0})) - r0 for key in base}
    assert all(g >= 0 for g in gains.values()), gains
    assert max(gains, key=gains.get) == "speed"


def test_prefers_fast_bodies_to_heavy_ones(tables):
    offer = [Body.from_dict(dict(id=k, **RULE_SET["bodies"][k])) for k in ("golem", "kite")]
    assert gearup.choose_body(offer, 1000, 6, tables) == "kite"


def test_fitting_respects_slot_types_and_beats_brute_force():
    stats = RULE_SET["bodies"]["scrapper"]["stats"]
    slots = RULE_SET["bodies"]["scrapper"]["slots"]
    owned = [_part(p) for p in ("spring", "anchor", "long_arm", "hammer", "shield_arm", "capacitor", "tactical")]
    fit, value = gearup.best_fitting(stats, slots, owned, (0.0, 100.0))
    for index, part in fit.items():
        assert part["slot"] == slots[index]
    assert len({p["id"] for p in fit.values()}) == len(fit)
    # Brute force over every slot assignment.
    best = gearup.rating(*gearup.apply_parts(stats, [], (0.0, 100.0)))
    options = [[None] + [p for p in owned if p["slot"] == s] for s in slots]
    for combo in itertools.product(*options):
        chosen = [p for p in combo if p is not None]
        if len({p["id"] for p in chosen}) < len(chosen):
            continue
        best = max(best, gearup.rating(*gearup.apply_parts(stats, chosen, (0.0, 100.0))))
    assert abs(value - best) < 1e-9


def test_gain_is_zero_for_a_part_the_body_cannot_fit():
    stats = RULE_SET["bodies"]["golem"]["stats"]
    slots = RULE_SET["bodies"]["golem"]["slots"]
    assert gearup.build_gain(stats, slots, [], _part("spring"), (0.0, 100.0)) == 0.0
    assert gearup.build_gain(stats, slots, [], _part("capacitor"), (0.0, 100.0)) > 0.0


def test_choose_body_is_affordable(tables):
    offer = [Body.from_dict(dict(id=k, **v)) for k, v in RULE_SET["bodies"].items()]
    chosen = gearup.choose_body(offer, 1000, 6, tables)
    assert chosen in RULE_SET["bodies"]
    poor = gearup.choose_body(offer, 400, 6, tables)
    assert RULE_SET["bodies"][poor]["cost"] <= 400


def test_bid_never_exceeds_opponent_credits_plus_one():
    model = gearup.BidModel()
    bid = gearup.choose_bid(10_000.0, 600, 120, 40.0, True, model)
    assert bid <= 121


def test_bid_undercuts_a_known_low_bidder():
    model = gearup.BidModel()
    for _ in range(10):
        model.observe(0.2, True)
    bid = gearup.choose_bid(300.0, 600, 600, 100.0, True, model)
    # The opponent bids about 20; one credit above it wins nearly always.
    assert 15 <= bid <= 60, bid


def test_no_bid_without_value():
    assert gearup.choose_bid(0.0, 600, 600, 100.0, True, gearup.BidModel()) == 0
