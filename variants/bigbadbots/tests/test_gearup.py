# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Gear-up: body choice, bids and fittings."""

from __future__ import annotations

import itertools

from b3 import gearup
from chipzen.bigbadbots import Body
from conftest import RULE_SET


def _part(pid):
    data = RULE_SET["parts"][pid]
    return {"id": pid, "slot": data["slot"], "bonus": dict(data["bonus"]), "effects": dict(data["effects"])}


def test_rating_never_falls_with_an_attribute_and_speed_then_reach_count_most():
    base = {k: 50.0 for k in ("health", "power", "speed", "reach", "guard", "stamina")}
    r0 = gearup.rating(base)
    gains = {key: gearup.rating(dict(base, **{key: 60.0})) - r0 for key in base}
    assert all(g >= 0 for g in gains.values()), gains
    assert sorted(gains, key=gains.get)[-2:] == ["reach", "speed"]
    assert gains["health"] > 0 and gains["power"] > 0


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


def test_a_lot_the_opponent_wants_more_takes_a_higher_bid_to_win():
    model = gearup.BidModel()
    chances = [model.win_probability(240, 100.0, k, opp_credits=600) for k in range(4)]
    assert chances == sorted(chances, reverse=True)
    assert [gearup.want(g) for g in (0.0, 0.3, 3.0, 6.5)] == [0, 1, 2, 3]
    # A high bid on a part it half wanted means still more on one it really wants.
    model.observe(3.0, 1)
    assert model.win_probability(300, 100.0, 3) < model.win_probability(300, 100.0, 1)


def test_no_bid_without_value():
    assert gearup.choose_bid(0.0, 600, 600, 100.0, True, gearup.BidModel()) == 0


# The planner, on the real 1.3 tables.
def _real_part(pid):
    from sim.rules import RULE_SET as REAL

    data = REAL["parts"][pid]
    return {"id": pid, "slot": data["slot"], "bonus": dict(data["bonus"]), "effects": dict(data["effects"])}


def _real_body(bid):
    from sim.rules import RULE_SET as REAL

    body = REAL["bodies"][bid]
    return {k: float(v) for k, v in body["stats"].items()}, list(body["slots"])


def test_empty_slots_ignore_owned_parts_that_do_not_fit():
    # A wisp (legs, head) that bought two arm parts still has both slots empty.
    stats, slots = _real_body("wisp")
    owned = [_real_part("whip"), _real_part("long_arm")]
    assert gearup.empty_slots(stats, slots, owned, (0.0, 100.0)) == {"legs": 1, "head": 1}


def test_last_useful_lot_bids_what_beats_the_opponent_for_sure():
    # Credits left after the auction are worth nothing.
    from sim.rules import RULE_SET as REAL

    stats, slots = _real_body("wisp")
    opp_stats, opp_slots = _real_body("mantis")
    unseen = [dict(_real_part(p), id=p) for p in REAL["parts"] if p != "sprinter"]
    bid = gearup.plan_bid(
        _real_part("sprinter"), 400, 150, 1, unseen, stats, slots, [], opp_stats, opp_slots, [], gearup.BidModel(), (0.0, 100.0)
    )
    assert bid == 151


def test_a_lot_nobody_can_use_gets_no_bid():
    from sim.rules import RULE_SET as REAL

    stats, slots = _real_body("wisp")
    unseen = [dict(_real_part(p), id=p) for p in REAL["parts"] if p != "juggernaut"]
    bid = gearup.plan_bid(
        _real_part("juggernaut"), 600, 500, 4, unseen, stats, slots, [], stats, slots, [], gearup.BidModel(), (0.0, 100.0)
    )
    assert bid == 0


def test_win_probability_is_one_above_the_opponents_credits():
    model = gearup.BidModel()
    assert model.win_probability(121, 40.0, True, opp_credits=120) == 1.0
    assert 0.0 < model.win_probability(60, 40.0, True, opp_credits=120) < 1.0
