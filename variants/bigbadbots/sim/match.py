# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""One arena match: gear-up, then rounds of the fight, between two Players.

Gear-up follows protocol section 6.1: private body offers drawn per seat, a
sealed-bid auction of distinct lots (highest bid wins and pays it, a tie is a
seeded coin flip, both 0 leaves it unsold), and a simultaneous fitting with
illegal entries dropped. Corrections follow section 3.7.
"""

from __future__ import annotations

import random

from . import view
from .engine import Build, Engine


class GearUp:
    def __init__(self, rules: dict, seed: int, match_id: str):
        self.rules = rules
        self.match_id = match_id
        self.rng = random.Random(seed)
        g = rules["gearup"]
        bodies = sorted(rules["bodies"])
        parts = sorted(rules["parts"])
        self.offers = [self.rng.sample(bodies, g["body_offer_size"]) for _ in range(2)]
        self.lots = self.rng.sample(parts, min(g["auction_lots"], len(parts)))
        self.credits = [g["budget"], g["budget"]]
        self.body: list[str | None] = [None, None]
        self.owned: list[list[str]] = [[], []]
        self.history: list[dict] = []
        self.fitting: list[dict[int, str]] = [{}, {}]
        self.violations = [0, 0]

    def slots(self, seat: int) -> list[str]:
        body = self.body[seat]
        return list(self.rules["bodies"][body]["slots"]) if body else []

    def run(self, players, seq) -> None:
        # Body shop.
        requests = [view.body_shop_request(self, s, next(seq)) for s in (0, 1)]
        answers = [players[s].ask(requests[s]) for s in (0, 1)]
        for s in (0, 1):
            offer = self.offers[s]
            choice = (answers[s] or (None, {}))[1].get("body") if answers[s] else None
            if choice not in offer:
                choice = offer[0] if answers[s] is None else min(offer, key=lambda b: self.rules["bodies"][b]["cost"])
                self.violations[s] += answers[s] is not None
            self.body[s] = choice
            self.credits[s] -= self.rules["bodies"][choice]["cost"]
            self.credits[s] = max(0, self.credits[s])
        # Auction.
        for i, part in enumerate(self.lots):
            requests = [view.auction_request(self, s, next(seq), i) for s in (0, 1)]
            answers = [players[s].ask(requests[s]) for s in (0, 1)]
            bids = []
            for s in (0, 1):
                amount = answers[s][1].get("amount", 0) if answers[s] else 0
                if not isinstance(amount, int) or isinstance(amount, bool):
                    amount = 0
                clamped = max(0, min(self.credits[s], amount))
                self.violations[s] += clamped != amount
                bids.append(clamped)
            if bids[0] == 0 and bids[1] == 0:
                winner = None
            elif bids[0] == bids[1]:
                winner = self.rng.randrange(2)
            else:
                winner = 0 if bids[0] > bids[1] else 1
            if winner is not None:
                self.credits[winner] -= bids[winner]
                self.owned[winner].append(part)
            self.history.append({"part": part, "bids": bids, "winner": winner})
        # Fitting.
        requests = [view.fitting_request(self, s, next(seq)) for s in (0, 1)]
        answers = [players[s].ask(requests[s]) for s in (0, 1)]
        for s in (0, 1):
            fit = answers[s][1].get("fit", {}) if answers[s] else {}
            slots = self.slots(s)
            used: set[str] = set()
            for key, part_id in (fit or {}).items():
                try:
                    index = int(key)
                except (TypeError, ValueError):
                    continue
                part = self.rules["parts"].get(part_id)
                ok = (
                    0 <= index < len(slots)
                    and part is not None
                    and part_id in self.owned[s]
                    and part_id not in used
                    and part["slot"] == slots[index]
                    and index not in self.fitting[s]
                )
                if ok:
                    self.fitting[s][index] = part_id
                    used.add(part_id)
                else:
                    self.violations[s] += 1

    def build(self, seat: int) -> Build:
        body = self.rules["bodies"][self.body[seat]]
        attrs = {k: float(v) for k, v in body["stats"].items()}
        effects: dict[str, float] = {}
        for part_id in self.fitting[seat].values():
            part = self.rules["parts"][part_id]
            for k, v in part.get("bonus", {}).items():
                attrs[k] = attrs.get(k, 0.0) + v
            for k, v in part.get("effects", {}).items():
                effects[k] = effects.get(k, 0.0) + v
        attrs = {k: int(min(100, max(0, v))) for k, v in attrs.items()}
        return Build(body=self.body[seat], special=body["special"], attrs=attrs, effects=effects)


def play_match(rules: dict, specs: tuple[str, str], seed: int, players=None) -> dict:
    """Play one match and return its record."""
    from .players import Player

    match_id = f"arena-{seed}"
    players = players or [Player(specs[0]), Player(specs[1])]
    counter = iter(range(1, 10**9))
    config = {
        "variant": "bigbadbots",
        "rule_set_id": "bigbadbots-1.3",
        "num_players": 2,
        "rule_set": rules,
        "engine_version": "arena",
        "response_clock": {"deadline_ms": 250, "time_bank_ms": 3000, "bank_scope": "match"},
        "seed_commitment": "0" * 64,
    }
    for s in (0, 1):
        players[s].match_start({"type": "match_start", "match_id": match_id, "seat": s, "game_config": config, "turn_timeout_ms": 1000})
    g = GearUp(rules, seed, match_id)
    g.run(players, counter)
    builds = [g.build(0), g.build(1)]
    engine = Engine(rules, builds, seed=seed, match_id=match_id)
    rounds = []
    while not engine.match_over():
        engine.start_round()
        last = ["idle", "idle"]
        while not engine.round_over():
            inputs = []
            for s in (0, 1):
                request = view.fight_request(engine, s, next(counter), 3250)
                answer = players[s].ask(request)
                action = answer[0] if answer else ("block" if last[s] == "block" else last[s] if last[s] in ("move_in", "move_out") else "idle")
                inputs.append(action)
            last = inputs
            engine.step(inputs)
        rounds.append(engine.finish_round())
    for s in (0, 1):
        players[s].match_end({"type": "match_end", "match_id": match_id, "winner": engine.match_winner()})
    return {
        "seed": seed,
        "specs": list(specs),
        "winner": engine.match_winner(),
        "rounds_won": list(engine.rounds_won),
        "rounds": rounds,
        "bodies": list(g.body),
        "attrs": [b.attrs for b in builds],
        "credits_left": list(g.credits),
        "violations": list(g.violations),
        "errors": [p.errors for p in players],
        "decide_ms_max": [max(p.decide_ms or [0.0]) for p in players],
        "decide_ms_mean": [sum(p.decide_ms) / max(1, len(p.decide_ms)) for p in players],
        "logs": [getattr(p, "log", "") for p in players],
    }
