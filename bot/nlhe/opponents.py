# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Per-seat tendencies over a match, from completed hands' public action histories.

The bot calls `Tracker.update(action_history)` from `on_round_result`; the trainer
calls it after every simulated hand, so both produce the same numbers. Only
finished hands count: the current hand's actions reach the model as action tokens.

Each rate is a Beta-prior posterior mean (`PRIORS`, `PRIOR_WEIGHT` pseudo-counts),
so a seat seen for a few hands reads near the population and a seat seen for
hundreds reads from its own record.
"""

import numpy as np

# counts per seat
HANDS, VPIP, PFR, RERAISE_CHANCES, RERAISES, AGGRESSIVE, PASSIVE, FACED_BET, FOLDED_TO_BET = range(9)
FOURBET_CHANCES, FOURBETS = 9, 10  # preflop actions facing a 3-bet or more, and raises among them (not features)
N_COUNTS = 11
# (numerator, denominator, prior mean)
RATES = (
    (VPIP, HANDS, 0.60),
    (PFR, HANDS, 0.35),
    (RERAISES, RERAISE_CHANCES, 0.15),
    (AGGRESSIVE, None, 0.35),       # denominator: aggressive + passive postflop actions
    (FOLDED_TO_BET, FACED_BET, 0.40),
)
PRIOR_WEIGHT = 8.0
CONFIDENCE_HANDS = 30.0
N_FEATURES = len(RATES) + 1
# Per-seat rows (`seat_row`) add confidences that count the opportunities behind the
# postflop rates rather than hands seen: a seat seen for 100 hands that has faced
# three bets has a fold-to-bet rate close to the prior.
CONFIDENCE_CHANCES = 10.0
N_SEAT_STATS = N_FEATURES + 2


class Tracker:
    def __init__(self):
        self.counts = {}

    def _row(self, seat):
        row = self.counts.get(seat)
        if row is None:
            row = np.zeros(N_COUNTS, dtype=np.float64)
            self.counts[seat] = row
        return row

    def update(self, history):
        """Fold one completed hand's `action_history` (list of protocol dicts) in."""
        street = "preflop"
        bets = {}
        current = 0
        raised_preflop = False
        raises = 0
        seen, vpip, pfr = set(), set(), set()
        for h in history:
            seat = h.get("seat")
            kind = h.get("action")
            amount = int(h.get("amount", 0))
            phase = h.get("phase", "preflop")
            if seat is None:
                continue
            if phase != street:
                street = phase
                bets = {}
                current = 0
            row = self._row(seat)
            if seat not in seen:
                seen.add(seat)
                row[HANDS] += 1
            if kind in ("post_small_blind", "post_big_blind"):
                bets[seat] = bets.get(seat, 0) + amount
                current = max(current, bets[seat])
                continue
            if kind == "post_ante":
                continue
            facing = current > bets.get(seat, 0)
            if street == "preflop":
                if kind in ("call", "raise"):
                    vpip.add(seat)
                if raised_preflop and kind in ("fold", "call", "raise"):
                    row[RERAISE_CHANCES] += 1
                    if kind == "raise":
                        row[RERAISES] += 1
                if raises >= 2 and facing and kind in ("fold", "call", "raise"):
                    row[FOURBET_CHANCES] += 1
                    if kind == "raise":
                        row[FOURBETS] += 1
                if kind == "raise":
                    pfr.add(seat)
                    raised_preflop = True
                    raises += 1
            else:
                if kind == "raise":
                    row[AGGRESSIVE] += 1
                elif kind in ("check", "call"):
                    row[PASSIVE] += 1
                if facing:
                    row[FACED_BET] += 1
                    if kind == "fold":
                        row[FOLDED_TO_BET] += 1
            if kind == "raise":
                bets[seat] = amount
                current = max(current, amount)
            elif kind == "call":
                bets[seat] = bets.get(seat, 0) + amount
        for seat in vpip:
            self.counts[seat][VPIP] += 1
        for seat in pfr:
            self.counts[seat][PFR] += 1

    def rates(self, seat):
        row = self.counts.get(seat)
        if row is None:
            row = np.zeros(N_COUNTS)
        out = []
        for num, den, prior in RATES:
            d = row[AGGRESSIVE] + row[PASSIVE] if den is None else row[den]
            out.append((row[num] + prior * PRIOR_WEIGHT) / (d + PRIOR_WEIGHT))
        out.append(row[HANDS] / (row[HANDS] + CONFIDENCE_HANDS))
        return np.array(out, dtype=np.float32)

    def seat_row(self, seat):
        """`rates(seat)` plus two confidences, chances / (chances + CONFIDENCE_CHANCES):
        bets faced after the flop (behind fold to a bet) and postflop actions (behind
        aggression)."""
        row = self.counts.get(seat)
        faced, actions = (0.0, 0.0) if row is None else (row[FACED_BET], row[AGGRESSIVE] + row[PASSIVE])
        extra = [faced / (faced + CONFIDENCE_CHANCES), actions / (actions + CONFIDENCE_CHANCES)]
        return np.concatenate([self.rates(seat), np.array(extra, dtype=np.float32)])

    def seat_rows(self, seats):
        """{seat: seat_row(seat)} for `seats`."""
        return {s: self.seat_row(s) for s in seats}

    def fourbets(self, seat):
        """(preflop actions facing a 3-bet or more, raises among them) for `seat`."""
        row = self.counts.get(seat)
        return (0.0, 0.0) if row is None else (float(row[FOURBET_CHANCES]), float(row[FOURBETS]))

    def features(self, seats):
        """Mean of `rates` over `seats` (the opponents still in the hand)."""
        if not seats:
            return self.rates(-1)
        return np.mean([self.rates(s) for s in seats], axis=0).astype(np.float32)
