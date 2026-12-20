# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Match memory: one token per completed hand, describing what one opponent did.

`summarize(result, dealer, opponent, me, big_blind)` turns a Chipzen
`round_result.result` payload (the engine builds the same dict) into a fixed-length
vector about `opponent` in that hand: position, preflop entry and raising, per-street
presence, aggression, folds to bets and largest bet relative to the pot, whether the
hand reached showdown and, if their cards were shown, how strong they were (made-hand
class, percentile against every combo on the final board, preflop strength), plus
their chip result. The range model reads the last `MAX_MEMORY` of these.

Only information both players saw is used: showdown cards are public at the end of
the hand, and cards of a player who folded are never revealed.
"""

import math

import numpy as np

from . import cards as C
from . import evaluator as E

MAX_MEMORY = 24
F_MEMORY = 25
STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


def _slog(x, scale=5.0):
    return math.copysign(math.log1p(abs(x)), x) / scale


def summarize(result, dealer, opponent, me, big_blind, preflop_table=None):
    """Feature layout: 0 present, 1 age (set by `MatchMemory.tokens`), 2 on the button,
    3-5 preflop call-or-raise / raise / re-raise, 6-14 flop, turn, river (saw the street,
    aggression, folded to a bet), 15-17 largest bet per street relative to the pot,
    18 reached showdown, 19 shown made-hand class, 20 cards shown, 21 shown strength
    percentile on the final board, 22 shown preflop strength, 23 chip result, 24 pot."""
    v = np.zeros(F_MEMORY, dtype=np.float32)
    v[0] = 1.0
    v[2] = float(dealer == opponent)
    history = result.get("action_history") or []
    bb = max(1, big_blind)
    bets = {}
    current = 0
    street = 0
    raised = False
    active_streets = set()
    folded = False
    pot = 0
    for h in history:
        s = h.get("seat")
        kind = h.get("action", "")
        amount = int(h.get("amount", 0))
        hs = STREETS.get(h.get("phase", "preflop"), 0)
        if hs != street:
            street = hs
            bets = {}
            current = 0
        if s == opponent and not folded:
            active_streets.add(hs)
        added = 0
        if kind in ("post_small_blind", "post_big_blind"):
            added = amount
            bets[s] = bets.get(s, 0) + amount
            current = max(current, bets[s])
        elif kind == "post_ante":
            added = amount
        elif kind == "call":
            added = amount
            bets[s] = bets.get(s, 0) + amount
        elif kind == "raise":
            added = max(0, amount - bets.get(s, 0))
        facing = current > bets.get(s, 0)
        if s == opponent:
            if hs == 0:
                if kind in ("call", "raise"):
                    v[3] = 1.0
                if kind == "raise":
                    v[4] = 1.0
                    if raised:
                        v[5] = 1.0
            else:
                base = 6 + 3 * (hs - 1)
                if kind == "raise":
                    v[base + 1] = min(1.0, v[base + 1] + 0.5)  # 0.5 per bet or raise, capped
                    v[15 + hs - 1] = max(v[15 + hs - 1], min(4.0, added / max(1, pot)) / 2.0)
                if kind == "fold" and facing:
                    v[base + 2] = 1.0
            if kind == "fold":
                folded = True
        if kind == "raise":
            bets[s] = amount
            current = max(current, amount)
            if hs == 0:
                raised = True
        pot += added
    for hs in (1, 2, 3):
        v[6 + 3 * (hs - 1)] = float(hs in active_streets)
    shown = {e["seat"]: e for e in result.get("showdown") or []}
    if opponent in shown:
        v[18] = 1.0
        entry = shown[opponent]
        hole = [C.parse(c) for c in entry.get("hole_cards", [])]
        board = _final_board(result, entry)
        if len(hole) == 2:
            v[20] = 1.0
            if len(board) == 5:
                value = E.evaluate_one(hole + board)
                v[19] = E.category(value) / 8.0
                values = E.combo_values(board)
                live = values >= 0
                v[21] = float((values[live] < value).mean() + 0.5 * (values[live] == value).mean())
            if preflop_table is not None:
                v[22] = float(preflop_table[C.hand_class(*hole), 0])
    payout = sum(p["amount"] for p in result.get("payouts") or [] if p["seat"] == opponent)
    paid = 0
    street_bets = {}
    for h in history:
        if h.get("seat") != opponent:
            continue
        kind = h.get("action", "")
        hs = STREETS.get(h.get("phase", "preflop"), 0)
        if kind in ("post_small_blind", "post_big_blind", "post_ante", "call"):
            paid += int(h.get("amount", 0))
            if kind != "post_ante":
                street_bets[hs] = street_bets.get(hs, 0) + int(h.get("amount", 0))
        elif kind == "raise":
            paid += max(0, int(h.get("amount", 0)) - street_bets.get(hs, 0))
            street_bets[hs] = int(h.get("amount", 0))
    v[23] = _slog((payout - paid) / bb)
    v[24] = _slog(int(result.get("pot", 0)) / bb)
    return v


def _final_board(result, entry):
    """The five board cards. A Chipzen `round_result` does not list the board, so the
    bot records it from `phase_change` messages and passes it in as `result["board"]`
    (see `MatchMemory.update`); the trainer passes the engine's board the same way."""
    board = result.get("board")
    return [C.parse(c) for c in board] if board else []


class MatchMemory:
    """Per-opponent hand summaries for one match, from our seat's point of view."""

    def __init__(self, preflop_table=None):
        self.hands = {}
        self.preflop_table = preflop_table

    def update(self, result, dealer, me, big_blind, board=None):
        if board is not None and "board" not in result:
            result = dict(result, board=board)
        seats = {h.get("seat") for h in result.get("action_history") or []}
        for s in seats:
            if s is None or s == me:
                continue
            self.hands.setdefault(s, []).append(
                summarize(result, dealer, s, me, big_blind, self.preflop_table))
            if len(self.hands[s]) > MAX_MEMORY:
                self.hands[s] = self.hands[s][-MAX_MEMORY:]

    def tokens(self, opponent):
        """(MAX_MEMORY, F_MEMORY) left-aligned, oldest first, with ages filled in."""
        rows = self.hands.get(opponent, [])
        out = np.zeros((MAX_MEMORY, F_MEMORY), dtype=np.float32)
        valid = np.zeros(MAX_MEMORY, dtype=bool)
        n = len(rows)
        for i, row in enumerate(rows):
            out[i] = row
            out[i, 1] = math.log1p(n - i) / 3.0
            valid[i] = True
        return out, valid
