# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""No-limit hold'em engine that follows the Chipzen poker protocol (Layer 2, v1).

It reproduces the rules a bot can observe on Chipzen, from
`docs/protocol/POKER-GAME-STATE-PROTOCOL.md` in the chipzen-sdk repository:

- Heads-up (two seats with chips, at a table of any size) the button posts the small
  blind and acts first preflop; the big blind acts first on later streets.
- `min_raise` is the current bet plus the last full raise increment (the big blind
  before any raise, and the big blind as the minimum bet on a new street). It is not
  capped by the stack. `max_raise` is the seat's bet this street plus its stack.
- A big blind shorter than the blind posts everything, but the bet to match stays at
  the full big blind; the unmatched part of a call is returned at settlement.
- An all-in raise smaller than a full raise does not reopen betting for seats that
  already acted. `raise` is offered only while another seat can still act.
- A raise amount outside the legal range is clamped into it.
- Side pots are settled from each seat's total contribution; odd chips go to the
  first winner left of the button, then clockwise.
- A timeout, or a reply the server cannot use, becomes check if legal, else fold.

`Hand` runs one hand and builds the exact wire payloads (`round_start.state`,
`turn_request`, `turn_result.details`, `phase_change.state`, `round_result.result`).
"""

import numpy as np

from . import cards as C
from . import evaluator as E

PHASES = ("preflop", "flop", "turn", "river")


def _cards(ints):
    return [C.name(int(c)) for c in ints]


class Hand:
    """One hand. Construct, then alternate `actor` / `request` / `act` until `done`.

    `stacks` are the seats' chips before the hand (0 for busted seats). `deck` is a
    permutation of the 52 cards: seat s is dealt deck[2s], deck[2s+1] and the board is
    deck[2n:2n+5], so swapping two bots between seats swaps their cards exactly.
    """

    def __init__(self, stacks, dealer, small_blind, big_blind, ante, deck, hand_number=1):
        n = len(stacks)
        self.n = n
        self.hand_number = hand_number
        self.start_stacks = list(stacks)
        self.stacks = list(stacks)
        self.sb, self.bb, self.ante = small_blind, big_blind, ante
        self.deck = [int(c) for c in deck]
        self.live = [s for s in range(n) if stacks[s] > 0]
        if dealer not in self.live:
            raise ValueError("dealer must be a live seat")
        self.dealer = dealer
        self.hole = {s: (self.deck[2 * s], self.deck[2 * s + 1]) for s in self.live}
        self.full_board = self.deck[2 * n: 2 * n + 5]
        self.board = []
        self.street = 0
        self.folded = set()
        self.bet = [0] * n
        self.contrib = [0] * n
        self.pot = 0
        self.history = []
        self.events = []  # ("turn_result", seat, details) / ("phase_change", state)
        self.result = None
        self.acted = set()

        if len(self.live) == 2:
            sb_seat, bb_seat = dealer, self._next_live(dealer)
        else:
            sb_seat = self._next_live(dealer)
            bb_seat = self._next_live(sb_seat)
        self.sb_seat, self.bb_seat = sb_seat, bb_seat
        self._post(sb_seat, small_blind, "post_small_blind", blind=True)
        self._post(bb_seat, big_blind, "post_big_blind", blind=True)
        if ante:
            for s in self._clockwise(dealer):
                self._post(s, ante, "post_ante", blind=False)
        self.post_blind_stacks = list(self.stacks)
        self.blind_pot = self.pot
        self.current_bet = big_blind
        self.increment = big_blind
        self.to_act = None
        first = bb_seat if len(self.live) > 2 else dealer
        if len(self.live) == 2:
            self.to_act = self._first_needing(dealer, include_start=True)
        else:
            self.to_act = self._first_needing(first, include_start=False)
        if self.to_act is None:
            self._end_street()

    # ------------------------------------------------------------------ seats
    def _next_live(self, seat):
        for k in range(1, self.n + 1):
            s = (seat + k) % self.n
            if s in self.hole:
                return s
        return seat

    def _clockwise(self, seat):
        """Live seats starting just left of `seat`, ending with `seat`."""
        return [(seat + k) % self.n for k in range(1, self.n + 1) if (seat + k) % self.n in self.hole]

    def _active(self):
        return [s for s in self.live if s not in self.folded]

    def _can_act(self, s):
        return s in self.hole and s not in self.folded and self.stacks[s] > 0

    def _needs_action(self, s):
        return self._can_act(s) and (s not in self.acted or self.bet[s] < self.current_bet)

    def _first_needing(self, seat, include_start):
        if include_start:
            order = [(seat + k) % self.n for k in range(self.n)]
        else:
            order = [(seat + k) % self.n for k in range(1, self.n + 1)]
        for s in order:
            if self._needs_action(s):
                return s
        return None

    # ---------------------------------------------------------------- posting
    def _post(self, seat, amount, kind, blind):
        paid = min(amount, self.stacks[seat])
        self.stacks[seat] -= paid
        self.contrib[seat] += paid
        self.pot += paid
        if blind:
            self.bet[seat] += paid
        self.history.append(
            {"seat": seat, "action": kind, "amount": paid, "phase": "preflop", "is_timeout": False}
        )

    # ------------------------------------------------------------ the decision
    @property
    def done(self):
        return self.result is not None

    @property
    def actor(self):
        return self.to_act

    def legal(self, seat):
        """(valid_actions, to_call, min_raise, max_raise) for the seat to act."""
        to_call = self.current_bet - self.bet[seat]
        max_raise = self.bet[seat] + self.stacks[seat]
        min_raise = self.current_bet + self.increment
        others_can_act = any(self._can_act(s) for s in self._active() if s != seat)
        can_raise = (
            seat not in self.acted
            and others_can_act
            and self.stacks[seat] > to_call
        )
        if to_call <= 0:
            valid = ["check"]
        else:
            valid = ["fold", "call"]
        if can_raise:
            valid.append("raise")
        return valid, max(0, to_call), min_raise, max_raise

    def request_state(self, seat):
        valid, to_call, min_raise, max_raise = self.legal(seat)
        state = {
            "hand_number": self.hand_number,
            "phase": PHASES[self.street],
            "board": _cards(self.board),
            "your_hole_cards": _cards(self.hole[seat]),
            "pot": self.pot,
            "your_stack": self.stacks[seat],
            "opponent_stacks": [self.stacks[s] for s in range(self.n) if s != seat],
            "to_call": to_call,
            "min_raise": min_raise,
            "max_raise": max_raise,
            "action_history": [dict(h) for h in self.history],
        }
        return valid, state

    def request(self, seat, request_id="", timeout_ms=5000):
        """The `turn_request` message for `seat`, as the server sends it."""
        valid, state = self.request_state(seat)
        return {
            "type": "turn_request",
            "seat": seat,
            "request_id": request_id,
            "timeout_ms": timeout_ms,
            "valid_actions": valid,
            "state": state,
        }

    def act(self, seat, action, amount=0, is_timeout=False):
        """Apply the actor's reply. Returns True if it was usable as sent.

        An action not in `valid_actions` becomes the server default (check, else
        fold) with `is_timeout` set, as the server does for an unusable reply.
        """
        if seat != self.to_act:
            raise ValueError(f"seat {seat} acted out of turn (expected {self.to_act})")
        valid, to_call, min_raise, max_raise = self.legal(seat)
        usable = action in valid
        if not usable:
            action = "check" if "check" in valid else "fold"
            is_timeout = True
        entry_amount = 0
        if action == "fold":
            self.folded.add(seat)
        elif action == "check":
            pass
        elif action == "call":
            paid = min(to_call, self.stacks[seat])
            self._commit(seat, paid)
            entry_amount = paid
        elif action == "raise":
            low = min(min_raise, max_raise)
            total = max(low, min(max_raise, int(amount)))
            paid = total - self.bet[seat]
            self._commit(seat, paid)
            if total - self.current_bet >= self.increment:
                self.increment = total - self.current_bet
                self.acted = set()
            self.current_bet = max(self.current_bet, total)
            entry_amount = total
        self.acted.add(seat)
        phase = PHASES[self.street]
        self.history.append(
            {"seat": seat, "action": action, "amount": entry_amount, "phase": phase,
             "is_timeout": bool(is_timeout)}
        )
        self.events.append(("turn_result", seat, {
            "action": action, "amount": entry_amount, "pot": self.pot,
            "stacks": list(self.stacks), "is_timeout": bool(is_timeout),
        }))
        if len(self._active()) == 1:
            self._settle()
            return usable
        self.to_act = self._first_needing(seat, include_start=False)
        if self.to_act is None:
            self._end_street()
        return usable

    def _commit(self, seat, paid):
        paid = max(0, min(paid, self.stacks[seat]))
        self.stacks[seat] -= paid
        self.bet[seat] += paid
        self.contrib[seat] += paid
        self.pot += paid

    # ---------------------------------------------------------------- streets
    def _end_street(self):
        while True:
            if self.street == 3:
                self._settle()
                return
            self.street += 1
            self.board = self.full_board[: 2 + self.street]
            self.bet = [0] * self.n
            self.current_bet = 0
            self.increment = self.bb
            self.acted = set()
            self.events.append(("phase_change", {"phase": PHASES[self.street],
                                                 "board": _cards(self.board)}))
            able = [s for s in self._active() if self.stacks[s] > 0]
            if len(able) >= 2:
                self.to_act = self._first_needing(self.dealer, include_start=False)
                if self.to_act is not None:
                    return

    # ------------------------------------------------------------- settlement
    def _settle(self):
        self.to_act = None
        active = self._active()
        values = {}
        showdown = []
        if len(active) > 1:
            board = self.full_board
            self.board = list(board)
            for s in active:
                seven = list(self.hole[s]) + list(board)
                values[s] = E.evaluate_one(seven)
            for s in sorted(active):
                showdown.append({
                    "seat": s,
                    "hole_cards": _cards(self.hole[s]),
                    "hand_rank": E.category_name(values[s]),
                    "best_hand": _cards(best_five(list(self.hole[s]) + list(board))),
                })
        payouts = [0] * self.n
        winners = set()
        levels = sorted({c for c in self.contrib if c > 0})
        previous = 0
        for level in levels:
            amount = sum(min(c, level) - min(c, previous) for c in self.contrib)
            eligible = [s for s in active if self.contrib[s] >= level] or list(active)
            previous = level
            if amount <= 0:
                continue
            if len(eligible) == 1:
                best = eligible
            else:
                top = max(values[s] for s in eligible)
                best = [s for s in eligible if values[s] == top]
            share, odd = divmod(amount, len(best))
            for s in best:
                payouts[s] += share
            for s in self._odd_chip_order(best)[:odd]:
                payouts[s] += 1
            if len(eligible) > 1 or len(active) == 1:
                winners.update(best)
        for s in range(self.n):
            self.stacks[s] += payouts[s]
        if not winners:
            winners = {s for s in range(self.n) if payouts[s] > 0}
        self.result = {
            "hand_number": self.hand_number,
            "winner_seats": sorted(winners),
            "pot": self.pot,
            "payouts": [{"seat": s, "amount": payouts[s]} for s in range(self.n) if payouts[s] > 0],
            "showdown": showdown,
            "action_history": [dict(h) for h in self.history],
            "stacks": list(self.stacks),
            "deck_commitment": "0" * 64,
            "deck_reveal": None,
        }
        assert sum(self.stacks) == sum(self.start_stacks), "chips not conserved"

    def _odd_chip_order(self, seats):
        order = [(self.dealer + k) % self.n for k in range(1, self.n + 1)]
        return [s for s in order if s in seats]

    # ----------------------------------------------------------- wire payloads
    def round_start_state(self, seat):
        return {
            "hand_number": self.hand_number,
            "dealer_seat": self.dealer,
            "your_hole_cards": _cards(self.hole[seat]) if seat in self.hole else [],
            "pot": self.blind_pot,
            "post_blind_stacks": list(self.post_blind_stacks),
            "stacks": list(self.start_stacks),
            "deck_commitment": "0" * 64,
        }


def best_five(seven):
    from itertools import combinations
    subsets = list(combinations(seven, 5))
    values = E.evaluate(np.array(subsets, dtype=np.int64))
    return list(subsets[int(np.argmax(values))])


def next_dealer(stacks, dealer):
    """The button moves to the next seat that still has chips."""
    n = len(stacks)
    for k in range(1, n + 1):
        s = (dealer + k) % n
        if stacks[s] > 0:
            return s
    return dealer
