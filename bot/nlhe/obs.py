# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The decision state, reconstructed from what a Chipzen `GameState` carries.

`observe(state, big_blind)` accepts the SDK's `GameState` (training builds the same
object from the engine's wire payloads with `GameState.from_turn_request`, so the
bot and the trainer read identical inputs). It rebuilds each seat's bet this
street and contribution this hand from `action_history`, the live seats and each
seat's position as defined in the protocol (section 5.9), and the legal-action
facts. Nothing here guesses hidden information.
"""

from . import cards as C

STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
ACTION_CODES = {"post_small_blind": 0, "post_big_blind": 0, "post_ante": 1, "fold": 2,
                "check": 3, "call": 4, "raise": 5}


class Obs:
    __slots__ = (
        "hole", "board", "street", "pot", "seat", "dealer", "n_seats", "stacks", "bb",
        "to_call", "min_raise", "max_raise", "valid", "history", "live", "position",
        "active", "folded", "bets", "contrib", "current_bet", "raises_street",
        "raises_hand", "aggressor", "street_aggressor", "acted_street", "start_stacks",
    )


def big_blind_from_history(history, default=0):
    for h in history:
        if h.get("action") == "post_big_blind":
            return max(1, int(h.get("amount", 1)))
    return max(1, default)


def observe(state, big_blind=0):
    o = Obs()
    o.hole = tuple(C.parse(c) for c in state.hole_cards)
    o.board = tuple(C.parse(c) for c in state.board)
    o.street = STREETS.get(state.phase, len(o.board) and len(o.board) - 2)
    o.pot = int(state.pot)
    o.seat = int(state.your_seat)
    o.dealer = int(state.dealer_seat)
    o.n_seats = len(state.opponent_stacks) + 1
    stacks = list(state.opponent_stacks)
    stacks.insert(o.seat, int(state.your_stack))
    o.stacks = stacks
    history = state.action_history or []
    # A posted big blind can be short (all-in), so prefer the configured blind.
    o.bb = big_blind if big_blind > 0 else big_blind_from_history(history, 1)
    o.min_raise = int(state.min_raise)
    o.max_raise = int(state.max_raise)
    o.valid = frozenset(state.valid_actions)
    o.to_call = max(0, min(int(state.to_call), o.stacks[o.seat]))

    n = o.n_seats
    bets = [0] * n
    contrib = [0] * n
    folded = set()
    acted_street = set()
    street = 0
    current_bet = o.bb
    raises_street = 0
    raises_hand = 0
    aggressor = -1          # last raiser on a finished street
    street_aggressor = -1   # last raiser on the current street
    parsed = []
    for h in history:
        s = int(h.get("seat", -1))
        kind = h.get("action", "")
        amount = int(h.get("amount", 0))
        hs = STREETS.get(h.get("phase", "preflop"), 0)
        if hs != street:
            street = hs
            bets = [0] * n
            current_bet = 0
            raises_street = 0
            acted_street = set()
            if street_aggressor >= 0:
                aggressor = street_aggressor
            street_aggressor = -1
        if not 0 <= s < n or kind not in ACTION_CODES:
            continue
        added = 0
        if kind in ("post_small_blind", "post_big_blind"):
            added = amount
            bets[s] += amount
        elif kind == "post_ante":
            added = amount
        elif kind == "call":
            added = amount
            bets[s] += amount
            acted_street.add(s)
        elif kind == "raise":
            added = max(0, amount - bets[s])
            bets[s] = amount
            current_bet = max(current_bet, amount)
            raises_street += 1
            raises_hand += 1
            street_aggressor = s
            acted_street.add(s)
        elif kind == "fold":
            folded.add(s)
            acted_street.add(s)
        elif kind == "check":
            acted_street.add(s)
        contrib[s] += added
        pot_before = sum(contrib) - added
        parsed.append((s, ACTION_CODES[kind], kind, amount, added, hs, pot_before,
                       bool(h.get("is_timeout", False))))
    if o.street != street:
        # A new street started with no action yet: bets reset.
        bets = [0] * n
        current_bet = 0
        raises_street = 0
        acted_street = set()
        if street_aggressor >= 0:
            aggressor = street_aggressor
        street_aggressor = -1
    o.history = parsed
    o.bets = bets
    o.contrib = contrib
    o.folded = folded
    o.acted_street = acted_street
    o.current_bet = current_bet
    o.raises_street = raises_street
    o.raises_hand = raises_hand
    o.aggressor = aggressor
    o.street_aggressor = street_aggressor
    o.start_stacks = [o.stacks[s] + contrib[s] for s in range(n)]

    acted = {p[0] for p in parsed}
    live = {o.seat, o.dealer}
    live.update(s for s in range(n) if o.stacks[s] > 0 or s in acted)
    o.live = sorted(live)
    k = len(o.live)
    d = o.live.index(o.dealer)
    o.position = {s: (i - d) % k for i, s in enumerate(o.live)}
    o.active = [s for s in o.live if s not in folded]
    return o


def position_kind(o, seat):
    """0 button, 1 small blind, 2 big blind, 3 other (heads-up: button is the SB)."""
    p = o.position.get(seat, 3)
    if len(o.live) == 2:
        return 0 if p == 0 else 2
    return min(p, 3)


def opponents_in_hand(o):
    return [s for s in o.active if s != o.seat]


def effective_behind(o):
    """Chips we can still put in that some active opponent can match."""
    mine = o.stacks[o.seat] + o.bets[o.seat]
    best = 0
    for s in opponents_in_hand(o):
        best = max(best, o.stacks[s] + o.bets[s])
    return max(0, min(mine, best) - o.bets[o.seat])
