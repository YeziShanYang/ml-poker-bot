# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Local matches between Chipzen `Bot` objects, through the SDK's own parsing.

Each bot receives the same message sequence the SDK client would hand it: the
`match_start` message, then per hand `round_start`, `turn_result` and `phase_change`
broadcasts, `round_result`, and `decide(GameState)` built by
`GameState.from_turn_request(message, your_seat=..., dealer_seat=...)`, exactly as
`chipzen.client` does. Replies are applied with the server's rules: a reply outside
`valid_actions` (including the SDK's `all_in`, which the server rejects) or an
exception becomes check-else-fold and is counted as an error.

Randomness is isolated per seat. Before any call into a bot, the harness installs
that seat's own state for the global `random` and NumPy generators and saves it
afterwards, so one bot's extra draws never change another's behaviour, and a
deterministic bot playing itself on mirrored decks scores exactly zero.

Two formats:
- `play_match`: an elimination freezeout (Chipzen bot-vs-bot), optional hand cap.
- `play_cash`: every hand starts from fixed stacks, for low-variance chip rates.
`duplicate` runs a format twice on the same decks with the two bots' seats swapped.
Both formats also report each seat's all-in luck (`sim.luck`), which evaluation
subtracts to remove the noise of all-in runouts without biasing the result.
"""

import random
import time
import zlib

import numpy as np
from chipzen import GameState

from .engine import Hand, next_dealer
from .luck import allin_luck


class SeatRandom:
    """Holds one seat's global-RNG states and swaps them in around each call."""

    def __init__(self, seed):
        r = random.Random(seed)
        self.py_state = r.getstate()
        self.np_state = np.random.RandomState(seed % (2**32)).get_state()

    def __enter__(self):
        self._saved = (random.getstate(), np.random.get_state())
        random.setstate(self.py_state)
        np.random.set_state(self.np_state)
        return self

    def __exit__(self, *exc):
        self.py_state = random.getstate()
        self.np_state = np.random.get_state()
        random.setstate(self._saved[0])
        np.random.set_state(self._saved[1])
        return False


class Seat:
    def __init__(self, bot, seed):
        self.bot = bot
        self.rng = SeatRandom(seed)
        self.errors = 0
        self.decisions = 0
        self.decide_ms = []

    def call(self, hook, *args):
        try:
            with self.rng:
                return getattr(self.bot, hook)(*args)
        except Exception:  # noqa: BLE001 - the SDK logs hook errors and carries on
            self.errors += 1
            return None


def _deck(rng):
    return rng.permutation(52)


def _broadcast_events(hand, seats, sent):
    while sent < len(hand.events):
        event = hand.events[sent]
        sent += 1
        if event[0] == "turn_result":
            _, seat, details = event
            msg = {"type": "turn_result", "seat": seat, "details": details}
        else:
            msg = {"type": "phase_change", "state": event[1]}
        hook = "on_turn_result" if event[0] == "turn_result" else "on_phase_change"
        for s in seats:
            s.call(hook, msg)
    return sent


def play_hand(hand, seats, timeout_ms=5000):
    """Run one `Hand` to completion, delivering every message to every seat."""
    for s, seat in enumerate(seats):
        seat.call("on_round_start", {
            "type": "round_start", "round_id": f"r_{hand.hand_number}",
            "round_number": hand.hand_number, "state": hand.round_start_state(s),
        })
    sent = _broadcast_events(hand, seats, 0)
    while not hand.done:
        s = hand.actor
        seat = seats[s]
        msg = hand.request(s, request_id=f"req_{hand.hand_number}_{len(hand.history)}",
                           timeout_ms=timeout_ms)
        state = GameState.from_turn_request(msg, your_seat=s, dealer_seat=hand.dealer)
        seat.decisions += 1
        start = time.perf_counter()
        try:
            with seat.rng:
                action = seat.bot.decide(state)
            name, amount = action.action, action.amount
        except Exception:  # noqa: BLE001 - SDK safe_mode sends fold; server may default
            seat.errors += 1
            name, amount = "fold", 0
        seat.decide_ms.append((time.perf_counter() - start) * 1000)
        if not hand.act(s, name, amount):
            seat.errors += 1
        sent = _broadcast_events(hand, seats, sent)
    for seat in seats:
        seat.call("on_round_result", {
            "type": "round_result", "round_id": f"r_{hand.hand_number}",
            "round_number": hand.hand_number, "result": hand.result,
        })


def _match_start(seats, config, timeout_ms, names=None):
    roster = [{"seat": s, "display_name": (names[s] if names and names[s] else f"seat{s}"), "participant_id": f"p_{s}"}
              for s in range(len(seats))]
    for s, seat in enumerate(seats):
        seat.call("on_match_start", {
            "type": "match_start", "match_id": "local",
            "seats": [dict(r, is_self=(r["seat"] == s)) for r in roster],
            "game_config": dict(config, num_players=len(seats)),
            "turn_timeout_ms": timeout_ms, "your_seat": s,
        })


def stable_seed(*parts):
    """A process-independent 63-bit seed from ints and strings (unlike `hash`)."""
    ints = [p if isinstance(p, int) else zlib.crc32(str(p).encode()) for p in parts]
    return int(np.random.SeedSequence(ints).generate_state(1, dtype=np.uint64)[0] >> 1)


def _seat_seeds(seed, n):
    return [stable_seed(seed, "seat", s) for s in range(n)]


# Chipzen's freezeout levels as multiples of the starting blinds, 20 hands each (read
# from 6-max match replays: 50/100, 75/150, 100/200, ... 2000/4000).
CHIPZEN_LEVELS = (1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 20, 30, 40)
CHIPZEN_LEVEL_HANDS = 20


def blinds_at(hand_number, small_blind, big_blind, escalate_every=None, factor=2.0, levels=None):
    """Blinds for a hand under an optional schedule that changes them every N hands.

    Without `levels` the blinds are multiplied by `factor` at each change. With `levels`
    (multiples of the starting blinds, one per level) they follow that list, and past
    its end keep multiplying by `factor`."""
    if not escalate_every:
        return small_blind, big_blind
    level = (hand_number - 1) // escalate_every
    if levels:
        mult = levels[level] if level < len(levels) else levels[-1] * factor ** (level - len(levels) + 1)
    else:
        mult = factor ** level
    return int(round(small_blind * mult)), int(round(big_blind * mult))


def play_match(bots, seed, starting_stack=1000, small_blind=5, big_blind=10, ante=0,
               max_hands=None, first_dealer=0, timeout_ms=5000, escalate_every=None,
               escalate_factor=2.0, record=False, levels=None, until_out=None, names=None):
    """Elimination match. `bots[s]` sits in seat s. Returns a summary dict.

    With `record`, also each hand's start and end stacks, blinds, dealer, hole cards,
    the five board cards dealt for it (including any the hand did not reach), action
    history and heads-up all-in details from `sim.luck` (`hand_records`).

    With `escalate_every`, blinds are multiplied by `escalate_factor` every that many
    hands, as Chipzen tournaments and longer matches escalate them; `match_start` still
    reports the starting blinds. `levels` gives the schedule explicitly (`blinds_at`).

    With `until_out`, the match stops after the hand in which that seat busts. `names[s]`, when
    given, is seat s's display name at match start (default "seat<s>")."""
    seats = [Seat(b, sd) for b, sd in zip(bots, _seat_seeds(seed, len(bots)))]
    config = {"variant": "nlhe", "starting_stack": starting_stack,
              "small_blind": small_blind, "big_blind": big_blind, "ante": ante}
    _match_start(seats, config, timeout_ms, names)
    deck_rng = np.random.default_rng(stable_seed(seed, "deck"))
    luck_rng = np.random.default_rng(stable_seed(seed, "luck"))
    stacks = [starting_stack] * len(bots)
    dealer = first_dealer
    hands = 0
    luck = [0.0] * len(bots)
    depths = []  # effective stack in big blinds at the start of each hand
    records = []
    while sum(1 for x in stacks if x > 0) > 1 and (max_hands is None or hands < max_hands) \
            and (until_out is None or stacks[until_out] > 0):
        hands += 1
        sb, bb = blinds_at(hands, small_blind, big_blind, escalate_every, escalate_factor, levels)
        live = sorted(x for x in stacks if x > 0)
        depths.append(live[-2] / bb)
        hand = Hand(stacks, dealer, sb, bb, ante, _deck(deck_rng), hands)
        play_hand(hand, seats, timeout_ms)
        info = {}
        if len(hand.live) == 2:
            for s, x in allin_luck(hand, luck_rng, info).items():
                luck[s] += x
        if record:
            records.append({"n": hands, "bb": bb, "dealer": dealer, "start": list(stacks),
                            "end": list(hand.stacks), "hole": {s: [int(c) for c in cs] for s, cs in hand.hole.items()},
                            "full_board": [int(c) for c in hand.full_board],
                            "history": [dict(e) for e in hand.history], "allin": info or None})
        stacks = list(hand.stacks)
        dealer = next_dealer(stacks, dealer)
    for seat in seats:
        seat.call("on_match_end", {"type": "match_end", "final_stacks": stacks})
    leader = max(range(len(stacks)), key=lambda s: stacks[s])
    out = {"stacks": stacks, "hands": hands, "winner": leader, "luck": luck, "depths": depths,
           "errors": [s.errors for s in seats], "decisions": [s.decisions for s in seats],
           "decide_ms": [s.decide_ms for s in seats]}
    if record:
        out["hand_records"] = records
    return out


def play_cash(bots, seed, hands, stack_bb=100, small_blind=5, big_blind=10, ante=0,
              timeout_ms=5000, record=False):
    """Every hand starts at `stack_bb` big blinds per seat; the button rotates.

    Returns per-seat chip results per hand (array hands x seats) and diagnostics.
    With `record`, also each hand's dealer, hole cards, board, action history and
    whether it reached showdown (`hand_records`).
    """
    n = len(bots)
    seats = [Seat(b, sd) for b, sd in zip(bots, _seat_seeds(seed, n))]
    start = int(round(stack_bb * big_blind))
    config = {"variant": "nlhe", "starting_stack": start, "small_blind": small_blind,
              "big_blind": big_blind, "ante": ante}
    _match_start(seats, config, timeout_ms)
    deck_rng = np.random.default_rng(stable_seed(seed, "deck"))
    luck_rng = np.random.default_rng(stable_seed(seed, "luck"))
    results = np.zeros((hands, n), dtype=np.int64)
    luck = np.zeros((hands, n))
    records = []
    for h in range(hands):
        hand = Hand([start] * n, h % n, small_blind, big_blind, ante, _deck(deck_rng), h + 1)
        play_hand(hand, seats, timeout_ms)
        results[h] = np.array(hand.stacks) - start
        for s, x in allin_luck(hand, luck_rng).items():
            luck[h, s] = x
        if record:
            records.append({"dealer": hand.dealer, "hole": {s: [int(c) for c in cs] for s, cs in hand.hole.items()},
                            "board": [int(c) for c in hand.board], "history": [dict(e) for e in hand.history],
                            "showdown": bool(hand.result["showdown"])})
    out = {"results": results, "luck": luck, "errors": [s.errors for s in seats],
           "decisions": [s.decisions for s in seats],
           "decide_ms": [s.decide_ms for s in seats]}
    if record:
        out["hand_records"] = records
    return out


def duplicate_cash(make_a, make_b, seed, hands, **kw):
    """Heads-up duplicate: A in seat 0 then seat 1 on the same decks.

    Returns A's average chip result per hand over the two seatings (array of length
    `hands`; each entry is one independent duplicate pair), the same with all-in
    luck removed (`a_adjusted`, see `sim.luck`) and diagnostics.
    """
    first = play_cash([make_a(), make_b()], seed, hands, **kw)
    second = play_cash([make_b(), make_a()], seed, hands, **kw)
    a = (first["results"][:, 0] + second["results"][:, 1]) / 2
    luck = (first["luck"][:, 0] + second["luck"][:, 1]) / 2
    return {"a": a, "a_adjusted": a - luck, "errors_a": first["errors"][0] + second["errors"][1],
            "errors_b": first["errors"][1] + second["errors"][0],
            "decide_ms_a": first["decide_ms"][0] + second["decide_ms"][1]}


def summarize(chips, big_blind=10, hands_per_unit=100):
    """Mean and 95% interval in big blinds per 100 hands (per independent unit)."""
    x = np.asarray(chips, dtype=float) / big_blind
    mean = x.mean() * hands_per_unit
    se = x.std(ddof=1) / np.sqrt(len(x)) * hands_per_unit if len(x) > 1 else float("nan")
    return mean, mean - 1.96 * se, mean + 1.96 * se
