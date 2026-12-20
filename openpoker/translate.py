# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Open Poker messages to the Chipzen-shaped messages the bot reads, and back.

The bot (bot/bot.py) was written against Chipzen's protocol: `match_start`,
`round_start`, a `turn_request` turned into a `GameState`, `phase_change` and
`round_result` with a Chipzen `action_history`. `HandState` rebuilds that history
from Open Poker's stream:

- Blinds are not broadcast as actions. The first `table_state` of a hand shows each
  seat's posted bet, and the blinds are taken from it (small blind, then big blind,
  in seat order from the button). Without a snapshot they are inferred from the
  button and the seats dealt in.
- `player_action.street` is the street after the action (a call that closes the
  flop is labelled "turn"), so the street is tracked from `community_cards`.
- Raises carry a raise-to total (`amount_mode: "to_total"`). Calls carry no amount;
  the chips added come from `contribution_delta` (or the stack change).
- `all_in` becomes a Chipzen raise when it raises the bet and a call otherwise.

Stacks in the `GameState` are listed for all six seats; seats not dealt into the
hand are given 0, so the bot's live-seat and position logic sees only real players.

`BotPlayer` drives a `TransformerBot`: each table is a new match for the bot's
opponent tracking, and a seat's tracking is cleared when a different player sits
there. The bot runs with the tournament veto off, since Open Poker ranks chip
totals rather than eliminations.
"""

STREETS = ("preflop", "flop", "turn", "river")
N_SEATS = 6


def _int(x, default=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


class HandState:
    """One hand, rebuilt as Chipzen sees it."""

    def __init__(self, hand_id, hand_number, me, dealer, sb, bb, stacks, names):
        self.hand_id = hand_id
        self.hand_number = hand_number
        self.me = me
        self.dealer = dealer
        self.sb, self.bb = sb, bb
        self.names = dict(names)
        self.known_stacks = dict(stacks)  # seat -> stack before the hand, from the table so far
        self.hole = []
        self.board = []
        self.street = 0
        self.in_hand = None  # seats dealt in, once a snapshot shows them
        self.start = None  # seat -> stack at the start of the hand (before blinds)
        self.history = []
        self.bets = {}
        self.current_bet = 0
        self.increment = bb  # the last full raise on this street (the engine's min-raise step)
        self.stacks = {}
        self.blinds_done = False
        self.started = False  # round_start delivered to the bot

    # ---------------------------------------------------------------- inputs
    def snapshot(self, msg):
        """A `table_state` for this hand: seats dealt in, and (first time) blinds."""
        seats = [s for s in msg.get("seats") or [] if isinstance(s, dict)]
        hero = msg.get("hero") or {}
        if hero.get("hole_cards") and not self.hole:
            self.hole = list(hero["hole_cards"])
        if not self.blinds_done and msg.get("street") == "preflop" and not self.history:
            dealt = [s for s in seats if s.get("in_hand")]
            if dealt:
                self.in_hand = sorted(_int(s["seat"]) for s in dealt)
                self.start = {_int(s["seat"]): _int(s.get("stack")) + _int(s.get("bet")) for s in dealt}
                self.stacks = {_int(s["seat"]): _int(s.get("stack")) for s in dealt}
                posted = {_int(s["seat"]): _int(s.get("bet")) for s in dealt if _int(s.get("bet")) > 0}
                self._post_blinds(posted)
        for s in seats:
            if s.get("name"):
                self.names[_int(s["seat"])] = s["name"]

    def _blind_seats(self, seats):
        seats = sorted(seats)
        if len(seats) < 2:
            return None, None
        if len(seats) == 2:
            sb = self.dealer if self.dealer in seats else seats[0]
            return sb, next(s for s in seats if s != sb)
        after = [s for s in seats if s > self.dealer] + [s for s in seats if s <= self.dealer]
        return after[0], after[1]

    def _post_blinds(self, posted=None):
        """Synthesize post_small_blind / post_big_blind entries (Chipzen records them)."""
        if self.blinds_done:
            return
        seats = self.in_hand or sorted(s for s, x in self.known_stacks.items() if x > 0)
        if self.start is None:
            self.start = {s: self.known_stacks.get(s, 0) for s in seats}
            self.stacks = dict(self.start)
        sb_seat, bb_seat = self._blind_seats(seats)
        for seat, kind, size in ((sb_seat, "post_small_blind", self.sb), (bb_seat, "post_big_blind", self.bb)):
            if seat is None:
                continue
            if posted is not None:
                amount = posted.get(seat, 0)
            else:
                amount = min(size, self.start.get(seat, 0))
                self.stacks[seat] = self.start.get(seat, 0) - amount
            if amount > 0:
                self.history.append({"seat": seat, "action": kind, "amount": amount, "phase": "preflop",
                                     "is_timeout": False})
                self.bets[seat] = self.bets.get(seat, 0) + amount
        self.current_bet = max([self.bb] + list(self.bets.values()))
        self.blinds_done = True

    def ensure_blinds(self):
        if not self.blinds_done:
            self._post_blinds()

    def action(self, msg):
        """A `player_action`: append its Chipzen entry."""
        self.ensure_blinds()
        seat = _int(msg.get("seat"), -1)
        kind = msg.get("action")
        before = msg.get("stack_before", msg.get("player_stack_before"))
        after = msg.get("stack_after", msg.get("player_stack_after", msg.get("stack")))
        added = msg.get("contribution_delta")
        if added is None and before is not None and after is not None:
            added = _int(before) - _int(after)
        added = max(0, _int(added))
        if kind == "all_in":
            # Open Poker reports an all_in with the state before it (stack_after equal to
            # stack_before, contribution_delta 0, pot unchanged): the shove is the whole stack.
            whole = _int(before) if before is not None else self.stacks.get(seat, 0)
            added = max(added, whole)
            after = 0
        if after is not None:
            self.stacks[seat] = _int(after)
        bet = self.bets.get(seat, 0)
        phase = STREETS[self.street]
        entry = {"seat": seat, "phase": phase, "is_timeout": msg.get("reason") == "timeout"}
        if kind == "fold":
            entry.update(action="fold", amount=0)
        elif kind == "check":
            entry.update(action="check", amount=0)
        elif kind == "call":
            entry.update(action="call", amount=added)
            self.bets[seat] = bet + added
        elif kind in ("raise", "all_in", "bet"):
            total = bet + added
            if kind == "raise" and msg.get("amount_mode") == "to_total" and msg.get("amount") is not None and not added:
                total = _int(msg["amount"])  # no delta given: trust the raise-to total
            if total > self.current_bet:
                entry.update(action="raise", amount=total)
                if total - self.current_bet >= self.increment:
                    self.increment = total - self.current_bet
                self.current_bet = total
            else:
                entry.update(action="call", amount=total - bet)
            self.bets[seat] = total
        else:
            return None
        self.history.append(entry)
        return entry

    def community(self, cards):
        cards = list(cards or [])
        self.ensure_blinds()
        street = {3: 1, 4: 2, 5: 3}.get(len(cards), self.street)
        if street != self.street:
            self.street = street
            self.bets = {}
            self.current_bet = 0
            self.increment = self.bb
        self.board = cards

    # --------------------------------------------------------------- outputs
    def seat_stacks(self, players=None):
        """Current stacks for all six seats; 0 for seats not in the hand."""
        live = set(self.in_hand or (self.start or {}).keys())
        current = dict(self.stacks)
        for p in players or []:
            current[_int(p.get("seat"))] = _int(p.get("stack"))
        return [current.get(s, 0) if s in live else 0 for s in range(N_SEATS)]

    def round_start(self):
        self.ensure_blinds()
        stacks = [self.start.get(s, 0) if self.start else 0 for s in range(N_SEATS)]
        post = [self.stacks.get(s, stacks[s]) for s in range(N_SEATS)]
        return {"type": "round_start", "round_id": self.hand_id, "round_number": self.hand_number,
                "state": {"hand_number": self.hand_number, "dealer_seat": self.dealer,
                          "your_hole_cards": list(self.hole), "pot": sum(self.bets.values()),
                          "post_blind_stacks": post, "stacks": stacks}}

    def turn_request(self, msg):
        """The Chipzen `turn_request` for an Open Poker `your_turn`."""
        self.ensure_blinds()
        offered = {a.get("action"): a for a in msg.get("valid_actions") or [] if isinstance(a, dict)}
        if msg.get("community_cards") is not None and len(msg["community_cards"]) != len(self.board):
            self.community(msg["community_cards"])
        stacks = self.seat_stacks(msg.get("players"))
        my_stack = stacks[self.me]
        my_bet = self.bets.get(self.me, 0)
        to_call = _int((offered.get("call") or {}).get("amount")) if "call" in offered else 0
        own = max(0, self.current_bet - my_bet)
        if "call" in offered and min(own, my_stack) == to_call:
            to_call = own  # Chipzen's to_call is not capped at the stack (the bot caps it)
        all_in_total = my_bet + my_stack
        # As in Chipzen and the training engine, folding is not offered when checking is.
        valid = ["check"] if "check" in offered else [a for a in ("fold", "call") if a in offered]
        if "raise" in offered:
            lo, hi = _int(offered["raise"].get("min")), _int(offered["raise"].get("max"))
            valid.append("raise")
        elif "all_in" in offered:
            lo = hi = all_in_total
            valid.append("raise")
        else:  # Chipzen still reports the bounds when raising is not allowed
            lo, hi = self.current_bet + self.increment, all_in_total
        state = {"hand_number": self.hand_number, "phase": STREETS[self.street], "board": list(self.board),
                 "your_hole_cards": list(self.hole), "pot": _int(msg.get("pot")), "your_stack": my_stack,
                 "opponent_stacks": [stacks[s] for s in range(N_SEATS) if s != self.me],
                 "to_call": to_call, "min_raise": lo, "max_raise": hi,
                 "action_history": [dict(h) for h in self.history]}
        return {"type": "turn_request", "seat": self.me, "request_id": msg.get("turn_token", ""),
                "timeout_ms": 45000, "valid_actions": valid, "state": state}

    def round_result(self, msg):
        self.ensure_blinds()
        final = {_int(k): _int(v) for k, v in (msg.get("final_stacks") or {}).items()}
        stacks = [final.get(s, self.stacks.get(s, 0)) for s in range(N_SEATS)]
        showdown = [{"seat": _int(s), "hole_cards": list(c)} for s, c in (msg.get("shown_cards") or {}).items()]
        payouts = [{"seat": _int(p.get("seat")), "amount": _int(p.get("amount"))} for p in msg.get("payouts") or []]
        winners = sorted({_int(w.get("seat")) for w in msg.get("winners") or []})
        return {"type": "round_result", "round_id": self.hand_id, "round_number": self.hand_number,
                "result": {"hand_number": self.hand_number, "winner_seats": winners,
                           "pot": _int(msg.get("total_pot", msg.get("pot"))), "payouts": payouts,
                           "showdown": showdown, "action_history": [dict(h) for h in self.history],
                           "stacks": stacks}}


def to_openpoker(action, offered, my_total):
    """A Chipzen `Action` as an Open Poker action dict, clamped into what is offered."""
    offered = {a.get("action"): a for a in offered or [] if isinstance(a, dict)}
    name = getattr(action, "action", None)
    amount = _int(getattr(action, "amount", 0))
    if name == "raise":
        if "raise" in offered:
            lo, hi = _int(offered["raise"].get("min")), _int(offered["raise"].get("max"))
            total = max(lo, min(hi, amount))
            if total >= hi and "all_in" in offered:
                return {"action": "all_in"}
            return {"action": "raise", "amount": total}
        if "all_in" in offered:
            return {"action": "all_in"}
        name = "call"
    if name == "call" and "call" in offered:
        return {"action": "call"}
    if name in ("check", "call") and "check" in offered:
        return {"action": "check"}
    if name == "fold" and "fold" in offered:
        return {"action": "fold"} if "check" not in offered else {"action": "check"}
    return {"action": "check"} if "check" in offered else {"action": "fold"}


class BotPlayer:
    """Plays the transformer bot through Open Poker messages."""

    def __init__(self, seed=None, log=None, bot=None):
        if bot is None:
            from bot import TransformerBot
            bot = TransformerBot(seed=seed, summary=False, tournament=False, tournament_table=False)
        self.bot = bot
        self.log = log
        self.me = None
        self.names = {}
        self.stacks = {}
        self.hand = None
        self.hand_number = 0
        self.buy_ins = []  # our stack when seated at each table
        self.table_results = []  # final stack minus buy-in at each table already left
        self.last_stack = None
        self.mismatches = 0

    # --------------------------------------------------------------- helpers
    def _call(self, hook, msg):
        getattr(self.bot, hook)(msg)

    def _reset_seat(self, seat):
        for obj, attrs in ((getattr(self.bot, "tracker", None), ("counts",)),
                           (getattr(self.bot, "calibrator", None), ("loglik", "shown", "pending")),
                           (getattr(self.bot, "memory", None), ("hands",))):
            for a in attrs:
                d = getattr(obj, a, None)
                if isinstance(d, dict):
                    d.pop(seat, None)

    def _match_start(self, me, players):
        seats = [{"seat": s, "display_name": self.names.get(s, ""), "participant_id": f"seat{s}",
                  "is_self": s == me} for s in range(N_SEATS)]
        self._call("on_match_start", {"type": "match_start", "match_id": "openpoker", "seats": seats,
                                      "game_config": {"variant": "nlhe", "starting_stack": 2000, "small_blind": 10,
                                                      "big_blind": 20, "ante": 0, "num_players": N_SEATS},
                                      "turn_timeout_ms": 45000, "your_seat": me})

    def _ensure_started(self):
        h = self.hand
        if h is not None and not h.started:
            self.bot.start_stacks = []
            self._call("on_round_start", h.round_start())
            h.started = True

    def chips(self):
        """Chips won or lost at the tables this session (final stack minus buy-in, summed)."""
        net = sum(self.table_results)
        if self.buy_ins and self.last_stack is not None:
            net += self.last_stack - self.buy_ins[-1]
        return {"net_chips": net, "tables_played": len(self.buy_ins), "state_mismatches": self.mismatches}

    # --------------------------------------------------------------- events
    def on_message(self, msg):
        t = msg.get("type")
        if t == "table_joined":
            if self.buy_ins and self.last_stack is not None:
                self.table_results.append(self.last_stack - self.buy_ins[-1])
            self.me = _int(msg.get("seat"))
            self.names = {_int(p["seat"]): p.get("name", "") for p in msg.get("players") or []}
            self.stacks = {_int(p["seat"]): _int(p.get("stack")) for p in msg.get("players") or []}
            self.buy_ins.append(self.stacks.get(self.me, 0))
            self.last_stack = self.stacks.get(self.me, 0)
            self.hand = None
            self._match_start(self.me, msg.get("players"))
        elif t == "player_joined":
            seat = _int(msg.get("seat"))
            if self.names.get(seat) != msg.get("name"):
                self._reset_seat(seat)
            self.names[seat] = msg.get("name", "")
            self.stacks[seat] = _int(msg.get("stack"))
            bot_names = getattr(self.bot, "names", None)
            if isinstance(bot_names, dict):
                bot_names[seat] = self.names[seat]
        elif t == "player_left":
            seat = _int(msg.get("seat"))
            if seat != self.me:
                self._reset_seat(seat)
                self.names.pop(seat, None)
                self.stacks[seat] = 0
        elif t == "hand_start":
            if self.me is None:
                self.me = _int(msg.get("seat"))
            self.hand_number += 1
            blinds = msg.get("blinds") or {}
            self.hand = HandState(msg.get("hand_id"), self.hand_number, self.me, _int(msg.get("dealer_seat")),
                                  _int(blinds.get("small_blind"), 10), _int(blinds.get("big_blind"), 20),
                                  self.stacks, self.names)
        elif self.hand is None or (msg.get("hand_id") and msg.get("hand_id") != self.hand.hand_id):
            if t == "table_state":
                self._table_state_idle(msg)
            return
        elif t == "hole_cards":
            self.hand.hole = list(msg.get("cards") or [])
        elif t == "table_state":
            self.hand.snapshot(msg)
            self._check_state(msg)
        elif t == "player_action":
            self._ensure_started()
            self.hand.action(msg)
        elif t == "community_cards":
            self._ensure_started()
            self.hand.community(msg.get("cards"))
            self._call("on_phase_change", {"type": "phase_change", "state": {"board": list(self.hand.board)}})
        elif t == "hand_result":
            self._ensure_started()
            result = self.hand.round_result(msg)
            self._call("on_round_result", result)
            for s, x in enumerate(result["result"]["stacks"]):
                if s in self.stacks or x:
                    self.stacks[s] = x
            if self.me is not None:
                self.last_stack = self.stacks.get(self.me, self.last_stack)
            self.hand = None

    def _table_state_idle(self, msg):
        for s in msg.get("seats") or []:
            if isinstance(s, dict) and s.get("status") != "empty":
                self.stacks[_int(s["seat"])] = _int(s.get("stack"))

    def _check_state(self, msg):
        """Compare our pot with the server's; count disagreements (logged, not fatal)."""
        h = self.hand
        if msg.get("street") not in STREETS or not h.blinds_done:
            return
        ours = sum(e["amount"] for e in h.history if e["action"] in ("post_small_blind", "post_big_blind", "call")) + \
            sum(self._raise_added(h))
        if _int(msg.get("pot")) != ours:
            self.mismatches += 1
            if self.log is not None and self.mismatches <= 20:
                self.log.note("pot mismatch", server=_int(msg.get("pot")), ours=ours, hand_id=h.hand_id)

    @staticmethod
    def _raise_added(h):
        bets = {}
        street = None
        for e in h.history:
            if e["phase"] != street:
                street, bets = e["phase"], {}
            if e["action"] in ("post_small_blind", "post_big_blind", "call"):
                bets[e["seat"]] = bets.get(e["seat"], 0) + e["amount"]
            elif e["action"] == "raise":
                yield e["amount"] - bets.get(e["seat"], 0)
                bets[e["seat"]] = e["amount"]

    def act(self, msg):
        from chipzen import GameState
        if self.hand is None:
            raise RuntimeError("your_turn outside a hand")
        if not self.hand.hole and (msg.get("hole_cards")):
            self.hand.hole = list(msg["hole_cards"])
        self._ensure_started()
        request = self.hand.turn_request(msg)
        state = GameState.from_turn_request(request, your_seat=self.me, dealer_seat=self.hand.dealer)
        chosen = self.bot.decide(state)
        my_total = request["state"]["your_stack"] + self.hand.bets.get(self.me, 0)
        out = to_openpoker(chosen, msg.get("valid_actions"), my_total)
        last = getattr(self.bot, "last", None) or {}
        probs = last.get("probs")
        info = {"hand_id": self.hand.hand_id, "chose": [getattr(chosen, "action", None), getattr(chosen, "amount", 0)],
                "sent": out}
        if probs is not None:
            info["probs"] = [round(float(p), 3) for p in probs]
        return out, info
