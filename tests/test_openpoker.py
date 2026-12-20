# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Open Poker translation: rebuilt Chipzen state matches the engine's, actions are legal."""

import sys
from pathlib import Path

import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import Action, GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from openpoker.translate import N_SEATS, BotPlayer, to_openpoker  # noqa: E402


class NullBot:
    """Accepts every hook; records nothing."""

    def __getattr__(self, name):
        return lambda *a, **k: None


def seat_row(seat, name, stack, bet=0, in_hand=True):
    return {"seat": seat, "name": name, "stack": stack, "bet": bet, "status": "active", "in_hand": in_hand,
            "folded": False}


def action(seat, kind, delta, before, street_after, amount=None):
    msg = {"type": "player_action", "hand_id": "h1", "seat": seat, "action": kind, "amount": amount,
           "amount_mode": "to_total" if kind == "raise" else "incremental", "street": street_after,
           "stack_before": before, "stack_after": before - delta, "contribution_delta": delta, "stack": before - delta}
    return msg


def turn(valid, pot, players, board=()):
    return {"type": "your_turn", "hand_id": "h1", "valid_actions": valid, "pot": pot, "community_cards": list(board),
            "players": players, "turn_token": "tok"}


def three_way_hand():
    """Seats 0, 2, 4 at a six-seat table; button 4, so seat 0 posts the small blind and we (2) the big."""
    p = BotPlayer(bot=NullBot())
    players = [{"seat": 0, "name": "a", "stack": 2000}, {"seat": 2, "name": "me", "stack": 2000},
               {"seat": 4, "name": "b", "stack": 3000}]
    p.on_message({"type": "table_joined", "table_id": "t", "seat": 2, "players": players})
    p.on_message({"type": "hand_start", "hand_id": "h1", "seat": 2, "dealer_seat": 4,
                  "blinds": {"small_blind": 10, "big_blind": 20}})
    p.on_message({"type": "hole_cards", "hand_id": "h1", "cards": ["Ah", "Kd"]})
    p.on_message({"type": "table_state", "hand_id": "h1", "street": "preflop", "pot": 30, "dealer_seat": 4,
                  "seats": [seat_row(0, "a", 1990, 10), seat_row(1, None, 0, in_hand=False),
                            seat_row(2, "me", 1980, 20), seat_row(4, "b", 3000)]})
    return p


def engine_state(p):
    """The engine's GameState for the same spot (same stacks, button, actions and cards)."""
    h = p.hand
    stacks = [h.start.get(s, 0) for s in range(N_SEATS)]
    hole = [C.parse(c) for c in h.hole]
    board = [C.parse(c) for c in h.board]
    rest = [c for c in range(52) if c not in hole + board]
    deck = []
    for s in range(N_SEATS):
        deck += hole if s == h.me else [rest.pop(), rest.pop()]
    deck += board + [rest.pop() for _ in range(5 - len(board))]
    eng = Hand(stacks, h.dealer, h.sb, h.bb, 0, deck + rest, h.hand_number)
    for e in h.history:
        if not e["action"].startswith("post_"):
            eng.act(e["seat"], e["action"], e["amount"] if e["action"] == "raise" else 0)
    return GameState.from_turn_request(eng.request(h.me), your_seat=h.me, dealer_seat=h.dealer)


FIELDS = ("hole_cards", "board", "pot", "your_stack", "opponent_stacks", "to_call", "min_raise", "max_raise",
          "valid_actions", "action_history", "phase")


def assert_same(p, msg):
    ours = GameState.from_turn_request(p.hand.turn_request(msg), your_seat=p.me, dealer_seat=p.hand.dealer)
    theirs = engine_state(p)
    for f in FIELDS:
        assert getattr(ours, f) == getattr(theirs, f), f
    return ours


def test_preflop_blinds_from_snapshot_and_raise_call():
    p = three_way_hand()
    p.on_message(action(4, "raise", 60, 3000, "preflop", amount=60))
    p.on_message(action(0, "call", 50, 1990, "preflop"))
    msg = turn([{"action": "fold"}, {"action": "call", "amount": 40}, {"action": "raise", "min": 100, "max": 2000},
                {"action": "all_in", "amount": 2000}], 140,
               [{"seat": 0, "stack": 1940}, {"seat": 2, "stack": 1980}, {"seat": 4, "stack": 2940}])
    st = assert_same(p, msg)
    assert st.to_call == 40 and st.pot == 140
    assert st.opponent_stacks == [1940, 0, 0, 2940, 0]  # empty seats 1, 3, 5 show 0
    kinds = [(h["seat"], h["action"], h["amount"]) for h in st.action_history]
    assert kinds == [(0, "post_small_blind", 10), (2, "post_big_blind", 20), (4, "raise", 60), (0, "call", 50)]


def test_flop_street_tracked_from_community_cards():
    p = three_way_hand()
    p.on_message(action(4, "raise", 60, 3000, "preflop", amount=60))
    p.on_message(action(0, "call", 50, 1990, "preflop"))
    p.on_message(action(2, "call", 40, 1980, "flop"))  # the call closing preflop is labelled "flop"
    p.on_message({"type": "community_cards", "hand_id": "h1", "cards": ["7d", "Ts", "2c"], "street": "flop"})
    p.on_message(action(0, "check", 0, 1940, "flop"))
    msg = turn([{"action": "fold"}, {"action": "check"}, {"action": "raise", "min": 20, "max": 1940},
                {"action": "all_in", "amount": 1940}], 180,
               [{"seat": 0, "stack": 1940}, {"seat": 2, "stack": 1940}, {"seat": 4, "stack": 2940}],
               board=["7d", "Ts", "2c"])
    st = assert_same(p, msg)
    assert st.phase == "flop" and st.valid_actions == ["check", "raise"]  # no fold when a check is free
    p.on_message(action(2, "raise", 90, 1940, "flop", amount=90))
    p.on_message(action(4, "all_in", 2940, 2940, "flop"))  # a shove that raises
    p.on_message(action(0, "fold", 0, 1940, "flop"))
    msg = turn([{"action": "fold"}, {"action": "call", "amount": 1850}], 3210,
               [{"seat": 0, "stack": 1940}, {"seat": 2, "stack": 1850}, {"seat": 4, "stack": 0}],
               board=["7d", "Ts", "2c"])
    st = assert_same(p, msg)
    assert st.action_history[-2]["action"] == "raise" and st.action_history[-2]["amount"] == 2940


def test_all_in_reported_with_pre_action_state_counts_the_whole_stack():
    """Open Poker sends all_in with stack_after == stack_before and contribution_delta 0."""
    p = three_way_hand()
    p.on_message(action(4, "raise", 60, 3000, "preflop", amount=60))
    stale = {"type": "player_action", "hand_id": "h1", "seat": 0, "action": "all_in", "amount": None,
             "amount_mode": "to_total", "street": "preflop", "stack_before": 1990, "stack_after": 1990,
             "contribution_delta": 0, "stack": 1990}
    p.on_message(stale)
    msg = turn([{"action": "fold"}, {"action": "call", "amount": 1980}], 2080,
               [{"seat": 0, "stack": 0}, {"seat": 2, "stack": 1980}, {"seat": 4, "stack": 2940}])
    st = assert_same(p, msg)
    assert st.action_history[-1] == {"seat": 0, "action": "raise", "amount": 2000, "phase": "preflop",
                                     "is_timeout": False}
    assert st.opponent_stacks[0] == 0


def test_round_result_carries_showdown_and_stacks():
    p = three_way_hand()
    h = p.hand
    p.on_message(action(4, "fold", 0, 3000, "preflop"))
    p.on_message(action(0, "call", 10, 1990, "preflop"))
    result = h.round_result({"type": "hand_result", "hand_id": "h1", "winners": [{"seat": 2}], "total_pot": 40,
                             "payouts": [{"seat": 2, "amount": 40}], "final_stacks": {"0": 1980, "2": 2020, "4": 3000},
                             "shown_cards": {"0": ["9c", "9d"], "2": ["Ah", "Kd"]}})["result"]
    assert result["stacks"] == [1980, 0, 2020, 0, 3000, 0]
    assert {e["seat"]: e["hole_cards"] for e in result["showdown"]} == {0: ["9c", "9d"], 2: ["Ah", "Kd"]}
    assert result["winner_seats"] == [2]


def test_heads_up_blinds_inferred_without_snapshot():
    p = BotPlayer(bot=NullBot())
    p.on_message({"type": "table_joined", "seat": 3, "players": [{"seat": 3, "name": "me", "stack": 2000},
                                                                 {"seat": 5, "name": "x", "stack": 1500}]})
    p.on_message({"type": "hand_start", "hand_id": "h1", "seat": 3, "dealer_seat": 5,
                  "blinds": {"small_blind": 10, "big_blind": 20}})
    p.on_message({"type": "hole_cards", "hand_id": "h1", "cards": ["2c", "7d"]})
    p.on_message(action(5, "raise", 50, 1490, "preflop", amount=60))  # the button (small blind) raises to 60
    msg = turn([{"action": "fold"}, {"action": "call", "amount": 40}, {"action": "raise", "min": 100, "max": 2000}],
               80, [{"seat": 3, "stack": 1980}, {"seat": 5, "stack": 1440}])
    st = assert_same(p, msg)
    assert [(h["seat"], h["action"]) for h in st.action_history[:2]] == [(5, "post_small_blind"), (3, "post_big_blind")]


def test_seat_change_clears_that_seats_tracking():
    class Bot(NullBot):
        def __init__(self):
            self.tracker = type("T", (), {"counts": {4: "old", 0: "keep"}})()
            self.names = {}

    p = BotPlayer(bot=Bot())
    p.on_message({"type": "table_joined", "seat": 2, "players": [{"seat": 2, "name": "me", "stack": 2000},
                                                                 {"seat": 4, "name": "b", "stack": 2000}]})
    p.bot.tracker.counts = {4: "old", 0: "keep"}
    p.on_message({"type": "player_left", "seat": 4, "name": "b", "reason": "left"})
    p.on_message({"type": "player_joined", "seat": 4, "name": "c", "stack": 2000})
    assert p.bot.tracker.counts == {0: "keep"} and p.bot.names[4] == "c"


@pytest.mark.parametrize("chosen, offered, expected", [
    (Action.raise_to(5000), [{"action": "fold"}, {"action": "call", "amount": 20},
                             {"action": "raise", "min": 40, "max": 2000}, {"action": "all_in", "amount": 2000}],
     {"action": "all_in"}),
    (Action.raise_to(25), [{"action": "fold"}, {"action": "call", "amount": 20},
                           {"action": "raise", "min": 40, "max": 2000}], {"action": "raise", "amount": 40}),
    (Action.raise_to(300), [{"action": "fold"}, {"action": "call", "amount": 20},
                            {"action": "raise", "min": 40, "max": 2000}], {"action": "raise", "amount": 300}),
    (Action.fold(), [{"action": "fold"}, {"action": "check"}], {"action": "check"}),
    (Action.raise_to(600), [{"action": "fold"}, {"action": "call", "amount": 300}, {"action": "all_in", "amount": 500}],
     {"action": "all_in"}),
    (Action.call(), [{"action": "fold"}, {"action": "check"}, {"action": "raise", "min": 20, "max": 900}],
     {"action": "check"}),
    (Action.check(), [{"action": "fold"}, {"action": "call", "amount": 40}], {"action": "fold"}),
])
def test_actions_are_clamped_into_what_is_offered(chosen, offered, expected):
    assert to_openpoker(chosen, offered, 2000) == expected


def test_transformer_bot_answers_a_turn():
    models = HOLDEM / "bot" / "models" / "policy.npz"
    if not models.exists():
        pytest.skip("model weights not present")
    p = three_way_hand()
    real = BotPlayer(seed=1)
    for m in ({"type": "table_joined", "table_id": "t", "seat": 2,
               "players": [{"seat": 0, "name": "a", "stack": 2000}, {"seat": 2, "name": "me", "stack": 2000},
                           {"seat": 4, "name": "b", "stack": 3000}]},
              {"type": "hand_start", "hand_id": "h1", "seat": 2, "dealer_seat": 4,
               "blinds": {"small_blind": 10, "big_blind": 20}},
              {"type": "hole_cards", "hand_id": "h1", "cards": ["Ah", "Kd"]},
              action(4, "raise", 60, 3000, "preflop", amount=60), action(0, "call", 50, 1990, "preflop")):
        real.on_message(m)
    out, info = real.act(turn([{"action": "fold"}, {"action": "call", "amount": 40},
                               {"action": "raise", "min": 100, "max": 2000}, {"action": "all_in", "amount": 2000}],
                              140, [{"seat": 0, "stack": 1940}, {"seat": 2, "stack": 1980}, {"seat": 4, "stack": 2940}]))
    assert out["action"] in ("fold", "call", "raise", "all_in")
    if out["action"] == "raise":
        assert 100 <= out["amount"] <= 2000
    assert len(info["probs"]) == 6
    del p


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        import json
        self.sent.append(json.loads(raw))


class FakeLog:
    def write(self, *a):
        pass

    def note(self, *a, **k):
        pass


def test_session_rejoins_after_close_reconnect_and_stale_resync():
    import asyncio
    import time

    from openpoker.client import PassivePlayer, Session

    async def scenario():
        ws = FakeWS()
        s = Session(PassivePlayer(), FakeLog(), minutes=10)
        await s.handle(ws, {"type": "connected"})
        await s.handle(ws, {"type": "lobby_joined"})
        await s.handle(ws, {"type": "table_joined", "table_id": "t1", "seat": 0, "players": []})
        await s.handle(ws, {"type": "table_closed"})
        assert ws.sent[-1]["type"] == "join_lobby" and s.table_id is None
        # The socket drops while queued: the new connection must queue again, not resync.
        await s.handle(ws, {"type": "connected"})
        assert ws.sent[-2]["type"] == "join_lobby"
        # A resync to a table we are no longer at: rejoin the lobby.
        s.table_id = "gone"
        await s.handle(ws, {"type": "error", "code": "not_at_table"})
        assert ws.sent[-1]["type"] == "join_lobby" and s.table_id is None
        # Neither seated nor queued for a while: the watchdog queues again.
        s.in_lobby, s.last_join = False, time.monotonic() - 60
        n = len(ws.sent)
        await s.tick(ws)
        assert len(ws.sent) == n + 1 and ws.sent[-1]["type"] == "join_lobby"
        # A turn is always answered with the hand id and token.
        await s.handle(ws, {"type": "your_turn", "hand_id": "h", "turn_token": "k",
                            "valid_actions": [{"action": "fold"}, {"action": "check"}]})
        assert ws.sent[-1]["action"] == "check" and ws.sent[-1]["turn_token"] == "k"

    asyncio.run(scenario())
