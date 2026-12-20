# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Focused decision scenarios for the model-based modules, built from hand-made states."""

from types import SimpleNamespace

import pytest
from poker_agent_sdk import Action, Event, LegalAction, Seat

from pokerbot import payouts
from pokerbot.cards import DECK, EVAL
from pokerbot.postflop import heads_up, river
from pokerbot.postflop.features import board_info, features, probabilities
from pokerbot.preflop import rejam, responses

from conftest import State


# Checked-pot initiative ---------------------------------------------------------------

def checked_pot(street=3, shown="4c", checked=True, flop_bet=False, short=False, raiser=1):
    hero = Seat(0, 2000, 0, "active", ("Jh",))
    opp = Seat(1, 100 if short else 2000, 0, "active", (shown,))
    board = ("Ks", "7d", "2c") + (("5d",) if street == 4 else ())
    history = [Event("raise", raiser, 75), Event("board", cards=board[:3])]
    if checked:
        history.append(Event("check", 1))
    if street == 4:
        history.append(Event("check", 0))
        if flop_bet:
            history.extend((Event("raise", 1, 50), Event("call", 0, 50)))
        history.append(Event("board", cards=board[3:]))
    return State(cards=("Jh", "9h"), board=board, seats=(hero, opp), seat=0, history=tuple(history),
                 to_call=0, pot=100, variant={"discarded": ("3h",)},
                 legal={"raise": LegalAction("raise", 25, 2000), "check": LegalAction("check")})


@pytest.mark.parametrize("state, expected", [
    (checked_pot(), "raise"),                      # the raiser checked the flop to us
    (checked_pot(checked=False), "check"),         # no check from the raiser: no stab
    (checked_pot(street=4), "raise"),              # turn probe after a checked flop
    (checked_pot(street=4, raiser=0), "raise"),    # delayed c-bet: we raised preflop, flop checked through
    (checked_pot(street=4, flop_bet=True), "check"),  # the flop was bet and called
    (checked_pot(shown="Kd"), "check"),            # their exposed card pairs the board
    (checked_pot(short=True), "check"),            # a short stack is not the measured spot
])
def test_initiative_bets_only_in_measured_spots(state, expected):
    action = heads_up.decide(state)
    assert action.kind == expected
    if action.kind == "raise":
        assert action.amount == 75  # 0.75 pot


# River enumeration ------------------------------------------------------------------

def river_spot(cards, board, shown, hero_stack=950, opp_bet=400, dead=()):
    seats = [Seat(0, hero_stack, 0, "active", (cards[0],)),
             Seat(1, 950 - opp_bet, opp_bet, "all_in" if opp_bet == 950 else "active", (shown,))]
    seats.extend(Seat(i + 2, 1000, 0, "folded", (c,)) for i, c in enumerate(dead))
    history = (Event("blind", 0, 50), Event("blind", 1, 50), Event("board", cards=board[:3]),
               Event("board", cards=board[3:4]), Event("board", cards=board[4:]), Event("raise", 1, opp_bet))
    return State(cards=cards, board=board, seats=tuple(seats), seat=0, pot=100 + opp_bet, to_call=opp_bet,
                 history=history, variant={"discarded": ("6c",)}, config=SimpleNamespace(payouts=(50, 30, 20)),
                 legal={"call": LegalAction("call"), "fold": LegalAction("fold")})


@pytest.mark.parametrize("state, expected", [
    (river_spot(("2c", "3c"), ("As", "Ks", "Qs", "Js", "Ts"), "4d"), "call"),  # the board is a royal flush: chop
    (river_spot(("Ah", "Kh"), ("Qh", "Jh", "Th", "2c", "3d"), "4s"), "call"),  # we hold the nuts
    (river_spot(("2c", "3c"), ("Ah", "Ad", "Ks", "7d", "4s"), "Ac"), "fold"),  # their exposed ace makes trips
])
def test_river_calls_by_enumeration(state, expected):
    assert river.decide(state, Action.fold()).kind == expected


def test_river_posterior_matches_direct_model_evaluation():
    """The optimized river loop equals scoring every hidden card with the full feature vector."""
    state = river_spot(("As", "Kd"), ("Qs", "Js", "Ts", "2c", "3d"), "9s", dead=("8s", "Ks"))
    opponent = state.seats[1]
    _, context = river.ledger(state, opponent)
    actual = river.distribution(state, opponent, context)

    info = board_info(state.board)
    import eval7
    hero_rank = eval7.evaluate(tuple(EVAL[c] for c in state.cards + state.board))
    dead = set(state.cards + state.board + tuple(state.variant["discarded"]))
    for seat in state.seats:
        dead.update(seat.shown_cards)
    stack, pot, call, players, threat = context
    weighted, counts, total, n = [0.] * 3, [0.] * 3, 0., 0
    for hidden in DECK:
        if hidden in dead:
            continue
        rank = eval7.evaluate(tuple(EVAL[c] for c in state.board + (opponent.shown_cards[0], hidden)))
        outcome = 0 if hero_rank > rank else 1 if hero_rank == rank else 2
        x = features(hidden, opponent.shown_cards[0], info, stack, pot, call, players, threat)
        weight = probabilities(x, river.MODEL, call > 0, True)[2]
        weighted[outcome] += weight
        counts[outcome] += 1
        total += weight
        n += 1
    expected = tuple(.85 * w / total + .15 * c / n for w, c in zip(weighted, counts))
    assert max(abs(a - b) for a, b in zip(actual, expected)) < 1e-12
    assert n == 52 - len(dead)


def test_river_short_call_cannot_win_unmatched_chips(monkeypatch):
    """Side pots: a 100-chip call against a 950-chip all-in wins only what it matched."""
    state = river_spot(("Ah", "Kh"), ("Qh", "Jh", "Th", "2c", "3d"), "4s", hero_stack=100, opp_bet=950)
    paid, _ = river.ledger(state, state.seats[1])
    seen = []
    original = payouts.prize_equity

    def checked(stacks, h, payout_table, initial):
        assert abs(sum(stacks) - sum(initial)) < 1e-9  # chips are conserved
        assert min(stacks) >= 0
        seen.append(stacks[:])
        return original(stacks, h, payout_table, initial)

    monkeypatch.setattr(river, "prize_equity", checked)
    river.outcome_values(state, state.seats[0], state.seats[1], paid)
    assert seen[1][:2] == [300, 850]   # call and win
    assert seen[2][:2] == [150, 1000]  # call and tie


# Re-jams ----------------------------------------------------------------------------

def test_rejam_fold_rate_falls_with_players_behind():
    state = State(seat=0, seats=tuple(Seat(i, 1000, 0, "active") for i in range(4)), button=1)
    two_behind = responses.rejam_fold_rate(state, 20, state.seats[1:], 1)
    state.button = 2
    none_behind = responses.rejam_fold_rate(state, 20, state.seats[1:], 1)
    assert two_behind == pytest.approx(.65)
    assert none_behind == pytest.approx(.805)
    assert responses.rejam_fold_rate(state, 30, state.seats[1:], 1) == .78


def test_deep_jams_are_capped_at_50_big_blinds():
    state = State(seat=0, seats=(Seat(0, 5000, 0, "active"), Seat(1, 4900, 100, "active")),
                  history=(Event("raise", 1, 100),), blinds=SimpleNamespace(big_blind=50),
                  legal={"raise": LegalAction("raise", 150, 5000), "call": LegalAction("call")})
    hero = state.seats[0]
    assert rejam.cap_deep_jam(state, hero, Action.raise_to(5000)) == Action.raise_to(300)
    state.legal["raise"] = LegalAction("raise", 3000, 5000)
    assert rejam.cap_deep_jam(state, hero, Action.raise_to(5000)).kind == "call"
    state.seats = (hero, Seat(1, 1000, 100, "active"))  # only 22 BB effective: keep the jam
    assert rejam.cap_deep_jam(state, hero, Action.raise_to(5000)).amount == 5000


# Facing a flop c-bet ----------------------------------------------------------------

def facing_cbet(cards, shown, amount, checked=False, status="active"):
    hero = Seat(0, 2000, 0, "active", (cards[0],))
    opp = Seat(1, 2000, amount, status, (shown,))
    history = (Event("raise", 1, 75), Event("board", cards=("Ks", "7d", "2c")))
    if checked:
        history += (Event("check", 0),)
    history += (Event("raise", 1, amount),)
    return State(cards=cards, board=("Ks", "7d", "2c"), seats=(hero, opp), seat=0, history=history,
                 to_call=amount, pot=100 + amount, variant={"discarded": ("3h",)},
                 legal={"raise": LegalAction("raise", amount * 2, 2000), "call": LegalAction("call"),
                        "fold": LegalAction("fold")})


@pytest.mark.parametrize("state, expected", [
    (facing_cbet(("7h", "9h"), "4c", 60), "call"),               # small bet, middle pair: defend
    (facing_cbet(("7h", "9h"), "Ac", 80), "fold"),               # big bet behind an exposed overcard
    (facing_cbet(("7h", "9h"), "Kd", 80, status="all_in"), "fold"),  # big bet, exposed card pairs the board
    (facing_cbet(("Kh", "Qh"), "4c", 50, checked=True), "raise"),    # check-raise top pair
    (facing_cbet(("Kh", "Qh"), "Ac", 80), "call"),               # strong hands continue
])
def test_cbet_defense_reads_the_exposed_card(state, expected):
    assert heads_up.decide(state).kind == expected


# Tournament payouts -------------------------------------------------------------------

def test_prize_equity_sums_to_the_prize_pool():
    stacks = [3000, 2000, 1500, 1000, 500]
    initial = stacks[:]
    total = sum(payouts.prize_equity(stacks, h, (50, 30, 20), initial) for h in range(len(stacks)))
    assert total == pytest.approx(100)


def test_icm_matches_closed_form_for_three_places():
    stacks = [3000, 2000, 1500, 1000]
    for h in range(4):
        assert payouts.icm_equity(stacks, h, (50, 30, 20)) == pytest.approx(
            payouts.prize_equity(stacks, h, (50, 30, 20), stacks))
