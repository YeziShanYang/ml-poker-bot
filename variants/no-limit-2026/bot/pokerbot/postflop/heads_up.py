# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up flop and turn play shaped by the real field's measured responses.

Measured in downloaded rounds (`analysis/history_spots.py`): heads-up flop c-bets made
everyone fold 60-78% of the time at 0.55-1.2 pot, more than a bluff needs at every size;
turn barrels paid only as overbets; and calling small c-bets beat folding unless the
bettor's exposed card paired the board or was an overcard. This module applies those
findings, bounded by what the exposed cards prove:

- As the preflop raiser: c-bet 0.85 pot on the flop; on the turn bet 1.25 / 0.8 pot by
  strength, and overbet air only if the value engine's sampled ranges support it.
- Facing a first c-bet: fold to big bets when the exposed card is a threat; defend small
  bets with any pair, live draw or overcards on a dry board, raising strong draws.
- Otherwise, fall back to the rule baseline.
"""

from poker_agent_sdk import Action

from ..actions import call_or_check, check_or_fold
from ..cards import BIT, DECK, STRAIGHT_OUTS, VALUE, category, hand_rank
from ..payouts import bubble_risk
from ..table import hero as find_hero
from ..table import opponents_in_hand, preflop_aggressor, street_raises
from . import initiative, rules, value_engine
from .hand_class import analyze


def live_outs(state, info):
    """(number of unseen cards that complete our draw, whether the flush draw is to the ace)."""
    if not (info["fd"] or info["oesd"] or info["gut"]):
        return 0, False
    cards = tuple(state.cards) + tuple(state.board)
    dead = set(cards) | set(state.variant.get("discarded", ()))
    for seat in state.seats:
        dead.update(seat.shown_cards)
    mask = 0
    for c in cards:
        mask |= BIT[c]
    straight = STRAIGHT_OUTS[mask] if info["oesd"] or info["gut"] else 0
    suits = {s for s in "cdhs" if sum(c[1] == s for c in cards) == 4
             and any(c[1] == s for c in state.cards)}
    outs = {c for c in DECK if c not in dead and (c[1] in suits or BIT[c] & straight)}
    nut_flush = any("A" + s in state.cards for s in suits)
    return len(outs), nut_flush


def called_flop(state, opponent):
    """Did `opponent` call our flop bet?"""
    street = 0
    bet = False
    for e in state.history:
        if e.kind == "board":
            street += 1
        elif street == 1 and e.kind == "raise":
            bet = e.seat == state.seat
        elif street == 1 and e.kind == "call" and e.seat == opponent and bet:
            return True
    return False


def decide(state):
    info = None

    def fallback():
        return rules.decide(state, info)

    if len(state.board) not in (3, 4):
        return fallback()
    opponents = opponents_in_hand(state)
    if len(opponents) != 1:
        return fallback()
    opp = opponents[0]
    hero = find_hero(state)
    info = analyze(state.cards, state.board)
    # The exposed card plus the board is a hand the opponent is guaranteed to have.
    floor = hand_rank(tuple(state.board) + tuple(opp.shown_cards)) if opp.shown_cards else 0
    exposed_better = category(floor) >= 1 and floor > info["value"]
    outs, nut_flush = live_outs(state, info)
    strong_draw = outs >= 6
    aggressor = preflop_aggressor(state)

    if state.to_call <= 0:
        if opp.status != "active":
            return fallback()
        bet = initiative.choose(state, hero, opp, info, exposed_better)
        if bet is not None:
            return bet
        if len(state.board) == 3 and aggressor == state.seat:
            if exposed_better and not strong_draw:
                return check_or_fold(state)
            return rules.bet_pot_fraction(state, .85)
        if len(state.board) == 4 and aggressor == state.seat:
            if exposed_better and not strong_draw:
                return check_or_fold(state)
            if info["tier"] >= 5:
                return rules.bet_pot_fraction(state, 1.25)
            if info["tier"] >= 3 or strong_draw:
                return rules.bet_pot_fraction(state, .8)
            # Air overbets only after a called flop c-bet, and only when the sampled
            # hidden-card ranges, dead cards and payout risk say it is profitable.
            target = int(1.25 * state.pot)
            if (called_flop(state, opp.seat) and min(hero.stack, opp.stack) >= target
                    and state.can("raise") and target >= state.can("raise").min_amount):
                plan = value_engine.choose(state, hero, opponents, bubble_risk(state, hero),
                                           fractions=(1.25,), allow_jam=False)
                if plan is not None and plan[0] == "raise":
                    return Action.raise_to(plan[1])
            return check_or_fold(state)
        return fallback()

    first_cbet = (len(state.board) == 3 and aggressor == opp.seat and hero.bet == 0
                  and street_raises(state) == 1)
    fraction = opp.bet / max(1, state.pot - opp.bet)
    exposed_pair = bool(opp.shown_cards and opp.shown_cards[0][0] in {c[0] for c in state.board})
    exposed_overcard = bool(opp.shown_cards and VALUE[opp.shown_cards[0]] > max(VALUE[c] for c in state.board))
    if first_cbet and fraction > .6 and (exposed_pair or exposed_overcard):
        # Big c-bets behind a threatening exposed card: calls lost 9-15 BB in the field.
        if info["tier"] < 4 or exposed_better:
            return check_or_fold(state)
    if first_cbet and fraction <= .6:
        ranks = [VALUE[c] for c in state.board]
        dry = (len(set(ranks)) == 3 and max(ranks) - min(ranks) > 4
               and max(sum(c[1] == s for c in state.board) for s in "cdhs") < 3)
        overcards = dry and all(VALUE[c] > max(ranks) for c in state.cards)
        defend = info["tier"] >= 1 or outs > 0 or overcards
        if exposed_better:
            defend = strong_draw
        if defend:
            baseline = fallback()
            if baseline.kind == "raise":
                return baseline
            checked = False
            for event in state.history:
                if event.kind == "board":
                    checked = False
                elif event.kind == "check" and event.seat == state.seat:
                    checked = True
            if checked and info["tier"] >= 4 and not exposed_pair and state.can("raise"):
                return rules.bet_pot_fraction(state, .9)  # check-raise strong hands
            if strong_draw and (nut_flush or info["oesd"]) and category(floor) < 2 and state.can("raise"):
                return rules.bet_pot_fraction(state, .9)  # raise strong draws
            return call_or_check(state)
    return fallback()
