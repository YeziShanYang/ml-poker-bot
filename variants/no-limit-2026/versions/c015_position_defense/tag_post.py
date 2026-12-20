# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
import bisect
import itertools
import random
import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState
RANKS = '23456789TJQKA'
RV = {r: i + 2 for i, r in enumerate(RANKS)}
SUITS = 'cdhs'
HANDTYPE_RANK = {'High Card': 0, 'Pair': 1, 'Two Pair': 2, 'Trips': 3, 'Straight': 4, 'Flush': 5, 'Full House': 6, 'Quads': 7, 'Straight Flush': 8}
STRAIGHT_MASKS = [31 << hi - 4 for hi in range(6, 15)] + [1 << 14 | 15 << 2]
_CARD = {}

def card(s):
    c = _CARD.get(s)
    if c is None:
        c = _CARD[s] = eval7.Card(s)
    return c

def seat_map(state):
    return {s.seat: s for s in state.seats}

def me(state):
    for s in state.seats:
        if s.seat == state.seat:
            return s
    return None

def preflop_events(state):
    out = []
    for e in state.history:
        if e.kind == 'board':
            break
        out.append(e)
    return out

def preflop_aggressor(state):
    last = None
    for e in preflop_events(state):
        if e.kind == 'raise':
            last = e.seat
    return last

def street_raises(state):
    """Raises (bets) on the current street so far."""
    count = 0
    for e in state.history:
        if e.kind == 'board':
            count = 0
        elif e.kind == 'raise':
            count += 1
    return count

def live_opponents(state):
    return sum((1 for s in state.seats if s.seat != state.seat and s.status in ('active', 'all_in')))

def max_bet(state):
    return max((s.bet for s in state.seats), default=0)

def check_or_fold(state):
    if state.can('check'):
        return Action.check()
    return Action.fold()

def call_or_check(state):
    if state.can('call'):
        return Action.call()
    if state.can('check'):
        return Action.check()
    return Action.fold()

def raise_action(state, total, jam_frac=0.85):
    r = state.can('raise')
    if r is None:
        return call_or_check(state)
    total = max(r.min_amount, min(r.max_amount, int(total)))
    if total >= jam_frac * r.max_amount:
        total = r.max_amount
    return Action.raise_to(total)

def bet_pot_frac(state, frac):
    return raise_action(state, max_bet(state) + frac * (state.pot + state.to_call))

def pot_odds(state):
    if state.to_call <= 0:
        return 0.0
    return state.to_call / float(state.pot + state.to_call)

def _straight_info(have, hole_mask):
    made = any((have & m == m and m & hole_mask for m in STRAIGHT_MASKS))
    outs = 0
    for m in STRAIGHT_MASKS:
        missing = m & ~have
        if missing and missing & missing - 1 == 0 and m & hole_mask:
            outs |= missing
    return (made, bin(outs).count('1'))

def rank_mask(ranks):
    mask = 0
    for r in ranks:
        mask |= 1 << r
    return mask

def analyze(hole, board):
    """Classify kept cards on a board.

    tier: 5 monster (set, straight+ made with our cards), 4 strong (overpair 10+, top pair
    good kicker, two pair, trips), 3 top pair / small overpair, 2 middle pair / underpair,
    1 weak pair, 0 nothing. Draw flags only before the river.
    """
    hc = [card(c) for c in hole]
    bc = [card(c) for c in board]
    value = eval7.evaluate(hc + bc)
    t = HANDTYPE_RANK.get(eval7.handtype(value), 0)
    bt = HANDTYPE_RANK.get(eval7.handtype(eval7.evaluate(bc)), 0) if bc else 0
    hr = sorted((RV[c[0]] for c in hole), reverse=True)
    br = sorted((RV[c[0]] for c in board), reverse=True)
    top = br[0] if br else 0
    second = br[1] if len(br) > 1 else 0
    tier = 0
    if len(hr) == 2 and hr[0] == hr[1]:
        p = hr[0]
        if p in br:
            tier = 5
        elif p > top:
            tier = 4 if p >= 10 else 3
        elif p > second:
            tier = 2
        else:
            tier = 1
    else:
        matches = [r for r in hr if r in br]
        if len(matches) == 2:
            tier = 4 if bt == 0 else 3
        elif len(matches) == 1:
            m = matches[0]
            kicker = hr[0] if hr[1] == m else hr[1]
            if br.count(m) >= 2:
                tier = 5 if kicker >= 12 else 4
            elif m == top:
                tier = 4 if kicker >= 11 else 3
            elif m == second:
                tier = 2
            else:
                tier = 1
    if t >= 4 and t > bt:
        tier = 5
    fd = oesd = gut = False
    if len(board) < 5 and t < 4:
        suits = [c[1] for c in hole] + [c[1] for c in board]
        for s in set((c[1] for c in hole)):
            if suits.count(s) == 4:
                fd = True
        allr = hr + br
        have = rank_mask(allr) | (1 << 14 if 14 in allr else 0)
        made, outs = _straight_info(have, rank_mask(hr))
        if not made:
            oesd = outs >= 2
            gut = outs == 1
    return {'tier': tier, 'type': t, 'value': value, 'fd': fd, 'oesd': oesd, 'gut': gut, 'ace_high': tier == 0 and hr and (hr[0] == 14), 'hi': hr[0] if hr else 0}
CBET_FRAC = 0.6
VALUE_FRAC = 0.66
DRAW_BET_FRAC = 0.5
CBET_AIR_FREQ = 0.45
RAISE_MONSTER_MULT = 2.8
CALL_ODDS = {4: 0.42, 3: 0.33, 2: 0.24, 1: 0.12}
DRAW_CALL_ODDS = 0.3
GUT_CALL_ODDS = 0.12

def postflop(state, info=None):
    if info is None:
        info = analyze(state.cards, state.board)
    tier = info['tier']
    strong_draw = info['fd'] or info['oesd']
    flop = len(state.board) == 3
    river = len(state.board) == 5
    opps = live_opponents(state)
    aggressor = preflop_aggressor(state) == state.seat
    if state.to_call <= 0:
        if tier >= 4:
            return bet_pot_frac(state, VALUE_FRAC)
        if tier == 3:
            return bet_pot_frac(state, CBET_FRAC)
        if strong_draw and (aggressor or opps <= 2):
            return bet_pot_frac(state, DRAW_BET_FRAC)
        if flop and aggressor and (opps == 1) and (random.random() < CBET_AIR_FREQ):
            return bet_pot_frac(state, 0.5)
        return check_or_fold(state)
    odds = pot_odds(state)
    if tier >= 5:
        if street_raises(state) <= 2:
            return raise_action(state, max_bet(state) * RAISE_MONSTER_MULT)
        return call_or_check(state)
    limit = CALL_ODDS.get(tier, 0.0)
    if river and tier <= 2:
        limit *= 0.8
    if odds <= limit:
        return call_or_check(state)
    if not river and strong_draw and (odds <= DRAW_CALL_ODDS):
        return call_or_check(state)
    if not river and info['gut'] and (odds <= GUT_CALL_ODDS):
        return call_or_check(state)
    return check_or_fold(state)
