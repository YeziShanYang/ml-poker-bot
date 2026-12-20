# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Field bot lag: a loose-aggressive version of tag, modelled on the top real-field entries
(VPIP ~0.38, PFR ~0.30, jam ~9% of hands, postflop aggression ~0.55): wide raise-or-fold
opens, more 3-bets and jams, frequent c-bets with any pair or air."""
"""Field bot: tight-aggressive (TAG).

Plays roughly 15-20% of 3-card holdings (by position), opens 2.5 BB, 3-bets premiums, folds
to big raises without a strong hand, pushes or folds when short. After the flop it keeps the
pair of cards that makes the best hand (draws as tiebreak) and reveals the less informative
kept card. Postflop it c-bets about 0.5-0.66 pot with top pair+ or strong draws, bets and
folds weak hands, and calls medium hands at reasonable pot odds.
"""

import bisect
import itertools
import random

import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState

# ---------------------------------------------------------------------------
# Shared helpers (duplicated in every field bot: bots may not import each other).
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
RV = {r: i + 2 for i, r in enumerate(RANKS)}
SUITS = "cdhs"
HANDTYPE_RANK = {
    "High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3, "Straight": 4,
    "Flush": 5, "Full House": 6, "Quads": 7, "Straight Flush": 8,
}
# Bit r set for rank value r (2..14); the wheel uses the ace bit.
STRAIGHT_MASKS = [0x1F << (hi - 4) for hi in range(6, 15)] + [(1 << 14) | (0xF << 2)]
_CARD = {}


def card(s):
    c = _CARD.get(s)
    if c is None:
        c = _CARD[s] = eval7.Card(s)
    return c


def chen(a, b):
    """Chen-style 2-card preflop score (AA = 20, 72o ~ -1)."""
    ra, rb = RV[a[0]], RV[b[0]]
    hi, lo = (ra, rb) if ra >= rb else (rb, ra)
    pts = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}.get(hi, hi / 2.0)
    if ra == rb:
        return max(5.0, pts * 2)
    if a[1] == b[1]:
        pts += 2
    gap = hi - lo - 1
    pts -= (0, 1, 2, 4)[gap] if gap < 4 else 5
    if gap <= 1 and hi < 12:
        pts += 1
    return pts


def score3(cards):
    """Score a 3-card holding by its best 2-card subset, plus small option bonuses."""
    if len(cards) < 3:
        return chen(cards[0], cards[1]) if len(cards) == 2 else 0.0
    a, b, c = cards[0], cards[1], cards[2]
    subs = sorted((chen(a, b), chen(a, c), chen(b, c)), reverse=True)
    s = subs[0] + 0.15 * subs[1]
    ranks = sorted((RV[a[0]], RV[b[0]], RV[c[0]]))
    if len(set(ranks)) == 2:
        third = ranks[0] if ranks[1] == ranks[2] else ranks[2]
        if third >= 10:
            s += 1.0  # pair plus a high card
    elif len(set(ranks)) == 3 and ranks[2] - ranks[0] <= 4:
        s += 0.5  # three connected cards
    if a[1] == b[1] == c[1]:
        s += 0.5
    return s


def _build_distribution():
    deck = [r + s for r in RANKS for s in SUITS]
    return sorted(score3(combo) for combo in itertools.combinations(deck, 3))


SCORE_DIST = _build_distribution()
_N_DIST = len(SCORE_DIST)


def top_frac(cards):
    """Fraction of 3-card holdings strictly better than these (0.0 = the very best)."""
    s = score3(cards)
    return (_N_DIST - bisect.bisect_right(SCORE_DIST, s)) / _N_DIST


def seat_map(state):
    return {s.seat: s for s in state.seats}


def me(state):
    for s in state.seats:
        if s.seat == state.seat:
            return s
    return None


def position(state):
    """(index, live players) in hand order: index 0 is the small blind, the button is last."""
    n = state.config.players
    seats = seat_map(state)
    order = []
    for k in range(1, n + 1):
        seat = (state.button + k) % n
        s = seats.get(seat)
        if s is not None and s.status != "busted":
            order.append(seat)
    if state.seat not in order:
        return 0, max(2, len(order))
    return order.index(state.seat), len(order)


def pos_class(state):
    idx, players = position(state)
    if players <= 3:
        return "late" if idx == players - 1 else "blind"
    if idx <= 1:
        return "blind"
    if players - 1 - idx >= 3:
        return "early"
    return "late"


def preflop_events(state):
    out = []
    for e in state.history:
        if e.kind == "board":
            break
        out.append(e)
    return out


def preflop_raises(state):
    return sum(1 for e in preflop_events(state) if e.kind == "raise")


def preflop_aggressor(state):
    last = None
    for e in preflop_events(state):
        if e.kind == "raise":
            last = e.seat
    return last


def street_raises(state):
    """Raises (bets) on the current street so far."""
    count = 0
    for e in state.history:
        if e.kind == "board":
            count = 0
        elif e.kind == "raise":
            count += 1
    return count


def live_opponents(state):
    return sum(1 for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in"))


def max_bet(state):
    return max((s.bet for s in state.seats), default=0)


def eff_stack_bb(state):
    m = me(state)
    bb = max(1, state.blinds.big_blind)
    total = (m.stack + m.bet) if m else 0
    biggest_other = max(
        (s.stack + s.bet for s in state.seats
         if s.seat != state.seat and s.status in ("active", "all_in")),
        default=total,
    )
    return min(total, biggest_other) / bb


def check_or_fold(state):
    if state.can("check"):
        return Action.check()
    return Action.fold()


def call_or_check(state):
    if state.can("call"):
        return Action.call()
    if state.can("check"):
        return Action.check()
    return Action.fold()


def raise_action(state, total, jam_frac=0.85):
    r = state.can("raise")
    if r is None:
        return call_or_check(state)
    total = max(r.min_amount, min(r.max_amount, int(total)))
    if total >= jam_frac * r.max_amount:
        total = r.max_amount
    return Action.raise_to(total)


def jam(state):
    r = state.can("raise")
    if r is None:
        return call_or_check(state)
    return Action.raise_to(r.max_amount)


def bet_pot_frac(state, frac):
    # Raise/bet frac of the pot (counting our call) on top of the current high bet.
    return raise_action(state, max_bet(state) + frac * (state.pot + state.to_call))


def pot_odds(state):
    if state.to_call <= 0:
        return 0.0
    return state.to_call / float(state.pot + state.to_call)


def safe_fallback(state):
    if state.phase == "select":
        return Action("select", cards=(2, 0))
    if state.can("check"):
        return Action.check()
    if state.can("fold"):
        return Action.fold()
    first = state.legal_actions[0]
    return Action(first.kind, first.min_amount)


def _straight_info(have, hole_mask):
    made = any((have & m) == m and (m & hole_mask) for m in STRAIGHT_MASKS)
    outs = 0
    for m in STRAIGHT_MASKS:
        missing = m & ~have
        if missing and (missing & (missing - 1)) == 0 and (m & hole_mask):
            outs |= missing
    return made, bin(outs).count("1")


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
        for s in set(c[1] for c in hole):
            if suits.count(s) == 4:
                fd = True
        allr = hr + br
        have = rank_mask(allr) | ((1 << 14) if 14 in allr else 0)
        made, outs = _straight_info(have, rank_mask(hr))
        if not made:
            oesd = outs >= 2
            gut = outs == 1
    return {
        "tier": tier, "type": t, "value": value, "fd": fd, "oesd": oesd, "gut": gut,
        "ace_high": tier == 0 and hr and hr[0] == 14, "hi": hr[0] if hr else 0,
    }


def select_choices(cards, board):
    """Score each kept pair; returns list of (score, discard_index, kept_indexes, info)."""
    out = []
    for d in range(3):
        kept = [i for i in range(3) if i != d]
        info = analyze([cards[i] for i in kept], board)
        score = (info["tier"] * 4 + info["fd"] * 3 + info["oesd"] * 2.5 + info["gut"]
                 + info["value"] / 1e9)
        out.append((score, d, kept, info))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def connection(c, board, other):
    """How much a single kept card says about the hand (higher = more informative)."""
    r, s = RV[c[0]], c[1]
    br = [RV[b[0]] for b in board]
    score = 0.0
    if r in br:
        score += 2.0
    if RV[other[0]] == r:
        score += 2.0
    if sum(1 for b in board if b[1] == s) >= 2:
        score += 1.0
    if any(abs(r - x) <= 2 for x in br):
        score += 0.5
    return score + r / 100.0


def select_best(state, reveal="low_info"):
    cards = list(state.cards)
    board = list(state.board)
    best = select_choices(cards, board)[0]
    _, d, kept, _ = best
    a, b = kept
    ca, cb = cards[a], cards[b]
    if reveal == "high":
        show = a if RV[ca[0]] >= RV[cb[0]] else b
    else:
        show = a if connection(ca, board, cb) <= connection(cb, board, ca) else b
    return Action("select", cards=(d, show))


# ---------------------------------------------------------------------------
# Strategy constants
# ---------------------------------------------------------------------------
OPEN_PCT = {"early": 0.24, "late": 0.45, "blind": 0.34}  # fraction of holdings opened
OPEN_SIZE_BB = 2.5
LIMPER_ADD_BB = 1.0
THREEBET_PCT = 0.10  # re-raise a single raise with these
CALL_RAISE_PCT = 0.15  # call a single raise with these...
CALL_RAISE_MAX_STACK = 0.15  # ...when the call costs at most this share of our stack
THREEBET_MULT = 3.0
FOURBET_PCT = 0.035  # facing a 3-bet: jam
CALL_3BET_PCT = 0.035  # facing a 3-bet: call if cheap enough
SHORT_BB = 15
PUSH_PCT = {"early": 0.26, "late": 0.46, "blind": 0.38}
CALL_PUSH_PCT = 0.14
CBET_FRAC = 0.6
VALUE_FRAC = 0.66
DRAW_BET_FRAC = 0.5
CBET_AIR_FREQ = 0.80  # heads-up flop c-bet with nothing as the preflop raiser
RAISE_MONSTER_MULT = 2.8
CALL_ODDS = {4: 0.42, 3: 0.33, 2: 0.24, 1: 0.12}  # max pot odds to call by tier
DRAW_CALL_ODDS = 0.30
GUT_CALL_ODDS = 0.12


def preflop(state):
    bb = state.blinds.big_blind
    tf = top_frac(state.cards)
    pos = pos_class(state)
    raises = preflop_raises(state)
    m = me(state)
    stack_total = (m.stack + m.bet) if m else 1
    eff = eff_stack_bb(state)
    if eff <= SHORT_BB:
        if raises == 0:
            if tf < PUSH_PCT[pos]:
                return jam(state)
            return check_or_fold(state)
        if tf < CALL_PUSH_PCT:
            return jam(state) if state.can("raise") else call_or_check(state)
        return check_or_fold(state)
    if raises == 0:
        if tf < OPEN_PCT[pos]:
            limpers = sum(1 for e in preflop_events(state) if e.kind == "call")
            return raise_action(state, bb * (OPEN_SIZE_BB + LIMPER_ADD_BB * limpers))
        return check_or_fold(state)
    if raises == 1:
        if tf < THREEBET_PCT:
            return raise_action(state, max_bet(state) * THREEBET_MULT)
        if tf < CALL_RAISE_PCT and state.to_call <= CALL_RAISE_MAX_STACK * stack_total:
            return call_or_check(state)
        return check_or_fold(state)
    if tf < FOURBET_PCT:
        return jam(state)
    if tf < CALL_3BET_PCT and state.to_call <= 0.25 * stack_total:
        return call_or_check(state)
    return check_or_fold(state)


def postflop(state):
    info = analyze(state.cards, state.board)
    tier = info["tier"]
    strong_draw = info["fd"] or info["oesd"]
    flop = len(state.board) == 3
    river = len(state.board) == 5
    opps = live_opponents(state)
    aggressor = preflop_aggressor(state) == state.seat
    if state.to_call <= 0:
        if tier >= 4:
            return bet_pot_frac(state, VALUE_FRAC)
        if tier >= 2:
            return bet_pot_frac(state, CBET_FRAC)
        if strong_draw and (aggressor or opps <= 2):
            return bet_pot_frac(state, DRAW_BET_FRAC)
        if flop and aggressor and opps <= 2 and random.random() < CBET_AIR_FREQ:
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
    if not river and strong_draw and odds <= DRAW_CALL_ODDS:
        return call_or_check(state)
    if not river and info["gut"] and odds <= GUT_CALL_ODDS:
        return call_or_check(state)
    return check_or_fold(state)


def decide(state):
    if state.phase == "select":
        return select_best(state, reveal="low_info")
    if state.phase != "betting":
        return safe_fallback(state)
    if not state.board:
        return preflop(state)
    return postflop(state)


class Agent(poker_agent_sdk.Agent):
    def act(self, state: GameState, memory: bytes) -> tuple[Action, bytes]:
        try:
            return decide(state), b""
        except Exception:
            return safe_fallback(state), b""
