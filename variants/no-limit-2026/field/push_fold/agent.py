# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Field bot: tight-normal when deep, pure all-in-or-fold at 15 big blinds or fewer.

The short-stack range follows a heads-up push chart, widened by stack size and position,
and ignores how many players are still to act behind.
"""

# ---------------------------------------------------------------------------
# Shared hand-strength helpers (copied into each field bot so every agent.py is
# self-contained).
# ---------------------------------------------------------------------------
import bisect
import itertools
import random

import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState

RANKS = "23456789TJQKA"
RANK_VALUE = {r: i + 2 for i, r in enumerate(RANKS)}
CARD = {r + s: eval7.Card(r + s) for r in RANKS for s in "cdhs"}
HANDTYPE_LEVEL = {
    "High Card": 0, "Pair": 1, "Two Pair": 2, "Trips": 3, "Straight": 4,
    "Flush": 5, "Full House": 6, "Quads": 7, "Straight Flush": 8,
}

# Postflop made-hand levels.
AIR, WEAK_PAIR, TOP_PAIR, TWO_PAIR, STRONG = 0, 1, 2, 3, 4


def chen(c1: str, c2: str) -> float:
    """Chen-formula style score for a two-card holding."""
    r1, r2 = RANK_VALUE[c1[0]], RANK_VALUE[c2[0]]
    hi, lo = max(r1, r2), min(r1, r2)
    points = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}.get(hi, hi / 2.0)
    if hi == lo:
        return max(points * 2.0, 5.0)
    score = points
    if c1[1] == c2[1]:
        score += 2.0
    gap = hi - lo - 1
    score -= (0.0, 1.0, 2.0, 4.0)[gap] if gap < 4 else 5.0
    if gap <= 1 and hi < 12:
        score += 1.0
    return score


def preflop_score(cards) -> float:
    """Best two-card score among the holding, plus a little for the spare options."""
    if len(cards) < 2:
        return 0.0
    if len(cards) == 2:
        return chen(cards[0], cards[1])
    scores = sorted((chen(a, b) for a, b in itertools.combinations(cards, 2)), reverse=True)
    return scores[0] + 0.3 * scores[1]


_ALL = [r + s for r in RANKS for s in "cdhs"]
_SORTED_SCORES = sorted(preflop_score(c) for c in itertools.combinations(_ALL, 3))
_N_SCORES = len(_SORTED_SCORES)


def preflop_top(cards) -> float:
    """Fraction of three-card holdings at least this good: 0.0 is the best hand, 1.0 the worst."""
    s = preflop_score(cards)
    return (_N_SCORES - bisect.bisect_left(_SORTED_SCORES, s)) / _N_SCORES


def made_level(hole, board) -> int:
    """How much the hole cards contribute to a made hand on this board."""
    v = eval7.evaluate([CARD[c] for c in tuple(hole) + tuple(board)])
    t = HANDTYPE_LEVEL.get(eval7.handtype(v), 0)
    bt = HANDTYPE_LEVEL.get(eval7.handtype(eval7.evaluate([CARD[c] for c in board])), 0)
    if t >= 3 and t > bt:
        return STRONG
    hr = [RANK_VALUE[c[0]] for c in hole]
    br = [RANK_VALUE[c[0]] for c in board]
    top = max(br)
    hits = [r for r in hr if r in br]
    if t == 2 and bt == 0 and len(hits) == 2 and hr[0] != hr[1]:
        return TWO_PAIR
    if len(hr) == 2 and hr[0] == hr[1]:
        return TOP_PAIR if hr[0] > top else WEAK_PAIR
    if hits:
        return TOP_PAIR if max(hits) == top else WEAK_PAIR
    return AIR


def draw_level(hole, board) -> int:
    """0 none, 1 gutshot, 2 flush draw or open-ended, 3 both."""
    if len(board) >= 5:
        return 0
    cards = tuple(hole) + tuple(board)
    level = 0
    for suit in "cdhs":
        if sum(1 for c in cards if c[1] == suit) == 4 and any(c[1] == suit for c in hole):
            level = 2
            break
    ranks = {RANK_VALUE[c[0]] for c in cards}
    if 14 in ranks:
        ranks.add(1)
    hole_ranks = {RANK_VALUE[c[0]] for c in hole}
    if 14 in hole_ranks:
        hole_ranks.add(1)
    completers = set()
    for low in range(1, 11):
        window = set(range(low, low + 5))
        missing = window - ranks
        if len(missing) == 1 and window & hole_ranks:
            completers |= missing
    straight = 2 if len(completers) >= 2 else (1 if completers else 0)
    if level == 2 and straight:
        return 3
    return max(level, straight)


def best_keep(cards, board, prefer=None):
    """Indexes (discard, reveal) keeping the two cards that play best with the board.

    The lower kept card is revealed. With `prefer` (an index), that card must be kept
    and revealed.
    """
    best = None
    for discard in range(3):
        kept = [i for i in range(3) if i != discard]
        if prefer is not None and prefer not in kept:
            continue
        hole = [cards[i] for i in kept]
        value = eval7.evaluate([CARD[c] for c in hole + list(board)])
        value += draw_level(hole, board) * 40000 + sum(RANK_VALUE[c[0]] for c in hole)
        if best is None or value > best[0]:
            if prefer is not None:
                reveal = prefer
            else:
                reveal = min(kept, key=lambda i: RANK_VALUE[cards[i][0]])
            best = (value, discard, reveal)
    return best[1], best[2]


def my_seat(state: GameState):
    for s in state.seats:
        if s.seat == state.seat:
            return s
    return None


def max_bet(state: GameState) -> int:
    return max((s.bet for s in state.seats), default=0)


def preflop_position(state: GameState) -> float:
    """0.0 first to act preflop, 1.0 last (big blind)."""
    live = sorted(s.seat for s in state.seats if s.status != "busted")
    if len(live) <= 2 or state.seat not in live:
        return 0.0 if state.seat == state.button else 0.5
    after = [x for x in live if x > state.button] + [x for x in live if x <= state.button]
    # after = SB, BB, UTG, ..., BTN; preflop order = UTG, ..., BTN, SB, BB.
    order = after[2:] + after[:2]
    return order.index(state.seat) / (len(order) - 1)


def raise_to(state: GameState, total) -> Action | None:
    legal = state.can("raise")
    if not legal:
        return None
    return Action.raise_to(max(legal.min_amount, min(legal.max_amount, int(total))))


def all_in(state: GameState) -> Action | None:
    legal = state.can("raise")
    return Action.raise_to(legal.max_amount) if legal else None


def passive(state: GameState) -> Action:
    return Action.check() if state.can("check") else Action.fold()


def call_or_check(state: GameState) -> Action:
    if state.can("call"):
        return Action.call()
    return passive(state)


def safe_select(state: GameState) -> Action:
    try:
        d, r = best_keep(list(state.cards), list(state.board))
        return Action("select", cards=(d, r))
    except Exception:
        return Action("select", cards=(2, 0))


def pot_bet(state: GameState, frac: float) -> Action | None:
    """Bet or raise a fraction of the pot (raise sizes include the call)."""
    me = my_seat(state)
    mine = me.bet if me else 0
    if state.to_call <= 0:
        return raise_to(state, mine + max(state.blinds.big_blind, frac * state.pot))
    return raise_to(state, max_bet(state) + frac * (state.pot + state.to_call))


# Generic tight-aggressive play used by several field bots.
TAG_OPEN_TOP = 0.22  # Open-raise with the top 22% of three-card holdings.
TAG_CALL_TOP = 0.13  # Call a normal raise.
TAG_3BET_TOP = 0.05  # Re-raise.
TAG_JAM_CALL_TOP = 0.07  # Call a raise of a large part of the stack.
TAG_OPEN_BB = 2.5


def tag_preflop(state: GameState, open_top=TAG_OPEN_TOP) -> Action:
    bb = state.blinds.big_blind
    top = preflop_top(state.cards)
    me = my_seat(state)
    stack = (me.stack + me.bet) if me else 1
    highest = max_bet(state)
    if highest <= bb:  # Unraised pot.
        limpers = sum(1 for s in state.seats if s.bet >= bb and s.seat != state.seat)
        if top <= open_top:
            act = raise_to(state, (TAG_OPEN_BB + max(0, limpers - 1)) * bb)
            if act:
                return act
        return passive(state)
    big = state.to_call >= 0.25 * stack
    if top <= TAG_3BET_TOP and not big:
        act = raise_to(state, 3 * highest)
        if act:
            return act
    if top <= (TAG_JAM_CALL_TOP if big else TAG_CALL_TOP):
        return call_or_check(state)
    return passive(state)


def tag_postflop(state: GameState) -> Action:
    hole, board = list(state.cards), list(state.board)
    level = made_level(hole, board)
    draw = draw_level(hole, board)
    if state.to_call <= 0:
        if level >= TWO_PAIR:
            return pot_bet(state, 0.7) or passive(state)
        if level == TOP_PAIR:
            return pot_bet(state, 0.6) or passive(state)
        if draw >= 2 and len(board) == 3:
            return pot_bet(state, 0.5) or passive(state)
        return passive(state)
    price = state.to_call / (state.pot + state.to_call)
    if level == STRONG:
        return pot_bet(state, 0.8) or call_or_check(state)
    if level == TWO_PAIR or (level == TOP_PAIR and price <= 0.4):
        return call_or_check(state)
    if level == WEAK_PAIR and price <= 0.25:
        return call_or_check(state)
    if (draw >= 2 and price <= 0.3) or (draw == 1 and price <= 0.15):
        return call_or_check(state)
    return passive(state)


def guarded(decide, state: GameState, memory: bytes):
    """Run a decision; on any error fall back to the platform's own default."""
    try:
        if state.phase not in ("select", "betting"):
            first = state.legal_actions[0]
            return Action(first.kind, first.min_amount), b""
        action = decide(state)
        if action is None:
            action = passive(state)
        return action, b""
    except Exception:
        if state.phase == "select":
            return Action("select", cards=(2, 0)), b""
        try:
            return passive(state), b""
        except Exception:
            return Action.fold(), b""


PUSH_FOLD_BB = 15  # At or below this many big blinds, only jam or fold.
PUSH_BASE_TOP = 0.35  # Push range at PUSH_FOLD_BB big blinds.
PUSH_WIDEN_PER_BB = 0.045  # Range widens by this per big blind below PUSH_FOLD_BB.
PUSH_POSITION_BONUS = 0.12  # Extra range from the last position before the blinds.
PUSH_MAX_TOP = 0.9
FACING_RAISE_FACTOR = 0.5  # Range multiplier when someone has already raised.


def short_preflop(state, stack_bb):
    top = preflop_top(state.cards)
    bb = state.blinds.big_blind
    rng = PUSH_BASE_TOP + PUSH_WIDEN_PER_BB * max(0.0, PUSH_FOLD_BB - stack_bb)
    rng += PUSH_POSITION_BONUS * preflop_position(state)
    if max_bet(state) > bb:
        rng *= FACING_RAISE_FACTOR
    rng = min(PUSH_MAX_TOP, rng)
    if top <= rng:
        return all_in(state) or call_or_check(state)
    return passive(state)


def short_postflop(state):
    hole, board = list(state.cards), list(state.board)
    if made_level(hole, board) >= WEAK_PAIR or draw_level(hole, board) >= 2:
        return all_in(state) or call_or_check(state)
    return passive(state)


def decide(state):
    if state.phase == "select":
        return safe_select(state)
    me = my_seat(state)
    bb = max(1, state.blinds.big_blind)
    stack_bb = ((me.stack + me.bet) if me else 0) / bb
    if stack_bb <= PUSH_FOLD_BB:
        return short_preflop(state, stack_bb) if not state.board else short_postflop(state)
    return tag_preflop(state) if not state.board else tag_postflop(state)


class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory):
        return guarded(decide, state, memory)
