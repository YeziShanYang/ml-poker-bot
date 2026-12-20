# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fast, conservative Bay Area baseline; all strength figures are heuristics."""

import gc

import poker_agent_sdk
from poker_agent_sdk import Action

try:
    import eval7
except ImportError:
    eval7 = None

# Read-only import-time card conversion; no table state is stored here.
RANKS = "23456789TJQKA"
DECK = tuple(r + s for r in RANKS for s in "cdhs")
VALUES = {c: RANKS.index(c[0]) + 2 for c in DECK}
EVAL_CARDS = {c: eval7.Card(c) for c in DECK} if eval7 else {}


def _straight(ranks):
    ranks = set(ranks)
    if 14 in ranks:
        ranks.add(1)
    for high in range(14, 4, -1):
        if all(r in ranks for r in range(high - 4, high + 1)):
            return high
    return 0


def _rank(cards):
    """Comparable best-five integer; supports incomplete exposed hands too."""
    if eval7 and len(cards) >= 5:
        return eval7.evaluate([EVAL_CARDS[c] for c in cards])
    counts = {}
    suits = {}
    for c in cards:
        r = VALUES[c]
        counts[r] = counts.get(r, 0) + 1
        suits.setdefault(c[1], []).append(r)
    ordered = sorted(counts, reverse=True)
    flush = next((sorted(rs, reverse=True) for rs in suits.values() if len(rs) >= 5), [])
    straight = _straight(ordered)
    sf = _straight(flush) if flush else 0
    trips = sorted((r for r in ordered if counts[r] >= 3), reverse=True)
    pairs = sorted((r for r in ordered if counts[r] >= 2), reverse=True)
    quads = next((r for r in ordered if counts[r] == 4), 0)
    if sf:
        cat, kick = 8, [sf]
    elif quads:
        cat, kick = 7, [quads] + [r for r in ordered if r != quads][:1]
    elif trips and any(r != trips[0] for r in pairs):
        cat, kick = 6, [trips[0], next(r for r in pairs if r != trips[0])]
    elif flush:
        cat, kick = 5, flush[:5]
    elif straight:
        cat, kick = 4, [straight]
    elif trips:
        cat, kick = 3, [trips[0]] + [r for r in ordered if r != trips[0]][:2]
    elif len(pairs) >= 2:
        cat, kick = 2, pairs[:2] + [r for r in ordered if r not in pairs[:2]][:1]
    elif pairs:
        cat, kick = 1, pairs[:1] + [r for r in ordered if r != pairs[0]][:3]
    else:
        cat, kick = 0, ordered[:5]
    # eval7 uses category in the high byte, then zero-based rank nibbles.
    return (cat << 24) + sum((r - 2) << (16 - 4 * i) for i, r in enumerate(kick))


def _draw(hole, board):
    if len(board) >= 5:
        return 0.0
    cards = hole + board
    bonus = 0.0
    for suit in "cdhs":
        n = sum(c[1] == suit for c in cards)
        if n == 4 and any(c[1] == suit for c in hole):
            high = max(VALUES[c] for c in hole if c[1] == suit)
            bonus += 0.12 + 0.025 * (high == 14)
    ranks = {VALUES[c] for c in cards}
    if 14 in ranks:
        ranks.add(1)
    hole_ranks = {VALUES[c] for c in hole}
    if 14 in hole_ranks:
        hole_ranks.add(1)
    missing = set()
    for high in range(5, 15):
        window = set(range(high - 4, high + 1))
        absent = window - ranks
        if len(absent) == 1 and hole_ranks & (window - {1}):
            missing.update(absent)
    bonus += min(0.10, 0.05 * len(missing))
    return bonus * (0.64 if len(board) == 4 else 1.0)


def _strength(hole, board):
    rank = _rank(hole + board)
    cat = rank >> 24
    br = _rank(board)
    bc = br >> 24
    vals = [VALUES[c] for c in hole]
    bv = [VALUES[c] for c in board]
    top = max(bv, default=2)
    if cat == 0:
        strength = 0.12 + 0.014 * (max(vals) - 7)
    elif cat == 1:
        pair = ((rank >> 16) & 15) + 2
        if vals[0] == vals[1] and vals[0] > top:
            strength = 0.69
        elif pair in vals and pair in bv:
            strength = 0.63 if pair == top else 0.43
            strength += 0.035 * (max(vals) == 14)
        elif vals[0] == vals[1]:
            strength = 0.39
        else:
            strength = 0.15 + 0.012 * max(vals)
    else:
        strength = (0.0, 0.0, 0.78, 0.86, 0.91, 0.94, 0.975, 0.99, 0.999)[cat]
        # Board-made monsters are shared; avoid playing them as private nuts.
        if cat == bc:
            if rank == br:
                strength = 0.38 if cat < 4 else 0.52
            elif cat in (2, 3):
                strength = 0.60
        if cat == 5:
            suit = max("cdhs", key=lambda s: sum(c[1] == s for c in hole + board))
            contributing = [VALUES[c] for c in hole if c[1] == suit]
            if contributing and sum(c[1] == suit for c in board) >= 4:
                strength = 0.68 + max(contributing) * 0.017
    return min(0.999, strength + _draw(hole, board)), rank


def _select(state):
    hole, board = tuple(state.cards), tuple(state.board)
    best = None
    for discard in range(3):
        keep = tuple(i for i in range(3) if i != discard)
        retained = tuple(hole[i] for i in keep)
        strength, rank = _strength(retained, board)
        # Selection option value is distinct from current-street betting value.
        # A real flush/combo draw can beat a weak pair, even with no made pair.
        if rank >> 24 == 0:
            draw = _draw(retained, board)
            if draw >= 0.12:
                strength += 0.90 * draw
        # Hide paired, high, and draw-defining cards; never sacrifice the pair
        # choice just to qualify for a side prize.
        def leak(i):
            c = hole[i]
            return (0.9 * VALUES[c] + 9 * any(c[0] == b[0] for b in board)
                    + 5 * sum(c[1] == b[1] for b in board))
        reveal = min(keep, key=leak)
        choice = (strength, rank, -leak(reveal), discard, reveal)
        if best is None or choice > best:
            best = choice
    return Action("select", cards=(best[3], best[4]))


def _preflop(cards):
    scores = []
    for i in range(len(cards)):
        for j in range(i + 1, len(cards)):
            a, b = sorted((VALUES[cards[i]], VALUES[cards[j]]), reverse=True)
            if a == b:
                score = 0.43 + 0.041 * a
            else:
                score = 0.16 + 0.022 * a + 0.010 * b
                score += 0.055 * (cards[i][1] == cards[j][1])
                score += 0.035 * (a - b == 1) + 0.015 * (a - b == 2)
                score += 0.035 * (a == 14 and b >= 10)
            scores.append(score)
    scores.sort(reverse=True)
    # Small option-value bonus; three pair choices are correlated, not equity.
    return min(0.995, scores[0] + (0.025 * max(0.0, scores[1] - 0.45) if len(scores) > 1 else 0))


def _risk(state, hero):
    payouts = tuple(state.config.payouts)
    alive = [s for s in state.seats if s.status != "busted"]
    paid = sum(p > 0 for p in payouts)
    if paid < 2 or len(alive) > paid + 1 or len(alive) <= 2:
        return 0.0
    # Payout/stack-based survival margin, deliberately not exact ICM.
    top = max(payouts, default=1)
    floor = payouts[min(len(alive) - 2, len(payouts) - 1)] if payouts else 0
    shorter = any(0 < s.stack + s.bet < (hero.stack + hero.bet) * 0.55
                  for s in alive if s.seat != state.seat)
    return min(0.10, 0.025 + 0.09 * floor / max(1, top)) * (1.0 if shorter else 0.4)



def _river_pot_safe(state, hero, opponent):
    """Prove the full pot is contested equally after a full call."""
    if (not state.history or len(state.history) > 256
            or state.to_call <= 0 or hero.stack < state.to_call
            or opponent.bet - hero.bet != state.to_call):
        return False
    committed = {s.seat: 0 for s in state.seats}
    bets = {s.seat: 0 for s in state.seats}
    board_count = 0
    for event in state.history:
        kind, seat, amount = event.kind, event.seat, event.amount
        if kind == "board":
            board_count += len(event.cards)
            bets = dict.fromkeys(bets, 0)
        elif kind in ("ante", "blind", "call", "raise"):
            if seat not in committed or amount < 0:
                return False
            delta = amount - bets[seat] if kind == "raise" else amount
            if delta < 0:
                return False
            committed[seat] += delta
            if kind != "ante":
                bets[seat] += delta
        elif kind in ("win", "stack", "refund"):
            return False
    matched = committed[opponent.seat]
    return (board_count == 5 and sum(committed.values()) == state.pot
            and bets[hero.seat] == hero.bet and bets[opponent.seat] == opponent.bet
            and committed[hero.seat] + state.to_call == matched
            and all(value <= matched for value in committed.values()))


def _river_equity(state, opponent):
    """Exact wins/ties under a UNIFORM feasible-hidden-card prior, not a fitted range."""
    discarded = tuple(state.variant.get("discarded", ()))
    if (len(state.cards) != 2 or len(state.board) != 5
            or len(discarded) != 1 or len(opponent.shown_cards) != 1):
        return None
    private = tuple(state.cards) + tuple(state.board) + discarded
    if len(set(private)) != len(private) or any(c not in EVAL_CARDS for c in private):
        return None
    dead = set(private)
    for seat in state.seats:
        shown = tuple(seat.shown_cards)
        if any(c not in EVAL_CARDS for c in shown) or len(set(shown)) != len(shown):
            return None
        if seat.seat == state.seat:
            if any(c not in state.cards for c in shown):
                return None
        else:
            if len(shown) > 2 or any(c in dead for c in shown):
                return None
            dead.update(shown)
    exposed = opponent.shown_cards[0]
    board = [EVAL_CARDS[c] for c in state.board]
    evaluate = eval7.evaluate
    hero_rank = evaluate(board + [EVAL_CARDS[c] for c in state.cards])
    opponent_cards = board + [EVAL_CARDS[exposed], None]
    wins = ties = count = 0
    for card in DECK:
        if card in dead:
            continue
        opponent_cards[-1] = EVAL_CARDS[card]
        rank = evaluate(opponent_cards)
        wins += hero_rank > rank
        ties += hero_rank == rank
        count += 1
    if not count:
        return None
    return (wins + 0.5 * ties) / count


def _river_response(state, hero, opponents, risk):
    # Only price a closing river call; baseline keeps check/value-bet decisions.
    if (eval7 is None or len(state.board) != 5 or len(opponents) != 1
            or state.to_call <= 0 or state.can("check")
            or not state.can("call") or not state.can("fold")
            or hero.status != "active"):
        return None
    opponent = opponents[0]
    if not _river_pot_safe(state, hero, opponent):
        return None
    equity = _river_equity(state, opponent)
    if equity is None:
        return None
    # This is showdown equity, unlike c002's category/draw strength heuristic.
    # Unknown opponent discards and reveal/betting selection remain unmodeled.
    price = state.to_call / (state.pot + state.to_call)
    return Action.call() if equity >= price + risk else Action.fold()


def _decide(state):
    if state.phase == "select":
        return _select(state)
    if state.phase != "betting":
        return _safe(state)
    hero = next(s for s in state.seats if s.seat == state.seat)
    opponents = [s for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in")]
    n = len(opponents)
    bb = max(1, state.blinds.big_blind)
    call = min(max(0, state.to_call), hero.stack)
    pot = max(1, state.pot)
    odds = call / (pot + call)
    risk = _risk(state, hero)
    raise_legal = state.can("raise")
    check = state.can("check")
    preflop = not state.board
    if preflop:
        strength = _preflop(state.cards)
        # Seats still to act are real risk; optionality does not justify wide jams.
        premium = strength >= 0.86
        open_threshold = 0.56 + min(0.06, n * 0.009) + risk
        cheap = call <= 2.5 * bb and call <= (hero.stack + hero.bet) * 0.10
        required = 0.51 + 0.20 * min(1.0, call / max(bb, hero.stack))
        required += min(0.07, max(0, n - 1) * 0.012) + risk
        if call > 6 * bb:
            required = max(required, 0.78 + risk)
        if call >= hero.stack * 0.70 and hero.stack > 6 * bb:
            required = max(required, 0.86 + risk)
        if raise_legal and (premium or (strength >= open_threshold and state.to_call <= bb)):
            desired = max(2.4 * bb, hero.bet + call + 0.55 * (pot + call))
            if hero.stack <= 9 * bb and strength >= 0.69 + risk:
                desired = raise_legal.max_amount
            if desired >= raise_legal.min_amount or premium:
                return _raise(raise_legal, desired)
        if check:
            return Action.check()
        if state.can("call") and strength >= required and (cheap or premium or strength >= 0.78 + risk):
            return Action.call()
        return _safe(state)
    river_action = _river_response(state, hero, opponents, risk)
    if river_action is not None:
        return river_action
    hole, board = tuple(state.cards), tuple(state.board)
    strength, rank = _strength(hole, board)
    cat = rank >> 24
    strength -= min(0.16, max(0, n - 1) * 0.035)
    for opponent in opponents:
        shown = tuple(opponent.shown_cards)
        if not shown:
            continue
        # A public card plus board is a guaranteed lower bound on that hand.
        floor = _rank(shown + board)
        if floor > rank:
            strength -= 0.30 if len(board) == 5 else 0.14
        elif any(VALUES[c] == max(VALUES[b] for b in board) for c in shown):
            strength -= 0.025
        if len(board) >= 4 and cat < 5:
            if any(sum(b[1] == c[1] for b in board) >= 3 for c in shown):
                strength -= 0.035
    strength = max(0.0, strength)
    # No bluff raises into a field expected to contain unusually wide callers.
    value_threshold = 0.74 + min(0.10, max(0, n - 1) * 0.025) + risk
    if raise_legal and strength >= value_threshold:
        desired = hero.bet + call + 0.60 * (pot + call)
        if strength > 0.94 and hero.stack <= 1.3 * (pot + call):
            desired = raise_legal.max_amount
        # Do not turn an oversized minimum raise into an accidental weak jam.
        if desired >= raise_legal.min_amount or strength >= 0.96:
            return _raise(raise_legal, desired)
    if check:
        return Action.check()
    # Translate a strength heuristic to a conservative calling threshold.
    required = 0.26 + 0.85 * odds + risk + (0.05 if len(board) == 5 else 0)
    if call >= hero.stack * 0.70 and hero.stack > 8 * bb:
        required = max(required, 0.76 + risk)
    if state.can("call") and strength >= required:
        return Action.call()
    return _safe(state)


def _raise(legal, desired):
    return Action.raise_to(max(legal.min_amount, min(legal.max_amount, int(desired))))


def _safe(state):
    if state.phase == "select":
        return Action("select", cards=(2, 0))
    for kind in ("check", "fold", "call"):
        if state.can(kind):
            return Action(kind)
    first = state.legal_actions[0]
    return Action(first.kind, first.min_amount)


class Agent(poker_agent_sdk.Agent):
    def act(self, state, memory):
        # No persistence is needed, so even corrupt/truncated memory is harmless.
        try:
            action = _decide(state)
        except Exception:
            action = _safe(state)
        return action, b""


# All per-decision objects are acyclic and no table objects are retained.
# Avoid cyclic-GC pauses inside the strict decision budget.
gc.disable()
# Initialize the evaluator and common scorer paths before any timed decision.
_strength(("Qd", "Jd"), ("Ad", "Kd", "7c"))
_strength(("As", "Ah"), ("Ad", "7s", "9h", "2c", "3d"))

if eval7:
    eval7.evaluate([EVAL_CARDS[c] for c in ("As", "Kd", "7c", "8h", "3s", "Qd", "Jh")])
