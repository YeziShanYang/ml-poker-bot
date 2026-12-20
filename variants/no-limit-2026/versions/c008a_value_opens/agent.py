# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fast, conservative Bay Area baseline; all strength figures are heuristics."""

import gc
import json
import math
from pathlib import Path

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
EQUITIES = json.loads(Path(__file__).with_name("equity.json").read_text())
RIVER_MODEL = json.loads(Path(__file__).with_name("river_model.json").read_text())
OPEN_MODEL = json.loads(Path(__file__).with_name("open_model.json").read_text())


def _profitable_open(state, hero, opponents, strength, legal):
    bb = max(1, state.blinds.big_blind)
    if (strength < OPEN_MODEL["observed_raise_score_min"] or any(s.status == "all_in" for s in opponents)
            or any(e.kind == "raise" for e in state.history)):
        return None
    cost = min(state.to_call, hero.stack)
    desired = max(2.4 * bb, hero.bet + cost + 0.55 * (state.pot + cost))
    desired = max(legal.min_amount, min(legal.max_amount, int(desired)))
    added = desired - hero.bet
    if added <= 0 or hero.stack - added < 6 * bb:
        return None
    voluntary = {e.seat for e in state.history if e.kind in ("call", "raise")}
    values = [VALUES[c] for c in state.cards]
    n = len(opponents)
    features = (1., strength, values.count(14) / 3, values.count(13) / 3, n / 7,
                math.log1p(added / bb) / 3, math.log1p(state.pot / bb) / 3,
                math.log1p(hero.stack / bb) / 5, hero.bet / bb,
                sum(s.seat in voluntary for s in opponents) / max(1, n),
                sum(s.stack < 8 * bb for s in opponents) / max(1, n))
    logit = sum(x * w for x, w in zip(features, OPEN_MODEL["weights"]))
    probability = 1 / (1 + math.exp(-max(-30, min(30, logit))))
    bucket = min(9, int(probability * 10))
    probability = min(probability, OPEN_MODEL["bins"][bucket]["lower"])
    # Even treating a contested opening as loss of the raise must clear zero.
    if probability * state.pot <= (1 - probability) * added:
        return None
    if any(state.config.payouts[3:]):
        return None
    stacks = [s.stack for s in state.seats]
    hi = next(i for i, s in enumerate(state.seats) if s.seat == hero.seat)
    won = stacks[:]
    won[hi] += state.pot
    ew = _hero_icm(won, hi, state.config.payouts)
    ef, el = 0.0, float("inf")
    for seat in opponents:
        vi = next(i for i, s in enumerate(state.seats) if s.seat == seat.seat)
        folded, lost = stacks[:], stacks[:]
        folded[vi] += state.pot
        lost[hi] -= added
        lost[vi] += state.pot + added
        ef = max(ef, _hero_icm(folded, hi, state.config.payouts))
        el = min(el, _hero_icm(lost, hi, state.config.payouts))
    if probability * ew + (1 - probability) * el > ef:
        return Action.raise_to(desired)
    return None


def _river_context(state, opponent):
    bets = {s.seat: 0 for s in state.seats}
    pot, board_count, context = 0, 0, None
    for e in state.history:
        if e.kind == "board":
            board_count += len(e.cards)
            bets = {s.seat: 0 for s in state.seats}
            context = None
        elif e.seat is not None and e.kind in ("ante", "blind", "call", "raise", "check"):
            old = bets[e.seat]
            cost = max(0, e.amount - old) if e.kind == "raise" else e.amount
            if board_count == 5 and e.seat == opponent.seat and e.kind in ("check", "call", "raise"):
                call = max(bets.values()) - old
                stack = opponent.stack + cost
                label = 0
                if e.kind == "raise":
                    label = 2 if cost >= pot or cost >= stack else 1
                context = (stack, pot, call, label)
            if e.kind != "ante":
                bets[e.seat] += cost
            pot += cost
    return context


def _river_action(state, hero, opponent, risk):
    if not eval7 or len(opponent.shown_cards) != 1 or any(state.config.payouts[3:]):
        return None
    board, hole = tuple(state.board), tuple(state.cards)
    dead = set(board + hole + tuple(state.variant.get("discarded", ())))
    for seat in state.seats:
        dead.update(seat.shown_cards)
    exposed = opponent.shown_cards[0]
    base = [EVAL_CARDS[c] for c in board + (exposed,)]
    hero_rank, board_rank = _rank(hole + board), _rank(board)
    context = _river_context(state, opponent)
    model, prior = RIVER_MODEL["weights"], RIVER_MODEL["class_prior"]
    wins = ties = losses = 0.0
    for hidden in DECK:
        if hidden in dead:
            continue
        rank = eval7.evaluate(base + [EVAL_CARDS[hidden]])
        weight = 1.0
        if context is not None:
            stack, pot, call, label = context
            a, b = VALUES[exposed], VALUES[hidden]
            features = (1., (rank >> 24) / 8, float(rank > board_rank),
                        max(a, b) / 14, min(a, b) / 14, (board_rank >> 24) / 8,
                        math.log1p(stack / max(1, pot)) / 4,
                        min(call, stack) / max(1, stack),
                        min(call, stack) / max(1, pot + min(call, stack)), a / 14)
            logits = [sum(x * row[j] for x, row in zip(features, model)) for j in range(3)]
            high = max(logits)
            scores = [math.exp(v - high) for v in logits]
            likelihood = scores[label] / sum(scores) / max(1e-8, prior[label])
            # Current legal card combinations dominate; learned action evidence
            # is only a bounded correction, never a way to add impossible cards.
            weight = min(2.0, max(0.5, likelihood))
        if hero_rank > rank:
            wins += weight
        elif hero_rank == rank:
            ties += weight
        else:
            losses += weight
    total = wins + ties + losses
    if total <= 0:
        return None
    if wins == 0 and ties == 0:
        return _safe(state)
    win, tie = wins / total, ties / total
    equity = win + 0.5 * tie
    def value_raise():
        legal = state.can("raise")
        if legal and win > 0 and equity >= 0.74 + risk:
            cost = min(state.to_call, hero.stack)
            desired = hero.bet + cost + 0.60 * (state.pot + cost)
            if equity > 0.94 and hero.stack <= 1.3 * (state.pot + cost):
                desired = legal.max_amount
            if desired >= legal.min_amount or losses == 0 and ties == 0:
                return _raise(legal, desired)
        return None
    if state.can("check"):
        return value_raise() or Action.check()
    if not state.can("call"):
        return _safe(state)
    # Compare this river's win/tie/loss settlements directly in tournament ICM.
    stacks = [s.stack for s in state.seats]
    hi = next(i for i, s in enumerate(state.seats) if s.seat == hero.seat)
    vi = next(i for i, s in enumerate(state.seats) if s.seat == opponent.seat)
    cost = min(state.to_call, hero.stack)
    refund = max(0, opponent.bet - hero.bet - cost)
    folded, won, lost, split = (stacks[:] for _ in range(4))
    folded[vi] += state.pot
    won[hi] += state.pot - refund
    won[vi] += refund
    lost[hi] -= cost
    lost[vi] += state.pot + cost
    share = (state.pot + cost - refund) / 2
    split[hi] += share - cost
    split[vi] += share + refund
    payouts = state.config.payouts
    ef = _hero_icm(folded, hi, payouts)
    ew = _hero_icm(won, hi, payouts)
    el = _hero_icm(lost, hi, payouts)
    et = _hero_icm(split, hi, payouts)
    if lost[hi] == 0:
        place = sum(s.stack + s.bet > 0 for s in state.seats) - 1
        el = payouts[place] if 0 <= place < len(payouts) else 0.0
    if win * ew + tie * et + losses / total * el >= ef:
        return value_raise() or Action.call()
    return _safe(state)


def _equity_key(cards):
    ranks = "".join(sorted((c[0] for c in cards), key=RANKS.index, reverse=True))
    suited = ["".join(sorted((c[0] for c in cards if c[1] == s), key=RANKS.index, reverse=True))
              for s in "cdhs"]
    return ranks + ":" + "".join(g for g in suited if len(g) > 1)


def _hero_icm(stacks, seat, payouts):
    """Exact hero-only ICM for up to three paying places."""
    total = sum(stacks)
    hero = stacks[seat]
    if hero <= 0 or total <= 0:
        return 0.0
    paid = tuple(payouts) + (0, 0, 0)
    result = hero / total * paid[0]
    others = [s for i, s in enumerate(stacks) if i != seat and s > 0]
    for i, first in enumerate(others):
        remain = total - first
        probability = first / total
        result += probability * hero / remain * paid[1]
        if paid[2]:
            for j, second in enumerate(others):
                if i != j:
                    result += probability * second / remain * hero / (remain - second) * paid[2]
    return result


def _jam_call(state, hero, opponent, rate, all_fold=1.0):
    """Compare sampled showdown equity with tournament ICM, without simulations."""
    row = EQUITIES.get(_equity_key(state.cards))
    if row is None or any(state.config.payouts[3:]):
        return None
    # Shrunk observed frequency selects a deliberately stronger modeled range.
    bucket = 2 if rate >= 0.85 else 1 if rate >= 0.55 else 0
    equity = row[bucket]
    cost = min(state.to_call, hero.stack)
    stacks = [s.stack for s in state.seats]
    # Seats are numbered by the protocol; use their IDs for all settlements.
    hero_index = next(i for i, s in enumerate(state.seats) if s.seat == state.seat)
    villain_index = next(i for i, s in enumerate(state.seats) if s.seat == opponent.seat)
    refund = max(0, opponent.bet - hero.bet - cost)
    folded, won, lost = stacks[:], stacks[:], stacks[:]
    folded[villain_index] += state.pot
    won[hero_index] += state.pot - refund
    won[villain_index] += refund
    lost[hero_index] -= cost
    lost[villain_index] += state.pot + cost
    payouts = state.config.payouts
    ef = _hero_icm(folded, hero_index, payouts)
    ew = _hero_icm(won, hero_index, payouts)
    el = _hero_icm(lost, hero_index, payouts)
    if lost[hero_index] == 0:
        place = sum(s.stack + s.bet > 0 for s in state.seats) - 1
        el = payouts[place] if 0 <= place < len(payouts) else 0.0
    required = (ef - el) / max(1e-12, ew - el)
    # At least 600 samples per class/range; include sampling/model margin.
    # When widening with players behind, count any extra caller as a loss.
    return (equity - 0.05) * all_fold >= required


def _pending_fold_probability(state, hero, jammer, pending, call_history=None):
    """Gradient-fitted response model, including this seat's observed response history."""
    probability = 1.0
    target = hero.bet + state.to_call
    alive = sum(s.stack + s.bet > 0 for s in state.seats)
    pot = state.pot + min(state.to_call, hero.stack)
    bb = max(1, state.blinds.big_blind)
    for seat in pending:
        if seat.status == "all_in" or seat.bet >= target:
            return 0.0
        call = min(target - seat.bet, seat.stack)
        fraction = call / max(1, seat.stack)
        odds = call / max(1, pot + call)
        depth = math.log1p(seat.stack / bb) / 5
        seen, continued = (call_history or {}).get(seat.seat, (0, 0))
        past_logit = math.log((continued + 0.5) / (seen - continued + 0.5))
        experience = math.log1p(seen) / 3
        logit = (0.0797030940806396 + -0.9727154331898449 * fraction
                 + -4.36571742403677 * odds + 1.068624970599885 * depth
                 + -0.2388777536261265 * alive / 8 + 0.5003443739784892 * past_logit
                 + 0.6366076973983247 * experience)
        continues = 1 / (1 + math.exp(-max(-30, min(30, logit))))
        # Calibration margin; the hand-range model also has its own margin.
        probability *= max(0.0, 1 - continues - 0.025)
    return probability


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


def _decide(state, shovers=None, call_history=None, intent=None):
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
        # A marginal opening is a small-pot attempt, not a commitment to a re-raise.
        if (intent is not None and intent[8] == state.hand_number and state.to_call > 0
                and any(e.kind == "raise" and e.seat == state.seat for e in state.history)):
            return _safe(state)
        # Seats still to act are real risk; optionality does not justify wide jams.
        premium = strength >= 0.86
        open_threshold = 0.56 + min(0.06, n * 0.009) + risk
        cheap = call <= 2.5 * bb and call <= (hero.stack + hero.bet) * 0.10
        required = 0.565 + 0.20 * min(1.0, call / max(bb, hero.stack))
        required += min(0.07, max(0, n - 1) * 0.012) + risk
        if call > 6 * bb:
            required = max(required, 0.78 + risk)
        if call >= hero.stack * 0.70 and hero.stack > 6 * bb:
            required = max(required, 0.86 + risk)
        # Exploit repeated preflop jams using this table's observed actions.
        # Require one opponent: multiway all-ins need much stronger hands.
        raisers = [e.seat for e in state.history if e.kind == "raise"]
        shover = raisers[-1] if raisers else None
        jam_exploit = (shovers and shover in shovers
                       and any(s.seat == shover and s.status == "all_in" for s in opponents))
        if jam_exploit:
            jammer = next(s for s in opponents if s.seat == shover)
            pending = [s for s in opponents if s.seat != shover]
            fold_probability = _pending_fold_probability(state, hero, jammer, pending, call_history)
            verdict = _jam_call(state, hero, jammer, shovers[shover], fold_probability)
            if verdict and state.can("call"):
                return Action.call()
            if n == 1 and verdict is not None:
                return _safe(state)
            jam_exploit = False
        if (raise_legal and not premium and strength < open_threshold
                and state.to_call <= bb):
            action = _profitable_open(state, hero, opponents, strength, raise_legal)
            if action is not None:
                if intent is not None:
                    intent[8] = state.hand_number
                return action
        if raise_legal and (premium or (strength >= open_threshold and state.to_call <= bb)):
            desired = max(2.4 * bb, hero.bet + call + 0.55 * (pot + call))
            if hero.stack <= 9 * bb and strength >= 0.69 + risk:
                desired = raise_legal.max_amount
            if desired >= raise_legal.min_amount or premium:
                return _raise(raise_legal, desired)
        if check:
            return Action.check()
        if state.can("call") and strength >= required and (cheap or premium or jam_exploit or strength >= 0.78 + risk):
            return Action.call()
        return _safe(state)
    hole, board = tuple(state.cards), tuple(state.board)
    if len(board) == 5 and n == 1:
        action = _river_action(state, hero, opponents[0], risk)
        if action is not None:
            return action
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
            # On the river this opponent already beats our complete hand.
            # With no side pot to contest, putting in chips cannot win.
            if len(board) == 5 and n == 1:
                return _safe(state)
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
        # Only returned memory carries per-table observations.
        try:
            shovers, call_history, data = _observe(state, memory)
            action = _decide(state, shovers, call_history, data)
            memory = json.dumps(data, separators=(",", ":")).encode()
        except Exception:
            action = _safe(state)
        return action, memory if len(memory) < state.config.memory_bytes else b""


def _observe(state, memory):
    size = max(s.seat for s in state.seats) + 1
    try:
        data = json.loads(memory) if memory else None
        stacks, bets, deals, jams, pre = data[:5]
        if len(data) >= 8:
            faced, continued, jam_mask = data[5:8]
        else:
            faced, continued, jam_mask = [0] * size, [0] * size, 0
        steal_hand = data[8] if len(data) == 9 else 0
        if type(steal_hand) is not int or steal_hand < 0:
            raise ValueError()
        if not all(len(a) == size for a in (stacks, bets, deals, jams)):
            raise ValueError()
        if not all(type(v) is int and v >= 0 for a in (stacks, bets, deals, jams) for v in a):
            raise ValueError()
        if (len(faced) != size or len(continued) != size or type(jam_mask) is not int
                or jam_mask < 0 or jam_mask >= 1 << size):
            raise ValueError()
        if any(type(f) is not int or type(c) is not int or not 0 <= c <= f
               for f, c in zip(faced, continued)):
            raise ValueError()
    except Exception:
        stacks = [state.config.starting_stack] * size
        bets, deals, jams = [0] * size, [0] * size, [0] * size
        faced, continued, jam_mask = [0] * size, [0] * size, 0
        steal_hand = 0
        pre = True
    for e in state.events:
        s, kind = e.seat, e.kind
        if kind == "hand":
            bets = [0] * size
            deals = [d + (stacks[i] > 0) for i, d in enumerate(deals)]
            pre = True
            jam_mask = 0
            steal_hand = 0
        elif kind == "board":
            bets = [0] * size
            pre = False
            jam_mask = 0
        elif s is not None and 0 <= s < size:
            if (pre and jam_mask and not jam_mask & (1 << s)
                    and kind in ("fold", "call", "raise")
                    and min(max(bets) - bets[s], stacks[s]) > 0):
                faced[s] += 1
                continued[s] += kind != "fold"
            if kind == "stack":
                stacks[s] = e.amount
            elif kind in ("ante", "blind", "call", "raise"):
                cost = max(0, e.amount - bets[s]) if kind == "raise" else e.amount
                if kind == "raise" and pre and stacks[s] > 0 and cost >= stacks[s]:
                    jams[s] += 1
                    jam_mask |= 1 << s
                stacks[s] = max(0, stacks[s] - cost)
                if kind != "ante":
                    bets[s] += cost
            elif kind in ("win", "refund"):
                stacks[s] += e.amount
    def fitted_rate(i):
        q = (jams[i] + 0.5) / (deals[i] + 2)
        logit = (-3.208808042778567 + 1.0537247809174952 * math.log(q / (1 - q))
                 + 3.755433832146006 * math.log1p(deals[i]) / 4 + 0.6801913875984077 * q)
        return 1 / (1 + math.exp(-max(-30, min(30, logit))))
    shovers = {i: fitted_rate(i) for i in range(size)
               if jams[i] >= 3 and deals[i] >= 6 and jams[i] / deals[i] >= 0.25}
    history = {i: (faced[i], continued[i]) for i in range(size)}
    data = [stacks, bets, deals, jams, pre, faced, continued, jam_mask, steal_hand]
    return shovers, history, data


# All per-decision objects are acyclic and no table objects are retained.
# Avoid cyclic-GC pauses inside the strict decision budget.
gc.disable()
# Initialize the evaluator and common scorer paths before any timed decision.
_strength(("Qd", "Jd"), ("Ad", "Kd", "7c"))
_strength(("As", "Ah"), ("Ad", "7s", "9h", "2c", "3d"))
