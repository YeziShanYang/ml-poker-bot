# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""River call-or-fold by exact enumeration of the opponent's hidden card.

Heads up on the river, the opponent has exposed one card and holds one unknown card.
We enumerate every card they could hold (at most 43 after removing every card we can
see, including our own discard), and weight each by the response model's probability
that a player holding it would make the river bet or raise we are facing: a posterior
over their hand, given their action. Win/tie/lose probabilities from that posterior are
mixed 85/15 with the uniform (unweighted) count, to hedge model error.

Each outcome is then valued in tournament prize equity with exact side pots, and we call
only if calling is worth at least as much as folding.
"""

import math

import eval7
from poker_agent_sdk import Action

from ..cards import DECK, EVAL, VALUE
from ..learned import RESPONSE as MODEL
from ..payouts import prize_equity
from ..table import hero as find_hero
from ..table import opponents_in_hand, pays_beyond_third

MODEL_SHARE = .85  # weight on the model posterior
UNIFORM_SHARE = .15  # weight on the plain card count


def ledger(state, opponent):
    """(chips each seat paid, the context of the opponent's river raise or None)."""
    size = max(s.seat for s in state.seats) + 1
    paid = [0] * size
    bets = [0] * size
    pot = 0
    board = 0
    context = None
    last_raiser = None
    seats = {s.seat: s for s in state.seats}
    active = {s.seat for s in state.seats if s.status != "busted"}
    for e in state.history:
        if e.kind == "board":
            board += len(e.cards)
            bets = [0] * size
            last_raiser = None
            continue
        s = e.seat
        if s is None:
            continue
        if e.kind == "fold":
            active.discard(s)
        if e.kind not in ("ante", "blind", "call", "raise", "check"):
            continue
        cost = max(0, e.amount - bets[s]) if e.kind == "raise" else e.amount
        if board == 5 and s == opponent.seat and e.kind == "raise":
            call = max(bets) - bets[s]
            aggressor = seats.get(last_raiser)
            threat = aggressor.shown_cards[0] if call and aggressor and aggressor.shown_cards else None
            context = (paid[s], pot, call, len(active), threat)
        paid[s] += cost
        pot += cost
        if e.kind != "ante":
            bets[s] += cost
        if e.kind == "raise":
            last_raiser = s
    if sum(paid) != state.pot:
        return None
    if context:
        before, pot, call, players, threat = context
        context = (opponent.stack + paid[opponent.seat] - before, pot, call, players, threat)
    return paid, context


def outcome_values(state, hero, opponent, paid):
    """Prize equity after [fold, call and win, call and tie, call and lose]."""
    h = hero.seat
    o = opponent.seat
    stacks = [0] * len(paid)
    for s in state.seats:
        stacks[s.seat] = s.stack
    initial = [s + p for s, p in zip(stacks, paid)]
    folded = stacks[:]
    folded[o] += state.pot
    values = [prize_equity(folded, h, state.config.payouts, initial)]
    call = min(hero.stack, state.to_call)
    funded = paid[:]
    funded[h] += call
    remaining = stacks[:]
    remaining[h] -= call
    won = remaining[:]
    lost = remaining[:]
    tied = remaining[:]
    previous = 0
    for level in sorted({v for v in funded if v > 0}):
        amount = (level - previous) * sum(v >= level for v in funded)
        previous = level
        hero_eligible = funded[h] >= level
        opp_eligible = funded[o] >= level
        if not hero_eligible and not opp_eligible:
            return None
        if hero_eligible and opp_eligible:
            won[h] += amount
            lost[o] += amount
            tied[h] += amount / 2
            tied[o] += amount / 2
        else:
            winner = h if hero_eligible else o
            won[winner] += amount
            lost[winner] += amount
            tied[winner] += amount
    values.extend(prize_equity(outcome, h, state.config.payouts, initial) for outcome in (won, tied, lost))
    return values


def distribution(state, opponent, context):
    """Posterior (P(win), P(tie), P(lose)) over the opponent's hidden card."""
    board = tuple(EVAL[c] for c in state.board)
    hero_rank = eval7.evaluate(board + tuple(EVAL[c] for c in state.cards))
    board_rank = eval7.evaluate(board)
    shown = opponent.shown_cards[0]
    dead = set(state.cards) | set(state.board) | set(state.variant.get("discarded", ()))
    for s in state.seats:
        dead.update(s.shown_cards)
    # On the river only three features vary with the hidden card (strength, improvement
    # over the board, high card), so the other logit terms are computed once.
    fixed_call = fixed_raise = 0.
    can_fold = False
    if context:
        stack, pot, call, players, threat = context
        can_fold = call > 0
        threat_rank = eval7.evaluate(board + (EVAL[threat],)) if threat else 0
        threat_strength = ((threat_rank >> 24) + ((threat_rank >> 16) & 15) / 16) / 9 if threat else 0.
        threat_suit = sum(c[1] == threat[1] for c in state.board) / 5 if threat else 0.
        x = (1., 0., 0., 0., 0., 0., min(call, stack) / max(1, stack),
             min(call, stack) / max(1, pot + min(call, stack)),
             math.log1p(stack / max(1, pot)) / 4, players / 8, threat_strength, threat_suit)
        fixed_call = sum(v * w[1] for v, w in zip(x, MODEL))
        fixed_raise = sum(v * w[2] for v, w in zip(x, MODEL))
    counts = [0., 0., 0.]
    weighted = [0., 0., 0.]
    n = 0
    total = 0.
    wc1, wr1 = MODEL[1][1:]
    wc2, wr2 = MODEL[2][1:]
    wc3, wr3 = MODEL[3][1:]
    exposed = EVAL[shown]
    shown_value = VALUE[shown]
    for hidden in DECK:
        if hidden in dead:
            continue
        rank = eval7.evaluate(board + (exposed, EVAL[hidden]))
        outcome = 0 if hero_rank > rank else 1 if hero_rank == rank else 2
        weight = 1.
        if context:
            strength = ((rank >> 24) + ((rank >> 16) & 15) / 16) / 9
            improvement = float(rank > board_rank)
            high = max(shown_value, VALUE[hidden]) / 14
            logit_call = fixed_call + wc1 * strength + wc2 * improvement + wc3 * high
            logit_raise = fixed_raise + wr1 * strength + wr2 * improvement + wr3 * high
            maximum = max(0., logit_call, logit_raise)
            e_raise = math.exp(logit_raise - maximum)
            weight = e_raise / (e_raise + math.exp(logit_call - maximum) + (math.exp(-maximum) if can_fold else 0.))
        counts[outcome] += 1
        weighted[outcome] += weight
        n += 1
        total += weight
    if not n or not total:
        return None
    return tuple(MODEL_SHARE * w / total + UNIFORM_SHARE * c / n for w, c in zip(weighted, counts))


def decide(state, default):
    """Fold a river call that is worth less than folding; otherwise keep `default`."""
    if len(state.board) != 5 or state.to_call <= 0 or not state.can("call") or pays_beyond_third(state):
        return default
    opponents = opponents_in_hand(state)
    if len(opponents) != 1 or len(opponents[0].shown_cards) != 1:
        return default
    opponent = opponents[0]
    hero = find_hero(state)
    data = ledger(state, opponent)
    if data is None:
        return default
    paid, context = data
    probabilities = distribution(state, opponent, context)
    values = outcome_values(state, hero, opponent, paid)
    if probabilities is None or values is None:
        return default
    fold, win, tie, lose = values
    call_value = sum(p * v for p, v in zip(probabilities, (win, tie, lose)))
    if call_value + 1e-10 < fold:
        return Action.fold()
    # The call/fold gate passed; keep an existing value raise.
    if default.kind == "raise":
        return default
    return Action.call()
