# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The variant's flop decision: which of three hole cards to discard, and which to expose.

After the flop every player still in discards one card face down and exposes one of the
two they keep. There are six (discard, reveal) choices. We score the three possible
two-card hands on the flop, then expose whichever kept card tells opponents the least.
"""

from poker_agent_sdk import Action

from .cards import VALUE, category, hand_rank


def draw_bonus(hole, board):
    """Extra strength for live flush and straight draws that use a hole card."""
    if len(board) >= 5:
        return 0.0
    cards = hole + board
    bonus = 0.0
    for suit in "cdhs":
        n = sum(c[1] == suit for c in cards)
        if n == 4 and any(c[1] == suit for c in hole):
            high = max(VALUE[c] for c in hole if c[1] == suit)
            bonus += 0.12 + 0.025 * (high == 14)
    ranks = {VALUE[c] for c in cards}
    if 14 in ranks:
        ranks.add(1)
    hole_ranks = {VALUE[c] for c in hole}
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


def made_hand_strength(hole, board):
    """(strength in [0, 1), exact rank) of two hole cards on a board.

    The strength is a hand-tuned scale, not an equity: overpairs, top pair and private
    two pair or better score high, while hands made mostly by the board are discounted
    because every opponent shares them.
    """
    rank = hand_rank(hole + board)
    cat = category(rank)
    board_rank = hand_rank(board)
    board_cat = category(board_rank)
    values = [VALUE[c] for c in hole]
    board_values = [VALUE[c] for c in board]
    top = max(board_values, default=2)
    if cat == 0:
        strength = 0.12 + 0.014 * (max(values) - 7)
    elif cat == 1:
        pair = ((rank >> 16) & 15) + 2
        if values[0] == values[1] and values[0] > top:
            strength = 0.69
        elif pair in values and pair in board_values:
            strength = 0.63 if pair == top else 0.43
            strength += 0.035 * (max(values) == 14)
        elif values[0] == values[1]:
            strength = 0.39
        else:
            strength = 0.15 + 0.012 * max(values)
    else:
        strength = (0.0, 0.0, 0.78, 0.86, 0.91, 0.94, 0.975, 0.99, 0.999)[cat]
        if cat == board_cat:
            if rank == board_rank:
                strength = 0.38 if cat < 4 else 0.52
            elif cat in (2, 3):
                strength = 0.60
        if cat == 5:
            suit = max("cdhs", key=lambda s: sum(c[1] == s for c in hole + board))
            contributing = [VALUE[c] for c in hole if c[1] == suit]
            if contributing and sum(c[1] == suit for c in board) >= 4:
                strength = 0.68 + max(contributing) * 0.017
    return min(0.999, strength + draw_bonus(hole, board)), rank


def keep_value(retained, board):
    """(score, rank) of keeping two cards on the flop; higher is better.

    A strong flush or combo draw can be worth more than a weak made pair, so unpaired
    hands get most of their draw value added again.
    """
    strength, rank = made_hand_strength(retained, board)
    if category(rank) == 0:
        draw = draw_bonus(retained, board)
        if draw >= 0.12:
            strength += 0.90 * draw
    return strength, rank


def choose(state):
    """Return Action("select", cards=(discard_index, reveal_index))."""
    hole, board = tuple(state.cards), tuple(state.board)
    best = None
    for discard in range(3):
        keep = tuple(i for i in range(3) if i != discard)
        retained = tuple(hole[i] for i in keep)
        strength, rank = keep_value(retained, board)

        def leak(i):
            """How much exposing card i tells opponents: high, paired and suited cards leak."""
            c = hole[i]
            return (0.9 * VALUE[c] + 9 * any(c[0] == b[0] for b in board)
                    + 5 * sum(c[1] == b[1] for b in board))

        reveal = min(keep, key=leak)
        choice = (strength, rank, -leak(reveal), discard, reveal)
        if best is None or choice > best:
            best = choice
    return Action("select", cards=(best[3], best[4]))
