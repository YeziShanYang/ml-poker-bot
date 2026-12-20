# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Postflop: rules for most spots, models and exact enumeration where they apply.

1. River guard   heads up, if the opponent's exposed card plus the board already beats
                 us, check or fold
2. `heads_up`    flop/turn heads-up play from measured field responses, which uses
                 `initiative` (bets into checked pots) and `value_engine` (Monte Carlo
                 over hidden cards) and falls back to `rules`
3. `river`       river calls: enumerate the opponent's hidden card, weight it by the
                 response model, call only if it beats folding in prize equity
"""

from ..actions import safe_default
from ..cards import hand_rank
from ..table import opponents_in_hand
from . import heads_up, river


def decide(state):
    opponents = opponents_in_hand(state)
    if (len(state.board) == 5 and len(opponents) == 1 and opponents[0].shown_cards
            and hand_rank(tuple(state.board) + tuple(opponents[0].shown_cards))
            > hand_rank(tuple(state.board) + tuple(state.cards))):
        return safe_default(state)
    action = heads_up.decide(state)
    return river.decide(state, action)
