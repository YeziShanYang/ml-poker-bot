# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How opponents respond to our preflop raises: fitted models and measured rates.

- `call_probability`: logistic regression fitted on 594,350 opponent decisions facing a
  preflop all-in in real tournament hand histories (held-out log loss 0.416 vs 0.446 for a
  constant rate). See `training/fit_jam_call_model.py`.
- `open_fold_probability`: logistic regression fitted on 222,066 of our own opens
  (held-out log loss 0.655 vs 0.693), capped by the Wilson lower bound of the matching
  held-out calibration bin. See `training/fit_open_fold_model.py`.
- `rejam_fold_rate`: the fold-out rate of re-jams over a single open, measured in a real
  round (`analysis/history_spots.py`) by stack depth and the number of players left to act.
"""

import math

from .. import learned
from ..cards import VALUE
from ..table import betting_orders
from .strength import best_pair_score


def call_probability(state, opponent, cost, added, bb):
    """P(opponent continues) facing a raise that costs them `cost` chips."""
    x = (1., cost / max(1, opponent.stack), cost / max(1, state.pot + added + cost),
         math.log1p(opponent.stack / bb) / 5, state.players_remaining / 8)
    return learned.sigmoid(learned.dot(x, learned.JAM_CALL))


def open_fold_probability(state, hero, opponents, added, bb):
    """P(everyone folds) to our open of `added` chips, conservatively calibrated."""
    values = [VALUE[c] for c in state.cards]
    x = (1., best_pair_score(state.cards), values.count(14) / 3, values.count(13) / 3,
         len(opponents) / 7, math.log1p(added / bb) / 3, math.log1p(state.pot / bb) / 3,
         math.log1p(hero.stack / bb) / 5, hero.bet / bb, 0.,
         sum(s.stack < 8 * bb for s in opponents) / len(opponents))
    model = learned.OPEN_FOLD
    p = learned.sigmoid(learned.dot(x, model["weights"]))
    return min(p, model["bins"][min(9, int(p * 10))]["lower"])


def rejam_fold_rate(state, effective, opponents, opener):
    """Measured P(everyone folds) to an all-in over one open.

    Each extra active player left to act costs about 8 points of fold-out. Rates above
    20 BB were measured only in aggregate, so the per-player penalty is extrapolated there.
    """
    order, _ = betting_orders(state)
    index = order.index(state.seat) if state.seat in order else len(order)
    behind_seats = set(order[index + 1:])
    behind = sum(s.seat in behind_seats and s.seat != opener and s.status == "active" for s in opponents)
    if effective <= 15:
        rates = (.725, .63, .55, .47, .47)
        return max(.15, rates[min(behind, 4)] - .08 * max(0, behind - 4))
    if effective <= 20:
        rates = (.805, .72, .65)
        return max(.15, rates[min(behind, 2)] - .08 * max(0, behind - 2))
    return max(.15, (.78 if effective <= 30 else .77) - .08 * behind)
