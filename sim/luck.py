# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""All-in luck in finished hands, for lower-variance evaluation.

When a heads-up pot is all in before the river, who wins it depends only on the
cards still to come. `allin_luck` returns each player's realized result minus its
expectation over those cards (exact on the flop and turn, 2,000 sampled runouts
preflop). Given everything that happened before the cards were dealt, the term has
mean zero, so subtracting it from a result removes noise without biasing it.

The same correction is applied to freezeout matches. Heads-up with equal skill, the
chance of winning a freezeout equals the share of the chips held, so a luck term
of x chips moves the chance of winning by about x / (total chips). The match
estimate `won - luck / total` keeps the expectation of `won` (each term has mean
zero whatever the stacks) and removes most of the variance from all-in coin flips.
"""

from itertools import combinations

import numpy as np

from nlhe import evaluator as E

PREFLOP_RUNOUTS = 2000


def heads_up_equity(hole_a, hole_b, board, rng):
    """Pot share of hole_a against hole_b over the runouts of `board`."""
    known = set(hole_a) | set(hole_b) | set(board)
    rest = [c for c in range(52) if c not in known]
    missing = 5 - len(board)
    if missing == 0:
        runouts = np.zeros((1, 0), dtype=np.int64)
    elif missing <= 2:
        runouts = np.array(list(combinations(rest, missing)), dtype=np.int64)
    else:
        runouts = E.sample_cards(rng, known, missing, PREFLOP_RUNOUTS)
    full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (len(runouts), len(board))),
                           runouts], axis=1)
    va = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole_a), (len(full), 2)), full], axis=1))
    vb = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole_b), (len(full), 2)), full], axis=1))
    return float(np.mean(np.where(va > vb, 1.0, np.where(va == vb, 0.5, 0.0))))


def allin_luck(hand, rng, info=None):
    """{seat: realized chips minus expected chips} for a finished hand; {} when no luck term applies.

    Applies when exactly two players reached a showdown and the last action came
    before the river, which means both were all in (or one was all in and the other
    could not act). The contested pot is twice the smaller contribution; any
    unmatched excess was returned and is not luck. Hands with a third player's dead
    money are left alone. A dict passed as `info` receives the two seats, the matched
    amount, seat a's equity and the street the chips went in on."""
    showdown = hand.result.get("showdown") or []
    if len(showdown) != 2:
        return {}
    cut = {"preflop": 0, "flop": 3, "turn": 4}.get(hand.history[-1]["phase"])
    if cut is None:
        return {}
    a, b = (entry["seat"] for entry in showdown)
    if any(hand.contrib[s] > 0 for s in range(hand.n) if s not in (a, b)):
        return {}
    m = min(hand.contrib[a], hand.contrib[b])
    eq = heads_up_equity(hand.hole[a], hand.hole[b], hand.full_board[:cut], rng)
    va = E.evaluate_one(list(hand.hole[a]) + list(hand.full_board))
    vb = E.evaluate_one(list(hand.hole[b]) + list(hand.full_board))
    share = 1.0 if va > vb else (0.5 if va == vb else 0.0)
    luck = (share - eq) * 2 * m
    if info is not None:
        info.update(a=a, b=b, m=int(m), eq=eq, street=hand.history[-1]["phase"])
    return {a: luck, b: -luck}
