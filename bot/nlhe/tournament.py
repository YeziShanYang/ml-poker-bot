# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Match-win probability, and a veto on stack-risking all-ins that lower it.

`TournamentModel` (trained by `training/train_tournament.py`) gives the chance of
winning a heads-up freezeout from our share s of the chips:

    W(s) = (1 - exp(-k s)) / (1 - exp(-k)),   k = (total chips in bb / 200) g(tendencies)

A table model (trained on table freezeouts) has the same form for the chance of
finishing first, with s our share of all chips at the table, the number of players
left as an extra input to g, and the tendencies averaged over the live opponents.

k > 0 when the opponent's tendencies mark them as weaker: W is then concave, and an
all-in that is a small favourite in chips can still lower the chance of winning the
match. `review` checks a heads-up decision that would put either player's whole
stack in the middle (calling an all-in, or moving in) and compares the expected W
of committing with the W of not committing:

- calling: equity against the opponent's predicted range;
- moving in: the opponent folds with an estimated probability (their postflop
  fold-to-bet rate, or one minus their preflop VPIP when they have not raised this
  hand, 0 when they have, capped at 0.8) and otherwise calls with the strongest part
  of their range (preflop by equity against a random hand, after the flop by current
  hand value).

The alternative to committing is folding, valued as giving up the chips already in the
pot. When checking is free it is checking instead, valued at showdown: the W of winning
the current pot weighted by our equity against the opponent's whole predicted range,
plus the W of losing what we put in weighted by the rest. Before the river this treats
the hand as checked down, and out of position it ignores a bet after our check. The bot
folds or checks when the alternative beats committing by more than `margin` in
match-win probability. It never forces a commit.
"""

import numpy as np

from . import cards as C
from . import evaluator as E
from .obs import opponents_in_hand
from .reads import equity_vs_ranges

DECISION_SAMPLES = 2000
MAX_FOLD = 0.8


class TournamentModel:
    def __init__(self, path):
        d = np.load(path)
        self.mean, self.std = d["mean"], d["std"]
        self.ref_total_bb = float(d["ref_total_bb"])
        self.k_clip = float(d["k_clip"])
        self.hidden = int(d["hidden"])
        self.w1, self.b1 = d["l1_weight"], d["l1_bias"]
        if self.hidden:
            self.w2, self.b2 = d["l2_weight"], d["l2_bias"]
        # A table model takes the number of players left after the tendencies.
        self.table = bool(d["table"]) if "table" in d.files else False

    def edge(self, tendencies, total_bb, players_left=2):
        """k for opponents with these tendency features, at this many total big blinds."""
        x = np.asarray(tendencies, dtype=np.float64)
        if self.table:
            x = np.append(x, float(players_left))
        x = (x - self.mean) / self.std
        h = x @ self.w1.T + self.b1
        g = (np.tanh(h) @ self.w2.T + self.b2) if self.hidden else h
        return float(np.clip(total_bb / self.ref_total_bb * g[0], -self.k_clip, self.k_clip))

    def win_prob(self, share, tendencies, total_bb, players_left=2):
        return win_prob(np.asarray(share, dtype=np.float64), self.edge(tendencies, total_bb, players_left))


def win_prob(share, k):
    share = np.clip(share, 0.0, 1.0)
    if abs(k) < 1e-4:
        return share + k * share * (1 - share) / 2
    return np.expm1(-k * share) / np.expm1(-k)


_PREFLOP_STRENGTH = {}


def _strength(board, tables):
    """A strength score per combo for ranking an opponent's calling range."""
    if board:
        return E.combo_values(list(board)).astype(np.float64)
    key = id(tables)
    if key not in _PREFLOP_STRENGTH:
        classes = np.array([C.hand_class(int(a), int(b)) for a, b in C.COMBOS])
        _PREFLOP_STRENGTH[key] = tables.preflop[classes, 0].astype(np.float64)
    return _PREFLOP_STRENGTH[key]


def calling_range(rng_probs, keep, board, tables):
    """The strongest `keep` share (by probability) of a range, as a new distribution."""
    order = np.argsort(-_strength(board, tables), kind="stable")
    p = rng_probs[order]
    cum = np.cumsum(p) / max(p.sum(), 1e-12)
    n = int(np.searchsorted(cum, keep)) + 1
    out = np.zeros_like(rng_probs)
    out[order[:n]] = rng_probs[order[:n]]
    return out


def commit_kind(o, name, amount):
    """'call' or 'shove' when the action puts a whole stack at stake against the one opponent left in
    the hand, else None."""
    opps = opponents_in_hand(o)
    if len(opps) != 1:
        return None
    me, opp = o.seat, opps[0]
    if name == "call" and (o.to_call >= o.stacks[me] or o.stacks[opp] == 0):
        return "call"
    if name == "raise":
        total_me = o.bets[me] + o.stacks[me]
        total_opp = o.bets[opp] + o.stacks[opp]
        if amount >= min(total_me, total_opp):
            return "shove"
    return None


def fold_probability(o, opp, rates):
    """Estimated chance the opponent folds to our all-in (rates: Tracker.rates(opp))."""
    if o.stacks[opp] == 0:
        return 0.0
    if o.street > 0:
        return float(min(MAX_FOLD, rates[4]))
    raised = any(p[0] == opp and p[2] == "raise" for p in o.history)
    return 0.0 if raised else float(min(MAX_FOLD, 1.0 - rates[0]))


def review(o, name, amount, model, tendencies, rates, opp_range, tables, rng, margin, check_alternative=True):
    """None, or a dict describing the check ('veto': True when not committing is better by more
    than `margin`; 'alternative' is the W of folding, or of a free check unless `check_alternative`
    is False).

    Heads-up `tendencies` are the opponent's; with more players left (a table model)
    they are averaged over the live opponents. Chips that players who folded put in
    this hand go to whoever wins the pot."""
    kind = commit_kind(o, name, amount)
    if kind is None:
        return None
    me = o.seat
    opp = opponents_in_hand(o)[0]
    start_me, start_opp = o.start_stacks[me], o.start_stacks[opp]
    total = sum(o.start_stacks)
    total_bb = total / max(1, o.bb)
    m = min(start_me, start_opp)
    dead = sum(o.contrib) - o.contrib[me] - o.contrib[opp]
    if opp_range is None:
        opp_range = (~C.blocked_mask(list(o.hole) + list(o.board))).astype(np.float64)
    shares = np.array([start_me + m + dead, start_me - m, start_me - o.contrib[me],
                       start_me + o.contrib[opp] + dead]) / total
    players = len(o.live)
    w_win, w_lose, w_fold, w_steal = model.win_prob(shares, tendencies, total_bb, players)
    if kind == "call":
        fold_p = 0.0
        eq = equity_vs_ranges(o.hole, o.board, [opp_range], rng, DECISION_SAMPLES)
    else:
        fold_p = fold_probability(o, opp, rates)
        called = calling_range(opp_range, 1.0 - fold_p, o.board, tables) if fold_p > 0 else opp_range
        eq = equity_vs_ranges(o.hole, o.board, [called], rng, DECISION_SAMPLES)
    commit = fold_p * w_steal + (1 - fold_p) * (eq * w_win + (1 - eq) * w_lose)
    alternative, check, showdown_eq = float(w_fold), None, None
    if check_alternative and o.to_call == 0 and "check" in o.valid:
        # checking keeps our share of the pot: won at showdown with our equity against the whole range
        showdown_eq = eq if fold_p == 0 else equity_vs_ranges(o.hole, o.board, [opp_range], rng, DECISION_SAMPLES)
        check = float(showdown_eq * w_steal + (1 - showdown_eq) * w_fold)
        alternative = check
    return {"kind": kind, "equity": eq, "fold_p": fold_p, "commit": float(commit), "fold": float(w_fold),
            "check": check, "showdown_equity": showdown_eq, "alternative": alternative,
            "k": model.edge(tendencies, total_bb, players), "players": players,
            "veto": bool(alternative - commit > margin)}
