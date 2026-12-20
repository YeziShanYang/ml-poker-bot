# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Hand ranges from the betting so far: Bayes over the transformer's action probabilities.

For a player's range, each of their past decisions in the hand is replayed through
the rules engine to rebuild exactly what they saw (stacks, price, legal actions,
history, board at the time). The transformer then scores every hole-card combo they
could hold, and each combo's weight is multiplied by the probability that a player
with that combo would have taken the action they actually took:

    w(h) = prior(h) * prod_t [ eps + (1 - eps) * P(a_t | view_t, h) ]

The floor `eps` keeps a combo the model considers unlikely from vanishing, which
hedges against model error. Opponents are modelled as the policy tilted by their
observed tendencies: logit offsets on fold and on aggressive actions, from their
match statistics compared with our own (`tendency_bias`), so a bet from a player
who bets far more often than we do is weaker evidence of strength.

Cost control: preflop the encoding depends only on the 169 starting-hand classes,
so only those are run; postflop, combos with negligible weight are skipped. Each
decision's likelihood is cached for the rest of the hand.
"""

import math

import numpy as np
from chipzen import GameState

from . import cards as C
from . import evaluator as E
from . import features as F
from .actions import (ALLIN, CALL, FOLD, LARGE, MEDIUM, N_ACTIONS, SIZE_ACTIONS, SMALL, aggressive, apply_allin_rule,
                      raise_totals)
from .engine import Hand
from .obs import observe, opponents_in_hand
from .transformer import masked_softmax

EPS = 0.05
PRUNE = 1e-3
# A calling station's fold rate can sit 2.5 logits below a sound player's; the cap
# keeps one odd statistic from dominating while still representing that.
BIAS_CAP = 3.0
CHUNK = 256  # combos per batch; the deadline is checked between batches
_CLASS_REP = {}
for _i, (_a, _b) in enumerate(C.COMBOS):
    _CLASS_REP.setdefault(int(C.COMBO_CLASS[_i]), (int(_a), int(_b)))


def _logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def tendency_bias(their_rates, our_rates, street):
    """Logit offsets (fold, aggressive) describing how a player differs from us.

    Rates are `Tracker.rates` vectors: VPIP, preflop raise, re-raise, postflop
    aggression, fold to a bet, confidence. Both are shrunk toward the same priors,
    so the offsets start near zero and grow as the match supplies evidence.
    """
    vpip, pfr, _, agg, ftb = 0, 1, 2, 3, 4
    if street == 0:
        aggressive = _logit(their_rates[pfr]) - _logit(our_rates[pfr])
        fold = -(_logit(their_rates[vpip]) - _logit(our_rates[vpip]))
    else:
        aggressive = _logit(their_rates[agg]) - _logit(our_rates[agg])
        fold = _logit(their_rates[ftb]) - _logit(our_rates[ftb])
    return float(np.clip(fold, -BIAS_CAP, BIAS_CAP)), float(np.clip(aggressive, -BIAS_CAP, BIAS_CAP))


def observed_action(view, entry, n_actions=N_ACTIONS):
    """Abstract action index closest to the concrete action in `entry`, among the first
    `n_actions` (the scoring model's output count)."""
    kind = entry["action"]
    if kind == "fold":
        return FOLD
    if kind in ("check", "call"):
        return CALL
    amount = int(entry["amount"])
    if amount >= view.max_raise:
        return ALLIN
    totals = raise_totals(view)
    best, best_gap = SMALL, None
    for action, total in zip(SIZE_ACTIONS, totals):
        if action >= n_actions:
            continue
        gap = abs(math.log(max(1, amount)) - math.log(max(1, total)))
        if best_gap is None or gap < best_gap:
            best, best_gap = action, gap
    return best


def replay_views(o, small_blind, ante):
    """[(history index, seat, GameState as that seat saw it)] for every voluntary action.

    The engine is rebuilt from the stacks at the start of the hand and the actions are
    re-applied, so stacks, prices, legal actions and the board at each point are exact.
    Hole cards in the returned states are placeholders.
    """
    return replay_hand(o, small_blind, ante)[1]


def replay_hand(o, small_blind, ante):
    """(the engine at the current decision, `replay_views`' list): our hole and the board are
    real, the other seats' holes placeholders."""
    n = o.n_seats
    known = list(o.hole) + list(o.board)
    filler = [c for c in range(52) if c not in known]
    deck = []
    for s in range(n):
        if s == o.seat:
            deck += list(o.hole)
        else:
            deck += [filler.pop(), filler.pop()]
    deck += list(o.board) + filler[: 5 - len(o.board)]
    deck += [c for c in range(52) if c not in deck]
    hand = Hand(list(o.start_stacks), o.dealer, small_blind, o.bb, ante, deck)
    views = []
    raw = [h for h in o.history]
    for i, (seat, code, kind, amount, added, street, pot_before, timeout) in enumerate(raw):
        if kind.startswith("post_"):
            continue
        if hand.done or hand.actor != seat:
            raise ValueError("replay diverged from the recorded history")
        msg = hand.request(seat)
        gs = GameState.from_turn_request(msg, your_seat=seat, dealer_seat=o.dealer)
        views.append((i, seat, gs, {"action": kind, "amount": amount}))
        hand.act(seat, kind, amount)
    return hand, views


class RangeEstimator:
    def __init__(self, policy):
        self.policy = policy
        self.cache = {}
        self.hand_key = None
        self.chunk = CHUNK

    def _n_actions(self):
        """Output count of the model that scores past actions (six for older weights)."""
        return int(getattr(getattr(self.policy, "model", None), "n_actions", N_ACTIONS))

    def reset(self, hand_key):
        if hand_key != self.hand_key:
            self.cache = {}
            self.hand_key = hand_key

    def ranges(self, o, tracker, small_blind, ante, seats, deadline=None):
        """Weights over the 1,326 combos for each seat in `seats`, given the betting so far.

        `deadline` is a `time.perf_counter()` value; decisions not yet scored when it
        passes are left out (the range stays wider rather than the bot running late).
        """
        import time
        views = replay_views(o, small_blind, ante)
        board_now = list(o.board)
        out = {}
        our_rates = tracker.rates(o.seat)
        for seat in seats:
            w = np.ones(C.N_COMBOS)
            w[C.blocked_mask(board_now)] = 0.0
            if seat != o.seat:
                w[C.blocked_mask(o.hole)] = 0.0
            for (i, s, gs, entry) in views:
                if s != seat:
                    continue
                if deadline is not None and time.perf_counter() > deadline:
                    break
                key = (seat, i)
                like = self.cache.get(key)
                if like is None:
                    view = observe(gs, o.bb)
                    if seat == o.seat:
                        bias = (0.0, 0.0)
                    else:
                        bias = tendency_bias(tracker.rates(seat), our_rates, view.street)
                    live = w > PRUNE * w.max()
                    like, complete = self._likelihood(view, entry, tracker, bias, live, deadline)
                    if complete:  # a deadline-cut likelihood is used once, not cached
                        self.cache[key] = like
                w = w * like
            out[seat] = w
        return out

    def _likelihood(self, view, entry, tracker, bias, live, deadline=None):
        """(likelihood over combos, complete?). Postflop combos are scored in chunks;
        if `deadline` passes, the combos not yet scored keep likelihood 1."""
        import time
        action = observed_action(view, entry, self._n_actions())
        opponent = tracker.features(opponents_in_hand(view))
        like = np.ones(C.N_COMBOS)
        if view.street == 0:
            classes = sorted({int(c) for c in C.COMBO_CLASS[live]})
            holes = [_CLASS_REP[c] for c in classes]
            probs = self._probs(view, holes, opponent, bias)
            p = EPS + (1 - EPS) * probs[:, action]
            table = np.ones(169)
            table[classes] = p
            like = table[C.COMBO_CLASS]
        else:
            rows = np.flatnonzero(live & ~C.blocked_mask(view.board))
            for start in range(0, len(rows), self.chunk):
                if deadline is not None and start and time.perf_counter() > deadline:
                    return like, False
                part = rows[start:start + self.chunk]
                holes = [tuple(int(x) for x in C.COMBOS[r]) for r in part]
                probs = self._probs(view, holes, opponent, bias)
                like[part] = EPS + (1 - EPS) * probs[:, action]
        return like, True

    def _probs(self, view, holes, opponent, bias):
        """Action probabilities of the (tilted) policy at `view` for each candidate hole."""
        tables = self.policy.tables
        base = F.encode(view, 0.5, 0.5, opponent)
        _, numeric0, actions0, valid0, mask0 = base
        n = len(holes)
        holes_arr = np.array(holes, dtype=np.int64)
        board = list(view.board)
        n_opp = max(1, len(opponents_in_hand(view)))
        cards = np.full((n, F.N_CARD_SLOTS), F.NO_CARD, dtype=np.int64)
        numeric = np.repeat(numeric0[None], n, axis=0)
        for j, hole in enumerate(holes):
            mapping = F.suit_map(hole, board)
            ordered = sorted(hole, key=lambda c: (c >> 2, mapping[c & 3]), reverse=True)
            for k, c in enumerate(ordered):
                cards[j, k] = F.canonical(c, mapping)
            for k, c in enumerate(board):
                cards[j, 2 + k] = F.canonical(c, mapping)
        if not board:
            classes = np.array([C.hand_class(*h) for h in holes])
            numeric[:, 26] = tables.preflop[classes, min(n_opp, 5) - 1]
            numeric[:, 27] = tables.preflop[classes, 0]
        else:
            boards = np.broadcast_to(np.array(board, dtype=np.int64), (n, len(board)))
            rng = self.policy.rng
            multi = F._group_equity(holes_arr, boards, n_opp, F.EQUITY_SAMPLES, rng)
            hu = multi if n_opp == 1 else F._group_equity(holes_arr, boards, 1, F.EQUITY_SAMPLES, rng)
            numeric[:, 26] = multi
            numeric[:, 27] = hu
            values = E.evaluate(np.concatenate([holes_arr, boards], axis=1))
            numeric[:, 28:37] = 0.0
            numeric[np.arange(n), 28 + (values >> 20)] = 1.0
            numeric[:, 40] = [F.flush_draw(h, board) for h in holes]
        actions = np.repeat(actions0[None], n, axis=0)
        valid = np.repeat(valid0[None], n, axis=0)
        logits, _ = self.policy.model.forward(cards, numeric, actions, valid)
        mask0 = apply_allin_rule(mask0, view, getattr(self.policy, "allin_rule", None), logits.shape[1])
        mask = np.repeat(mask0[None], n, axis=0)
        fold_bias, aggressive_bias = bias
        logits[:, FOLD] += fold_bias
        logits[:, aggressive(logits.shape[1])] += aggressive_bias
        return masked_softmax(logits, mask)


__all__ = ["RangeEstimator", "replay_views", "replay_hand", "tendency_bias", "observed_action",
           "CALL", "MEDIUM", "LARGE"]


class QueryRangeEstimator(RangeEstimator):
    """The same Bayes ranges, with action probabilities from the hand-query network.

    For each past decision the public state is encoded once and every candidate hand
    is scored in one batched pass (`query_model.QueryModel`), instead of one full
    forward pass per hand."""

    def __init__(self, policy, query_model):
        super().__init__(policy)
        self.query = query_model

    def _n_actions(self):
        return int(getattr(self.query, "n_actions", N_ACTIONS))
        self.chunk = C.N_COMBOS  # one batched pass covers every hand

    def _probs(self, view, holes, opponent, bias):
        from .query_features import all_hand_inputs, public_inputs
        board, pub, actions, valid, mask = public_inputs(view, opponent)
        hcards, hfeats = all_hand_inputs(view, np.asarray(holes, dtype=np.int64),
                                         self.policy.tables, self.policy.rng)
        mem, neg = self.query.encode(board[None], pub[None], actions[None], valid[None])
        logits, _ = self.query.decode(mem, neg, pub[None], hcards[None], hfeats[None])
        logits = logits[0]
        mask = apply_allin_rule(mask, view, getattr(self.policy, "allin_rule", None), logits.shape[1])
        fold_bias, aggressive_bias = bias
        logits[:, FOLD] += fold_bias
        logits[:, aggressive(logits.shape[1])] += aggressive_bias
        return masked_softmax(logits, np.broadcast_to(mask, logits.shape))
