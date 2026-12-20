# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The transformer policy at decision time: encode, run, and sample an action."""

import hashlib

import numpy as np

from . import actions as A
from . import features as F
from .transformer import Transformer, masked_softmax

PRUNE = 0.03  # drop actions below this probability before sampling, then renormalize


def state_rng(o, salt=0):
    """A generator seeded from the decision state (seat, cards, board, betting), so repeated calls on
    one state draw the same Monte Carlo deals."""
    key = repr((salt, o.seat, tuple(o.hole), tuple(o.board), tuple(p[:4] for p in o.history))).encode()
    return np.random.default_rng(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))


class Policy:
    # Monte Carlo deals behind the postflop equity features. Training uses the default and draws
    # them from `rng`; the live bot uses more deals, seeded from the state (`state_seeded`), so the
    # same state gives the same mix (nlhe.features).
    equity_samples = F.EQUITY_SAMPLES
    state_seeded = False

    def __init__(self, model_path, tables_path, seed=None):
        self.model = Transformer(model_path)
        self.tables = F.Tables(tables_path)
        self.rng = np.random.default_rng(seed)
        # The all-in rule (nlhe.actions.allin_allowed) the weights were trained with, or None.
        # TransformerBot.set_allin_rule can override it.
        self.allin_rule = self.model.allin_rule

    def action_mask(self, o, mask, n_actions):
        """The legal mask the policy samples from: `mask` with its all-in rule applied."""
        return A.apply_allin_rule(mask, o, self.allin_rule, n_actions)

    def evaluate(self, o, opponent=None, reader=None, seats=None):
        """(action probabilities, value in big blinds, model inputs, predicted range).

        `reader(o, enc)` may return (ranges, (pot share vs those ranges, concentration))
        to fill the range-read features and the per-seat range summaries; the ranges are
        passed back. `seats` holds each opponent's own tendency row
        (`features.seat_features`)."""
        eq_multi, eq_hu = F.equity_pair(o, self.tables, self.feature_rng(o), self.equity_samples)
        enc = F.encode(o, eq_multi, eq_hu, opponent, seats=seats)
        predicted = None
        if reader is not None:
            result = reader(o, enc)
            if result is not None:
                predicted, read = result
                F.set_read(enc[1], eq_hu, read)
                F.set_seat_ranges(enc[1], o, predicted, self.tables.preflop[:, 0])
        cards, numeric, actions, action_valid, mask = enc
        logits, value = self.model.forward(cards[None], numeric[None], actions[None],
                                           action_valid[None])
        mask = self.action_mask(o, mask, logits.shape[1])
        enc = (cards, numeric, actions, action_valid, mask)
        probs = masked_softmax(logits, mask[None])[0]
        return probs, float(value[0]) * VALUE_SCALE, enc, predicted

    def feature_rng(self, o, salt=0):
        return state_rng(o, salt) if self.state_seeded else self.rng

    def choose(self, probs, prune=PRUNE):
        p = np.where(probs >= prune, probs, 0.0)
        if p.sum() <= 0:
            p = probs
        p = p / p.sum()
        return int(self.rng.choice(len(p), p=p))


VALUE_SCALE = 20.0  # the value head predicts big blinds / 20 (training REWARD_SCALE)


class QueryPolicy(Policy):
    """The hand-query network as the deciding policy (same interface as `Policy`).

    The `reader`'s read (pot share against the opponent's predicted range and its
    concentration) is a per-hand input; its ranges are passed back for the solver."""

    def __init__(self, model_path, tables_path, seed=None):
        from .query_model import QueryModel
        self.model = QueryModel(model_path)
        self.tables = F.Tables(tables_path)
        self.rng = np.random.default_rng(seed)
        self.allin_rule = self.model.allin_rule

    def evaluate(self, o, opponent=None, reader=None, seats=None):
        from .query_features import canonical_hands, hand_features, public_inputs
        eq_multi, eq_hu = F.equity_pair(o, self.tables, self.feature_rng(o), self.equity_samples)
        board, pub, actions, valid, mask = public_inputs(o, opponent)
        predicted, read = None, None
        if reader is not None:
            result = reader(o, F.encode(o, eq_multi, eq_hu, opponent))
            if result is not None:
                predicted, read = result
        cards = canonical_hands([o.hole], o.board)
        feats = hand_features([o.hole], o.board, eq_multi, eq_hu, read)
        logits, value = self.model.forward(board[None], pub[None], actions[None], valid[None],
                                           cards, feats)
        mask = self.action_mask(o, mask, logits.shape[1])
        probs = masked_softmax(logits, mask[None])[0]
        return probs, float(value[0]) * VALUE_SCALE, (board, pub, actions, valid, mask), predicted
