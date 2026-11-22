"""The transformer policy at decision time: encode, run, and sample an action."""

import numpy as np

from . import features as F
from .actions import N_ACTIONS
from .transformer import Transformer, masked_softmax

PRUNE = 0.03  # drop actions below this probability before sampling, then renormalize


class Policy:
    def __init__(self, model_path, tables_path, seed=None):
        self.model = Transformer(model_path)
        self.tables = F.Tables(tables_path)
        self.rng = np.random.default_rng(seed)

    def evaluate(self, o, opponent=None, reader=None):
        """(action probabilities, value in big blinds, model inputs, predicted range).

        `reader(o, enc)` may return (range probabilities, (equity vs range,
        concentration)) to fill the range-read features; the range is passed back."""
        eq_multi, eq_hu = F.equity_pair(o, self.tables, self.rng)
        enc = F.encode(o, eq_multi, eq_hu, opponent)
        predicted = None
        if reader is not None:
            result = reader(o, enc)
            if result is not None:
                predicted, read = result
                F.set_read(enc[1], eq_hu, read)
        cards, numeric, actions, action_valid, mask = enc
        logits, value = self.model.forward(cards[None], numeric[None], actions[None],
                                           action_valid[None])
        probs = masked_softmax(logits, mask[None])[0]
        return probs, float(value[0]) * VALUE_SCALE, enc, predicted

    def choose(self, probs, prune=PRUNE):
        p = np.where(probs >= prune, probs, 0.0)
        if p.sum() <= 0:
            p = probs
        p = p / p.sum()
        return int(self.rng.choice(N_ACTIONS, p=p))


VALUE_SCALE = 20.0  # the value head predicts big blinds / 20 (training REWARD_SCALE)
