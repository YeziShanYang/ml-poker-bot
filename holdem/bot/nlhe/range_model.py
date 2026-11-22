"""Range transformer: a distribution over the opponent's 1,326 possible hole-card combos.

Inputs are the policy's tokens for the current decision (state, card slots, this
hand's actions) plus up to `memory.MAX_MEMORY` match-memory tokens, one per earlier
hand of the opponent being predicted. Output is a logit per combo in the decision's
canonical suit labelling (`features.suit_map`); `predict` maps it back to real cards
and removes combos that use our hole cards or the board. The output is factored:
a combo's logit is the sum of a score for each of its two cards, a score for its
starting-hand class and a per-combo residual.

Trained by supervised learning on simulated hands, where the opponent's actual cards
are known (`holdem/training/train_range.py`); mirrored in PyTorch by
`training/model_torch.RangeTransformer`.
"""

import numpy as np

from . import cards as C
from .features import NO_CARD, TOKEN_KINDS, canonical, suit_map
from .memory import F_MEMORY, MAX_MEMORY
from .transformer import _gelu, _layer_norm, encoder

KIND_MEMORY = 6
_COMBO_A = C.COMBOS[:, 0].astype(np.int64)
_COMBO_B = C.COMBOS[:, 1].astype(np.int64)
_COMBO_CLASS = C.COMBO_CLASS.astype(np.int64) + 52


def canonical_combo_index(hole, board):
    """For each real combo, the index of its canonical counterpart (shape (1326,))."""
    mapping = suit_map(hole, board)
    canon = np.array([canonical(c, mapping) for c in range(52)], dtype=np.int64)
    return C.COMBO_INDEX[canon[C.COMBOS[:, 0]], canon[C.COMBOS[:, 1]]]


class RangeModel:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d = int(data["cfg_d"])
        self.heads = int(data["cfg_heads"])
        self.layers = int(data["cfg_layers"])

    def forward(self, cards, numeric, actions, action_valid, memory, memory_valid):
        """Batched logits (B, 1326) over canonical combos (blocked combos not masked)."""
        w = self.w
        B = cards.shape[0]
        numeric = numeric[:, :w["state_w"].shape[1]]  # trained on the first 52 state features
        used = int(action_valid.sum(axis=1).max()) if B else 0
        actions, action_valid = actions[:, :used], action_valid[:, :used]
        mem_used = int(memory_valid.sum(axis=1).max()) if B else 0
        memory, memory_valid = memory[:, :mem_used], memory_valid[:, :mem_used]
        head = np.concatenate([
            (numeric @ w["state_w"].T + w["state_b"])[:, None, :],
            w["card_emb"][cards],
            actions @ w["act_w"].T + w["act_b"],
        ], axis=1)
        T = head.shape[1]
        head = head + w["kind_emb"][TOKEN_KINDS[:T]][None] + w["pos_emb"][:T][None]
        mem = memory @ w["mem_w"].T + w["mem_b"] + w["kind_emb"][KIND_MEMORY] + w["mem_pos"][:mem_used][None]
        x = np.concatenate([head, mem], axis=1)
        valid = np.concatenate([np.ones((B, 1), dtype=bool), cards != NO_CARD, action_valid,
                                memory_valid], axis=1)
        x = encoder(w, x, valid, self.layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        z = _gelu(np.concatenate([s, numeric], axis=-1) @ w["head_w"].T + w["head_b"])
        out = z @ w["range_w"].T + w["range_b"]
        # Factored output: per-card scores, per-class scores and a per-combo residual.
        return (out[:, _COMBO_A] + out[:, _COMBO_B] + out[:, _COMBO_CLASS] + out[:, 52 + 169:])

    def predict(self, o, enc, memory, memory_valid):
        """Probabilities over the 1,326 real combos for one decision (blockers removed)."""
        cards, numeric, actions, action_valid, _ = enc
        logits = self.forward(cards[None], numeric[None], actions[None], action_valid[None],
                              memory[None], memory_valid[None])[0]
        real = logits[canonical_combo_index(o.hole, o.board)]
        blocked = C.blocked_mask(list(o.hole) + list(o.board))
        real = np.where(blocked, -np.inf, real)
        real = np.exp(real - real.max())
        return real / real.sum()


def empty_memory():
    return np.zeros((MAX_MEMORY, F_MEMORY), dtype=np.float32), np.zeros(MAX_MEMORY, dtype=bool)
