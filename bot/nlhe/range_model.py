# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Range transformer: a distribution over one opponent's 1,326 possible hole-card combos.

Inputs are the policy's tokens for the current decision (state, card slots, this hand's
actions), a flag on each action taken by the opponent being predicted (the target),
a few facts about the target now (position, stack, bet this street, share of the pot,
whether they hold the betting lead), and up to `memory.MAX_MEMORY` match-memory
tokens, one per earlier hand of that opponent. In a multiway pot the model runs once
per opponent.

The output is coarse on purpose. A combo's logit is the sum of a score for each of its
two cards and a score for its starting-hand class (in the decision's canonical suit
labelling), so the model describes a range (which ranks and suits, which pairs,
suited or offsuit hands) rather than memorizing individual combos. `reads.py` maps it
to real cards and removes combos that use our hole cards or the board.

Trained by supervised learning on simulated hands with known cards
(`training/train_range.py`); mirrored in PyTorch by
`training/model_torch.RangeTransformer`.
"""

import numpy as np

from . import cards as C
from .features import MAX_ACTIONS, NO_CARD, TOKEN_KINDS, canonical, suit_map
from .memory import F_MEMORY, MAX_MEMORY
from .obs import position_kind
from .transformer import _gelu, _layer_norm, encoder

KIND_MEMORY = 6
F_TARGET = 8
N_RANGE_OUT = 52 + 169
_COMBO_A = C.COMBOS[:, 0].astype(np.int64)
_COMBO_B = C.COMBOS[:, 1].astype(np.int64)
_COMBO_CLASS = C.COMBO_CLASS.astype(np.int64) + 52


def canonical_combo_index(hole, board):
    """For each real combo, the index of its canonical counterpart (shape (1326,))."""
    mapping = suit_map(hole, board)
    canon = np.array([canonical(c, mapping) for c in range(52)], dtype=np.int64)
    return C.COMBO_INDEX[canon[C.COMBOS[:, 0]], canon[C.COMBOS[:, 1]]]


def target_inputs(o, target):
    """(flags on the target's actions, aligned with the action tokens; target facts)."""
    flags = np.zeros(MAX_ACTIONS, dtype=bool)
    seats = [h[0] for h in o.history][-MAX_ACTIONS:]
    if seats:
        flags[:len(seats)] = np.array(seats) == target
    f = np.zeros(F_TARGET, dtype=np.float32)
    f[position_kind(o, target)] = 1.0
    pot = max(1, o.pot)
    f[4] = np.log1p(max(0, o.stacks[target]) / o.bb) / 5.0
    f[5] = min(3.0, o.bets[target] / pot)
    f[6] = min(1.0, o.contrib[target] / pot)
    f[7] = float(o.street_aggressor == target or (o.street_aggressor < 0 and o.aggressor == target))
    return flags, f


def factored_logits(out):
    """(B, 221) card and class scores -> (B, 1326) combo logits."""
    return out[:, _COMBO_A] + out[:, _COMBO_B] + out[:, _COMBO_CLASS]


class RangeModel:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d = int(data["cfg_d"])
        self.heads = int(data["cfg_heads"])
        self.layers = int(data["cfg_layers"])
        self.n_numeric = int(data["cfg_numeric"])

    def forward(self, cards, numeric, actions, action_valid, target_flags, target, memory,
                memory_valid):
        """Batched canonical combo logits (B, 1326); blocked combos are not masked."""
        w = self.w
        B = cards.shape[0]
        numeric = np.concatenate([numeric[:, :self.n_numeric], target], axis=1)
        used = int(action_valid.sum(axis=1).max()) if B else 0
        # the action columns it was trained on (the seat-slot columns came later), plus the target flag
        actions = np.concatenate([actions[:, :used, :w["act_w"].shape[1] - 1], target_flags[:, :used, None]],
                                 axis=2)
        action_valid = action_valid[:, :used]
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
        return factored_logits(z @ w["range_w"].T + w["range_b"])


def empty_memory():
    return np.zeros((MAX_MEMORY, F_MEMORY), dtype=np.float32), np.zeros(MAX_MEMORY, dtype=bool)
