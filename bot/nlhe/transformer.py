# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""NumPy forward pass of the policy/value transformer (weights from an .npz file).

Architecture (mirrored exactly by `training/model_torch.py`):

    tokens: [STATE] + 7 card slots + 32 action slots, each embedded as
        state:  W_s @ numeric + b_s
        card:   card_emb[card id]           (undealt slots are padding)
        action: W_a @ action_feats + b_a     (unused slots are padding)
      plus kind_emb[kind] + pos_emb[position]
    L pre-LayerNorm encoder blocks: x += MHA(LN(x)) with padding masked; x += FFN(LN(x))
    h = LN_f(x)[STATE token]
    z = GELU(W_h [h ; numeric] + b_h)
    policy logits = W_p z + b_p (illegal actions masked to -inf), value = W_v z + b_v

Optional parts, present when the weights hold them (see `PolicyTransformer`):
    seat tokens (`seat_w`): [STATE] + 7 card slots + 5 seat slots + 32 action slots;
        seat:   W_seat @ (seat block ; seat range summary) + slot_emb[slot]
        action tokens also get slot_emb by actor (one-hot columns in the action row)
    candidate head (`cand_in_w`): logit_a += w_o @ GELU(W_c [z ; candidate row a] + b_c) + b_o

Weights trained with a privileged critic also hold a training-only value head that
reads z and hidden information `priv`; `forward(..., priv=...)` returns its output as
well. The bot never passes `priv`.

GELU is the tanh approximation, in both implementations, so the exported weights
reproduce the PyTorch outputs to float32 rounding.
"""

import numpy as np

from .actions import allin_rule_from_npz
from .features import (ACTION_SLOT_START, CAND_START, F_CAND, F_SEAT, F_SEAT_RANGE, N_SEAT_IDS, NO_CARD,
                       SEAT_RANGE_START, SEAT_SLOTS, SEATS_START, TOKEN_KINDS, TOKEN_KINDS_SEATS)


def _layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _gelu(x):
    inner = x * (0.7978845608028654 + 0.0356774081363001 * (x * x))  # sqrt(2/pi)*(x+0.044715x^3)
    return 0.5 * x * (1.0 + np.tanh(inner))


def encoder(w, x, valid, layers, heads, d):
    """Pre-LayerNorm blocks over tokens `x` (B,T,d) with padding mask `valid` (B,T).

    Returns the STATE token's output (B,1,d): only that token reaches the heads, so
    the last block computes its output for that token alone (keys and values still
    span every token)."""
    B, T, _ = x.shape
    H = heads
    dh = d // H
    neg = np.where(valid, 0.0, -1e9).astype(np.float32)[:, None, None, :]
    for i in range(layers):
        p = f"l{i}_"
        last = i == layers - 1
        h = _layer_norm(x, w[p + "ln1_w"], w[p + "ln1_b"])
        qkv = h @ w[p + "qkv_w"].T + w[p + "qkv_b"]
        q, k, v = np.split(qkv, 3, axis=-1)
        if last:
            q = q[:, :1]
            x = x[:, :1]
        Tq = q.shape[1]
        q = q.reshape(B, Tq, H, dh).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, dh).transpose(0, 2, 3, 1)
        v = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        scores = (q @ k) * np.float32(1.0 / np.sqrt(dh)) + neg
        scores -= scores.max(-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(-1, keepdims=True)
        out = (att @ v).transpose(0, 2, 1, 3).reshape(B, Tq, d)
        x = x + out @ w[p + "out_w"].T + w[p + "out_b"]
        h = _layer_norm(x, w[p + "ln2_w"], w[p + "ln2_b"])
        h = _gelu(h @ w[p + "ff1_w"].T + w[p + "ff1_b"])
        x = x + h @ w[p + "ff2_w"].T + w[p + "ff2_b"]
    return x


def encoder_full(w, x, neg, layers, heads, d):
    """Pre-LayerNorm self-attention blocks returning every token's output (B, T, d)."""
    B, T, _ = x.shape
    dh = d // heads
    for i in range(layers):
        p = f"l{i}_"
        h = _layer_norm(x, w[p + "ln1_w"], w[p + "ln1_b"])
        q, k, v = np.split(h @ w[p + "qkv_w"].T + w[p + "qkv_b"], 3, axis=-1)
        q = q.reshape(B, T, heads, dh).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, heads, dh).transpose(0, 2, 3, 1)
        v = v.reshape(B, T, heads, dh).transpose(0, 2, 1, 3)
        s = (q @ k) * np.float32(1.0 / np.sqrt(dh)) + neg
        s -= s.max(-1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d) @ w[p + "out_w"].T + w[p + "out_b"]
        h = _gelu(_layer_norm(x, w[p + "ln2_w"], w[p + "ln2_b"]) @ w[p + "ff1_w"].T + w[p + "ff1_b"])
        x = x + h @ w[p + "ff2_w"].T + w[p + "ff2_b"]
    return x


class Transformer:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d = int(data["cfg_d"])
        self.heads = int(data["cfg_heads"])
        self.layers = int(data["cfg_layers"])
        self.allin_rule = allin_rule_from_npz(data)  # (K, B) if trained with the all-in rule (nlhe.actions)

    def forward(self, cards, numeric, actions, action_valid, priv=None):
        """Batched inputs from `features.encode`: (B,7) ints, (B,F_STATE), (B,32,F_ACTION),
        (B,32) bool. Returns (logits (B, n_actions), value (B,)), and the privileged value
        (B,) as a third output when `priv` (B, priv_dim) is given.
        """
        w = self.w
        B = cards.shape[0]
        # A model trained before later state features were added reads only the first
        # features it knows, so older weight files keep working.
        numeric = numeric[:, :w["state_w"].shape[1]]
        # Action slots are left-aligned, so slots past the longest history are padding
        # in every row; dropping them leaves the outputs unchanged.
        used = int(action_valid.sum(axis=1).max()) if B else 0
        actions = actions[:, :used, :w["act_w"].shape[1]]
        action_valid = action_valid[:, :used]
        state = (numeric @ w["state_w"].T + w["state_b"])[:, None, :]
        card = w["card_emb"][cards]
        act = actions @ w["act_w"].T + w["act_b"]
        parts = [state, card]
        valid = [np.ones((B, 1), dtype=bool), cards != NO_CARD]
        kinds = TOKEN_KINDS
        if "seat_w" in w:
            seats = np.concatenate([
                numeric[:, SEATS_START:SEAT_RANGE_START].reshape(B, SEAT_SLOTS, F_SEAT),
                numeric[:, SEAT_RANGE_START:CAND_START].reshape(B, SEAT_SLOTS, F_SEAT_RANGE)], axis=-1)
            parts.append(seats @ w["seat_w"].T + w["seat_b"] + w["slot_emb"][1:][None])
            valid.append(seats[..., 0] > 0.5)
            act = act + actions[..., ACTION_SLOT_START:ACTION_SLOT_START + N_SEAT_IDS] @ w["slot_emb"]
            kinds = TOKEN_KINDS_SEATS
        parts.append(act)
        valid.append(action_valid)
        x = np.concatenate(parts, axis=1)
        T = x.shape[1]
        x = x + w["kind_emb"][kinds[:T]][None]
        x = x + w["pos_emb"][:T][None]
        x = encoder(w, x, np.concatenate(valid, axis=1), self.layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        z = _gelu(np.concatenate([s, numeric], axis=-1) @ w["head_w"].T + w["head_b"])
        logits = z @ w["pol_w"].T + w["pol_b"]
        if "cand_in_w" in w:
            n = logits.shape[1]
            cand = numeric[:, CAND_START:CAND_START + n * F_CAND].reshape(B, n, F_CAND)
            zc = np.concatenate([np.broadcast_to(z[:, None], (B, n, z.shape[1])), cand], axis=-1)
            hidden = _gelu(zc @ w["cand_in_w"].T + w["cand_in_b"])
            logits = logits + (hidden @ w["cand_out_w"].T + w["cand_out_b"])[..., 0]
        value = (z @ w["val_w"].T + w["val_b"])[:, 0]
        if priv is None:
            return logits, value
        hidden = _gelu(np.concatenate([z, priv.astype(np.float32)], axis=-1) @ w["pval_in_w"].T + w["pval_in_b"])
        pvalue = (z @ w["pval_base_w"].T + w["pval_base_b"] + hidden @ w["pval_out_w"].T + w["pval_out_b"])[:, 0]
        return logits, value, pvalue

    @property
    def n_actions(self):
        return int(self.w["pol_w"].shape[0])

    @property
    def privileged(self):
        return "pval_in_w" in self.w


def masked_softmax(logits, mask):
    """Softmax over legal actions. The mask is cut to the logits' width, so a model with
    fewer outputs (six-action weights) pairs with the seven-action legal mask."""
    mask = mask[..., :logits.shape[-1]]
    z = np.where(mask, logits, -np.inf)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)
