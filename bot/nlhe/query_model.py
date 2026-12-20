# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""NumPy forward pass of the hand-query policy (`training/model_torch.HandQueryPolicy`).

`encode` runs the public tokens once; `decode` scores any number of hands against that
encoding. `forward` is the batched one-hand-per-decision form used in training rollouts.
"""

import numpy as np

from .actions import allin_rule_from_npz
from .transformer import _gelu, _layer_norm, encoder_full

NO_CARD = 52


class QueryModel:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d = int(data["cfg_d"])
        self.heads = int(data["cfg_heads"])
        self.pub_layers = int(data["cfg_pub_layers"])
        self.hand_layers = int(data["cfg_hand_layers"])
        self.n_hand = self.w["hand_w"].shape[1]  # older models read fewer hand features
        self.allin_rule = allin_rule_from_npz(data)  # (K, B) if trained with the all-in rule (nlhe.actions)

    @property
    def n_actions(self):
        return int(self.w["pol_w"].shape[0])

    def encode(self, board, pub, actions, action_valid):
        """Public memory (B, T, d) and its attention offsets (B, 1, 1, T)."""
        w = self.w
        B = board.shape[0]
        used = int(action_valid.sum(axis=1).max()) if B else 0
        x = np.concatenate([(pub @ w["pub_w"].T + w["pub_b"])[:, None], w["card_emb"][board],
                            actions[:, :used, :w["act_w"].shape[1]] @ w["act_w"].T + w["act_b"]], axis=1)
        T = x.shape[1]
        kinds = np.array([0] + [1] * 5 + [2] * 32)[:T]
        x = x + w["kind_emb"][kinds][None] + w["pos_emb"][:T][None]
        valid = np.concatenate([np.ones((B, 1), dtype=bool), board != NO_CARD,
                                action_valid[:, :used]], axis=1)
        neg = np.where(valid, 0.0, -1e9).astype(np.float32)[:, None, None, :]
        x = encoder_full(w, x, neg, self.pub_layers, self.heads, self.d)
        return _layer_norm(x, w["lnm_w"], w["lnm_b"]), neg

    def decode(self, mem, neg, pub, hand_cards, hand_feats):
        """mem (B,T,d); hand_cards (B,N,2); hand_feats (B,N,F) -> logits (B,N,A), value (B,N)."""
        w = self.w
        hand_feats = hand_feats[..., :self.n_hand]
        B, N = hand_cards.shape[:2]
        d, H = self.d, self.heads
        dh = d // H
        emb = w["card_emb"][hand_cards].reshape(B, N, 2 * d)
        q = emb @ w["hcard_w"].T + w["hcard_b"] + hand_feats @ w["hand_w"].T + w["hand_b"]
        T = mem.shape[1]
        for i in range(self.hand_layers):
            p = f"x{i}_"
            qq = (_layer_norm(q, w[p + "lnq_w"], w[p + "lnq_b"]) @ w[p + "q_w"].T + w[p + "q_b"])
            kv = mem @ w[p + "kv_w"].T + w[p + "kv_b"]
            k, v = np.split(kv, 2, axis=-1)
            qq = qq.reshape(B, N, H, dh).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, H, dh).transpose(0, 2, 3, 1)
            v = v.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            s = (qq @ k) * np.float32(1.0 / np.sqrt(dh)) + neg
            s -= s.max(-1, keepdims=True)
            a = np.exp(s)
            a /= a.sum(-1, keepdims=True)
            q = q + (a @ v).transpose(0, 2, 1, 3).reshape(B, N, d) @ w[p + "out_w"].T + w[p + "out_b"]
            h = _gelu(_layer_norm(q, w[p + "ln2_w"], w[p + "ln2_b"]) @ w[p + "ff1_w"].T + w[p + "ff1_b"])
            q = q + h @ w[p + "ff2_w"].T + w[p + "ff2_b"]
        pooled = np.broadcast_to(mem[:, :1], (B, N, d))
        z = np.concatenate([_layer_norm(q, w["lnf_w"], w["lnf_b"]), pooled,
                            np.broadcast_to(pub[:, None], (B, N, pub.shape[-1])), hand_feats], -1)
        z = _gelu(z @ w["head_w"].T + w["head_b"])
        return z @ w["pol_w"].T + w["pol_b"], (z @ w["val_w"].T + w["val_b"])[..., 0]

    def forward(self, board, pub, actions, action_valid, hand_cards, hand_feats):
        mem, neg = self.encode(board, pub, actions, action_valid)
        logits, value = self.decode(mem, neg, pub, hand_cards[:, None], hand_feats[:, None])
        return logits[:, 0], value[:, 0]
