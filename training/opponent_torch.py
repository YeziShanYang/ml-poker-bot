# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""PyTorch twin of `nlhe.opponent_model.OpponentModel`, for training and export.

Two ways to turn an opponent's earlier hands into the state the range transformer reads
(`pool`):

- "mean": the mean of the per-hand vectors, every hand weighted equally, and log(1 + n).
  This is the form the NumPy model and `export_opponent_npz` support.
- "attn": attention over the per-hand vectors with a query from the current decision's
  public situation and target facts. Keys and values come from the hand vectors alone, with
  no position, order or recency, so every earlier hand is judged by the same rule. The
  state is the attended values, each head's evidence softplus(logsumexp of its scores)
  (zero with no hands, larger with more relevant hands, so one matching hand and fifty look
  different) and log(1 + n).

With `aux`, a small head predicts the opponent's own description from the state (training
only): a population bot's parameters and its fold rate to each of our bet sizes.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HOLDEM = Path(__file__).resolve().parents[1]
if str(HOLDEM / "bot") not in sys.path:
    sys.path.insert(0, str(HOLDEM / "bot"))

from nlhe.cards import COMBO_CLASS, COMBOS  # noqa: E402
from nlhe.features import ACTION_SLOT_START, F_CAND, MAX_ACTIONS, NO_CARD  # noqa: E402
from nlhe.opponent_model import (F_ACT, F_COMBO, F_HAND, F_STATE_IN, HAND_KINDS, N_ACTIONS,  # noqa: E402
                                 RANGE_KINDS, STATE_IDX)
from training.model_torch import Block  # noqa: E402


def _neg(valid):
    return torch.where(valid, 0.0, -1e9)[:, None, None, :]


class OpponentNet(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, hand_layers=1, ff=128, head=256, d_state=64, d_resp=64,
                 dropout=0.1, combo_dropout=0.1, pool="mean", aux=False, n_aux=24, attn_heads=4):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "layers": layers, "hand_layers": hand_layers, "ff": ff,
                    "head": head, "d_state": d_state, "d_resp": d_resp, "pool": pool, "aux": aux}
        self.d_state = d_state
        self.pool = pool
        state_dim = d_state + 1 if pool == "mean" else d_state + attn_heads + 1
        self.state_dim = state_dim
        if pool == "attn":
            self.attn_heads = attn_heads
            self.q_in = nn.Linear(F_STATE_IN, d_state)
            self.k_in = nn.Linear(d_state, d_state)
            self.v_in = nn.Linear(d_state, d_state)
        elif pool != "mean":
            raise ValueError(f"pool must be mean or attn, not {pool!r}")
        self.has_aux = bool(aux)
        if aux:
            self.aux1 = nn.Linear(state_dim, 64)
            self.aux2 = nn.Linear(64, n_aux)
        # per-hand encoder
        self.h_card = nn.Embedding(53, d)
        self.h_kind = nn.Embedding(4, d)
        self.h_pos = nn.Parameter(torch.zeros(1 + 7 + MAX_ACTIONS, d))
        self.h_hand = nn.Linear(F_HAND, d)
        self.h_act = nn.Linear(F_ACT, d)
        self.h_blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(hand_layers)])
        self.h_lnf = nn.LayerNorm(d)
        self.h_out = nn.Linear(d, d_state)
        # range transformer
        self.card = nn.Embedding(53, d)
        self.kind = nn.Embedding(7, d)
        self.pos = nn.Parameter(torch.zeros(2 + 7 + MAX_ACTIONS, d))
        self.state_in = nn.Linear(F_STATE_IN, d)
        self.opp_in = nn.Linear(state_dim, d)
        self.act_in = nn.Linear(F_ACT, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d + F_STATE_IN + state_dim, head)
        self.combo_drop = nn.Dropout(combo_dropout)
        # combo head: factored base plus a shared per-combo network
        self.base = nn.Linear(head, 52 + 169)
        nn.init.zeros_(self.base.bias)
        self.cz = nn.Linear(head, d_resp)
        self.c1 = nn.Linear(d_resp, d_resp)
        self.c2 = nn.Linear(d_resp, 1)
        # per-combo inputs shared by both heads
        self.rcard = nn.Embedding(52, d_resp)
        self.rf = nn.Linear(F_COMBO, d_resp)
        # response head
        self.rz = nn.Linear(head, d_resp)
        self.ra = nn.Linear(F_CAND + N_ACTIONS, d_resp)
        self.r1 = nn.Linear(d_resp, d_resp)
        self.r2 = nn.Linear(d_resp, N_ACTIONS)
        for p in (self.h_pos, self.pos):
            nn.init.normal_(p, std=0.02)
        self.register_buffer("hand_kinds", torch.as_tensor(HAND_KINDS), persistent=False)
        self.register_buffer("range_kinds", torch.as_tensor(RANGE_KINDS), persistent=False)
        self.register_buffer("state_idx", torch.as_tensor(STATE_IDX), persistent=False)
        self.register_buffer("combo_cards", torch.as_tensor(COMBOS.astype(np.int64)), persistent=False)
        self.register_buffer("combo_cls", torch.as_tensor(COMBO_CLASS.astype(np.int64) + 52), persistent=False)
        self.register_buffer("eye", torch.eye(N_ACTIONS), persistent=False)

    def encode_hands(self, cards, numeric, actions, valid):
        N = cards.shape[0]
        used = max(1, int(valid.sum(dim=1).max())) if N else 1
        x = torch.cat([self.h_hand(numeric)[:, None], self.h_card(cards), self.h_act(actions[:, :used])], dim=1)
        T = x.shape[1]
        x = x + self.h_kind(self.hand_kinds[:T])[None] + self.h_pos[None, :T]
        mask = torch.cat([torch.ones(N, 1, dtype=torch.bool, device=cards.device), cards != NO_CARD,
                          valid[:, :used]], dim=1)
        neg = _neg(mask)
        for b in self.h_blocks:
            x = b(x, neg)
        return self.h_out(self.h_lnf(x[:, 0]))

    def num_in(self, numeric, target):
        """The state token's inputs (public situation and target facts), also the attention query's."""
        return torch.cat([numeric[:, self.state_idx], target], dim=1)

    def kv(self, vec):
        """Keys and values of hand vectors (..., d_state), computed once per hand."""
        return self.k_in(vec), self.v_in(vec)

    def attend(self, num, vec, mask):
        """`pool="attn"` state: num (B, F_STATE_IN), vec (B, L, d_state) earlier hands' vectors,
        mask (B, L) which are present -> (B, state_dim)."""
        k, v = self.kv(vec)
        return self.attend_kv(num, k, v, mask)

    def attend_kv(self, num, k, v, mask):
        """`attend` with keys and values already computed: k, v (B, L, d_state)."""
        B, L, D = k.shape
        h = self.attn_heads
        dh = D // h
        q = self.q_in(num).view(B, h, dh)
        k = k.view(B, L, h, dh)
        v = v.view(B, L, h, dh)
        s = torch.einsum("bhd,blhd->bhl", q, k) / math.sqrt(dh)
        s = s.masked_fill(~mask[:, None, :], -1e9)
        lse = torch.logsumexp(s, dim=-1)
        w = torch.softmax(s, dim=-1) * mask[:, None, :]
        pooled = torch.einsum("bhl,blhd->bhd", w, v).reshape(B, D)
        n = mask.sum(1).float()
        return torch.cat([pooled, F.softplus(lse), (torch.log1p(n) / 5.0)[:, None]], dim=1)

    def aux(self, state):
        """Predicted opponent description in [0, 1]: (B, n_aux)."""
        return torch.sigmoid(self.aux2(F.gelu(self.aux1(state), approximate="tanh")))

    def forward(self, cards, numeric, actions, action_valid, target_flags, target, opp_state, combo_feats):
        B = cards.shape[0]
        num = torch.cat([numeric[:, self.state_idx], target], dim=1)
        used = max(1, int(action_valid.sum(dim=1).max())) if B else 1
        acts = torch.cat([actions[:, :used, :ACTION_SLOT_START], target_flags[:, :used, None].float()], dim=2)
        x = torch.cat([self.state_in(num)[:, None], self.opp_in(opp_state)[:, None], self.card(cards),
                       self.act_in(acts)], dim=1)
        T = x.shape[1]
        x = x + self.kind(self.range_kinds[:T])[None] + self.pos[None, :T]
        mask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=cards.device), cards != NO_CARD,
                          action_valid[:, :used]], dim=1)
        neg = _neg(mask)
        for b in self.blocks:
            x = b(x, neg)
        s = self.lnf(x[:, 0])
        z = F.gelu(self.head(torch.cat([s, num, opp_state], dim=-1)), approximate="tanh")
        zd = self.combo_drop(z)
        base = self.base(zd)
        cc = self.combo_cards
        logits = base[:, cc[:, 0]] + base[:, cc[:, 1]] + base[:, self.combo_cls]
        ec = self.rcard(cc[:, 0]) + self.rcard(cc[:, 1])
        h = F.gelu(self.cz(zd)[:, None] + ec[None] + self.rf(combo_feats), approximate="tanh")
        h = F.gelu(self.c1(h), approximate="tanh")
        return logits + self.c2(h)[..., 0], z

    def response(self, z, cand, combo_feats, combos, actions):
        """Logits over the target's reply for combo `combos[b, k]` and our action
        `actions[b, k]`: z (B, head), cand (B, N_ACTIONS, F_CAND), combo_feats (B, K, F_COMBO)
        for those combos, combos and actions (B, K) -> (B, K, N_ACTIONS)."""
        cc = self.combo_cards[combos]
        zr = self.rz(z)[:, None]
        ec = self.rcard(cc[..., 0]) + self.rcard(cc[..., 1])
        fc = self.rf(combo_feats)
        rows = torch.gather(cand, 1, actions[..., None].expand(-1, -1, cand.shape[-1]))
        fa = self.ra(torch.cat([rows, self.eye[actions]], dim=-1))
        h = F.gelu(zr + ec + fc + fa, approximate="tanh")
        h = F.gelu(self.r1(h), approximate="tanh")
        return self.r2(h)


def _block_weights(prefix, blocks):
    w = {}
    for i, b in enumerate(blocks):
        p = f"{prefix}l{i}_"
        w.update({p + "ln1_w": b.ln1.weight, p + "ln1_b": b.ln1.bias, p + "qkv_w": b.qkv.weight,
                  p + "qkv_b": b.qkv.bias, p + "out_w": b.out.weight, p + "out_b": b.out.bias,
                  p + "ln2_w": b.ln2.weight, p + "ln2_b": b.ln2.bias, p + "ff1_w": b.ff1.weight,
                  p + "ff1_b": b.ff1.bias, p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias})
    return w


def export_opponent_npz(m, path):
    if m.pool != "mean":
        raise ValueError("the NumPy opponent model supports mean pooling only; keep the torch state dict")
    w = {"h_card_emb": m.h_card.weight, "h_kind_emb": m.h_kind.weight, "h_pos_emb": m.h_pos,
         "h_hand_w": m.h_hand.weight, "h_hand_b": m.h_hand.bias, "h_act_w": m.h_act.weight,
         "h_act_b": m.h_act.bias, "h_lnf_w": m.h_lnf.weight, "h_lnf_b": m.h_lnf.bias,
         "h_out_w": m.h_out.weight, "h_out_b": m.h_out.bias,
         "r_card_emb": m.card.weight, "r_kind_emb": m.kind.weight, "r_pos_emb": m.pos,
         "r_state_w": m.state_in.weight, "r_state_b": m.state_in.bias, "r_opp_w": m.opp_in.weight,
         "r_opp_b": m.opp_in.bias, "r_act_w": m.act_in.weight, "r_act_b": m.act_in.bias,
         "r_lnf_w": m.lnf.weight, "r_lnf_b": m.lnf.bias, "r_head_w": m.head.weight, "r_head_b": m.head.bias,
         "r_base_w": m.base.weight, "r_base_b": m.base.bias, "r_cz_w": m.cz.weight, "r_cz_b": m.cz.bias,
         "r_c1_w": m.c1.weight, "r_c1_b": m.c1.bias, "r_c2_w": m.c2.weight, "r_c2_b": m.c2.bias,
         "r_rz_w": m.rz.weight, "r_rz_b": m.rz.bias, "r_rcard_emb": m.rcard.weight,
         "r_rf_w": m.rf.weight, "r_rf_b": m.rf.bias, "r_ra_w": m.ra.weight, "r_ra_b": m.ra.bias,
         "r_r1_w": m.r1.weight, "r_r1_b": m.r1.bias, "r_r2_w": m.r2.weight, "r_r2_b": m.r2.bias}
    w.update(_block_weights("h_", m.h_blocks))
    w.update(_block_weights("r_", m.blocks))
    arrays = {k: v.detach().cpu().float().numpy() for k, v in w.items()}
    c = m.cfg
    arrays.update(cfg_d=np.int64(c["d"]), cfg_heads=np.int64(c["heads"]), cfg_layers=np.int64(c["layers"]),
                  cfg_hand_layers=np.int64(c["hand_layers"]), cfg_d_state=np.int64(c["d_state"]))
    np.savez(path, **arrays)
