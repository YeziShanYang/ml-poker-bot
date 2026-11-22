"""PyTorch twin of `nlhe.transformer.Transformer`, used for training and export."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HOLDEM = Path(__file__).resolve().parents[1]
if str(HOLDEM / "bot") not in sys.path:
    sys.path.insert(0, str(HOLDEM / "bot"))

from nlhe.actions import N_ACTIONS  # noqa: E402
from nlhe.features import F_ACTION, F_STATE, MAX_TOKENS, N_KINDS, NO_CARD, TOKEN_KINDS  # noqa: E402


class Block(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x, neg):
        B, T, D = x.shape
        H = self.heads
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, H, D // H).transpose(1, 2)
        k = k.view(B, T, H, D // H).transpose(1, 2)
        v = v.view(B, T, H, D // H).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / (D // H) ** 0.5 + neg
        att = scores.softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, T, D))
        x = x + self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh"))
        return x


class PolicyTransformer(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, ff=128, head=128):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "layers": layers, "ff": ff, "head": head}
        self.card_emb = nn.Embedding(53, d)
        self.kind_emb = nn.Embedding(N_KINDS, d)
        self.pos_emb = nn.Parameter(torch.zeros(MAX_TOKENS, d))
        self.state_in = nn.Linear(F_STATE, d)
        self.act_in = nn.Linear(F_ACTION, d)
        self.register_buffer("token_kinds", torch.as_tensor(TOKEN_KINDS), persistent=False)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d + F_STATE, head)
        self.pol = nn.Linear(head, N_ACTIONS)
        self.val = nn.Linear(head, 1)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.card_emb.weight, std=0.1)
        nn.init.normal_(self.kind_emb.weight, std=0.1)
        nn.init.zeros_(self.pol.bias)
        self.pol.weight.data.mul_(0.01)

    def forward(self, cards, numeric, actions, action_valid):
        B = cards.shape[0]
        used = int(action_valid.sum(dim=1).max()) if B else 0
        actions = actions[:, :used]
        action_valid = action_valid[:, :used]
        x = torch.cat([self.state_in(numeric)[:, None], self.card_emb(cards),
                       self.act_in(actions)], dim=1)
        T = x.shape[1]
        x = x + self.kind_emb(self.token_kinds[:T])[None] + self.pos_emb[None, :T]
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cards.device),
                           cards != NO_CARD, action_valid], dim=1)
        neg = torch.where(valid, 0.0, -1e9)[:, None, None, :]
        for block in self.blocks:
            x = block(x, neg)
        s = self.lnf(x[:, 0])
        z = F.gelu(self.head(torch.cat([s, numeric], dim=-1)), approximate="tanh")
        return self.pol(z), self.val(z)[:, 0]


def export_npz(model, path):
    """Write weights under the names `nlhe.transformer.Transformer` reads."""
    m = model
    w = {
        "card_emb": m.card_emb.weight, "kind_emb": m.kind_emb.weight, "pos_emb": m.pos_emb,
        "state_w": m.state_in.weight, "state_b": m.state_in.bias,
        "act_w": m.act_in.weight, "act_b": m.act_in.bias,
        "lnf_w": m.lnf.weight, "lnf_b": m.lnf.bias,
        "head_w": m.head.weight, "head_b": m.head.bias,
        "pol_w": m.pol.weight, "pol_b": m.pol.bias,
        "val_w": m.val.weight, "val_b": m.val.bias,
    }
    for i, b in enumerate(m.blocks):
        p = f"l{i}_"
        w.update({
            p + "ln1_w": b.ln1.weight, p + "ln1_b": b.ln1.bias,
            p + "qkv_w": b.qkv.weight, p + "qkv_b": b.qkv.bias,
            p + "out_w": b.out.weight, p + "out_b": b.out.bias,
            p + "ln2_w": b.ln2.weight, p + "ln2_b": b.ln2.bias,
            p + "ff1_w": b.ff1.weight, p + "ff1_b": b.ff1.bias,
            p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias,
        })
    arrays = {k: v.detach().cpu().float().numpy() for k, v in w.items()}
    arrays["cfg_d"] = np.int64(m.cfg["d"])
    arrays["cfg_heads"] = np.int64(m.cfg["heads"])
    arrays["cfg_layers"] = np.int64(m.cfg["layers"])
    np.savez(path, **arrays)


def numpy_weights(model):
    """The same arrays as `export_npz`, in memory (for rollout workers)."""
    import io
    buf = io.BytesIO()
    export_npz(model, buf)
    return buf.getvalue()
