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
    def __init__(self, d, heads, ff, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.drop = nn.Dropout(dropout)  # training only; NumPy inference has no dropout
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
        x = x + self.drop(self.out((att @ v).transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh")))
        return x


class PolicyTransformer(nn.Module):
    def __init__(self, d=64, heads=4, layers=2, ff=128, head=128):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "layers": layers, "ff": ff, "head": head}
        self.n_numeric = F_STATE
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
        numeric = numeric[:, :self.n_numeric]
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


RANGE_STATE_FEATURES = 52  # the range model reads the state features that predate it


class RangeTransformer(nn.Module):
    """PyTorch twin of `nlhe.range_model.RangeModel`: policy tokens, a target-seat flag on
    each action, target facts and match memory; factored card + class output."""

    def __init__(self, d=64, heads=4, layers=2, ff=128, head=256, dropout=0.1,
                 n_numeric=RANGE_STATE_FEATURES):
        super().__init__()
        from nlhe.cards import COMBO_CLASS, COMBOS
        from nlhe.memory import F_MEMORY, MAX_MEMORY
        from nlhe.range_model import F_TARGET, N_RANGE_OUT
        self.cfg = {"d": d, "heads": heads, "layers": layers, "ff": ff, "head": head}
        self.n_numeric = n_numeric
        self.card_emb = nn.Embedding(53, d)
        self.kind_emb = nn.Embedding(N_KINDS + 1, d)
        self.pos_emb = nn.Parameter(torch.zeros(MAX_TOKENS, d))
        self.mem_pos = nn.Parameter(torch.zeros(MAX_MEMORY, d))
        self.state_in = nn.Linear(n_numeric + F_TARGET, d)
        self.act_in = nn.Linear(F_ACTION + 1, d)
        self.mem_in = nn.Linear(F_MEMORY, d)
        self.register_buffer("token_kinds", torch.as_tensor(TOKEN_KINDS), persistent=False)
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d + n_numeric + F_TARGET, head)
        self.range = nn.Linear(head, N_RANGE_OUT)
        nn.init.zeros_(self.range.bias)
        self.register_buffer("combo_a", torch.as_tensor(COMBOS[:, 0].astype(np.int64)), persistent=False)
        self.register_buffer("combo_b", torch.as_tensor(COMBOS[:, 1].astype(np.int64)), persistent=False)
        self.register_buffer("combo_cls", torch.as_tensor(COMBO_CLASS.astype(np.int64) + 52), persistent=False)
        for p in (self.pos_emb, self.mem_pos):
            nn.init.normal_(p, std=0.02)

    def forward(self, cards, numeric, actions, action_valid, target_flags, target, memory,
                memory_valid):
        B = cards.shape[0]
        numeric = torch.cat([numeric[:, :self.n_numeric], target], dim=1)
        used = int(action_valid.sum(dim=1).max()) if B else 0
        actions = torch.cat([actions[:, :used], target_flags[:, :used, None].float()], dim=2)
        action_valid = action_valid[:, :used]
        mem_used = int(memory_valid.sum(dim=1).max()) if B else 0
        memory, memory_valid = memory[:, :mem_used], memory_valid[:, :mem_used]
        x = torch.cat([self.state_in(numeric)[:, None], self.card_emb(cards), self.act_in(actions)], dim=1)
        T = x.shape[1]
        x = x + self.kind_emb(self.token_kinds[:T])[None] + self.pos_emb[None, :T]
        mem = self.mem_in(memory) + self.kind_emb.weight[N_KINDS] + self.mem_pos[None, :mem_used]
        x = torch.cat([x, mem], dim=1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cards.device),
                           cards != NO_CARD, action_valid, memory_valid], dim=1)
        neg = torch.where(valid, 0.0, -1e9)[:, None, None, :]
        for block in self.blocks:
            x = block(x, neg)
        s = self.lnf(x[:, 0])
        z = F.gelu(self.head(torch.cat([s, numeric], dim=-1)), approximate="tanh")
        out = self.range(z)
        return out[:, self.combo_a] + out[:, self.combo_b] + out[:, self.combo_cls]


def export_range_npz(model, path):
    m = model
    w = {"card_emb": m.card_emb.weight, "kind_emb": m.kind_emb.weight, "pos_emb": m.pos_emb,
         "mem_pos": m.mem_pos, "state_w": m.state_in.weight, "state_b": m.state_in.bias,
         "act_w": m.act_in.weight, "act_b": m.act_in.bias, "mem_w": m.mem_in.weight,
         "mem_b": m.mem_in.bias, "lnf_w": m.lnf.weight, "lnf_b": m.lnf.bias,
         "head_w": m.head.weight, "head_b": m.head.bias, "range_w": m.range.weight,
         "range_b": m.range.bias}
    for i, b in enumerate(m.blocks):
        p = f"l{i}_"
        w.update({p + "ln1_w": b.ln1.weight, p + "ln1_b": b.ln1.bias, p + "qkv_w": b.qkv.weight,
                  p + "qkv_b": b.qkv.bias, p + "out_w": b.out.weight, p + "out_b": b.out.bias,
                  p + "ln2_w": b.ln2.weight, p + "ln2_b": b.ln2.bias, p + "ff1_w": b.ff1.weight,
                  p + "ff1_b": b.ff1.bias, p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias})
    arrays = {k: v.detach().cpu().float().numpy() for k, v in w.items()}
    arrays.update(cfg_d=np.int64(m.cfg["d"]), cfg_heads=np.int64(m.cfg["heads"]),
                  cfg_layers=np.int64(m.cfg["layers"]), cfg_numeric=np.int64(m.n_numeric))
    np.savez(path, **arrays)


def load_widened(model, state_dict):
    """Load a policy checkpoint trained with fewer state features into `model`.

    The new features' input weights (in the state-token projection and the head) start
    at zero, so the widened model makes exactly the old decisions until training moves
    them."""
    own = model.state_dict()
    for key, value in state_dict.items():
        target = own[key]
        if value.shape == target.shape:
            own[key] = value
        elif key == "state_in.weight":
            own[key] = torch.zeros_like(target)
            own[key][:, :value.shape[1]] = value
        elif key == "head.weight":
            d = model.cfg["d"]
            old_numeric = value.shape[1] - d
            own[key] = torch.zeros_like(target)
            own[key][:, :d + old_numeric] = value
        else:
            raise ValueError(f"cannot widen {key}: {tuple(value.shape)} -> {tuple(target.shape)}")
    model.load_state_dict(own)
