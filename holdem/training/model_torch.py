"""PyTorch twin of `nlhe.transformer.Transformer`, used for training and export."""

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
        # softmax(q k^T / sqrt(d) + neg) v as one fused kernel (same result as the explicit form)
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=neg)
        x = x + self.drop(self.out(att.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh")))
        return x


class PolicyTransformer(nn.Module):
    """Policy and value heads over the encoder's state token.

    With `priv_dim` > 0 the model also has a privileged value head for training: it
    reads the head features (detached, so it never shapes the shared layers) plus
    `priv`, information hidden from the player such as its pot share against the
    opponents' actual cards. Only the advantage baseline uses it; the policy head
    never sees `priv`. It is the ordinary value head plus a correction whose output
    layer starts at zero, so a freshly added head predicts exactly the ordinary value.
    """

    def __init__(self, d=64, heads=4, layers=2, ff=128, head=128, priv_dim=0, priv_hidden=64,
                 n_actions=N_ACTIONS):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "layers": layers, "ff": ff, "head": head, "n_actions": n_actions}
        if priv_dim:
            self.cfg.update(priv_dim=priv_dim, priv_hidden=priv_hidden)
        self.priv_dim = priv_dim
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
        self.pol = nn.Linear(head, n_actions)
        self.val = nn.Linear(head, 1)
        if priv_dim:
            # Built on a forked RNG, so the rest of the model (and anything seeded after it)
            # draws the same random numbers as a model without this head.
            with torch.random.fork_rng(devices=[]):
                self.pval_base = nn.Linear(head, 1)
                self.pval_in = nn.Linear(head + priv_dim, priv_hidden)
                self.pval_out = nn.Linear(priv_hidden, 1)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.card_emb.weight, std=0.1)
        nn.init.normal_(self.kind_emb.weight, std=0.1)
        nn.init.zeros_(self.pol.bias)
        self.pol.weight.data.mul_(0.01)
        if priv_dim:
            init_privileged_head(self)

    def forward(self, cards, numeric, actions, action_valid, priv=None):
        """(policy logits, value), plus the privileged value when `priv` is given."""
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
        if priv is None:
            return self.pol(z), self.val(z)[:, 0]
        zd = z.detach()
        hidden = F.gelu(self.pval_in(torch.cat([zd, priv], dim=-1)), approximate="tanh")
        pvalue = self.pval_base(zd)[:, 0] + self.pval_out(hidden)[:, 0]
        return self.pol(z), self.val(z)[:, 0], pvalue


def init_privileged_head(model):
    """Start the privileged value head as a copy of the ordinary value head."""
    with torch.no_grad():
        model.pval_base.weight.copy_(model.val.weight)
        model.pval_base.bias.copy_(model.val.bias)
        nn.init.zeros_(model.pval_out.weight)
        nn.init.zeros_(model.pval_out.bias)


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
    if getattr(m, "priv_dim", 0):
        w.update({"pval_base_w": m.pval_base.weight, "pval_base_b": m.pval_base.bias,
                  "pval_in_w": m.pval_in.weight, "pval_in_b": m.pval_in.bias,
                  "pval_out_w": m.pval_out.weight, "pval_out_b": m.pval_out.bias})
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


def _widen_policy_rows(key, value, target):
    """Policy-output rows for actions added after `value` was trained.

    Actions are appended (`nlhe.actions`: 2x pot is index 6, after all-in). A new raise
    size starts as a copy of its neighbour, the 5/4-pot row, with its bias lowered by
    log 2, so it begins at half that size's probability and the other actions keep their
    relative odds."""
    from nlhe.actions import LARGE
    out = torch.zeros_like(target)
    k = value.shape[0]
    out[:k] = value
    for a in range(k, target.shape[0]):
        out[a] = value[LARGE] - (math.log(2.0) if key == "pol.bias" else 0.0)
    return out


def npz_state_dict(path):
    """A `PolicyTransformer` state dict from weights exported by `export_npz`."""
    data = np.load(path, allow_pickle=False)
    names = {"card_emb": "card_emb.weight", "kind_emb": "kind_emb.weight", "pos_emb": "pos_emb",
             "state_w": "state_in.weight", "state_b": "state_in.bias", "act_w": "act_in.weight",
             "act_b": "act_in.bias", "lnf_w": "lnf.weight", "lnf_b": "lnf.bias", "head_w": "head.weight",
             "head_b": "head.bias", "pol_w": "pol.weight", "pol_b": "pol.bias", "val_w": "val.weight",
             "val_b": "val.bias", "pval_base_w": "pval_base.weight", "pval_base_b": "pval_base.bias",
             "pval_in_w": "pval_in.weight", "pval_in_b": "pval_in.bias", "pval_out_w": "pval_out.weight",
             "pval_out_b": "pval_out.bias"}
    block = {"ln1_w": "ln1.weight", "ln1_b": "ln1.bias", "qkv_w": "qkv.weight", "qkv_b": "qkv.bias",
             "out_w": "out.weight", "out_b": "out.bias", "ln2_w": "ln2.weight", "ln2_b": "ln2.bias",
             "ff1_w": "ff1.weight", "ff1_b": "ff1.bias", "ff2_w": "ff2.weight", "ff2_b": "ff2.bias"}
    out = {}
    for k in data.files:
        if k.startswith("cfg_"):
            continue
        if k in names:
            out[names[k]] = torch.as_tensor(data[k])
        else:
            layer, rest = k[1:].split("_", 1)
            out[f"blocks.{int(layer)}.{block[rest]}"] = torch.as_tensor(data[k])
    return out


def load_widened(model, state_dict):
    """Load a policy checkpoint trained with fewer state features or actions into `model`.

    The new features' input weights (in the state-token projection and the head) start
    at zero, so the widened model makes exactly the old decisions until training moves
    them. A privileged value head missing from the checkpoint starts as a copy of the
    ordinary one; one present in the checkpoint is dropped if `model` has none."""
    own = model.state_dict()
    for key, value in state_dict.items():
        if key not in own and key.startswith("pval_"):
            continue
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
        elif key in ("pol.weight", "pol.bias") and value.shape[0] < target.shape[0]:
            own[key] = _widen_policy_rows(key, value, target)
        else:
            raise ValueError(f"cannot widen {key}: {tuple(value.shape)} -> {tuple(target.shape)}")
    model.load_state_dict(own)
    if getattr(model, "priv_dim", 0) and "pval_base.weight" not in state_dict:
        init_privileged_head(model)


class CrossBlock(nn.Module):
    """Hand tokens attend to the encoded public tokens (pre-LayerNorm)."""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.ln_q = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x, mem, neg):
        # x (B, N, d) hand tokens; mem (B, T, d) public tokens (already normalized); neg (B,1,1,T)
        B, N, D = x.shape
        T = mem.shape[1]
        H = self.heads
        q = self.q(self.ln_q(x)).view(B, N, H, D // H).transpose(1, 2)
        k, v = self.kv(mem).chunk(2, dim=-1)
        k = k.view(B, T, H, D // H).transpose(1, 2)
        v = v.view(B, T, H, D // H).transpose(1, 2)
        att = (q @ k.transpose(-1, -2) / (D // H) ** 0.5 + neg).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, N, D))
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh"))


class HandQueryPolicy(nn.Module):
    """Policy/value network whose hole cards enter only through per-hand query tokens.

    The public tokens (state numbers, board cards, the hand's actions) are encoded once;
    each hand token then cross-attends to them (hand_head="attn") or is combined with
    the pooled public encoding by an MLP (hand_head="mlp"). One pass therefore scores
    any number of hands for the same public state."""

    def __init__(self, d=64, heads=4, pub_layers=2, hand_layers=1, ff=128, head=128,
                 hand_head="attn"):
        super().__init__()
        from nlhe.query_features import F_HAND, F_PUBLIC
        self.cfg = {"d": d, "heads": heads, "pub_layers": pub_layers, "hand_layers": hand_layers,
                    "ff": ff, "head": head, "hand_head": hand_head}
        self.card_emb = nn.Embedding(53, d)
        self.kind_emb = nn.Embedding(3, d)  # public state, board card, action
        self.pos_emb = nn.Parameter(torch.zeros(1 + 5 + 32, d))
        self.pub_in = nn.Linear(F_PUBLIC, d)
        self.act_in = nn.Linear(F_ACTION, d)
        self.hand_cards = nn.Linear(2 * d, d)
        self.hand_in = nn.Linear(F_HAND, d)
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(pub_layers)])
        self.ln_mem = nn.LayerNorm(d)
        self.cross = nn.ModuleList([CrossBlock(d, heads, ff) for _ in range(hand_layers)]) \
            if hand_head == "attn" else nn.ModuleList()
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(2 * d + F_PUBLIC + F_HAND, head)
        self.pol = nn.Linear(head, N_ACTIONS)
        self.val = nn.Linear(head, 1)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.card_emb.weight, std=0.1)
        nn.init.zeros_(self.pol.bias)
        self.pol.weight.data.mul_(0.01)
        kinds = [0] + [1] * 5 + [2] * 32
        self.register_buffer("kinds", torch.as_tensor(kinds), persistent=False)

    def encode_public(self, board, pub, actions, action_valid):
        B = board.shape[0]
        used = int(action_valid.sum(dim=1).max()) if B else 0
        x = torch.cat([self.pub_in(pub)[:, None], self.card_emb(board), self.act_in(actions[:, :used])], 1)
        T = x.shape[1]
        x = x + self.kind_emb(self.kinds[:T])[None] + self.pos_emb[None, :T]
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=board.device),
                           board != NO_CARD, action_valid[:, :used]], 1)
        neg = torch.where(valid, 0.0, -1e9)[:, None, None, :]
        for block in self.blocks:
            x = block(x, neg)
        return self.ln_mem(x), neg

    def decode_hands(self, mem, neg, pub, hand_cards, hand_feats):
        # hand_cards (B, N, 2), hand_feats (B, N, F_HAND) -> logits (B, N, A), value (B, N)
        emb = self.card_emb(hand_cards)  # (B, N, 2, d)
        q = self.hand_cards(emb.flatten(-2)) + self.hand_in(hand_feats)
        for block in self.cross:
            q = block(q, mem, neg)
        N = q.shape[1]
        pooled = mem[:, :1].expand(-1, N, -1)
        z = torch.cat([self.lnf(q), pooled, pub[:, None].expand(-1, N, -1), hand_feats], -1)
        z = F.gelu(self.head(z), approximate="tanh")
        return self.pol(z), self.val(z)[..., 0]

    def forward(self, board, pub, actions, action_valid, hand_cards, hand_feats):
        mem, neg = self.encode_public(board, pub, actions, action_valid)
        logits, value = self.decode_hands(mem, neg, pub, hand_cards[:, None], hand_feats[:, None])
        return logits[:, 0], value[:, 0]


def export_query_npz(model, path):
    m = model
    w = {"card_emb": m.card_emb.weight, "kind_emb": m.kind_emb.weight, "pos_emb": m.pos_emb,
         "pub_w": m.pub_in.weight, "pub_b": m.pub_in.bias, "act_w": m.act_in.weight,
         "act_b": m.act_in.bias, "hcard_w": m.hand_cards.weight, "hcard_b": m.hand_cards.bias,
         "hand_w": m.hand_in.weight, "hand_b": m.hand_in.bias, "lnm_w": m.ln_mem.weight,
         "lnm_b": m.ln_mem.bias, "lnf_w": m.lnf.weight, "lnf_b": m.lnf.bias,
         "head_w": m.head.weight, "head_b": m.head.bias, "pol_w": m.pol.weight,
         "pol_b": m.pol.bias, "val_w": m.val.weight, "val_b": m.val.bias}
    for i, b in enumerate(m.blocks):
        p = f"l{i}_"
        w.update({p + "ln1_w": b.ln1.weight, p + "ln1_b": b.ln1.bias, p + "qkv_w": b.qkv.weight,
                  p + "qkv_b": b.qkv.bias, p + "out_w": b.out.weight, p + "out_b": b.out.bias,
                  p + "ln2_w": b.ln2.weight, p + "ln2_b": b.ln2.bias, p + "ff1_w": b.ff1.weight,
                  p + "ff1_b": b.ff1.bias, p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias})
    for i, b in enumerate(m.cross):
        p = f"x{i}_"
        w.update({p + "lnq_w": b.ln_q.weight, p + "lnq_b": b.ln_q.bias, p + "q_w": b.q.weight,
                  p + "q_b": b.q.bias, p + "kv_w": b.kv.weight, p + "kv_b": b.kv.bias,
                  p + "out_w": b.out.weight, p + "out_b": b.out.bias, p + "ln2_w": b.ln2.weight,
                  p + "ln2_b": b.ln2.bias, p + "ff1_w": b.ff1.weight, p + "ff1_b": b.ff1.bias,
                  p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias})
    arrays = {k: v.detach().cpu().float().numpy() for k, v in w.items()}
    arrays.update(cfg_d=np.int64(m.cfg["d"]), cfg_heads=np.int64(m.cfg["heads"]),
                  cfg_pub_layers=np.int64(m.cfg["pub_layers"]),
                  cfg_hand_layers=np.int64(len(m.cross)))
    np.savez(path, **arrays)


def load_query_npz(model, path):
    """Load weights written by `export_query_npz` back into a HandQueryPolicy."""
    data = np.load(path, allow_pickle=False)
    t = lambda k: torch.as_tensor(data[k])  # noqa: E731
    m = model
    pairs = [(m.card_emb.weight, "card_emb"), (m.kind_emb.weight, "kind_emb"), (m.pos_emb, "pos_emb"),
             (m.pub_in.weight, "pub_w"), (m.pub_in.bias, "pub_b"), (m.act_in.weight, "act_w"),
             (m.act_in.bias, "act_b"), (m.hand_cards.weight, "hcard_w"), (m.hand_cards.bias, "hcard_b"),
             (m.ln_mem.weight, "lnm_w"), (m.ln_mem.bias, "lnm_b"), (m.lnf.weight, "lnf_w"),
             (m.lnf.bias, "lnf_b"), (m.pol.weight, "pol_w"), (m.pol.bias, "pol_b"),
             (m.val.weight, "val_w"), (m.val.bias, "val_b"), (m.hand_in.bias, "hand_b")]
    for i, b in enumerate(m.blocks):
        p = f"l{i}_"
        pairs += [(b.ln1.weight, p + "ln1_w"), (b.ln1.bias, p + "ln1_b"), (b.qkv.weight, p + "qkv_w"),
                  (b.qkv.bias, p + "qkv_b"), (b.out.weight, p + "out_w"), (b.out.bias, p + "out_b"),
                  (b.ln2.weight, p + "ln2_w"), (b.ln2.bias, p + "ln2_b"), (b.ff1.weight, p + "ff1_w"),
                  (b.ff1.bias, p + "ff1_b"), (b.ff2.weight, p + "ff2_w"), (b.ff2.bias, p + "ff2_b")]
    for i, b in enumerate(m.cross):
        p = f"x{i}_"
        pairs += [(b.ln_q.weight, p + "lnq_w"), (b.ln_q.bias, p + "lnq_b"), (b.q.weight, p + "q_w"),
                  (b.q.bias, p + "q_b"), (b.kv.weight, p + "kv_w"), (b.kv.bias, p + "kv_b"),
                  (b.out.weight, p + "out_w"), (b.out.bias, p + "out_b"), (b.ln2.weight, p + "ln2_w"),
                  (b.ln2.bias, p + "ln2_b"), (b.ff1.weight, p + "ff1_w"), (b.ff1.bias, p + "ff1_b"),
                  (b.ff2.weight, p + "ff2_w"), (b.ff2.bias, p + "ff2_b")]
    with torch.no_grad():
        for param, key in pairs:
            param.copy_(t(key))
        # Hand-feature inputs may have been added since the file was written: new columns
        # (and their head columns) start at zero, which keeps the old outputs.
        hw = t("hand_w")
        m.hand_in.weight.zero_()
        m.hand_in.weight[:, :hw.shape[1]] = hw
        hd = t("head_w")
        d = m.cfg["d"]
        from nlhe.query_features import F_PUBLIC
        old_hand = hd.shape[1] - 2 * d - F_PUBLIC
        m.head.weight.zero_()
        m.head.weight[:, :2 * d + F_PUBLIC + old_hand] = hd
        m.head.bias.copy_(t("head_b"))


def export_policy(model, path):
    """Write either architecture's NumPy weights."""
    if isinstance(model, HandQueryPolicy):
        export_query_npz(model, path)
    else:
        export_npz(model, path)


def policy_bytes(model):
    import io
    buf = io.BytesIO()
    export_policy(model, buf)
    return buf.getvalue()
