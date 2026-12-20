# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""PyTorch twin of `nlhe.v7.V7Model`: the v7 network for training and export.

`V7Net` = `pub` (an `OpponentNet`, the public trunk) + `pol` (`V7Policy`, the policy trunk).
In training the policy reads the public trunk's decision encoding z of each opponent in the
hand computed here, so PPO gradients reach the range transformer; the opponent states (means
of the per-hand encoder's vectors over earlier hands) arrive as inputs computed at rollout
time, and the per-hand encoder learns through the card-prediction loss on recorded real hands
(`card_loss_real`). Equity against the predicted ranges is an input computed at rollout time
from the rollout weights' ranges (no gradient), exactly as the bot computes it.

Per stored decision (`INPUTS`): the policy-format encoding (cards, numeric, actions,
action_valid), `extra`, each seat slot's dynamic facts (`seat_dyn`) and presence
(`seat_valid`); and per opponent in the hand (S of them; heads-up S = 1) its slot (`tslot`,
-1 for none), the public trunk's target inputs (`tflags`, `target`), its opponent state
(`opp_state`) and our equity against its range with the range's concentration (`seat_eq`).
The card-prediction loss also uses the public card slots (`pub_cards`, `hero_s`), the board's
made-hand buckets (`buckets`) and the opponent's actual combo (`combo_s`, -1 unknown).
"""

import io
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe.actions import N_ACTIONS  # noqa: E402
from nlhe.features import (ACTION_SLOT_START, CAND_START, F_ACTION, F_CAND, MAX_ACTIONS, N_SEAT_IDS,  # noqa: E402
                           NO_CARD, SEAT_DYNAMIC)
from nlhe.v7 import F_EXTRA, F_POLICY_NUM, F_SEAT_EQ, FORMAT, N_SLOTS, POLICY_IDX, POLICY_KINDS  # noqa: E402
from training.model_torch import Block  # noqa: E402
from training.opponent_torch import OpponentNet, export_opponent_npz  # noqa: E402

INPUTS = ("cards", "numeric", "actions", "action_valid", "extra", "seat_dyn", "seat_valid",
          "tslot", "tflags", "target", "opp_state", "seat_eq", "pub_cards")
AUX_INPUTS = ("hero_s", "buckets", "combo_s")
PRIV_DIM = 2


class V7Policy(nn.Module):
    """Policy trunk; mirrors `nlhe.v7.V7Model.policy` (see that module's notes)."""

    def __init__(self, seat_in_dim, d=128, heads=4, layers=3, ff=256, head=256, cand_hidden=64,
                 priv_dim=PRIV_DIM, priv_hidden=64, n_actions=N_ACTIONS):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "layers": layers, "ff": ff, "head": head, "cand_hidden": cand_hidden,
                    "priv_dim": priv_dim, "priv_hidden": priv_hidden, "n_actions": n_actions,
                    "seat_in_dim": seat_in_dim}
        n_num = F_POLICY_NUM + F_EXTRA
        self.n_num = n_num
        self.priv_dim = priv_dim
        self.state_in = nn.Linear(n_num, d)
        self.card_emb = nn.Embedding(53, d)
        self.seat_in = nn.Linear(seat_in_dim, d)
        self.act_in = nn.Linear(F_ACTION, d)
        self.slot_emb = nn.Parameter(torch.randn(N_SEAT_IDS, d) * 0.1)
        self.kind_emb = nn.Embedding(int(POLICY_KINDS.max()) + 1, d)
        self.pos_emb = nn.Parameter(torch.zeros(1 + 7 + N_SLOTS + MAX_ACTIONS, d))
        self.blocks = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d + n_num, head)
        self.pol = nn.Linear(head, n_actions)
        self.val = nn.Linear(head, 1)
        self.cand_in = nn.Linear(head + F_CAND, cand_hidden)
        self.cand_out = nn.Linear(cand_hidden, 1)
        self.register_buffer("kinds", torch.as_tensor(POLICY_KINDS), persistent=False)
        self.register_buffer("policy_idx", torch.as_tensor(POLICY_IDX), persistent=False)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.card_emb.weight, std=0.1)
        nn.init.normal_(self.kind_emb.weight, std=0.1)
        nn.init.zeros_(self.pol.bias)
        self.pol.weight.data.mul_(0.01)
        nn.init.zeros_(self.cand_out.weight)
        nn.init.zeros_(self.cand_out.bias)
        if priv_dim:
            self.pval_base = nn.Linear(head, 1)
            self.pval_in = nn.Linear(head + priv_dim, priv_hidden)
            self.pval_out = nn.Linear(priv_hidden, 1)
            with torch.no_grad():
                self.pval_base.weight.copy_(self.val.weight)
                self.pval_base.bias.copy_(self.val.bias)
                nn.init.zeros_(self.pval_out.weight)
                nn.init.zeros_(self.pval_out.bias)

    def forward(self, cards, numeric, actions, action_valid, extra, seat_in, seat_valid, priv=None):
        B = cards.shape[0]
        num = torch.cat([numeric[:, self.policy_idx], extra], dim=1)
        used = max(1, int(action_valid.sum(dim=1).max())) if B else 1
        act = actions[:, :used]
        a = self.act_in(act) + act[..., ACTION_SLOT_START:ACTION_SLOT_START + N_SEAT_IDS] @ self.slot_emb
        s_tok = self.seat_in(seat_in) + self.slot_emb[1:][None]
        x = torch.cat([self.state_in(num)[:, None], self.card_emb(cards), s_tok, a], dim=1)
        T = x.shape[1]
        x = x + self.kind_emb(self.kinds[:T])[None] + self.pos_emb[None, :T]
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cards.device), cards != NO_CARD, seat_valid,
                           action_valid[:, :used]], dim=1)
        neg = torch.where(valid, 0.0, -1e9)[:, None, None, :]
        for b in self.blocks:
            x = b(x, neg)
        s = self.lnf(x[:, 0])
        z = F.gelu(self.head(torch.cat([s, num], dim=-1)), approximate="tanh")
        logits = self.pol(z)
        n = logits.shape[1]
        cand = numeric[:, CAND_START:CAND_START + n * F_CAND].reshape(B, n, F_CAND)
        h = F.gelu(self.cand_in(torch.cat([z[:, None].expand(B, n, z.shape[1]), cand], dim=-1)), approximate="tanh")
        logits = logits + self.cand_out(h)[..., 0]
        value = self.val(z)[:, 0]
        if priv is None:
            return logits, value
        zd = z.detach()
        hidden = F.gelu(self.pval_in(torch.cat([zd, priv], dim=-1)), approximate="tanh")
        return logits, value, self.pval_base(zd)[:, 0] + self.pval_out(hidden)[:, 0]


def pub_encode(net, cards, numeric, actions, action_valid, target_flags, target, opp_state):
    """`OpponentNet.forward` up to the decision encoding z (no combo head)."""
    B = cards.shape[0]
    num = torch.cat([numeric[:, net.state_idx], target], dim=1)
    used = max(1, int(action_valid.sum(dim=1).max())) if B else 1
    acts = torch.cat([actions[:, :used, :ACTION_SLOT_START], target_flags[:, :used, None].float()], dim=2)
    x = torch.cat([net.state_in(num)[:, None], net.opp_in(opp_state)[:, None], net.card(cards), net.act_in(acts)],
                  dim=1)
    T = x.shape[1]
    x = x + net.kind(net.range_kinds[:T])[None] + net.pos[None, :T]
    mask = torch.cat([torch.ones(B, 2, dtype=torch.bool, device=cards.device), cards != NO_CARD,
                      action_valid[:, :used]], dim=1)
    neg = torch.where(mask, 0.0, -1e9)[:, None, None, :]
    for b in net.blocks:
        x = b(x, neg)
    s = net.lnf(x[:, 0])
    return F.gelu(net.head(torch.cat([s, num, opp_state], dim=-1)), approximate="tanh")


def pub_combo_logits(net, z, combo_feats):
    """The rest of `OpponentNet.forward`: canonical combo logits from z."""
    zd = net.combo_drop(z)
    base = net.base(zd)
    cc = net.combo_cards
    logits = base[:, cc[:, 0]] + base[:, cc[:, 1]] + base[:, net.combo_cls]
    ec = net.rcard(cc[:, 0]) + net.rcard(cc[:, 1])
    h = F.gelu(net.cz(zd)[:, None] + ec[None] + net.rf(combo_feats), approximate="tanh")
    h = F.gelu(net.c1(h), approximate="tanh")
    return logits + net.c2(h)[..., 0]


class ComboFeatures(nn.Module):
    """`nlhe.opponent_model.combo_features` in torch (as `train_opponent.Batcher.combo_feats`)."""

    def __init__(self, preflop_strength):
        super().__init__()
        self.register_buffer("strength", torch.as_tensor(np.asarray(preflop_strength, np.float32)), persistent=False)
        self.register_buffer("combo_cards", torch.as_tensor(C.COMBOS.astype(np.int64)), persistent=False)

    def forward(self, cards, buckets):
        B = cards.shape[0]
        idx = torch.where(buckets == 255, torch.full_like(buckets, 7), buckets.clamp(max=6))
        f = F.one_hot(idx, 8).float()
        s = self.strength[None].expand(B, -1)
        board = cards[:, 2:7]
        valid = board < 52
        counts = (F.one_hot(board % 4, 4) * valid[..., None]).sum(1)
        top_n, top = counts.max(1)
        n_board = valid.sum(1)
        cc = self.combo_cards
        match = (cc[None, :, 0] % 4 == top[:, None]).long() + (cc[None, :, 1] % 4 == top[:, None]).long()
        flop_on = (n_board >= 3)[:, None]
        suit = F.one_hot(match, 3).float() * flop_on[..., None]
        draw = (((top_n[:, None] + match) == 4) & flop_on & (n_board < 5)[:, None]).float()
        return torch.cat([f, s[..., None], suit, draw[..., None]], dim=-1)


class V7Net(nn.Module):
    def __init__(self, pub_cfg=None, d=128, heads=4, layers=3, ff=256, head=256, priv_dim=PRIV_DIM):
        super().__init__()
        pub_cfg = dict(pub_cfg or {})
        pub_cfg.pop("aux", None)
        pub_cfg.pop("pool", None)
        # no dropout: the policy reads z, and PPO ratios must match the rollout weights' outputs
        self.pub = OpponentNet(pool="mean", aux=False, dropout=0.0, combo_dropout=0.0, **pub_cfg)
        self.d_state = self.pub.d_state
        head_pub = self.pub.head.out_features
        self.seat_in_dim = SEAT_DYNAMIC + self.d_state + 1 + head_pub + F_SEAT_EQ
        self.pol = V7Policy(self.seat_in_dim, d=d, heads=heads, layers=layers, ff=ff, head=head, priv_dim=priv_dim)
        self.cfg = {"pub": {k: v for k, v in self.pub.cfg.items() if k not in ("pool", "aux")}, "pol": self.pol.cfg}
        self.priv_dim = priv_dim

    def seat_inputs(self, numeric, actions, action_valid, seat_dyn, tslot, tflags, target, opp_state, seat_eq,
                    pub_cards):
        """(B, N_SLOTS, seat_in_dim): slot facts, and for each opponent in the hand its state, the
        public trunk's z (computed here, with gradient) and our equity against its range. Also
        returns z per stored opponent (B, S, head) and which are present (B, S)."""
        B, S = tslot.shape
        hz = self.pub.head.out_features
        present = tslot >= 0
        zs = torch.zeros(B, S, hz, device=numeric.device)
        if present.any():
            bi, si = torch.nonzero(present, as_tuple=True)
            z = pub_encode(self.pub, pub_cards[bi], numeric[bi], actions[bi], action_valid[bi],
                           tflags[bi, si], target[bi, si], opp_state[bi, si])
            zs = zs.index_put((bi, si), z)
        feats = torch.cat([opp_state, zs, seat_eq], dim=-1) * present[..., None]
        onehot = F.one_hot(tslot.clamp(min=0).long(), N_SLOTS).float() * present[..., None]
        placed = torch.einsum("bsk,bsf->bkf", onehot, feats)
        return torch.cat([seat_dyn, placed], dim=-1), zs, present

    def forward(self, cards, numeric, actions, action_valid, extra, seat_dyn, seat_valid, tslot, tflags, target,
                opp_state, seat_eq, pub_cards, priv=None, return_z=False):
        seat_in, zs, present = self.seat_inputs(numeric, actions, action_valid, seat_dyn, tslot, tflags, target,
                                                opp_state, seat_eq, pub_cards)
        out = self.pol(cards, numeric, actions, action_valid, extra, seat_in, seat_valid, priv=priv)
        return (*out, zs, present) if return_z else out


def load_pub(net, path):
    """Load an opponent-model checkpoint (a state dict, as `train_opponent.py` saves) into net.pub;
    parts v7 does not use (the auxiliary head) are skipped."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd and not any(k.startswith("h_") for k in sd):
        sd = sd["model"]
    sd = {k: v for k, v in sd.items() if not k.startswith("aux")}
    missing, unexpected = net.pub.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(f"opponent-model checkpoint mismatch: missing {missing}, unexpected {unexpected}")


def _block_weights(prefix, blocks):
    w = {}
    for i, b in enumerate(blocks):
        p = f"{prefix}l{i}_"
        w.update({p + "ln1_w": b.ln1.weight, p + "ln1_b": b.ln1.bias, p + "qkv_w": b.qkv.weight,
                  p + "qkv_b": b.qkv.bias, p + "out_w": b.out.weight, p + "out_b": b.out.bias,
                  p + "ln2_w": b.ln2.weight, p + "ln2_b": b.ln2.bias, p + "ff1_w": b.ff1.weight,
                  p + "ff1_b": b.ff1.bias, p + "ff2_w": b.ff2.weight, p + "ff2_b": b.ff2.bias})
    return w


def export_arrays(net):
    """The NumPy model's weight arrays (`nlhe.v7.V7Model`)."""
    buf = io.BytesIO()
    export_opponent_npz(net.pub, buf)
    buf.seek(0)
    pub = np.load(buf, allow_pickle=False)
    arrays = {"p_" + k: pub[k] for k in pub.files}
    m = net.pol
    w = {"state_w": m.state_in.weight, "state_b": m.state_in.bias, "card_emb": m.card_emb.weight,
         "seat_w": m.seat_in.weight, "seat_b": m.seat_in.bias, "act_w": m.act_in.weight, "act_b": m.act_in.bias,
         "slot_emb": m.slot_emb, "kind_emb": m.kind_emb.weight, "pos_emb": m.pos_emb,
         "lnf_w": m.lnf.weight, "lnf_b": m.lnf.bias, "head_w": m.head.weight, "head_b": m.head.bias,
         "pol_w": m.pol.weight, "pol_b": m.pol.bias, "val_w": m.val.weight, "val_b": m.val.bias,
         "cand_in_w": m.cand_in.weight, "cand_in_b": m.cand_in.bias, "cand_out_w": m.cand_out.weight,
         "cand_out_b": m.cand_out.bias}
    if m.priv_dim:
        w.update({"pval_base_w": m.pval_base.weight, "pval_base_b": m.pval_base.bias,
                  "pval_in_w": m.pval_in.weight, "pval_in_b": m.pval_in.bias,
                  "pval_out_w": m.pval_out.weight, "pval_out_b": m.pval_out.bias})
    w.update(_block_weights("", m.blocks))
    arrays.update({"q_" + k: v.detach().cpu().float().numpy() for k, v in w.items()})
    arrays.update(qc_d=np.int64(m.cfg["d"]), qc_heads=np.int64(m.cfg["heads"]), qc_layers=np.int64(m.cfg["layers"]),
                  v7_format=np.int64(FORMAT))
    return arrays


def v7_bytes(net):
    buf = io.BytesIO()
    np.savez(buf, **export_arrays(net))
    return buf.getvalue()


def export_v7(net, path):
    Path(path).write_bytes(v7_bytes(net))


def build(cfg=None):
    """A V7Net from a saved `cfg` ({"pub": ..., "pol": ...}) or the defaults."""
    if not cfg:
        return V7Net()
    pol = dict(cfg["pol"])
    pol.pop("seat_in_dim", None)
    pol.pop("n_actions", None)
    pol.pop("cand_hidden", None)
    pol.pop("priv_hidden", None)
    return V7Net(pub_cfg=cfg.get("pub"), d=pol["d"], heads=pol["heads"], layers=pol["layers"], ff=pol["ff"],
                 head=pol["head"], priv_dim=pol.get("priv_dim", PRIV_DIM))


def param_counts(net):
    return {"pub": sum(p.numel() for p in net.pub.parameters()),
            "pol": sum(p.numel() for p in net.pol.parameters())}
