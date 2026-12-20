# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A real-player opponent built from the PHH predictor (`train_predictor.py`).

The predictor has two heads over the public view of a decision: the action
distribution P(action | state), and the actor's hole cards given the action taken,
P(cards | action, state). Bayes' rule turns them into a card-aware policy:

    P(action | cards, state) ∝ P(action | state) · P(cards | action, state)

so the bot plays the way the 2009 HandHQ players and the Pluribus session did with
the cards it holds: it continues against large bets mostly with hands that real
players continued with. The hole-card head was trained on shown-down hands
(HandHQ) and on every Pluribus hand, so bluffs that won without a showdown are
under-represented; this bot bluffs less than the real population did.

It uses the predictor's own action set (the bot's first six actions, no 2x size)
and the same inputs `phh_data.public_encoding` built for training: the actor's
public view with hole cards hidden, and the actor as the target seat. No equity
estimate is needed, so a decision costs one small transformer pass plus one output
layer per legal action, in NumPy.

    python training/phh_bot.py export runs/phh/predictor_w/predictor.pt runs/phh/phh_bot.npz
    python training/phh_bot.py stats runs/phh/phh_bot.npz --hands 3000
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import Action, Bot  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe.obs import big_blind_from_history, observe  # noqa: E402
from nlhe.range_model import target_inputs  # noqa: E402
from nlhe.transformer import _gelu, _layer_norm, encoder  # noqa: E402

DEFAULT_MODEL = HOLDEM / "training" / "runs" / "phh" / "phh_bot.npz"
HIDDEN = list(range(26, 37)) + [40, 52, 53, 54]  # as phh_data.HIDDEN: features that depend on hole cards
INCIDENCE = np.vstack([C.CARD_IN_COMBO, np.zeros((1, C.N_COMBOS), dtype=bool)])  # row 52: no card


def export(pt_path, npz_path):
    """Write a trained predictor's weights for NumPy inference."""
    import torch
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    names = {"card_emb.weight": "card_emb", "kind_emb.weight": "kind_emb", "pos_emb": "pos_emb",
             "state_in.weight": "state_w", "state_in.bias": "state_b", "act_in.weight": "act_w",
             "act_in.bias": "act_b", "lnf.weight": "lnf_w", "lnf.bias": "lnf_b", "head.weight": "head_w",
             "head.bias": "head_b", "range.weight": "range_w", "range.bias": "range_b",
             "action_head.weight": "action_w", "action_head.bias": "action_b", "act_cond.weight": "act_cond"}
    block = {"ln1.weight": "ln1_w", "ln1.bias": "ln1_b", "qkv.weight": "qkv_w", "qkv.bias": "qkv_b",
             "out.weight": "out_w", "out.bias": "out_b", "ln2.weight": "ln2_w", "ln2.bias": "ln2_b",
             "ff1.weight": "ff1_w", "ff1.bias": "ff1_b", "ff2.weight": "ff2_w", "ff2.bias": "ff2_b"}
    arrays = {}
    for k, v in st.items():
        if k in names:
            arrays[names[k]] = v.float().numpy()
        elif k.startswith("blocks."):
            _, i, rest = k.split(".", 2)
            arrays[f"l{i}_{block[rest]}"] = v.float().numpy()
    cfg = ck["cfg"]
    arrays.update(cfg_d=np.int64(cfg["d"]), cfg_heads=np.int64(cfg["heads"]), cfg_layers=np.int64(cfg["layers"]),
                  cfg_numeric=np.int64(arrays["state_w"].shape[1] - 8))  # state_w reads numeric + 8 target facts
    np.savez(npz_path, **arrays)


class PhhModel:
    """NumPy forward pass of the predictor."""

    def __init__(self, path_or_file):
        data = np.load(path_or_file, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d, self.heads, self.layers = int(data["cfg_d"]), int(data["cfg_heads"]), int(data["cfg_layers"])
        self.n_numeric = int(data["cfg_numeric"])
        self.n_actions = int(self.w["action_w"].shape[0])

    def trunk(self, cards, numeric, actions, action_valid, flags, target):
        w = self.w
        num = np.concatenate([numeric[:, :self.n_numeric], target], axis=1).astype(np.float32)
        used = max(1, int(action_valid.sum(axis=1).max()))
        acts = np.concatenate([actions[:, :used, :w["act_w"].shape[1] - 1].astype(np.float32),
                               flags[:, :used, None].astype(np.float32)], axis=2)
        state = (num @ w["state_w"].T + w["state_b"])[:, None, :]
        x = np.concatenate([state, w["card_emb"][cards], acts @ w["act_w"].T + w["act_b"]], axis=1)
        T = x.shape[1]
        x = x + w["kind_emb"][F.TOKEN_KINDS[:T]][None] + w["pos_emb"][:T][None]
        valid = np.concatenate([np.ones((len(cards), 1), dtype=bool), cards != F.NO_CARD, action_valid[:, :used]], axis=1)
        x = encoder(w, x, valid, self.layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        return _gelu(np.concatenate([s, num], axis=-1) @ w["head_w"].T + w["head_b"])

    def action_probs(self, z, legal):
        logits = z @ self.w["action_w"].T + self.w["action_b"]
        logits = np.where(legal, logits, -np.inf)
        logits -= logits.max(-1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(-1, keepdims=True)

    def card_logp(self, z, actions, combo, cards):
        """log P(combo | action, state) for one decision (z: (head,)) and each action in `actions`."""
        out = (z[None] + self.w["act_cond"][actions]) @ self.w["range_w"].T + self.w["range_b"]  # (k, 52+169)
        logits = out[:, C.COMBOS[:, 0]] + out[:, C.COMBOS[:, 1]] + out[:, 52 + C.COMBO_CLASS]
        blocked = INCIDENCE[cards[2:]].any(axis=0)
        logits = np.where(blocked[None], -np.inf, logits)
        m = logits.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logits - m).sum(1))
        return logits[:, combo] - lse

    def policy(self, o):
        """P(action | the actor's cards, public state) over the predictor's actions for observation `o`."""
        cards, numeric, acts, valid, legal, mapping = public_encoding(o, self.n_actions)
        flags, target = target_inputs(o, o.seat)
        z = self.trunk(cards[None].astype(np.int64), numeric[None], acts[None], valid[None], flags[None],
                       target[None].astype(np.float32))[0]
        prior = self.action_probs(z[None], legal[None])[0]
        a, b = (F.canonical(c, mapping) for c in o.hole)
        combo = int(C.COMBO_INDEX[a, b])
        cand = np.flatnonzero(legal)
        logpost = np.log(np.maximum(prior[cand], 1e-12)) + self.card_logp(z, cand, combo, cards)
        logpost -= logpost.max()
        post = np.zeros(self.n_actions)
        post[cand] = np.exp(logpost)
        return post / post.sum(), prior


def public_encoding(o, n_actions):
    """As `phh_data.public_encoding`: the actor's view with its hole cards hidden."""
    mapping = F.suit_map((), o.board)
    cards = np.full(F.N_CARD_SLOTS, F.NO_CARD, dtype=np.int64)
    for i, c in enumerate(o.board):
        cards[2 + i] = F.canonical(c, mapping)
    numeric = F.state_vector(o, 0.0, 0.0, None, None)
    numeric[HIDDEN] = 0.0
    actions = np.zeros((F.MAX_ACTIONS, F.F_ACTION), dtype=np.float32)
    valid = np.zeros(F.MAX_ACTIONS, dtype=bool)
    rows = F.action_rows(o)[-F.MAX_ACTIONS:]
    if rows:
        actions[:len(rows)] = rows
        valid[:len(rows)] = True
    return cards, numeric.astype(np.float32), actions, valid, A.legal_mask(o, n_actions), mapping


_MODELS = {}


def load_model(source=None):
    """A cached PhhModel from bytes, a path, $PHH_MODEL or the default export."""
    if isinstance(source, (bytes, bytearray)):
        key = hash(bytes(source[:4096])) ^ len(source)
        if key not in _MODELS:
            import io
            _MODELS[key] = PhhModel(io.BytesIO(source))
        return _MODELS[key]
    path = str(source or os.environ.get("PHH_MODEL") or DEFAULT_MODEL)
    if path not in _MODELS:
        _MODELS[path] = PhhModel(path)
    return _MODELS[path]


class PhhBot(Bot):
    """Field bot that samples from the predictor's card-aware policy."""

    def __init__(self, model=None, seed=0):
        super().__init__()
        self.model = model if isinstance(model, PhhModel) else load_model(model)
        self.rng = np.random.default_rng(seed)
        self.big_blind = 0

    def on_match_start(self, message):
        cfg = (message or {}).get("game_config") or {}
        self.big_blind = int(cfg.get("big_blind") or 0)

    def decide(self, state):
        bb = max(self.big_blind, big_blind_from_history(state.action_history or [], self.big_blind or 1))
        o = observe(state, bb)
        post, _ = self.model.policy(o)
        a = int(self.rng.choice(len(post), p=post))
        name, amount = A.to_chipzen(o, a)
        valid = state.valid_actions
        if name == "raise" and "raise" in valid:
            low = min(state.min_raise, state.max_raise)
            return Action.raise_to(int(max(low, min(state.max_raise, amount))))
        if name == "call" and "call" in valid:
            return Action.call()
        if name == "check" and "check" in valid:
            return Action.check()
        if name == "fold" and "fold" in valid:
            return Action.fold()
        return Action.check() if "check" in valid else Action.fold()


def stats(model_path, hands, seed=0, seats=6):
    """Frequencies of PhhBot seats playing each other at 100 bb tables, to compare with real players."""
    import time
    from chipzen import GameState
    from sim.engine import Hand
    rng = np.random.default_rng(seed)
    model = load_model(model_path)
    bots = [PhhBot(model, seed + s) for s in range(seats)]
    for b in bots:
        b.on_match_start({"game_config": {"big_blind": 10}})
    c = dict(hands=0, vpip=0, pfr=0, threebet_chances=0, threebets=0, faced_bet=0, folded_bet=0,
             faced_allin=0, folded_allin=0, decisions=0)
    t = time.perf_counter()
    for h in range(hands):
        n = int(rng.integers(2, seats + 1))
        hand = Hand([1000] * n, int(rng.integers(n)), 5, 10, 0, rng.permutation(52), h + 1)
        entered, raised = set(), set()
        while not hand.done:
            s = hand.actor
            gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
            o = observe(gs, 10)
            act = bots[s].decide(gs)
            c["decisions"] += 1
            pre = o.street == 0
            raises_before = sum(1 for e in o.history if e[2] == "raise" and e[5] == 0) if pre else 0
            allin_facing = o.to_call > 0 and any(o.stacks[x] == 0 and o.bets[x] >= o.current_bet
                                                 for x in o.active if x != s)
            if pre:
                if act.action in ("call", "raise"):
                    entered.add(s)
                if act.action == "raise":
                    raised.add(s)
                if raises_before == 1:
                    c["threebet_chances"] += 1
                    c["threebets"] += act.action == "raise"
            elif o.to_call > 0 and not allin_facing:
                c["faced_bet"] += 1
                c["folded_bet"] += act.action == "fold"
            if o.to_call > 0 and allin_facing and not pre:
                c["faced_allin"] += 1
                c["folded_allin"] += act.action == "fold"
            hand.act(s, act.action, getattr(act, "amount", 0) or 0)
        c["hands"] += n
        c["vpip"] += len(entered)
        c["pfr"] += len(raised)
    ms = 1000 * (time.perf_counter() - t) / max(1, c["decisions"])
    pct = lambda a, b: 100.0 * c[a] / max(1, c[b])  # noqa: E731
    return (f"{hands} hands, {c['decisions']} decisions, {ms:.2f} ms per decision: VPIP {pct('vpip', 'hands'):.0f}%, "
            f"PFR {pct('pfr', 'hands'):.0f}%, 3-bet {pct('threebets', 'threebet_chances'):.0f}%, "
            f"fold to a postflop bet {pct('folded_bet', 'faced_bet'):.0f}% ({c['faced_bet']}), "
            f"fold to a postflop all-in {pct('folded_allin', 'faced_allin'):.0f}% ({c['faced_allin']})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("pt")
    e.add_argument("npz")
    s = sub.add_parser("stats")
    s.add_argument("npz")
    s.add_argument("--hands", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.pt, args.npz)
        print(f"wrote {args.npz}")
    else:
        print(stats(args.npz, args.hands, args.seed))


if __name__ == "__main__":
    main()
