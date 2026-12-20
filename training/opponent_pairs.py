# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Paired-opponent test for the opponent model (`training/train_opponent.py`).

Two population players share every parameter except `read`, how much our bet size
narrows their read of our range, and the calling margin: the size reader (read 1.0)
folds far more to large bets than to small ones; the size-blind player (read 0.0) needs
more equity to call (margin 0.22 against 0.01), which matches its overall fold-to-bet
rate and other tracked statistics to the size reader's, but folds to every size at
similar rates. The
learner (v6 heads-up) plays heads-up sessions against each. For decisions after n
hands against the opponent, a logistic regression tells the two apart from (a) the
tracked statistics the policy reads today (the averaged tendency row and the opponent's
seat row) and (b) the opponent model's state, on sessions held out of the fit. The
reply head's predicted fold rate to our small and large bets is compared with the
observed rate for each player.

    python training/opponent_pairs.py --model training/runs/opponent_pilot/opponent.npz \
        --out training/runs/opponent_pilot/pairs.txt
"""

import argparse
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe.features import SEATS_START  # noqa: E402
from nlhe.opponent_model import OpponentModel, candidate_block, combo_features  # noqa: E402
from training.train_opponent import DEFAULT_POLICY, DEFAULT_RANGE, Groups  # noqa: E402
from training.train_range import build_cfg  # noqa: E402

BASE = dict(open_scale=1.0, limp=0.02, open_bb=2.5, defend_scale=1.0, threebet_scale=1.0, allin_call=0.16,
            pushfold=True, push_bb=12.0, push=0.38, read=0.5, margin=0.01, value=0.62, raise_value=0.82,
            bluff=0.9, cbet=0.55, trap=0.15, size=0.6, polar=0.45, adapt=0.0)
# margin 0.22 brings the size-blind player's tracked fold-to-bet rate to the size reader's (0.41)
PAIRS = {"size_reader": dict(read=1.0), "size_blind": dict(read=0.0, margin=0.22)}


def register(name, changes):
    from field.population import Params, PopBot
    params = replace(Params(**BASE), **changes)
    mod = types.ModuleType(f"field.{name}")
    mod.make = lambda seed=0, **kw: PopBot(params, seed=seed, archetype=name)
    sys.modules[f"field.{name}"] = mod


def generate(name, decisions, seed):
    from training import selfplay as SP
    register(name, PAIRS[name])
    cfg = build_cfg(argparse.Namespace(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                                       agent_bots=name, agent_share=1.0, style_share=0.0, tilt_extreme=0.0,
                                       freezeout=0.6, deep_share=0.5, p_self=0.0, p_pool=0.0, tables=24,
                                       policy_range_model=str(DEFAULT_RANGE)))
    cfg["record_opponent"] = True
    data, _ = SP.rollout((Path(DEFAULT_POLICY).read_bytes(), [], seed, decisions, cfg))
    return data["range"], data["opp_hands"]


def states(model, G):
    """Opponent state for every row (causal mean of earlier hands' vectors)."""
    H, R = G.hands, G.rows
    out = np.zeros((len(R["session"]), model.d_state + 1), dtype=np.float32)
    for g in range(G.n):
        rec = G.hand_order[G.g_start[g]:G.g_end[g]]
        vec = model.encode_hands(H["cards"][rec].astype(np.int64), H["numeric"][rec].astype(np.float32),
                                 H["actions"][rec].astype(np.float32), H["valid"][rec])
        for r in G.rows_of[g]:
            out[r] = model.state(vec[:G.prior[r]])
    return out


def logistic_accuracy(X, y, train, test, steps=400, lr=0.5, l2=1e-3):
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z[train] @ w + b)))
        g = p - y[train]
        w -= lr * (Z[train].T @ g / len(train) + l2 * w)
        b -= lr * g.mean()
    p = 1 / (1 + np.exp(-(Z[test] @ w + b)))
    return float(((p > 0.5) == y[test]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decisions", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=5100)
    ap.add_argument("--data", default=None, help="data file: reused if it exists, else written")
    ap.add_argument("--generate-only", action="store_true")
    args = ap.parse_args()
    from training.selfplay import tables
    from training.train_opponent import load, save
    if args.data and Path(args.data).exists():
        rows, hands = load(args.data)
    else:
        parts = []
        for i, name in enumerate(PAIRS):
            rows, hands = generate(name, args.decisions, args.seed + i)
            hands["session"] = hands["session"] * 2 + i
            rows["session"] = rows["session"] * 2 + i
            parts.append((rows, hands))
        rows = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
        hands = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
        if args.data:
            save(args.data, rows, hands)
    if args.generate_only:
        return
    model = OpponentModel(args.model)
    strength = tables().preflop[C.COMBO_CLASS.astype(np.int64), 0]
    G = Groups(rows, hands)
    y = (rows["session"] % 2).astype(float)  # 1 = size_blind
    S = states(model, G)
    tracked = np.concatenate([rows["numeric"][:, 46:52], rows["numeric"][:, SEATS_START + 8:SEATS_START + 16]],
                             axis=1)  # averaged tendencies and the opponent's own seat statistics
    sessions = np.unique(rows["session"])
    rng = np.random.default_rng(0)
    test_s = set(rng.choice(sessions, len(sessions) // 3, replace=False).tolist())
    is_test = np.array([s in test_s for s in rows["session"]])
    lines = ["Paired opponents: identical parameters except read and margin (size_reader 1.0 / 0.01, "
             "size_blind 0.0 / 0.22)", ""]
    for name, i in zip(PAIRS, range(2)):
        m = (rows["session"] % 2) == i
        hm = (hands["session"] % 2) == i
        lines.append(f"{name}: {m.sum()} rows, {hm.sum()} hands, tracked VPIP, PFR, re-raise, aggression, "
                     "fold to bet after 20+ hands: "
                     + ", ".join(f"{v:.3f}" for v in tracked[m & (G.prior >= 20)].mean(0)[:5]))
    lines.append("")
    lines.append("Accuracy telling them apart on held-out sessions, rows after at least n hands:")
    lines.append(f"{'n':>5s} {'rows':>7s} {'tracked statistics':>20s} {'opponent state':>16s}")
    for n in (1, 5, 10, 20, 50):
        sel = G.prior >= n
        train = np.nonzero(sel & ~is_test)[0]
        test = np.nonzero(sel & is_test)[0]
        if len(test) < 50 or len(np.unique(y[train])) < 2:
            continue
        lines.append(f"{n:5d} {len(test):7d} {logistic_accuracy(tracked, y, train, test):20.3f} "
                     f"{logistic_accuracy(S, y, train, test):16.3f}")
    # reply head: predicted and observed fold rate to our small and large bets, after 20+ hands
    lines.append("")
    lines.append("Fold rate to our bets after 20+ hands: observed, predicted with the state, predicted with an "
                 "empty state")
    has = (rows["response"] >= 0) & (G.prior >= 20)
    for name, i in zip(PAIRS, range(2)):
        for label, acts in (("small (0.33 pot)", [2]), ("large (1.25 pot, 2x, all in)", [4, 5, 6])):
            m = np.nonzero(has & ((rows["session"] % 2) == i) & np.isin(rows["our_action"], acts))[0]
            if len(m) < 20:
                continue
            pf, pe = [], []
            for k in range(0, len(m), 64):
                r = m[k:k + 64]
                args_ = (rows["cards_s"][r].astype(np.int64), rows["numeric"][r].astype(np.float32),
                         rows["actions"][r].astype(np.float32), rows["action_valid"][r], rows["target_flags"][r],
                         rows["target"][r].astype(np.float32))
                feats = combo_features(rows["cards_s"][r], rows["buckets"][r], strength)
                cand = candidate_block(rows["numeric"][r].astype(np.float32))
                for st, acc in ((S[r], pf), (np.zeros_like(S[r]), pe)):
                    logits, z = model.forward(*args_, st, feats)
                    blocked = np.zeros_like(logits, dtype=bool)
                    used = np.concatenate([args_[0], rows["hero_s"][r].astype(np.int64)], axis=1)
                    for s in range(used.shape[1]):
                        c = used[:, s]
                        ok = c < 52
                        blocked[ok] |= C.CARD_IN_COMBO[c[ok]]
                    lg = np.where(blocked, -np.inf, logits)
                    p = np.exp(lg - lg.max(1, keepdims=True))
                    p /= p.sum(1, keepdims=True)
                    resp = model.response(z, cand, feats)
                    a = rows["our_action"][r]
                    q = np.exp(resp - resp.max(-1, keepdims=True))
                    q /= q.sum(-1, keepdims=True)
                    acc.extend((p * q[np.arange(len(r)), :, a, 0]).sum(1).tolist())
            obs = float((rows["response"][m] == 0).mean())
            lines.append(f"  {name:12s} {label:30s} n={len(m):5d} observed {obs:.3f}  state {np.mean(pf):.3f}  "
                         f"empty {np.mean(pe):.3f}")
    text = "\n".join(lines)
    Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
