# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Predict real players' actions and hole cards from the PHH rows of `phh_data.py`.

The model is the range transformer (`model_torch.RangeTransformer`: policy tokens with
a flag on the target's actions, target facts) on the public view of a decision, with
two outputs:

- an action head: the distribution over the bot's six actions, masked to the legal
  ones, trained on every row;
- a range head conditioned on the action taken (an embedding of the action added
  before the output layer): the actor's hole cards given the public state and what
  they did, trained on rows where the cards are known.

Known cards are biased. In the HandHQ hands a player's cards are known only when they
were shown down, so hands that ended with a fold (most bluffs that worked, most weak
hands that gave up) are missing, and shown hands lean strong. The Pluribus hands show
every player's cards and are unbiased but small (10,000 hands, five professionals and
Pluribus, 100 big blinds, 6 seats). The report separates the two.

The converter keeps rows at different rates (every decision that starts a tracked line,
`--keep-known` of decisions whose actor showed down, `--keep-unknown` of the rest), and
an actor who showed down never folded in that hand. Every loss, baseline and rate here
is weighted by 1 / keep probability, so the rows stand for all decisions again; without
the weights, folds are badly under-counted (facing a postflop bet: 21% unweighted, 52%
weighted).

Splits keep each hand's rows together (by hand id): 80% train, 10% validation for
early stopping, 10% test. The report gives held-out log loss against baselines (uniform
over legal actions; action frequencies by street, facing a bet, raises this street and
players dealt; uniform over unblocked combos; class frequencies by street and action)
and compares real players with what the bot assumes:

- folds facing an all-in against `nlhe.tournament.fold_probability` with the tracker's
  prior rates (an opponent the bot has no record of);
- folds facing a postflop bet against the tracker's prior fold-to-bet rate;
- the strength of tracked lines (preflop 4-bets, river third barrels) against the bot's
  range model read, alone and with the live 4-bet prior.

    python training/train_predictor.py --data runs/phh/shards --out runs/phh/predictor \
        --torch-threads 16
"""

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402
from nlhe.features import F_STATE, NO_CARD  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.tournament import MAX_FOLD  # noqa: E402
from training.model_torch import RANGE_ACTION_FEATURES, RangeTransformer  # noqa: E402

ACTION_NAMES = ("fold", "check/call", "raise 1/3", "raise 3/4", "raise 5/4", "all-in")
ROW_KEYS = ("cards", "numeric", "actions", "action_valid", "legal", "target_flags", "target", "act",
            "combo", "known", "street", "n_players", "site", "to_call_bb", "pot_bb", "facing_allin",
            "raised_pre", "raises_street", "hand", "line")
EV_KEYS = ("ev_kind", "ev_row", "ev_known", "ev_strong", "ev_site", "ev_read_share", "ev_read_share_prior")
PLURIBUS = 6
CLASS_SIZE = np.bincount(C.COMBO_CLASS, minlength=169).astype(np.float64)
QQ_AK = None


class Predictor(RangeTransformer):
    def __init__(self, n_actions=6, **kw):
        super().__init__(**kw)
        head = self.cfg["head"]
        self.cfg["n_actions"] = n_actions  # the rows' action set (phh_data.PHH_ACTIONS)
        self.action_head = nn.Linear(head, n_actions)
        self.act_cond = nn.Embedding(n_actions, head)
        nn.init.zeros_(self.act_cond.weight)
        incidence = np.zeros((53, C.N_COMBOS), dtype=bool)
        incidence[:52] = C.CARD_IN_COMBO
        self.register_buffer("incidence", torch.as_tensor(incidence), persistent=False)

    def trunk(self, cards, numeric, actions, action_valid, target_flags, target):
        B = cards.shape[0]
        numeric = torch.cat([numeric[:, :self.n_numeric], target], dim=1)
        used = max(1, int(action_valid.sum(dim=1).max())) if B else 1
        actions = torch.cat([actions[:, :used, :RANGE_ACTION_FEATURES], target_flags[:, :used, None].float()],
                            dim=2)
        action_valid = action_valid[:, :used]
        x = torch.cat([self.state_in(numeric)[:, None], self.card_emb(cards), self.act_in(actions)], dim=1)
        T = x.shape[1]
        x = x + self.kind_emb(self.token_kinds[:T])[None] + self.pos_emb[None, :T]
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=cards.device), cards != NO_CARD,
                           action_valid], dim=1)
        neg = torch.where(valid, 0.0, -1e9)[:, None, None, :]
        for block in self.blocks:
            x = block(x, neg)
        s = self.lnf(x[:, 0])
        return Fn.gelu(self.head(torch.cat([s, numeric], dim=-1)), approximate="tanh")

    def forward(self, cards, numeric, actions, action_valid, target_flags, target, legal, act):
        z = self.trunk(cards, numeric, actions, action_valid, target_flags, target)
        logits = self.action_head(z).masked_fill(~legal, -1e9)
        out = self.range(z + self.act_cond(act))
        combo = out[:, self.combo_a] + out[:, self.combo_b] + out[:, self.combo_cls]
        blocked = self.incidence[cards[:, 2:].long()].any(dim=1)
        return logits, combo.masked_fill(blocked, -1e9)


def load(data_dir, max_rows=0):
    files = sorted(glob.glob(str(Path(data_dir) / "shard_*.npz")))
    parts, evs, offset = {k: [] for k in ROW_KEYS}, {k: [] for k in EV_KEYS}, 0
    for f in files:
        d = np.load(f)
        n = len(d["act"])
        for k in ROW_KEYS:
            parts[k].append(d[k])
        for k in EV_KEYS:
            v = d[k].astype(np.float64)
            evs[k].append(v + offset if k == "ev_row" else v)
        offset += n
        if max_rows and offset >= max_rows:
            break
    data = {k: np.concatenate(v) for k, v in parts.items()}
    data.update({k: np.concatenate(v) for k, v in evs.items()})
    data["cards"] = data["cards"].astype(np.int64)
    return data


def splits(data):
    h = (data["hand"].astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32) % np.uint64(10)
    return {"train": np.nonzero(h >= 2)[0], "val": np.nonzero(h == 1)[0], "test": np.nonzero(h == 0)[0]}


def batch(data, idx):
    t = torch.as_tensor
    return (t(data["cards"][idx]), t(data["numeric"][idx]), t(data["actions"][idx].astype(np.float32)),
            t(data["action_valid"][idx]), t(data["target_flags"][idx]), t(data["target"][idx]),
            t(data["legal"][idx]), t(data["act"][idx]), t(data["combo"][idx]))


def sample_weights(data, keep_known, keep_unknown, keep_pluribus):
    """1 / the converter's keep probability for each row.

    `phh_data.py` keeps every decision that starts a tracked line, and otherwise keeps a
    decision with one probability when the actor's cards are known (they reached
    showdown, so they never folded in that hand) and a much lower one when they are not.
    Unweighted, folds are badly under-represented; these weights undo the sampling."""
    plur = data["site"] == PLURIBUS
    known = data["known"].astype(bool)
    keep = np.where(data["line"] >= 0, 1.0,
                    np.where(plur, keep_pluribus, np.where(known, keep_known, keep_unknown)))
    return (1.0 / keep).astype(np.float32)


def wmean(x, w, sel=None):
    """Weighted mean of x (ignoring NaN), optionally over a boolean selection."""
    x, w = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    m = ~np.isnan(x) if sel is None else (sel & ~np.isnan(x))
    return float((x[m] * w[m]).sum() / w[m].sum()) if m.any() else float("nan")


def losses(model, b, range_weight, w=None):
    cards, numeric, actions, valid, flags, target, legal, act, combo = b
    logits, combo_logits = model(cards, numeric, actions, valid, flags, target, legal, act)
    la = Fn.cross_entropy(logits, act, reduction="none")
    if w is None:
        w = torch.ones_like(la)
    known = combo >= 0
    lr = torch.zeros_like(la)
    if known.any():
        lr[known] = Fn.cross_entropy(combo_logits[known], combo[known], reduction="none")
    range_term = (lr * w)[known].sum() / w[known].sum() if known.any() else lr.sum()
    loss = (la * w).sum() / w.sum() + range_weight * range_term
    return loss, la, lr, known


def evaluate(model, data, idx, chunk=4096):
    """Per-row action and range losses, P(fold) and the action-conditioned range for event rows."""
    model.eval()
    la_all, lr_all, pfold = np.zeros(len(idx)), np.full(len(idx), np.nan), np.zeros(len(idx))
    with torch.no_grad():
        for s in range(0, len(idx), chunk):
            b = batch(data, idx[s:s + chunk])
            _, la, lr, known = losses(model, b, 1.0)
            logits, _ = model(*b[:8])
            la_all[s:s + chunk] = la.numpy()
            lr_np = lr.numpy()
            k = known.numpy()
            lr_all[s:s + chunk][k] = lr_np[k]
            pfold[s:s + chunk] = torch.softmax(logits, dim=1)[:, 0].numpy()
    model.train()
    return la_all, lr_all, pfold


def range_probs(model, data, rows, chunk=2048):
    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            b = batch(data, rows[s:s + chunk])
            _, combo = model(*b[:8])
            out.append(torch.softmax(combo, dim=1).numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, C.N_COMBOS))


def train(data, sp, args):
    torch.manual_seed(args.seed)
    model = Predictor(d=args.d, layers=args.layers, head=args.head, dropout=0.1, n_numeric=F_STATE,
                      n_actions=int(data["legal"].shape[1]))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    train_idx, val_idx = sp["train"], sp["val"]
    best, best_state, bad = np.inf, None, 0
    steps_per_epoch = max(1, len(train_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    for epoch in range(args.epochs):
        start = time.time()
        perm = rng.permutation(train_idx)
        total = 0.0
        for i in range(steps_per_epoch):
            idx = np.sort(perm[i * args.batch:(i + 1) * args.batch])
            loss, _, _, _ = losses(model, batch(data, idx), args.range_weight, torch.as_tensor(data["w"][idx]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss)
        la, lr, _ = evaluate(model, data, val_idx)
        wv = data["w"][val_idx]
        val_a, val_r = wmean(la, wv), wmean(lr, wv)
        val = val_a + args.range_weight * val_r
        print(f"epoch {epoch + 1}: train {total / steps_per_epoch:.4f}, val action {val_a:.4f}, "
              f"val range {val_r:.4f} ({time.time() - start:.0f} s)", flush=True)
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 2:
                break
    model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------- baselines
def _action_key(data, idx):
    street = data["street"][idx]
    facing = (data["to_call_bb"][idx] > 0).astype(np.int64)
    raises = np.minimum(data["raises_street"][idx], 3)
    n = data["n_players"][idx]
    players = np.where(n == 2, 0, np.where(n <= 4, 1, 2))
    return ((street * 2 + facing) * 4 + raises) * 3 + players


def action_baselines(data, sp):
    tr, te = sp["train"], sp["test"]
    counts = np.ones((4 * 2 * 4 * 3, data["legal"].shape[1]))
    np.add.at(counts, (_action_key(data, tr), data["act"][tr]), data["w"][tr])
    legal = data["legal"][te]
    p = counts[_action_key(data, te)] * legal
    p /= p.sum(1, keepdims=True)
    act = data["act"][te]
    freq = -np.log(p[np.arange(len(te)), act])
    uniform = np.log(legal.sum(1))
    return uniform, freq


def range_baselines(data, sp, chunk=4096):
    tr = sp["train"][data["combo"][sp["train"]] >= 0]
    te = sp["test"][data["combo"][sp["test"]] >= 0]
    freq = np.ones((4, data["legal"].shape[1], 169))
    np.add.at(freq, (data["street"][tr], data["act"][tr], C.COMBO_CLASS[data["combo"][tr]]), data["w"][tr])
    per_combo = freq / CLASS_SIZE  # (4, 6, 169) per-combo weight of each class
    uni, fr = np.zeros(len(te)), np.zeros(len(te))
    inc = np.zeros((53, C.N_COMBOS), dtype=bool)
    inc[:52] = C.CARD_IN_COMBO
    for s in range(0, len(te), chunk):
        rows = te[s:s + chunk]
        blocked = inc[data["cards"][rows, 2:]].any(axis=1)
        live = ~blocked
        uni[s:s + chunk] = np.log(live.sum(1))
        w = per_combo[data["street"][rows], data["act"][rows]][:, C.COMBO_CLASS] * live
        w /= w.sum(1, keepdims=True)
        fr[s:s + chunk] = -np.log(w[np.arange(len(rows)), data["combo"][rows]])
    return te, uni, fr


# ---------------------------------------------------------------- comparisons
def fold_comparisons(data, idx, pfold):
    prior = Tracker().rates(0)  # an opponent with no record: the priors
    fold_pre, fold_post = min(MAX_FOLD, 1.0 - prior[0]), min(MAX_FOLD, prior[4])
    act = data["act"][idx]
    w = data["w"][idx]
    lines = []

    def row(name, m, assumed):
        if m.sum() == 0:
            return
        lines.append(f"| {name} | {m.sum():,} | {100 * wmean(act == 0, w, m):.0f}% | {100 * wmean(pfold, w, m):.0f}% "
                     f"| {assumed} |")
    allin = data["facing_allin"][idx]
    pre = data["street"][idx] == 0
    raised = data["raised_pre"][idx]
    lines.append("| Spot | Rows | Real players fold | Predictor | Bot assumes |")
    lines.append("|---|---|---|---|---|")
    row("All-in, preflop, had not raised", allin & pre & ~raised, f"{100 * fold_pre:.0f}%")
    row("All-in, preflop, had raised", allin & pre & raised, "0%")
    for st, name in ((1, "flop"), (2, "turn"), (3, "river")):
        row(f"All-in, {name}", allin & (data["street"][idx] == st), f"{100 * fold_post:.0f}%")
    bet = (data["to_call_bb"][idx] > 0) & ~allin & ~pre
    row("Postflop bet, not all-in", bet, f"{100 * prior[4]:.0f}% (fold-to-bet prior)")
    return lines


def line_comparisons(model, data):
    global QQ_AK
    rank = C.COMBOS // 4
    hi, lo = rank.max(1), rank.min(1)
    QQ_AK = ((hi == lo) & (hi >= 10)) | ((hi == 12) & (lo == 11))
    kind, rows = data["ev_kind"].astype(int), data["ev_row"].astype(int)
    probs = range_probs(model, data, rows)
    share = np.zeros(len(rows))
    for i, r in enumerate(rows):
        if kind[i] == 0:
            mask = QQ_AK
        else:
            board = [int(c) for c in data["cards"][r, 2:] if c < 52]
            values = E.combo_values(board)
            mask = (values >= 0) & ((values >> 20) >= 2)
        share[i] = probs[i][mask].sum()
    lines = ["| Line | Hands | Real share (cards known) | Bot read | Bot read with v3 4-bet prior | Predictor |",
             "|---|---|---|---|---|---|"]
    for k, name in ((0, "Preflop 4-bet+, 40 bb+ deep: QQ+/AK"), (1, "River third barrel: two pair or better")):
        for src, sm in (("Pluribus (all cards)", data["ev_site"] == PLURIBUS),
                        ("HandHQ, shown down", (data["ev_site"] < PLURIBUS) & (data["ev_strong"] >= 0)),
                        ("HandHQ, all", data["ev_site"] < PLURIBUS)):
            m = (kind == k) & sm
            if m.sum() == 0:
                continue
            known = m & (data["ev_strong"] >= 0)
            real = f"{100 * data['ev_strong'][known].mean():.0f}%" if known.any() else "-"
            lines.append(f"| {name}, {src} | {m.sum():,} | {real} | {100 * np.nanmean(data['ev_read_share'][m]):.0f}% "
                         f"| {100 * np.nanmean(data['ev_read_share_prior'][m]):.0f}% | {100 * share[m].mean():.0f}% |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head", type=int, default=256)
    ap.add_argument("--range-weight", type=float, default=0.5)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--keep-known", type=float, default=0.25, help="as passed to phh_data.py")
    ap.add_argument("--keep-unknown", type=float, default=0.03, help="as passed to phh_data.py")
    ap.add_argument("--keep-pluribus", type=float, default=1.0, help="as passed to phh_data.py")
    args = ap.parse_args()
    torch.set_num_threads(args.torch_threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    data = load(args.data, args.max_rows)
    data["w"] = sample_weights(data, args.keep_known, args.keep_unknown, args.keep_pluribus)
    sp = splits(data)
    print(f"{len(data['act']):,} rows ({data['known'].mean():.0%} with known cards), "
          f"{len(data['ev_kind']):,} tracked lines; loaded in {time.time() - start:.0f} s", flush=True)
    model = train(data, sp, args)
    torch.save({"state": model.state_dict(), "cfg": model.cfg, "args": vars(args)}, out / "predictor.pt")

    te = sp["test"]
    la, lr, pfold = evaluate(model, data, te)
    uni_a, freq_a = action_baselines(data, sp)
    te_k, uni_r, freq_r = range_baselines(data, sp)
    lr_k = lr[data["combo"][te] >= 0]
    plur = data["site"][te] == PLURIBUS
    plur_k = data["site"][te_k] == PLURIBUS

    w_te, w_te_k = data["w"][te], data["w"][te_k]

    def nll(name, x, sel):
        ww = w_te if len(x) == len(te) else w_te_k
        return f"{wmean(x, ww, sel):.3f}" if sel.any() else "-"
    report = ["# PHH predictor", "",
              f"{len(data['act']):,} rows from real hands, {data['known'].mean():.0%} with the actor's cards known; "
              f"test split {len(te):,} rows. Log loss in nats per row, lower is better.", "",
              "## Action prediction (held out)", "",
              "| Model | All | HandHQ | Pluribus |", "|---|---|---|---|"]
    for name, x in (("Uniform over legal actions", uni_a), ("Frequencies by spot", freq_a), ("Predictor", la)):
        report.append(f"| {name} | {wmean(x, w_te):.3f} | {nll(name, x, ~plur)} | {nll(name, x, plur)} |")
    report += ["", "## Hole cards given the action (held out, rows with known cards)", "",
               "| Model | All | HandHQ (shown down) | Pluribus (all cards) |", "|---|---|---|---|"]
    for name, x in (("Uniform over unblocked combos", uni_r), ("Class frequencies by street and action", freq_r),
                    ("Predictor", lr_k)):
        report.append(f"| {name} | {wmean(x, w_te_k):.3f} | {nll(name, x, ~plur_k)} | {nll(name, x, plur_k)} |")
    report += ["", "## Folds: real players against the bot's assumptions (test split)", ""]
    report += fold_comparisons(data, te, pfold)
    report += ["", "## Strength of aggressive lines (all tracked lines)", ""]
    report += line_comparisons(model, data)
    report += ["", "HandHQ cards are known only at showdown, so the HandHQ real shares lean strong (bluffs "
               "that won without a showdown are missing). Pluribus shows every hand, so its real shares are "
               "unbiased, though they describe one bot and five professionals at 100 big blinds.", "",
               f"Total time {time.time() - start:.0f} s."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
