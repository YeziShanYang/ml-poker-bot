# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit the tournament model: the chance of winning a heads-up freezeout from its state.

The model is the win probability of a random walk with drift between absorbing
barriers (gambler's ruin):

    W(s) = (1 - exp(-k s)) / (1 - exp(-k))

where s is our share of the chips. W(0) = 0, W(1) = 1, and W rises with s for every
k, so the model is monotone in chip share by construction. k measures our edge
relative to the variance per hand: k = 0 gives W = s (an even match), k > 0 a concave
curve (we are better, so we should avoid risking the stack), k < 0 a convex one.
For a walk with drift mu and variance sigma^2 per hand over T chips, k = 2 mu T /
sigma^2. Both mu and sigma scale with the big blind, so k scales with the total
chips in big blinds; the model is k = (total_bb / 200) g(tendencies), with g linear
or a small MLP of the opponent's standardized tendency features.

With table data (`build_tournament_data.py --seats N`, which has a `players_left`
column) the label is finishing first, s is the share of all chips at the table, and
g also takes the number of players left; the saved model is marked as a table model.

Training data: `build_tournament_data.py`. Matches are split into training and
validation sets (never hands of one match into both). Each match has total weight
one, so long matches do not dominate. Reports validation log loss against W = s and
a single fitted k, a calibration table and the mean k per opponent, and saves
`bot/models/tournament.npz` for `nlhe.tournament.TournamentModel`.

    python training/train_tournament.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HOLDEM = Path(__file__).resolve().parents[1]
REF_TOTAL_BB = 200.0
K_CLIP = 30.0
TENDENCY = ("vpip", "pfr", "reraise", "aggression", "fold_to_bet", "confidence")


def win_prob_torch(share, k):
    k = k.clamp(-K_CLIP, K_CLIP)
    small = k.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(k), k)
    exact = torch.expm1(-safe * share) / torch.expm1(-safe)
    return torch.where(small, share + k * share * (1 - share) / 2, exact)


class EdgeModel(torch.nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.hidden = hidden
        if hidden:
            self.l1 = torch.nn.Linear(n_in, hidden)
            self.l2 = torch.nn.Linear(hidden, 1)
        else:
            self.l1 = torch.nn.Linear(n_in, 1)

    def forward(self, x):
        if self.hidden:
            return self.l2(torch.tanh(self.l1(x)))[:, 0]
        return self.l1(x)[:, 0]


def fit(x, share, scale, y, w, hidden, steps=3000, lr=0.03, l2=1e-4, seed=0):
    torch.manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    model = EdgeModel(x.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        p = win_prob_torch(share, scale * model(x)).clamp(1e-6, 1 - 1e-6)
        loss = -(w * (y * torch.log(p) + (1 - y) * torch.log(1 - p))).sum() / w.sum()
        loss = loss + l2 * sum((q ** 2).sum() for q in model.parameters())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def log_loss(p, y, w):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HOLDEM / "training" / "runs" / "tournament" / "data.npz"))
    ap.add_argument("--out", default=str(HOLDEM / "bot" / "models" / "tournament.npz"))
    ap.add_argument("--hidden", type=int, default=16, help="MLP width for g (0: linear only)")
    ap.add_argument("--val-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = np.load(args.data)
    f, match, y, opp = d["features"], d["match"], d["won"], d["opponent"]
    names = [str(n) for n in d["opponents"]]
    columns = [str(c) for c in d["columns"]]
    table = "players_left" in columns
    inputs = list(TENDENCY) + (["players_left"] if table else [])
    rng = np.random.default_rng(args.seed)
    n_match = int(match.max()) + 1
    val_matches = rng.random(n_match) < args.val_share
    val = val_matches[match]
    counts = np.bincount(match, minlength=n_match).astype(np.float64)
    w = 1.0 / counts[match]
    tend = f[:, [columns.index(c) for c in inputs]].astype(np.float64)
    mean, std = tend[~val].mean(0), tend[~val].std(0) + 1e-6
    x = (tend - mean) / std
    share = f[:, columns.index("share")].astype(np.float64)
    scale = f[:, columns.index("total_bb")].astype(np.float64) / REF_TOTAL_BB
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    tr = ~val
    print(f"{n_match} matches ({int(val_matches.sum())} validation), {len(y)} hands "
          f"({int(val.sum())} validation)")

    results = {}
    p_even = share[val]
    results["W = share (k = 0)"] = (log_loss(p_even, y[val], w[val]), None)
    const = fit(np.zeros((tr.sum(), 1)), T(share[tr]), T(scale[tr]), T(y[tr]), T(w[tr]), hidden=0, l2=0.0)
    k_const = float(const.l1.bias.detach()[0])
    p = win_prob_torch(T(share[val]), T(scale[val]) * k_const).numpy()
    results[f"one k ({k_const:+.2f})"] = (log_loss(p, y[val], w[val]), None)
    models = {"linear": 0}
    if args.hidden:
        models[f"mlp{args.hidden}"] = args.hidden
    for label, hidden in models.items():
        m = fit(x[tr], T(share[tr]), T(scale[tr]), T(y[tr]), T(w[tr]), hidden=hidden, seed=args.seed)
        with torch.no_grad():
            p = win_prob_torch(T(share[val]), T(scale[val]) * m(T(x[val]))).numpy()
        results[label] = (log_loss(p, y[val], w[val]), m)
    print("validation log loss (each match weighted equally):")
    for label, (loss, _) in results.items():
        print(f"  {label:<20} {loss:.4f}")
    best = min((lbl for lbl in models), key=lambda lbl: results[lbl][0])
    model = results[best][1]
    print(f"saving {best}")

    with torch.no_grad():
        k_all = (T(scale) * model(T(x))).numpy()
        p_val = win_prob_torch(T(share[val]), T(k_all[val])).numpy()
    print("\ncalibration on validation hands (deciles of predicted W, match-weighted):")
    print(f"  {'predicted':>10} {'won':>8} {'hands':>7} {'matches':>8}")
    edges = np.quantile(p_val, np.linspace(0, 1, 11))
    yv, wv, mv = y[val], w[val], match[val]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p_val >= lo) & (p_val <= hi)
        if sel.any():
            print(f"  {np.average(p_val[sel], weights=wv[sel]):10.3f} {np.average(yv[sel], weights=wv[sel]):8.3f} "
                  f"{int(sel.sum()):7d} {len(np.unique(mv[sel])):8d}")
    first = np.zeros(n_match)
    first[match] = y
    print("\nmean k by opponent (all hands) and the bot's match win rate:")
    for i, name in enumerate(names):
        sel = opp == i
        if sel.any():
            print(f"  {name:<11} k {np.average(k_all[sel], weights=w[sel]):+6.2f}   "
                  f"won {100 * first[np.unique(match[sel])].mean():5.1f}%")
    if table:
        players = f[:, columns.index("players_left")]
        print("\nby players left (validation hands): mean k, predicted and actual first-place rate")
        for n in np.unique(players):
            sel = val & (players == n)
            if sel.any():
                pv = win_prob_torch(T(share[sel]), T(k_all[sel])).numpy()
                print(f"  {int(n)} left  k {np.average(k_all[sel], weights=w[sel]):+6.2f}   predicted "
                      f"{np.average(pv, weights=w[sel]):.3f}   won {np.average(y[sel], weights=w[sel]):.3f}   "
                      f"even {np.average(share[sel], weights=w[sel]):.3f}   hands {int(sel.sum())}")

    # monotonicity check over a grid (holds by construction for any k)
    grid = torch.linspace(0, 1, 101)
    for k in (-10.0, -1.0, 0.0, 1.0, 10.0, 30.0):
        wv_ = win_prob_torch(grid, torch.full_like(grid, k)).numpy()
        assert np.all(np.diff(wv_) >= -1e-6), k
    print("monotone in chip share: checked on a grid for k from -10 to 30")

    save(model, mean, std, args.out, table=table)
    print(f"saved {args.out}")


def save(model, mean, std, path, table=False):
    """Write the model in the format `nlhe.tournament.TournamentModel` reads."""
    out = {"mean": np.asarray(mean, dtype=np.float64), "std": np.asarray(std, dtype=np.float64),
           "ref_total_bb": np.array(REF_TOTAL_BB), "k_clip": np.array(K_CLIP), "hidden": np.array(model.hidden),
           "table": np.array(bool(table))}
    for name, t in model.state_dict().items():
        out[name.replace(".", "_")] = t.detach().numpy().astype(np.float64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)


if __name__ == "__main__":
    main()
