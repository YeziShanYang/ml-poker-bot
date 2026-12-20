# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit P(everyone folds) to our unopened-pot raises, with a calibration table.

Each of our first raises in an unraised preflop pot is one example: did it win the pot
with no caller? Features describe our three cards (with the same score function the bot
uses live), the open size, the pot, stack depths and the table. Logistic regression by
Adam, with the hand-score coefficient constrained to be non-negative.

The bot does not trust the raw probability: predictions are binned in tenths on the
held-out tables, and each bin stores the Wilson 95% lower bound of its observed fold-out
rate. Live, P(all fold) is the minimum of the model and its bin's lower bound.

Used live by `bot/pokerbot/preflop/responses.py::open_fold_probability`.

Usage: python training/fit_open_fold_model.py DOWNLOAD [--out bot/models/open_fold_model.json]
"""

import argparse
import json
import math

import numpy as np

from common import MODELS, adam, is_heldout, read_tables, sigmoid, write_json

from pokerbot.cards import VALUE
from pokerbot.preflop.strength import best_pair_score

FEATURE_NAMES = ["bias", "current_3card_score", "aces/3", "kings/3", "opponents/7", "log1p(added/bb)/3",
                 "log1p(pot/bb)/3", "log1p(stack/bb)/5", "hero_bet/bb", "limper_fraction",
                 "short_opponent_fraction"]


def examples(path):
    train, test = [], []
    for index, table, you in read_tables(path):
        hero = you["seat"]
        target = test if is_heldout(index) else train
        for hand, cards in zip(table["hands"], you["cards"]):
            if not cards:
                continue
            stacks = hand["stacks_before"][:]
            bets = [0] * len(stacks)
            active = {s for s, v in enumerate(stacks) if v > 0}
            voluntary = set()
            pot = 0
            raised = False
            x = None
            called = False
            won = False
            bb = hand["blinds"][1]
            for e in hand["events"]:
                kind = e["kind"]
                s = e.get("seat")
                amount = e.get("amount", 0)
                if kind == "board":
                    break
                if x is not None and s != hero and kind in ("call", "raise"):
                    called = True
                if x is not None and kind == "win" and s == hero:
                    won = True
                if s is None:
                    continue
                if s == hero and kind == "raise" and not raised:
                    opponents = [p for p in active if p != hero]
                    if opponents and all(stacks[p] > 0 for p in opponents):
                        values = [VALUE[c] for c in cards]
                        added = amount - bets[hero]
                        x = [1., best_pair_score(cards), values.count(14) / 3, values.count(13) / 3,
                             len(opponents) / 7, math.log1p(added / bb) / 3, math.log1p(pot / bb) / 3,
                             math.log1p(stacks[hero] / bb) / 5, bets[hero] / bb,
                             sum(p in voluntary for p in opponents) / len(opponents),
                             sum(stacks[p] < 8 * bb for p in opponents) / len(opponents)]
                if kind == "fold":
                    active.discard(s)
                if kind in ("call", "raise"):
                    voluntary.add(s)
                if kind == "raise":
                    raised = True
                if kind in ("ante", "blind", "call", "raise"):
                    cost = amount - bets[s] if kind == "raise" else amount
                    stacks[s] = max(0, stacks[s] - cost)
                    pot += cost
                    if kind != "ante":
                        bets[s] += cost
            if x is not None:
                target.append((x, int(won and not called)))
        if index % 1000 == 0:
            print(index, "tables", len(train) + len(test), "raises", flush=True)
    return train, test


def wilson_lower(successes, n, z=1.96):
    if not n:
        return 0.
    rate = successes / n
    return (rate + z * z / (2 * n) - z * ((rate * (1 - rate) + z * z / (4 * n)) / n) ** .5) / (1 + z * z / n)


def fit(train, test):
    x = np.array([a for a, _ in train])
    y = np.array([b for _, b in train])
    xt = np.array([a for a, _ in test])
    yt = np.array([b for _, b in test])

    def gradient(w, _step):
        return x.T @ (sigmoid(x @ w) - y) / len(y) + 1e-4 * w

    def project(w):
        w[1] = max(0., w[1])  # a stronger hand never makes a fold-out less likely
        return w

    w = adam(gradient, np.zeros(x.shape[1]), steps=1800, lr=.025, project=project)
    p = sigmoid(xt @ w)
    bins = []
    for b in range(10):
        mask = (p >= b / 10) & (p < (b + 1) / 10)
        n = int(mask.sum())
        successes = int(yt[mask].sum())
        bins.append({"n": n, "success": successes, "lower": wilson_lower(successes, n)})
    prior = float(y.mean())
    loss = float(-(yt * np.log(np.clip(p, 1e-8, 1)) + (1 - yt) * np.log(np.clip(1 - p, 1e-8, 1))).mean())
    base = float(-(yt * np.log(prior) + (1 - yt) * np.log(1 - prior)).mean())
    return {"weights": w.tolist(), "bins": bins, "train": len(y), "heldout": len(yt), "log_loss": loss,
            "constant_log_loss": base, "observed_raise_score_min": float(x[:, 1].min()),
            "feature_names": FEATURE_NAMES,
            "optimizer": "Projected Adam; current-card-score coefficient nonnegative. Whole-table holdout."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("download")
    parser.add_argument("--out", default=str(MODELS / "open_fold_model.json"))
    args = parser.parse_args()
    result = fit(*examples(args.download))
    print(json.dumps({k: v for k, v in result.items() if k not in ("weights", "bins")}, indent=2))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
