# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fit the postflop fold/call/raise model with opponents' hidden cards integrated out.

After the flop every player has exposed one card and holds one hidden card. For each
opponent decision (fold, check/call or bet/raise) we know the board, the price and the
exposed card, but the hidden card only if it was later shown at showdown. The model is a
multinomial logistic regression p(action | features(hidden, exposed, situation)); when
the hidden card is unknown, the likelihood of the observed action is the average over
every card it could be (the cards we cannot see):

    log L = sum_decisions log( mean_{h in candidates} p(action | x_h) )

The gradient of that marginal log-likelihood weights each candidate by its posterior
responsibility p(action | x_h) / sum_h' p(action | x_h'), the E-step of EM, so the fit
learns what hidden cards make each action likely without ever seeing most of them.
Optimized with minibatch Adam; fold is the reference class, and sign constraints keep
the model monotone (more strength or draws never reduce continuing; a higher price never
increases it). Evaluated on whole held-out tables against class priors.

The same `features` function is used live by `bot/pokerbot/postflop/value_engine.py`
(posterior weights for sampled hidden cards) and `river.py` (exact river enumeration).

Usage: python training/fit_response_model.py DOWNLOAD [--tables 2000] [--out bot/models/response_model.json]
"""

import argparse
import json
import random

import numpy as np

from common import MODELS, adam, is_heldout, read_tables, write_json

from pokerbot.cards import DECK
from pokerbot.postflop.features import FEATURE_NAMES, board_info, features

SAMPLE_SIZES = (9600, 2400)  # reservoir-sampled decisions kept for train / held out
MONOTONE_UP = [1, 4, 5]      # strength, flush draw, straight outs: never lower continue/raise
MONOTONE_DOWN = [6, 7]       # price / stack, pot odds: never raise continue/raise


def collect(path, tables):
    """Reservoir-sample opponent postflop decisions where the actor has exposed a card."""
    rng = random.Random(8608)
    groups = [[], []]
    seen = [0, 0]
    for index, table, you in read_tables(path, limit=tables):
        hero = you["seat"]
        split = int(is_heldout(index))
        for hand, original in zip(table["hands"], you["cards"]):
            if not original:
                continue
            stack = hand["stacks_before"][:]
            bets = [0] * len(stack)
            active = {s for s, v in enumerate(stack) if v > 0}
            board = []
            shown = {}
            pot = 0
            last_raiser = None
            for e in hand["events"]:
                kind = e["kind"]
                s = e.get("seat")
                amount = e.get("amount", 0)
                if kind == "board":
                    board.extend(e["cards"])
                    bets = [0] * len(stack)
                    last_raiser = None
                    continue
                if kind == "reveal":
                    shown[s] = e["cards"][0]
                if s is None:
                    continue
                if len(board) >= 3 and s != hero and s in shown and kind in ("check", "fold", "call", "raise"):
                    seen[split] += 1
                    pick = rng.randrange(seen[split])
                    limit = SAMPLE_SIZES[split]
                    if len(groups[split]) < limit or pick < limit:
                        dead = set(board + list(original) + list(shown.values()))
                        final = hand["cards"][s]
                        known = next((c for c in final if c != shown[s]), None) if len(final) == 2 else None
                        call = max(bets) - bets[s]
                        label = 0 if kind == "fold" else 2 if kind == "raise" else 1
                        can_raise = stack[s] > call and any(stack[p] > 0 for p in active if p != s)
                        record = (tuple(board), shown[s], tuple(dead), known, stack[s], pot, call, len(active),
                                  label, call > 0, can_raise, shown.get(last_raiser) if call > 0 else None)
                        if len(groups[split]) < limit:
                            groups[split].append(record)
                        else:
                            groups[split][pick] = record
                if kind == "fold":
                    active.discard(s)
                if kind == "raise":
                    last_raiser = s
                if kind in ("ante", "blind", "call", "raise"):
                    cost = amount - bets[s] if kind == "raise" else amount
                    stack[s] = max(0, stack[s] - cost)
                    pot += cost
                    if kind != "ante":
                        bets[s] += cost
        if index % 250 == 0:
            print("tables", index, "observations", seen, flush=True)
    return groups, seen


def arrays(records):
    """Features for every candidate hidden card: (decisions, 52 slots, features) plus a mask."""
    width = len(FEATURE_NAMES)
    x = np.zeros((len(records), 52, width), np.float32)
    mask = np.zeros((len(records), 52), np.float32)
    labels, legal = [], []
    for i, (board, shown, dead, known, stack, pot, call, players, y, can_fold, can_raise, threat) in enumerate(records):
        info = board_info(board)
        candidates = [known] if known else [c for c in DECK if c not in dead]
        for h, c in enumerate(candidates):
            x[i, h] = features(c, shown, info, stack, pot, call, players, threat)
            mask[i, h] = 1.
        labels.append(y)
        legal.append((can_fold, True, can_raise))
    return x, mask, np.array(labels), np.array(legal)


def softmax(x, w, legal):
    z = np.einsum("bhd,dc->bhc", x, w)
    z = np.where(legal[:, None, :], z, -1000)
    z -= z.max(axis=2, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=2, keepdims=True)


def fit(groups, steps=1600, batch=128):
    x, mask, y, legal = arrays(groups[0])
    xt, mt, yt, lt = arrays(groups[1])
    batches = np.random.default_rng(86)

    def gradient(w, _step):
        ix = batches.integers(len(y), size=batch)
        xx, mm, yy, ll = x[ix], mask[ix], y[ix], legal[ix]
        p = softmax(xx, w, ll)
        likelihood = np.take_along_axis(p, yy[:, None, None], axis=2)[:, :, 0] * mm
        responsibility = likelihood / np.maximum(1e-12, likelihood.sum(axis=1, keepdims=True))
        delta = (p - np.eye(3)[yy][:, None, :]) * responsibility[:, :, None]
        return np.einsum("bhd,bhc->dc", xx, delta) / len(ix) + 1e-4 * w

    def project(w):
        w[:, 0] = 0  # fold is the reference class
        w[MONOTONE_UP, 1:] = np.maximum(0, w[MONOTONE_UP, 1:])
        w[MONOTONE_DOWN, 1:] = np.minimum(0, w[MONOTONE_DOWN, 1:])
        return w

    w = adam(gradient, np.zeros((len(FEATURE_NAMES), 3)), steps=steps, lr=.02, project=project)
    p = softmax(xt, w, lt)
    py = np.take_along_axis(p, yt[:, None, None], axis=2)[:, :, 0]
    marginal = (py * mt).sum(axis=1) / mt.sum(axis=1)
    prior = np.bincount(y, minlength=3) / len(y)
    baseline = prior[None, :] * lt
    baseline /= baseline.sum(axis=1, keepdims=True)
    return w, {
        "train": len(y),
        "heldout": len(yt),
        "log_loss": float(-np.log(np.maximum(1e-12, marginal)).mean()),
        "constant_log_loss": float(-np.log(np.maximum(1e-12, baseline[np.arange(len(yt)), yt])).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("download")
    parser.add_argument("--tables", type=int, default=2000)
    parser.add_argument("--out", default=str(MODELS / "response_model.json"))
    args = parser.parse_args()
    groups, seen = collect(args.download, args.tables)
    w, metrics = fit(groups)
    result = {"weights": w.tolist(), **metrics, "observations_seen": seen, "feature_names": list(FEATURE_NAMES),
              "method": "Latent-card fold/call/raise likelihood; integrate unknown hidden cards, condition on "
                        "legally shown cards; projected Adam; whole-table holdout."}
    print(json.dumps({k: v for k, v in result.items() if k != "weights"}, indent=2))
    write_json(args.out, result)


if __name__ == "__main__":
    main()
