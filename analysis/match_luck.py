# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How much of a heads-up result was luck, and how strong are the players once it is taken out?

Replays show both players' cards. Given both hands, the next card changes a player's chance to win the pot by zero on
average, whatever anyone did before it, and so do the hole cards before they are dealt. So

    luck = sum over deals of weight x pot x (equity after the deal - equity before)

plus the same for the hole cards, has mean zero for every player, and *won - luck* has the same average as *won* with
much less noise (a control variate, as in MIVAT, White and Bowling 2009, and AIVAT, Burch et al. 2018). After an all-in
the weight is exactly 1. The other weights (`WEIGHTS`) were fitted once on recorded hands, by least squares, and depend
only on stack depth, street and stacks left over the pot, never on who plays. Chips turn into match wins as the share
of all chips in play. Checks on later matches: analysis/README.md.

This is the library; `analysis/analyze.py` is the program.
"""

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(HOLDEM / "bot"), str(HOLDEM)) if p not in sys.path]

from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402

DEPTHS = (8, 15, 30, 60)  # effective stack in big blinds
SPRS = (0.5, 1, 2, 4, 8)  # chips the shorter stack has left over the pot, when the card is dealt
STREETS = ("flop", "turn", "river")
DEALT = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}
SAMPLES = 1000  # runouts for equity before the flop
N_HOLE = 3 * (len(DEPTHS) + 1)
N_FEATURES = N_HOLE + len(STREETS) * (len(SPRS) + 1)
WEIGHTS = (  # hole cards, a row for each stack depth: own hand, other hand, one against the other
    1.85, -0.90, 1.01,
    0.75, -0.98, 3.38,
    -0.21, -0.68, 5.23,
    -0.98, 0.25, 7.18,
    -1.64, 1.66, 10.23,
    # flop, turn, river, a row each, by stacks left over the pot
    1.30, 1.99, 2.20, 2.47, 2.76, 3.19,
    1.31, 1.69, 2.12, 2.50, 2.53, 2.36,
    1.22, 1.53, 1.75, 1.81, 1.65, 1.55,
)
NOISE = 0.095  # variance of *won - luck* around the chance of winning, 4,458 recorded matches (0.25 for *won*)
LUCK = 0.37  # usual size of the luck in one match, in match wins, in the same matches
PRIOR_SD = 0.6  # spread of true strength between bots, in log-odds
_VS_RANDOM = None


def vs_random():
    """Equity of each of the 169 starting hands against a random one, minus the mean over all deals."""
    global _VS_RANDOM
    if _VS_RANDOM is None:
        table = np.load(HOLDEM / "bot" / "models" / "tables.npz")["preflop_equity"][:, 0].astype(float)
        deals = np.bincount([C.hand_class(a, b) for a, b in combinations(range(52), 2)], minlength=169)
        _VS_RANDOM = table - (table * deals).sum() / deals.sum()
    return _VS_RANDOM


def equity(a, b, board, rng, samples=SAMPLES):
    """Pot share of hand `a` against `b`: exact from the flop on, sampled before it."""
    known = set(a) | set(b) | set(board)
    missing = 5 - len(board)
    if missing == 5:
        run = E.sample_cards(rng, known, 5, samples)
    else:
        rest = [c for c in range(52) if c not in known]
        run = np.array(list(combinations(rest, missing)), dtype=np.int64).reshape(-1 if missing else 1, missing)
    fixed = np.broadcast_to(np.array(board, dtype=np.int64), (len(run), len(board)))
    va, vb = (E.evaluate(np.concatenate([np.broadcast_to(np.array(h), (len(run), 2)), fixed, run], axis=1)) for h in (a, b))
    return float((va > vb).mean() + 0.5 * (va == vb).mean())


def hand_terms(r, rng):
    """(features, exact all-in luck, result) of a finished hand, in chips and from the dealer's side.

    None if the chips do not add up. `r` is a record of `chipzen_clone.parse_match`."""
    d = int(r["dealer"])
    o = 1 - d
    start, bb = r["start"], r["bb"]
    put, bet, phase = [0, 0], [0, 0], "preflop"
    at = {}  # street -> what each player had put in when it was dealt
    for e in r["history"]:
        if e["phase"] != phase:
            put, bet, phase = [put[0] + bet[0], put[1] + bet[1]], [0, 0], e["phase"]
            at[phase] = list(put)
        s, a = int(e["seat"]), e["action"]
        if a == "raise":
            bet[s] = int(e["amount"])
        elif a not in ("check", "fold"):
            bet[s] += int(e["amount"])
    put = [put[0] + bet[0], put[1] + bet[1]]
    matched, result = min(put), r["end"][d] - start[d]
    folded = r["history"][-1]["action"] == "fold"
    last = DEALT[phase] if folded else 5
    if any(put[s] > start[s] for s in (0, 1)) or r["end"][0] + r["end"][1] != start[0] + start[1]:
        return None
    if abs(result) not in ((matched,) if folded else (matched, 0)):
        return None
    hole = {int(s): tuple(int(c) for c in cards) for s, cards in r["hole"].items()}
    board = [int(c) for c in r["full_board"]]
    x, sure = np.zeros(N_FEATURES), 0.0
    eq = equity(hole[d], hole[o], [], rng)
    k = 3 * int(np.searchsorted(DEPTHS, min(start) / bb, side="right"))
    g = vs_random()
    x[k:k + 3] = bb * g[C.hand_class(*hole[d])], bb * g[C.hand_class(*hole[o])], bb * (eq - 0.5)
    for i, street in enumerate(STREETS):
        n = DEALT[street]
        if n > last:
            break
        now = equity(hole[d], hole[o], board[:n], rng)
        change, eq = now - eq, now
        if street in at:  # there was betting on it: not all in yet
            pot = 2 * min(at[street])
            left = min(start[s] - at[street][s] for s in (0, 1))
            x[N_HOLE + i * (len(SPRS) + 1) + int(np.searchsorted(SPRS, left / pot, side="right"))] = pot * change
        else:
            sure += 2 * matched * change
    return x, sure, result


def total(records, terms):
    """One match from seat 0's side, over all chips in play: (features, all-in luck, share of the chips at the end).

    `terms` are the `hand_terms` of its records; hands without any (None) are skipped."""
    x, sure, share = np.zeros(N_FEATURES), 0.0, 0.5
    chips = sum(records[0]["start"])
    for r, t in zip(records, terms):
        if t is not None:
            side = (1 if r["dealer"] == 0 else -1) / chips
            x += side * t[0]
            sure += side * t[1]
            share += side * t[2]
    return x, sure, share


def fit(x, y):
    """Least-squares weights for hand results `y` (all-in luck already taken out) on features `x`."""
    scale = np.sqrt((x ** 2).mean(0)) + 1e-9
    z = x / scale
    return np.linalg.solve(z.T @ z + 1e-6 * len(y) * np.eye(z.shape[1]), z.T @ y) / scale


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def rate(a, b, score, n, prior_sd=PRIOR_SD, noise=None):
    """Strengths (log-odds, 0 = average) from `score` of bot `a[i]` against `b[i]`, and their covariance.

    `score` is 1 or 0 for a win or a loss; with luck taken out it can lie outside. `noise` is the variance of a score
    around its chance; None means plain wins, p(1 - p)."""
    r = np.zeros(n)
    for _ in range(60):
        p = sigmoid(r[a] - r[b])
        v = p * (1 - p)
        w = np.ones(len(a)) if noise is None else v / noise  # weight of the score equation (quasi-likelihood)
        g = np.bincount(a, w * (score - p), n) - np.bincount(b, w * (score - p), n) - r / prior_sd ** 2
        h = np.eye(n) / prior_sd ** 2
        np.add.at(h, (a, a), w * v)
        np.add.at(h, (b, b), w * v)
        np.add.at(h, (a, b), -w * v)
        np.add.at(h, (b, a), -w * v)
        step = np.linalg.solve(h, g)
        r += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-6:
            break
    return r, np.linalg.inv(h)


def lucks(matches):
    """Luck of seat 0 in each match, in match wins (0.25 = a quarter of a win)."""
    return np.array([m["x"] @ np.array(WEIGHTS) + m["sure"] for m in matches])


def table(matches, luck, prior_sd=PRIOR_SD):
    """One row a bot: wins, luck, wins without luck, and strength against an average bot of these matches."""
    ids = sorted({b for m in matches for b in m["bots"]})
    ix = {b: i for i, b in enumerate(ids)}
    a, b = (np.array([ix[m["bots"][s]] for m in matches]) for s in (0, 1))
    won = np.array([m["won"] for m in matches])
    adjusted = won - luck
    r, cov = rate(a, b, adjusted, len(ids), prior_sd, NOISE)
    name = {}
    for m in matches:
        name.update(zip(m["bots"], m["names"]))
    shared = Counter(name.values())
    for bot, q in name.items():
        if shared[q] > 1:
            tag = "older upload" if bot.endswith(":old") else "no id" if bot.startswith("name:") else bot[:4]
            name[bot] = f"{q} ({tag})"
    rows = []
    for i, bot in enumerate(ids):
        w = np.concatenate([won[a == i], 1 - won[b == i]])
        k = np.concatenate([luck[a == i], -luck[b == i]])
        n, adj, sd = len(w), w - k, np.sqrt(cov[i, i])
        half = 1.96 * np.sqrt(NOISE / n)
        rows.append({"bot": bot, "name": name[bot], "matches": n, "wins": int(w.sum()), "luck": float(k.sum()),
                     "luck_sd": float(np.sqrt((luck ** 2).mean() * n)), "won": w.mean(), "adjusted": adj.mean(), "half": half,
                     "strength": float(sigmoid(r[i])), "low": float(sigmoid(r[i] - 1.96 * sd)), "high": float(sigmoid(r[i] + 1.96 * sd)),
                     "rating": float(r[i])})
    return sorted(rows, key=lambda q: -q["rating"])
