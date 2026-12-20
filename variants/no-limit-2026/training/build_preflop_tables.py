# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Precompute preflop strength for all 22,100 three-card hands by Monte Carlo.

Three hole cards break hold'em's preflop charts: the hand that matters is whichever two
cards survive the flop discard. For every starting hand (one per suit-isomorphism class)
this deals random heads-up runouts against a random three-card hand, lets both players
keep their best two cards on the flop with the bot's own selection rule, and records the
equity. Hands are then ranked into percentiles, and a 25 x 25 matrix of equity between
percentile buckets is simulated, so the bot can read "equity of my hand against the top
x% of hands" in constant time (`bot/pokerbot/preflop/strength.py::equity_vs_top`).

Output keys: pct (percentile per hand, in itertools.combinations(range(52), 3) order),
eq (equity per hand), B (bucket count), M (bucket-vs-bucket equity).

Usage: python training/build_preflop_tables.py [--samples 1000] [--pair-samples 2000]
                                               [--workers 8] [--out bot/models/preflop_equity.json]
"""

import argparse
import itertools
import random
from multiprocessing import Pool

import eval7

from common import MODELS, write_json

from pokerbot.cards import DECK, EVAL, RANKS
from pokerbot.selection import keep_value

BUCKETS = 25


def class_key(cards):
    """Suit-isomorphism class: ranks, plus which ranks share a suit."""
    ranks = "".join(sorted((c[0] for c in cards), key=RANKS.index, reverse=True))
    suited = ["".join(sorted((c[0] for c in cards if c[1] == s), key=RANKS.index, reverse=True)) for s in "cdhs"]
    return ranks + ":" + ",".join(sorted(g for g in suited if len(g) > 1))


def kept(cards, flop):
    """The two cards the bot keeps on this flop."""
    options = [tuple(c for i, c in enumerate(cards) if i != discard) for discard in range(3)]
    return max(options, key=lambda pair: keep_value(pair, flop))


def showdown(hero, villain, board):
    """1 / 0.5 / 0 for hero winning / tying / losing after both select on the flop."""
    flop = board[:3]
    a = eval7.evaluate([EVAL[c] for c in kept(hero, flop) + board])
    b = eval7.evaluate([EVAL[c] for c in kept(villain, flop) + board])
    return (a > b) + .5 * (a == b)


def hand_equity(job):
    hand, samples, seed = job
    rng = random.Random(seed)
    deck = [c for c in DECK if c not in hand]
    total = 0.
    for _ in range(samples):
        deal = rng.sample(deck, 8)
        total += showdown(hand, tuple(deal[:3]), tuple(deal[3:]))
    return total / samples


MEMBERS = []  # hands in each percentile bucket, shared with worker processes


def _share(members):
    MEMBERS[:] = members


def bucket_equity(job):
    i, j, samples, seed = job
    members = MEMBERS
    rng = random.Random(seed)
    total = 0.
    done = 0
    while done < samples:
        a = members[i][rng.randrange(len(members[i]))]
        b = members[j][rng.randrange(len(members[j]))]
        if set(a) & set(b):
            continue  # the two hands must not share a card
        deck = [c for c in DECK if c not in a and c not in b]
        total += showdown(a, b, tuple(rng.sample(deck, 5)))
        done += 1
    return i, j, total / samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000, help="Runouts per hand class.")
    parser.add_argument("--pair-samples", type=int, default=2000, help="Runouts per bucket pair.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7004)
    parser.add_argument("--out", default=str(MODELS / "preflop_equity.json"))
    args = parser.parse_args()

    hands = list(itertools.combinations(range(52), 3))
    classes = {}
    for combo in hands:
        cards = tuple(DECK[i] for i in combo)
        classes.setdefault(class_key(cards), cards)
    print(len(hands), "hands in", len(classes), "classes", flush=True)
    names = sorted(classes)
    with Pool(args.workers) as pool:
        values = pool.map(hand_equity, [(classes[n], args.samples, args.seed + k) for k, n in enumerate(names)],
                          chunksize=8)
        by_class = dict(zip(names, values))
        equity = [by_class[class_key(tuple(DECK[i] for i in combo))] for combo in hands]

        # Percentile = rank among all hands; isomorphic hands tie, so break ties at random.
        rng = random.Random(args.seed)
        order = sorted(range(len(hands)), key=lambda k: (equity[k], rng.random()))
        percentile = [0.] * len(hands)
        for rank, k in enumerate(order):
            percentile[k] = round(rank / (len(hands) - 1), 4)

    members = [[] for _ in range(BUCKETS)]
    for k, combo in enumerate(hands):
        members[min(BUCKETS - 1, int(percentile[k] * BUCKETS))].append(tuple(DECK[i] for i in combo))
    jobs = [(i, j, args.pair_samples, args.seed * 1000 + i * BUCKETS + j) for i in range(BUCKETS) for j in range(BUCKETS)]
    matrix = [[0.] * BUCKETS for _ in range(BUCKETS)]
    with Pool(args.workers, initializer=_share, initargs=(members,)) as pool:
        for i, j, value in pool.imap_unordered(bucket_equity, jobs, chunksize=4):
            matrix[i][j] = round(value, 4)
    write_json(args.out, {
        "pct": percentile, "eq": [round(e, 4) for e in equity], "B": BUCKETS, "M": matrix,
        "method": "heads-up equity vs a random three-card hand; both keep their best two cards on the flop "
                  "with the bot's selection rule",
        "samples_per_class": args.samples, "samples_per_bucket_pair": args.pair_samples, "seed": args.seed,
    }, indent=None)


if __name__ == "__main__":
    main()
