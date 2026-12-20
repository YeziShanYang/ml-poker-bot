# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Compile sufficient statistics for the jam-call model in one streaming pass.

For every opponent decision facing a preflop all-in (our own decisions excluded), record
the price they faced and whether they continued. Features are rounded to 2 decimals only
to aggregate identical situations into (count, continues) rows; the fit weights each row
by its count, which gives the same likelihood as fitting every decision individually.

Usage: python training/compile_jam_calls.py DOWNLOAD [DOWNLOAD ...] --out counts.json.gz
"""

import argparse
import gzip
import json
import math
from collections import defaultdict

from common import is_heldout, read_tables

FEATURES = ["call / stack", "pot odds", "log1p(stack / bb) / 5", "players alive / 8"]


def compile_counts(paths):
    groups = [defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])]  # train, held out
    tables = 0
    for path in paths:
        for index, table, you in read_tables(path):
            group = groups[int(is_heldout(index))]
            for hand in table["hands"]:
                stacks = hand["stacks_before"][:]
                bets = [0] * len(stacks)
                jammed = set()
                pot = 0
                alive = sum(s > 0 for s in stacks)
                bb = hand["blinds"][1]
                for e in hand["events"]:
                    kind = e["kind"]
                    s = e.get("seat")
                    if kind == "board":
                        break
                    if s is None:
                        continue
                    cost_to_call = min(max(bets) - bets[s], stacks[s])
                    if s != you["seat"] and jammed and cost_to_call > 0 and kind in ("fold", "call", "raise"):
                        key = (round(cost_to_call / max(1, stacks[s]), 2),
                               round(cost_to_call / max(1, pot + cost_to_call), 2),
                               round(math.log1p(stacks[s] / bb) / 5, 2), round(alive / 8, 2))
                        group[key][0] += 1
                        group[key][1] += int(kind != "fold")
                    if kind in ("ante", "blind", "call", "raise"):
                        cost = e.get("amount", 0) - (bets[s] if kind == "raise" else 0)
                        if kind == "raise" and cost >= stacks[s] and stacks[s] > 0:
                            jammed.add(s)
                        stacks[s] = max(0, stacks[s] - cost)
                        pot += cost
                        if kind != "ante":
                            bets[s] += cost
            tables += 1
            if tables % 1000 == 0:
                print(tables, "tables", flush=True)
    return {"tables": tables, "features": FEATURES,
            "rows": [[list(k) + v for k, v in group.items()] for group in groups]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("downloads", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = compile_counts(args.downloads)
    with gzip.open(args.out, "wt") as out:
        json.dump(data, out, separators=(",", ":"))
    print(f"wrote {args.out}: {data['tables']} tables, {sum(len(g) for g in data['rows'])} rows")


if __name__ == "__main__":
    main()
