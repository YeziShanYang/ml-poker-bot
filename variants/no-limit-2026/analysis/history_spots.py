# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How the real field responds in key spots, from a hand-history download (all seats).

  python sim/history_spots.py HISTORY.jsonl[.gz] [--exclude NAME] [--out FILE.json]

Spots (results in big blinds for the player taking the action; fold-out = every opponent folded):
  open      first raise preflop, not all-in: by position and size; fold-out rate, net bb
  open_jam  first raise preflop all-in: by stack depth (BB) and players behind; fold-out, net bb
  rejam     an all-in raise over exactly one open: by jammer stack; opener fold rate, net bb
  cbet      preflop raiser bets first on the flop: by size and opponents; fold-out, net bb
  check_pfr preflop raiser checks the flop when first to bet (comparison for cbet), net bb
  barrel    after a called flop c-bet, the same player bets first on the turn: fold-out, net bb
`--exclude` drops spots where the named entry (e.g. our own) takes the action; responses from it
still count, as it is part of the field.
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def tables(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))
        public = None
        for line in source:
            record = json.loads(line)
            if isinstance(record.get("you"), dict):
                yield header, public
                public = None
            else:
                public = record


def bucket(value, edges):
    for edge in edges:
        if value <= edge:
            return f"<={edge}"
    return f">{edges[-1]}"


def position(seat, hand, n):
    alive = [i for i in range(n) if hand["stacks_before"][i] > 0]
    order = sorted(alive, key=lambda i: (i - hand["button"] - 1) % n)
    k = order.index(seat)
    if k <= 1:
        return ("SB", "BB")[k]
    return {1: "BTN", 2: "CO", 3: "HJ"}.get(len(order) - k, "EP")


def main():
    parser = argparse.ArgumentParser(prog="history_spots")
    parser.add_argument("history")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--out")
    args = parser.parse_args()
    agg = defaultdict(lambda: [0, 0, 0.0])  # key -> [count, fold-outs, net bb]
    for header, table in tables(Path(args.history)):
        if table is None:
            continue
        names = {e["entry_id"]: e["team_name"] for e in header["entries"]}
        seats = table["seats"]
        n = len(seats)
        for hand in table["hands"]:
            bb = hand["blinds"][1] or 1
            before, after = hand["stacks_before"], hand["stacks_after"]
            net = [(after[i] - before[i]) / bb for i in range(n)]
            remaining = list(before)
            street_bet = [0] * n
            pot = 0
            street = 0
            folded = set()
            in_hand = {i for i in range(n) if before[i] > 0}
            pre_raises = 0
            pfr = None
            spots = []  # [kind, key, actor, responders_pending(set), folded_all(bool)]
            open_actor = None
            flop_bet = turn_bet = False
            cbet_called = False
            for e in hand["events"]:
                kind, seat, amount = e["kind"], e.get("seat"), e.get("amount", 0)
                if kind == "board":
                    street += 1
                    street_bet = [0] * n
                    continue
                if kind in ("ante", "blind"):
                    remaining[seat] -= amount
                    pot += amount
                    if kind == "blind":
                        street_bet[seat] += amount
                    continue
                if kind not in ("fold", "check", "call", "raise"):
                    continue
                for spot in spots:  # opponents answering an open spot
                    if spot[3] is not None and seat in spot[3] and seat != spot[2]:
                        spot[3].discard(seat)
                        if kind != "fold":
                            spot[4] = False
                            if spot[0] == "cbet" and kind == "call":
                                cbet_called = True
                actor_name = names.get(seats[seat], "")
                skip = args.exclude and actor_name == args.exclude
                contesting = {i for i in in_hand if i != seat and i not in folded}
                live_opps = {i for i in contesting if remaining[i] > 0}  # can still act
                # Someone already all-in keeps contesting the pot: no fold-out is possible.
                no_foldout = len(live_opps) < len(contesting)
                if kind == "raise":
                    added = amount - street_bet[seat]
                    allin = remaining[seat] - added <= 0
                    stack_bb = (remaining[seat] + street_bet[seat]) / bb
                    if street == 0:
                        if pre_raises == 0 and not skip:
                            pos = position(seat, hand, n)
                            if allin:
                                key = ("open_jam", bucket(stack_bb, [8, 12, 16, 20, 25, 30, 40, 60]), f"opps={min(len(live_opps), 5)}")
                            else:
                                key = ("open", pos, bucket(amount / bb, [2.0, 2.5, 3.0, 4.0, 6.0, 10.0]))
                            spots.append([key[0], key, seat, set(live_opps), not no_foldout])
                            open_actor = seat
                        elif pre_raises == 1 and allin and not skip:
                            key = ("rejam", bucket(stack_bb, [10, 15, 20, 30, 50]))
                            spots.append(["rejam", key, seat, set(live_opps), not no_foldout])
                        pre_raises += 1
                        pfr = seat
                    elif street == 1 and not flop_bet:
                        flop_bet = True
                        if seat == pfr and not skip:
                            frac = amount / max(1, pot)
                            key = ("cbet", bucket(frac, [0.25, 0.4, 0.55, 0.7, 0.9, 1.2]), f"opps={min(len(live_opps), 4)}")
                            spots.append(["cbet", key, seat, set(live_opps), not no_foldout])
                    elif street == 2 and not turn_bet:
                        turn_bet = True
                        if seat == pfr and cbet_called and not skip:
                            frac = amount / max(1, pot)
                            key = ("barrel", bucket(frac, [0.4, 0.6, 0.8, 1.1]), f"opps={min(len(live_opps), 3)}")
                            spots.append(["barrel", key, seat, set(live_opps), not no_foldout])
                    remaining[seat] -= added
                    pot += added
                    street_bet[seat] = amount
                elif kind == "call":
                    remaining[seat] -= amount
                    pot += amount
                    street_bet[seat] += amount
                elif kind == "check":
                    if street == 1 and not flop_bet and seat == pfr and not skip:
                        spots.append(["check_pfr", ("check_pfr", f"opps={min(len(live_opps), 4)}"), seat, None, False])
                        flop_bet = True  # only the first flop decision of the raiser counts
                elif kind == "fold":
                    folded.add(seat)
            for spot in spots:
                key = spot[1]
                record = agg[key]
                record[0] += 1
                record[1] += bool(spot[4]) and spot[3] is not None
                record[2] += net[spot[2]]
    rows = [
        {"spot": k[0], "key": list(k[1:]), "n": v[0], "fold_out": round(v[1] / v[0], 3), "net_bb": round(v[2] / v[0], 2)}
        for k, v in agg.items() if v[0] >= 50
    ]
    rows.sort(key=lambda r: (r["spot"], r["key"]))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    current = None
    for r in rows:
        if r["spot"] != current:
            current = r["spot"]
            print(f"\n== {current}")
            print(f"{'bucket':28s} {'n':>7s} {'fold-out':>8s} {'net bb':>7s}")
        print(f"{' '.join(r['key']):28s} {r['n']:7d} {r['fold_out']:8.3f} {r['net_bb']:7.2f}")


if __name__ == "__main__":
    main()
