# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Second-level spot splits from a hand-history download (all seats except --exclude as actor).

  python sim/history_spots2.py HISTORY.jsonl --deep DEEP.json [--exclude NAME] [--out FILE.json]

  rejam      all-in raise over exactly one open, split by jammer stack (BB), players still to act
             behind the jammer, and the opener's open rate (from DEEP.json, `sim/history_deep.py`);
             fold-out, and when called: jammer's showdown win rate and net bb
  jam_called open-jams and re-jams that were called: jammer showdown win rate by stack bucket
  cbet_def   heads-up flop c-bets: the defender's response and net bb, split by bet size and by
             the threat shown by the bettor's exposed card (pairs the flop / overcard to the flop /
             suited with two flop cards / none)
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}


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


def threat(card, flop):
    ranks = [RANK[c[0]] for c in flop]
    if RANK[card[0]] in ranks:
        return "pairs_flop"
    if sum(c[1] == card[1] for c in flop) >= 2:
        return "flush_suit"
    if RANK[card[0]] > max(ranks):
        return "overcard"
    return "none"


def main():
    parser = argparse.ArgumentParser(prog="history_spots2")
    parser.add_argument("history")
    parser.add_argument("--deep", required=True)
    parser.add_argument("--exclude", default="")
    parser.add_argument("--out")
    args = parser.parse_args()
    open_rate = {r["name"]: r["open_rate"] for r in json.loads(Path(args.deep).read_text())}

    def style(name):
        rate = open_rate.get(name)
        if rate is None:
            return "unknown"
        return "tight<0.15" if rate < 0.15 else ("loose>0.25" if rate > 0.25 else "medium")

    agg = defaultdict(lambda: defaultdict(float))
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
            events = hand["events"]
            showdown = any(e["kind"] == "show" for e in events)
            remaining = list(before)
            street_bet = [0] * n
            pot = 0
            street = 0
            folded = set()
            alive = [i for i in range(n) if before[i] > 0]
            pre_raises = 0
            opener = None
            pfr = None
            acted = set()
            jams = []  # [kind, key, jammer, pending responders, all_folded, called]
            flop = []
            exposed = {}
            cbet = None  # [key, bettor, defender]
            flop_bet = False
            for e in events:
                kind, seat, amount = e["kind"], e.get("seat"), e.get("amount", 0)
                if kind == "board":
                    street += 1
                    street_bet = [0] * n
                    if street == 1:
                        flop = e.get("cards", [])
                    continue
                if kind in ("ante", "blind"):
                    remaining[seat] -= amount
                    pot += amount
                    if kind == "blind":
                        street_bet[seat] += amount
                    continue
                if kind == "reveal":
                    exposed[seat] = e["cards"][0]
                    continue
                if kind not in ("fold", "check", "call", "raise"):
                    continue
                for jam in jams:
                    if seat in jam[3] and seat != jam[2]:
                        jam[3].discard(seat)
                        if kind != "fold":
                            jam[4] = False
                            jam[5] = True
                if cbet is not None and seat == cbet[2] and cbet[3] is None:
                    cbet[3] = kind
                name = names.get(seats[seat], "")
                skip = args.exclude and name == args.exclude
                contesting = {i for i in alive if i != seat and i not in folded}
                live = {i for i in contesting if remaining[i] > 0}
                if kind == "raise":
                    added = amount - street_bet[seat]
                    allin = remaining[seat] - added <= 0
                    stack_bb = (remaining[seat] + street_bet[seat]) / bb
                    if street == 0:
                        if pre_raises == 0:
                            opener = seat
                            if allin and not skip and len(live) == len(contesting):
                                jams.append(["open_jam", (bucket(stack_bb, [10, 15, 20, 30, 50]),), seat, set(live), True, False])
                        elif pre_raises == 1 and allin and not skip and len(live) == len(contesting):
                            behind = len([i for i in live if i not in acted and i != opener])
                            key = (bucket(stack_bb, [10, 15, 20, 30, 50]), f"behind={min(behind, 4)}",
                                   style(names.get(seats[opener], "")))
                            jams.append(["rejam", key, seat, set(live), True, False])
                        pre_raises += 1
                        pfr = seat
                    elif street == 1 and not flop_bet:
                        flop_bet = True
                        if seat == pfr and len(contesting) == 1 and seat in exposed and not skip:
                            defender = next(iter(contesting))
                            frac = amount / max(1, pot)
                            key = (bucket(frac, [0.4, 0.6, 0.9, 1.3]), threat(exposed[seat], flop))
                            cbet = [key, seat, defender, None]
                    remaining[seat] -= added
                    pot += added
                    street_bet[seat] = amount
                elif kind == "call":
                    remaining[seat] -= amount
                    pot += amount
                    street_bet[seat] += amount
                elif kind == "fold":
                    folded.add(seat)
                elif kind == "check" and street == 1 and seat == pfr:
                    flop_bet = True
                if street == 0:
                    acted.add(seat)
            for jam in jams:
                a = agg[(jam[0],) + jam[1]]
                a["n"] += 1
                a["fold_out"] += jam[4]
                a["net"] += net[jam[2]]
                if jam[5]:
                    a["called"] += 1
                    if showdown:
                        a["sd"] += 1
                        a["sd_won"] += net[jam[2]] > 0
                    if jam[0] in ("open_jam", "rejam"):
                        c = agg[("jam_called", jam[0]) + jam[1][:1]]
                        c["n"] += 1
                        c["net"] += net[jam[2]]
                        if showdown:
                            c["sd"] += 1
                            c["sd_won"] += net[jam[2]] > 0
            if cbet is not None and cbet[3] is not None:
                for response in (cbet[3], "any"):
                    a = agg[("cbet_def",) + cbet[0] + (response,)]
                    a["n"] += 1
                    a["net"] += net[cbet[2]]
    rows = []
    for key, a in agg.items():
        if a["n"] < 40:
            continue
        rows.append({
            "spot": key[0], "key": list(key[1:]), "n": int(a["n"]),
            "fold_out": round(a["fold_out"] / a["n"], 3) if key[0] in ("open_jam", "rejam") else None,
            "net_bb": round(a["net"] / a["n"], 2),
            "called": int(a["called"]),
            "jammer_sd_win": round(a["sd_won"] / a["sd"], 3) if a["sd"] else None,
        })
    rows.sort(key=lambda r: (r["spot"], r["key"]))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    current = None
    for r in rows:
        if r["spot"] != current:
            current = r["spot"]
            print(f"\n== {current}")
            print(f"{'bucket':40s} {'n':>7s} {'fold-out':>8s} {'net bb':>7s} {'called':>7s} {'jam sd win':>10s}")
        fo = "" if r["fold_out"] is None else f"{r['fold_out']:.3f}"
        sd = "" if r["jammer_sd_win"] is None else f"{r['jammer_sd_win']:.3f}"
        print(f"{' '.join(r['key']):40s} {r['n']:7d} {fo:>8s} {r['net_bb']:7.2f} {r['called']:7d} {sd:>10s}")


if __name__ == "__main__":
    main()
