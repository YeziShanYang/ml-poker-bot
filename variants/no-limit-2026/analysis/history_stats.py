# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Profile every entry in a hand-history file: points, style stats and prize-relevant counts.

Works on a tournament hand-history download and on local `poker-agent play --history`
files (same format). Standard library only. Streams one table at a time.

Usage:
  python sim/history_stats.py HISTORY.jsonl.gz [--out stats.json] [--md stats.md] [--include-fillers]

Columns (per entry, over the seats it played):
  pts      mean points per scored table (final equity_after)      tables  scored tables
  vpip     share of dealt hands with a voluntary preflop call or raise
  pfr      share of dealt hands with a preflop raise
  jam%     share of dealt hands with a preflop all-in raise
  shoves   all-in bets/raises on any street (The Shover count)
  callshr  calls / (folds + checks + calls + raises) (Calling Station share)
  f2r      folds when facing a preflop raise, share of those spots
  pagg     postflop bets+raises / postflop decisions
  lowrev   share of reveals that were a 2-5;  lowbet: share of those followed by a bet/raise
  bluffw   hands won without showdown after a 2-5 reveal and a bet/raise (Empty Bluffer)
  wtsd     share of hands that reached the flop which went to showdown
  auto     actions the platform played for this entry (only known for your own entry)
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

LOW = set("2345")


def read_history(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))
        table = None
        for line in source:
            record = json.loads(line)
            if "you" in record and isinstance(record["you"], dict):
                yield header, table, record["you"]
                table = None
            else:
                table = record


def new_stats():
    return defaultdict(float)


def analyze_table(table, own, header_you, stats, include_fillers):
    seats = table["seats"]
    fillers = table.get("fillers") or [False] * len(seats)
    hands = table["hands"]
    if not hands:
        return
    last = hands[-1]
    for seat, entry in enumerate(seats):
        if fillers[seat] and not include_fillers:
            continue
        s = stats[entry]
        s["tables"] += 1
        s["points"] += float(last["equity_after"][seat])
    own_seat = own.get("seat") if own else None
    if own_seat is not None:
        stats[seats[own_seat]]["auto"] += len(own.get("automatic") or [])
    for hand in hands:
        before = hand["stacks_before"]
        remaining = list(before)
        street_bet = [0] * len(seats)
        street = 0
        raised_preflop = False
        voluntary = set()
        preflop_raisers = set()
        low_revealed = set()
        bet_after_reveal = set()
        revealed = set()
        saw_flop = set()
        showed = set()
        winners = set()
        folded = set()
        for event in hand["events"]:
            kind = event["kind"]
            seat = event.get("seat")
            amount = event.get("amount", 0)
            entry = seats[seat] if seat is not None else None
            count = entry is not None and (include_fillers or not fillers[seat])
            s = stats[entry] if count else None
            if kind == "board":
                street += 1
                street_bet = [0] * len(seats)
                if street == 1:
                    saw_flop = {i for i in range(len(seats)) if remaining[i] >= 0 and i not in folded and before[i] > 0}
                continue
            if kind == "ante":
                remaining[seat] -= amount
                continue
            if kind == "blind":
                remaining[seat] -= amount
                street_bet[seat] += amount
                continue
            if kind == "reveal":
                revealed.add(seat)
                if count:
                    s["reveals"] += 1
                if any(card[0] in LOW for card in event.get("cards", [])):
                    low_revealed.add(seat)
                    if count:
                        s["low_reveals"] += 1
                continue
            if kind == "show":
                showed.add(seat)
                continue
            if kind == "win":
                winners.add(seat)
                continue
            if kind.startswith("prize_") and count:
                s[kind] += 1
                continue
            if kind not in ("fold", "check", "call", "raise"):
                continue
            if count:
                s["decisions"] += 1
                s[kind + "s"] += 1
                if street == 0 and raised_preflop and seat not in preflop_raisers:
                    s["faced_raise"] += 1
                    if kind == "fold":
                        s["fold_to_raise"] += 1
                if street > 0:
                    s["post_decisions"] += 1
                    if kind == "raise":
                        s["post_raises"] += 1
            if kind == "fold":
                folded.add(seat)
            elif kind == "call":
                remaining[seat] -= amount
                street_bet[seat] += amount
                if street == 0:
                    voluntary.add(seat)
            elif kind == "raise":
                added = amount - street_bet[seat]
                remaining[seat] -= added
                street_bet[seat] = amount
                if remaining[seat] <= 0 and count:
                    s["shoves"] += 1
                    if street == 0:
                        s["preflop_jams"] += 1
                if street == 0:
                    voluntary.add(seat)
                    preflop_raisers.add(seat)
                    raised_preflop = True
                if seat in revealed:
                    bet_after_reveal.add(seat)
        for seat, entry in enumerate(seats):
            if before[seat] <= 0 or (fillers[seat] and not include_fillers):
                continue
            s = stats[entry]
            s["hands"] += 1
            s["vpip"] += seat in voluntary
            s["pfr"] += seat in preflop_raisers
            if seat in saw_flop:
                s["saw_flop"] += 1
                s["wtsd"] += seat in showed
            if seat in winners and not showed:
                s["won_no_showdown"] += 1
                if seat in low_revealed and seat in bet_after_reveal:
                    s["bluff_wins"] += 1
            if seat in low_revealed and seat in bet_after_reveal:
                s["low_bets"] += 1


def rate(n, d):
    return round(n / d, 3) if d else None


def main():
    parser = argparse.ArgumentParser(prog="history_stats")
    parser.add_argument("history")
    parser.add_argument("--out")
    parser.add_argument("--md")
    parser.add_argument("--include-fillers", action="store_true")
    args = parser.parse_args()
    stats = defaultdict(new_stats)
    names = {}
    you = None
    for header, table, own in read_history(Path(args.history)):
        names = {e["entry_id"]: e["team_name"] for e in header.get("entries", [])} or names
        you = header.get("you")
        if table is not None:
            analyze_table(table, own, you, stats, args.include_fillers)
    rows = []
    for entry, s in stats.items():
        if not s["tables"]:
            continue
        rows.append(
            {
                "entry": entry,
                "name": names.get(entry, entry),
                "you": entry == you,
                "tables": int(s["tables"]),
                "pts": round(s["points"] / s["tables"], 2),
                "hands": int(s["hands"]),
                "vpip": rate(s["vpip"], s["hands"]),
                "pfr": rate(s["pfr"], s["hands"]),
                "jam%": rate(s["preflop_jams"], s["hands"]),
                "shoves": int(s["shoves"]),
                "callshr": rate(s["calls"], s["decisions"]),
                "f2r": rate(s["fold_to_raise"], s["faced_raise"]),
                "pagg": rate(s["post_raises"], s["post_decisions"]),
                "lowrev": rate(s["low_reveals"], s["reveals"]),
                "lowbet": rate(s["low_bets"], s["low_reveals"]),
                "bluffw": int(s["bluff_wins"]),
                "wtsd": rate(s["wtsd"], s["saw_flop"]),
                "auto": int(s["auto"]),
                "prize_shover": int(s["prize_the_shover"]),
                "prize_bluffer": int(s["prize_the_empty_bluffer"]),
            }
        )
    rows.sort(key=lambda r: -r["pts"])
    columns = ["name", "tables", "pts", "hands", "vpip", "pfr", "jam%", "shoves", "callshr", "f2r",
               "pagg", "lowrev", "lowbet", "bluffw", "wtsd", "auto"]
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    for r in rows:
        cells = [("**" + r["name"] + "** (you)") if r["you"] else r["name"]] + [
            "" if r[c] is None else str(r[c]) for c in columns[1:]
        ]
        lines.append("| " + " | ".join(cells) + " |")
    table_md = "\n".join(lines)
    print(table_md)
    if args.md:
        Path(args.md).write_text(table_md + "\n")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
