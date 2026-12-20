# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Deep per-entry breakdown of a hand-history file: where chips come from and how each entry plays.

  python sim/history_deep.py HISTORY.jsonl[.gz] [--min-hands 3000] [--names A,B,...] [--out FILE.json]

For each entry with enough hands (scored seats only), in big blinds per 100 hands dealt (bb/100):
  net        total chip result
  uncont     hands that ended preflop with no caller (steals and blinds lost)
  postnsd    hands that saw a flop and ended without showdown
  showdown   hands that went to showdown
and style details: open size (BB), open/limp/3-bet rates by position, flop c-bet rate and size,
fold to c-bet, all-in confrontations, reveal choice (high or low card of the kept pair), showdown
hand classes, and results by blind level. Places come from final equity at each table.
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

try:
    import eval7
except ImportError:  # Showdown classes are skipped without eval7.
    eval7 = None

RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}


def tables(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        header = json.loads(next(source))
        public = None
        for line in source:
            record = json.loads(line)
            if isinstance(record.get("you"), dict):
                yield header, public, record["you"]
                public = None
            else:
                public = record


def hand_class(cards, board):
    if eval7 is None or len(cards) != 2 or len(board) != 5:
        return None
    value = eval7.evaluate([eval7.Card(c) for c in list(cards) + list(board)])
    return eval7.handtype(value)


def position_of(seat, hand, n_seats):
    """0 = small blind, 1 = big blind, then UTG..., button last among live seats."""
    alive = [i for i in range(n_seats) if hand["stacks_before"][i] > 0]
    button = hand["button"]
    order = sorted(alive, key=lambda i: (i - button - 1) % n_seats)  # SB first, button last.
    index = order.index(seat)
    if index <= 1:
        return ("SB", "BB")[index]
    remaining = len(order) - index  # 1 = button.
    return {1: "BTN", 2: "CO", 3: "HJ"}.get(remaining, "EP")


def analyze(path: Path, min_hands: int):
    S = defaultdict(lambda: defaultdict(float))
    names = {}
    for header, table, own in tables(path):
        names = {e["entry_id"]: e["team_name"] for e in header["entries"]}
        if table is None:
            continue
        seats, fillers, payouts = table["seats"], table["fillers"], table["payouts"]
        n = len(seats)
        hands = table["hands"]
        if not hands:
            continue
        final = hands[-1]["equity_after"]
        order = sorted(range(n), key=lambda i: -final[i])
        for place, seat in enumerate(order, 1):
            if fillers[seat]:
                continue
            s = S[seats[seat]]
            s["tables"] += 1
            s["points"] += final[seat]
            s[f"place{min(place, 4)}"] += 1
            s["hands_survived"] += sum(1 for h in hands if h["stacks_before"][seat] > 0)
        for hand in hands:
            bb = hand["blinds"][1] or 1
            before = hand["stacks_before"]
            after = hand["stacks_after"]
            events = hand["events"]
            showdown = any(e["kind"] == "show" for e in events)
            board = [c for e in events if e["kind"] == "board" for c in e.get("cards", [])]
            committed = [0] * n
            street_bet = [0] * n
            remaining = list(before)
            street = 0
            pot = 0
            raises_pre = 0
            last_pre_raiser = None
            flop_bet_seen = False
            cbettor = None
            saw_flop = set()
            folded = set()
            revealed = {}
            shown = {}
            allin = set()
            callers_pre = set()
            acted_pre = defaultdict(list)
            for e in events:
                kind, seat, amount = e["kind"], e.get("seat"), e.get("amount", 0)
                if kind == "board":
                    street += 1
                    street_bet = [0] * n
                    if street == 1:
                        saw_flop = {i for i in range(n) if before[i] > 0 and i not in folded}
                    continue
                if kind in ("ante", "blind"):
                    remaining[seat] -= amount
                    committed[seat] += amount
                    pot += amount
                    if kind == "blind":
                        street_bet[seat] += amount
                    continue
                if kind == "reveal":
                    revealed[seat] = e["cards"][0]
                    continue
                if kind == "show":
                    shown[seat] = e["cards"]
                    continue
                if kind not in ("fold", "check", "call", "raise"):
                    continue
                entry = seats[seat]
                scored = not fillers[seat]
                s = S[entry] if scored else defaultdict(float)
                if street == 0:
                    pos = position_of(seat, hand, n)
                    if not acted_pre[seat]:
                        s[f"pre_spots_{pos}"] += 1
                        if raises_pre == 0 and kind == "raise":
                            s[f"open_{pos}"] += 1
                            s["opens"] += 1
                            s["open_bb"] += amount / bb
                            if remaining[seat] - (amount - street_bet[seat]) <= 0:
                                s["open_jams"] += 1
                                s["open_jam_stack_bb"] += before[seat] / bb
                        elif raises_pre == 0 and kind == "call":
                            s["limps"] += 1
                        elif raises_pre == 1:
                            s["faced_open"] += 1
                            s["threebet"] += kind == "raise"
                            s["call_open"] += kind == "call"
                            s["fold_open"] += kind == "fold"
                    acted_pre[seat].append(kind)
                if street == 1:
                    if kind == "raise" and not flop_bet_seen:
                        flop_bet_seen = True
                        if seat == last_pre_raiser:
                            cbettor = seat
                            s["cbets"] += 1
                            s["cbet_frac"] += amount / max(1, pot)
                    elif kind == "check" and not flop_bet_seen and seat == last_pre_raiser:
                        s["cbet_checks"] += 1
                    if cbettor is not None and seat != cbettor and street_bet[cbettor] > street_bet[seat]:
                        s["faced_cbet"] += 1
                        s["fold_cbet"] += kind == "fold"
                        s["raise_cbet"] += kind == "raise"
                if kind == "fold":
                    folded.add(seat)
                elif kind == "call":
                    paid = amount
                    remaining[seat] -= paid
                    committed[seat] += paid
                    street_bet[seat] += paid
                    pot += paid
                    if street == 0:
                        callers_pre.add(seat)
                    if remaining[seat] <= 0:
                        allin.add(seat)
                elif kind == "raise":
                    added = amount - street_bet[seat]
                    remaining[seat] -= added
                    committed[seat] += added
                    street_bet[seat] = amount
                    pot += added
                    if street == 0:
                        raises_pre += 1
                        last_pre_raiser = seat
                    if remaining[seat] <= 0:
                        allin.add(seat)
            uncontested = street == 0 and not showdown
            for seat in range(n):
                if before[seat] <= 0 or fillers[seat]:
                    continue
                s = S[seats[seat]]
                net = (after[seat] - before[seat]) / bb
                s["hands"] += 1
                s["net_bb"] += net
                level = min(hand["blinds"][1], 4000)
                s[f"lvl_hands_{level}"] += 1
                s[f"lvl_net_{level}"] += net
                if uncontested:
                    s["uncont_bb"] += net
                elif showdown and seat in shown:
                    s["sd_bb"] += net
                    s["showdowns"] += 1
                    s["sd_won"] += net > 0
                    cls = hand_class(shown[seat], board)
                    if cls:
                        s[f"sdclass_{cls}"] += 1
                        s[f"sdclass_won_{cls}"] += net > 0
                else:
                    s["post_nsd_bb"] += net
                if seat in allin and showdown:
                    s["allin_sd"] += 1
                    s["allin_won"] += net > 0
                if seat in revealed:
                    s["reveals"] += 1
                    r = RANK[revealed[seat][0]]
                    s["reveal_rank_sum"] += r
                    if seat in shown and len(shown[seat]) == 2:
                        other = [c for c in shown[seat] if c != revealed[seat]]
                        if other:
                            o = RANK[other[0][0]]
                            s["reveal_known"] += 1
                            s["reveal_higher"] += r > o
                            s["reveal_lower"] += r < o
                            s["reveal_paired_board"] += any(c[0] == revealed[seat][0] for c in board[:3])
    rows = []
    for entry, s in S.items():
        if s["hands"] < min_hands or not s["tables"]:
            continue
        h = s["hands"]
        per100 = lambda k: round(100 * s[k] / h, 1)
        rate = lambda a, b: round(s[a] / s[b], 3) if s[b] else None
        row = {
            "name": names.get(entry, entry),
            "tables": int(s["tables"]),
            "pts": round(s["points"] / s["tables"], 2),
            "first%": round(s["place1"] / s["tables"], 3),
            "top3%": round((s["place1"] + s["place2"] + s["place3"]) / s["tables"], 3),
            "hands": int(h),
            "net_bb100": per100("net_bb"),
            "uncont_bb100": per100("uncont_bb"),
            "postnsd_bb100": per100("post_nsd_bb"),
            "showdown_bb100": per100("sd_bb"),
            "open_rate": round(s["opens"] / h, 3),
            "open_bb": round(s["open_bb"] / s["opens"], 2) if s["opens"] else None,
            "open_jam_share": rate("open_jams", "opens"),
            "open_jam_stack_bb": round(s["open_jam_stack_bb"] / s["open_jams"], 1) if s["open_jams"] else None,
            "limp_rate": round(s["limps"] / h, 3),
            "3bet_vs_open": rate("threebet", "faced_open"),
            "call_vs_open": rate("call_open", "faced_open"),
            "fold_vs_open": rate("fold_open", "faced_open"),
            "cbet_rate": round(s["cbets"] / (s["cbets"] + s["cbet_checks"]), 3) if s["cbets"] + s["cbet_checks"] else None,
            "cbet_pot_frac": round(s["cbet_frac"] / s["cbets"], 2) if s["cbets"] else None,
            "fold_to_cbet": rate("fold_cbet", "faced_cbet"),
            "raise_vs_cbet": rate("raise_cbet", "faced_cbet"),
            "showdown_win": rate("sd_won", "showdowns"),
            "allin_sd": int(s["allin_sd"]),
            "allin_win": rate("allin_won", "allin_sd"),
            "reveal_higher": rate("reveal_higher", "reveal_known"),
            "reveal_avg_rank": round(s["reveal_rank_sum"] / s["reveals"], 1) if s["reveals"] else None,
            "reveal_pairs_flop": rate("reveal_paired_board", "reveal_known"),
            "open_by_pos": {p: rate(f"open_{p}", f"pre_spots_{p}") for p in ("EP", "HJ", "CO", "BTN", "SB")},
            "level_bb100": {
                lvl: round(100 * s[f"lvl_net_{lvl}"] / s[f"lvl_hands_{lvl}"], 1)
                for lvl in (20, 40, 60, 100, 160, 250, 400, 600, 1000, 1600, 2400, 4000)
                if s[f"lvl_hands_{lvl}"] >= 200
            },
            "showdown_classes": {
                k[8:]: [int(v), round(s["sdclass_won_" + k[8:]] / v, 2)]
                for k, v in s.items() if k.startswith("sdclass_") and not k.startswith("sdclass_won_")
            },
        }
        rows.append(row)
    rows.sort(key=lambda r: -r["pts"])
    return rows


def main():
    parser = argparse.ArgumentParser(prog="history_deep")
    parser.add_argument("history")
    parser.add_argument("--min-hands", type=int, default=3000)
    parser.add_argument("--out")
    args = parser.parse_args()
    rows = analyze(Path(args.history), args.min_hands)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    keys = ["name", "tables", "pts", "first%", "net_bb100", "uncont_bb100", "postnsd_bb100", "showdown_bb100",
            "open_rate", "open_bb", "open_jam_share", "limp_rate", "3bet_vs_open", "fold_vs_open",
            "cbet_rate", "cbet_pot_frac", "fold_to_cbet", "showdown_win", "allin_win", "reveal_higher"]
    print("| " + " | ".join(keys) + " |")
    print("|" + " --- |" * len(keys))
    for r in rows:
        print("| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
