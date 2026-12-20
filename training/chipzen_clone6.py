# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copy recorded Chipzen 6-max bots into playable opponents (`field/clone6_bot.py`), and measure
how well the copies match the real bots.

The heads-up pipeline (`training/chipzen_clone.py`) fits one decision network on heads-up
hands. This one fits the same network on the decisions of hands dealt to three or more
players, with inputs that read the whole table. Every hole card is in the logged-in replays,
so each player's decisions are fitted directly: inputs are its own cards and the situation,
the label is what it did. Bots are keyed by bot id, or by display name when the replay gives
no id; names stay in the run folder.

Subcommands (each writes into the run folder `--out`):

    build    replays -> data.npz (one row per decision of a seat with known cards at a table of
             three or more; with --with-hu also the heads-up decisions of the bots seen at
             those tables, flagged multi = 0) and records.json.gz (the multi-player hands, for
             style statistics)
    events   replays -> events.json: the multi-table events rebuilt from the tables (date,
             start hour, rounds, each table's players, who advanced, the winner) and each
             bot's real results in them; field.json, the 12:00 UTC event's entrants since
             --since with their attendance
    train    data.npz -> <name>.npz with `chipzen_clone.train` (--only-multi: fit on the
             multi-player decisions only)
    fidelity held-out log loss and accuracy on multi-player decisions per bot for a copy
             network, the population vector and frequency tables (`chipzen_clone.fidelity`)
    stats    each copy plays first-round tables against copies of the players it actually
             met; its style statistics against the real ones -> stats6.json
    report   report.txt (bot names read from the run folder at run time)

Splits as in the heads-up pipeline: each bot's latest 20% of matches are its test matches, 5%
of the remaining matches validation, no whole bots held out; `train --half A|B` keeps
alternate matches of each bot for transfer checks. The replay JSON is untrusted: run with
`python -I`, from outside the data folder.

    python -I training/chipzen_clone6.py build <replays> --out runs/chipzen_clone6 --with-hu
    python -I training/chipzen_clone6.py events <replays> --out runs/chipzen_clone6
    python -I training/chipzen_clone6.py train --out runs/chipzen_clone6 --only-multi --name copy6_multi.npz
    python -I training/chipzen_clone6.py fidelity --out runs/chipzen_clone6 --model copy6_multi.npz
    python -I training/chipzen_clone6.py stats --out runs/chipzen_clone6 --model copy6_all.npz
    python -I training/chipzen_clone6.py report --out runs/chipzen_clone6
"""

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field.clone6_bot import EQ_COL6, EQM_COL6, features6, opponent_inputs, preflop_rank  # noqa: E402
from training import chipzen_clone as CC  # noqa: E402

TABLES = CC.TABLES
HU_PHASE_FROM = CC.HU_PHASE_FROM
START_STACK = 10000
EVENT_HOURS = (0, 12)  # UTC start hours of the daily events


# ----------------------------------------------------------------------------- keys

def bot_keys(manifest_matches):
    """{(bot id or None, name): key}: the bot id, else the id the same name has elsewhere, else
    "n:<name>"."""
    ids = defaultdict(set)
    for v in manifest_matches.values():
        for _seat, bid, name, _net in v["players"]:
            if bid:
                ids[name].add(bid)
    out = {}
    for v in manifest_matches.values():
        for _seat, bid, name, _net in v["players"]:
            if bid:
                out[(bid, name)] = bid
            elif len(ids[name]) == 1:
                out[(bid, name)] = next(iter(ids[name]))
            else:
                out[(bid, name)] = f"n:{name}"
    return out


# ----------------------------------------------------------------------------- build

def protocol_history(hj):
    """A replay hand's actions as the protocol's `action_history` (a raise's amount is the
    street total, a call's or a blind's the chips added): what `nlhe.opponents.Tracker` reads
    from every completed hand in live play."""
    out = []
    for street in hj.get("streets") or []:
        phase = street.get("street") or street.get("name") or "preflop"
        bets = defaultdict(int)
        for a in street.get("actions") or []:
            kind, s, added = a.get("action_type"), a.get("seat"), int(a.get("amount") or 0)
            if kind == "raise":
                bets[s] += added
                amount = bets[s]
            else:
                if kind in ("call", "post_small_blind", "post_big_blind"):
                    bets[s] += added
                amount = added
            out.append({"seat": s, "action": kind, "amount": amount, "phase": phase})
    return out


def parse_match6(job):
    """Rows and multi-player hand records for one match.
    job: (path, match index, {seat: bot index}, seed, take heads-up hands, bots whose heads-up
    decisions are kept)."""
    from chipzen import GameState

    from nlhe import features as F
    from nlhe.engine import Hand
    from nlhe.obs import observe
    from nlhe.opponents import Tracker
    from sim.chipzen_replay import BLIND_ACTIONS, _dealer, _deck

    path, mi, seat_bots, seed, take_hu, hu_bots = job
    counts = Counter()
    rows, records = [], []
    try:
        data = json.loads(gzip.open(path).read())
    except (OSError, ValueError):
        counts["unreadable"] += 1
        return rows, records, counts
    rng = np.random.default_rng(seed)
    tables = np.load(TABLES)
    pre_table = tables["preflop_equity"]
    pre_rank = preflop_rank(pre_table[:, 0])
    tracker = Tracker()  # every completed hand's public actions, as live play sees them
    n = max([int(p["seat"]) for p in data.get("metadata", {}).get("players") or []] + [1]) + 1
    start_bb = None
    for hj in data.get("hands") or []:
        if start_bb is None:
            try:
                start_bb = int(hj["blinds"]["big_blind"])
            except (KeyError, ValueError, TypeError):
                pass
        try:
            done = protocol_history(hj)
        except (KeyError, ValueError, TypeError):
            done = []
        try:
            rows_hand = _parse_hand(hj, n, rng, take_hu, seat_bots, hu_bots, pre_table, pre_rank, tracker, start_bb,
                                    mi, counts, Hand, GameState, observe, BLIND_ACTIONS, _dealer, _deck)
        finally:
            tracker.update(done)
        if rows_hand is None:
            continue
        hand_rows, record, start_bb = rows_hand
        rows += hand_rows
        if record is not None:
            records.append(record)
    need = [i for i, r in enumerate(rows) if r["_eq"] is not None]
    if need:
        eq = F.equity_batch([rows[i]["_eq"] for i in need], F.Tables(TABLES), rng, CC.EQUITY_SAMPLES)
        for i, (multi_eq, hu_eq) in zip(need, eq):
            rows[i]["num"][EQ_COL6] = hu_eq
            rows[i]["num"][EQM_COL6] = multi_eq
    for r in rows:
        r.pop("_eq")
    counts["rows"] += len(rows)
    return rows, records, counts


def _parse_hand(hj, n, rng, take_hu, seat_bots, hu_bots, pre_table, pre_rank, tracker, start_bb, mi, counts,
                Hand, GameState, observe, BLIND_ACTIONS, _dealer, _deck):
    """One replay hand: (its rows, its record or None, the match's first big blind), or None
    when the hand is skipped or does not replay. `tracker` holds the completed hands before it."""
    try:
        stacks = [0] * n
        for s in hj.get("starting_stacks") or []:
            stacks[int(s["seat"])] = int(s["starting_stack"])
        live = [s for s in range(n) if stacks[s] > 0]
        bb = int(hj["blinds"]["big_blind"])
        start_bb = start_bb or bb
        multi = len(live) >= 3
        if not multi and not take_hu:
            counts["heads_up_skipped"] += 1
            return None
        if len(live) < 2:
            return None
        counts["hands_multi" if multi else "hands_hu"] += 1
        deck, shown = _deck(hj, n, rng)
        dealer = _dealer(hj, live)
        hand = Hand(stacks, dealer, int(hj["blinds"]["small_blind"]), bb, 0, deck, int(hj["hand_number"]))
    except (KeyError, ValueError, TypeError, IndexError):
        counts["dropped"] += 1
        return None
    hand_rows, problem = [], None
    for street in hj.get("streets") or []:
        for a in street.get("actions") or []:
            kind = a.get("action_type")
            if kind in BLIND_ACTIONS:
                continue
            s = a.get("seat")
            if hand.done or s != hand.actor:
                problem = "out_of_turn"
                break
            total = hand.bet[s] + int(a.get("amount", 0)) if kind == "raise" else 0
            keep = s in shown and s in seat_bots and (multi or seat_bots[s] in hu_bots)
            if keep:
                gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
                o = observe(gs, 0)
                n_opp = max(1, sum(1 for x in o.active if x != s))
                opponents = opponent_inputs(o, tracker, pre_rank, rng)
                num, cls, hist = features6(o, start_bb, hand.hand_number, 0.0, 0.0, pre_table, opponents=opponents)
                lab = CC.label(o, kind, total)
                mask = CC.legal(o)
                mask[lab] = True
                frac = CC.raise_fraction(o, total) if CC.FIRST_RAISE <= lab < CC.ALLIN else np.nan
                hand_rows.append({"num": num, "cls": cls, "hist": hist.astype(np.float16), "mask": mask,
                                  "label": lab, "frac": frac, "bot": seat_bots[s], "seat": s,
                                  "street": o.street, "facing": CC.facing_bucket(o), "hand": hand.hand_number,
                                  "match": mi, "multi": int(multi), "live": len(o.live),
                                  "_eq": (o.hole, o.board, n_opp) if o.board else None})
            usable = hand.act(s, kind, total)
            entry = hand.history[-1]
            if not usable:
                problem = "rejected"
                break
            if (kind == "raise" and entry["amount"] != total) or (
                    kind == "call" and entry["amount"] != int(a.get("amount", 0))):
                problem = "amount"
                break
        if problem:
            break
    if problem is None and not hand.done:
        problem = "unfinished"
    after = hj.get("stacks_after") or {}
    if problem is None and after:
        active = hand._active()
        known = all(s in shown for s in active) if len(active) >= 2 else True
        actual = [int(after.get(str(i), after.get(i, 0)) or 0) for i in range(n)]
        if known and actual != list(hand.stacks):
            problem = "stacks"
    if problem is not None:
        counts["dropped"] += 1
        counts[problem] += 1
        return None
    record = None
    if multi:
        record = {"m": mi, "bots": [seat_bots.get(s, -1) for s in range(n)], "n": hand.hand_number,
                  "bb": bb, "dealer": dealer, "start": list(hand.start_stacks), "end": list(hand.stacks),
                  "hole": {s: [int(c) for c in shown[s]] for s in shown},
                  "full_board": [int(c) for c in hand.full_board],
                  "history": [dict(e) for e in hand.history]}
    return hand_rows, record, start_bb


def build(args):
    replays = Path(args.replays)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((replays / "manifest.json").read_text())
    mm = manifest["matches"]
    keys = bot_keys(mm)
    multi = sorted((m for m, v in mm.items() if (v.get("seats") or 0) > 2), key=lambda m: mm[m].get("completed_at") or "")
    six_bots = {keys[(bid, name)] for m in multi for _s, bid, name, _n in mm[m]["players"]}
    matches = list(multi)
    if args.with_hu:
        hu = [m for m, v in mm.items() if v.get("seats") == 2
              and any(keys[(bid, name)] in six_bots for _s, bid, name, _n in v["players"])]
        matches = sorted(set(matches) | set(hu), key=lambda m: mm[m].get("completed_at") or "")
    if args.limit:
        matches = matches[:: max(1, len(matches) // args.limit)][: args.limit]
    bots, index, names = [], {}, {}
    jobs, match_ids = [], []
    for m in matches:
        path = replays / f"{m}.json.gz"
        if not path.exists():
            continue
        seats = {}
        for seat, bid, name, _net in mm[m]["players"]:
            k = keys[(bid, name)]
            if k not in index:
                index[k] = len(bots)
                bots.append(k)
            names[k] = name
            seats[int(seat)] = index[k]
        seats_n = mm[m].get("seats") or 0
        take_hu = args.with_hu and (seats_n == 2 or (mm[m].get("completed_at") or "") >= HU_PHASE_FROM)
        jobs.append((str(path), len(match_ids), seats, args.seed * 100003 + len(match_ids), take_hu, None))
        match_ids.append(m)
    hu_bots = {index[k] for k in six_bots if k in index}
    jobs = [j[:5] + (hu_bots,) for j in jobs]
    t = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(parse_match6, jobs, chunksize=2)
    rows = [r for res in results for r in res[0]]
    records = [r for res in results for r in res[1]]
    counts = Counter()
    for res in results:
        counts.update(res[2])
    arrays = {k: np.stack([r[k] for r in rows]) if isinstance(rows[0][k], np.ndarray) else np.array([r[k] for r in rows])
              for k in rows[0]}
    for k, dt in (("cls", np.int16), ("label", np.int8), ("frac", np.float32), ("bot", np.int32), ("seat", np.int8),
                  ("street", np.int8), ("facing", np.int8), ("hand", np.int16), ("match", np.int32),
                  ("multi", np.int8), ("live", np.int8)):
        arrays[k] = arrays[k].astype(dt)
    n_multi = np.bincount(arrays["bot"][arrays["multi"] == 1], minlength=len(bots))
    targets = [b for b in range(len(bots)) if n_multi[b] >= args.min_target]
    info = {"bots": bots, "targets": targets, "matches": match_ids, "counts": dict(counts), "holdout": 0,
            "rows": len(rows), "rows_multi": int(arrays["multi"].sum()), "records": len(records),
            "seconds": round(time.time() - t, 1)}
    np.savez(out / "data.npz", **arrays, info=np.array(json.dumps(info)))
    with gzip.open(out / "records.json.gz", "wt") as f:
        json.dump(records, f)
    (out / "names.json").write_text(json.dumps(names))
    print(json.dumps({k: v for k, v in info.items() if k not in ("bots", "matches", "targets")}))


# ----------------------------------------------------------------------------- events

def _table_summary(path, players, keys):
    d = json.loads(gzip.open(path).read())
    md = d["metadata"]
    hands = d["hands"]
    h0, hl = hands[0], hands[-1]
    seat_key = {int(s): keys[(bid, name)] for s, bid, name, _ in players}
    start = {int(x["seat"]): int(x["starting_stack"]) for x in h0["starting_stacks"]}
    end = {int(k): int(v) for k, v in (hl.get("stacks_after") or {}).items()}
    # bust order: the hand each seat went out in; seats out together rank by chips at its start
    out_hand, out_chips = {}, {}
    for h in hands:
        st = {int(x["seat"]): int(x["starting_stack"]) for x in h["starting_stacks"]}
        for k, v in (h.get("stacks_after") or {}).items():
            s = int(k)
            if int(v) <= 0 and s not in out_hand and st.get(s, 0) > 0:
                out_hand[s], out_chips[s] = h["hand_number"], st[s]
    alive = sorted((s for s in start if start[s] > 0 and end.get(s, 0) > 0), key=lambda s: -end[s])
    busted = sorted(out_hand, key=lambda s: (-out_hand[s], -out_chips[s]))
    order = alive + busted
    return {"start": md["start_time"], "players": {seat_key[s]: start[s] for s in start if start[s] > 0},
            "place": {seat_key[s]: i + 1 for i, s in enumerate(order)}, "alive": [seat_key[s] for s in alive],
            "end": {seat_key[s]: end.get(s, 0) for s in start if start[s] > 0},
            "bb_start": int(h0["blinds"]["big_blind"]), "bb_end": int(hl["blinds"]["big_blind"]), "hands": len(hands),
            "equal": len({v for v in start.values() if v > 0}) == 1 and max(start.values()) == START_STACK}


def rebuild_events(replays, keys=None):
    """The multi-table events in the replays, one per (date, start hour): rounds of tables in
    start order. A table starting from equal stacks of 10,000 is a first-round table; a table
    with carried (unequal) stacks belongs to the next round; the last round is the final."""
    manifest = json.loads((Path(replays) / "manifest.json").read_text())
    mm = manifest["matches"]
    keys = keys or bot_keys(mm)
    tables = []
    for m, v in mm.items():
        if (v.get("seats") or 0) < 3:
            continue
        path = Path(replays) / f"{m}.json.gz"
        if not path.exists():
            continue
        t = _table_summary(path, v["players"], keys)
        t["match"] = m
        tables.append(t)
    by = defaultdict(list)
    for t in tables:
        hour = int(t["start"][11:13])
        if hour in EVENT_HOURS:
            by[(t["start"][:10], hour)].append(t)
    events = []
    for (date, hour), ts in sorted(by.items()):
        ts.sort(key=lambda t: t["start"])
        first = [t for t in ts if t["equal"]]
        later = [t for t in ts if not t["equal"]]
        rounds = [first] if first else []
        # later rounds: group by total chips seen so far; a final holds every chip of the event
        later.sort(key=lambda t: t["start"])
        while later:
            grp = [t for t in later if abs(_minutes(t["start"]) - _minutes(later[0]["start"])) <= 1]
            rounds.append(grp)
            later = [t for t in later if t not in grp]
        if len(rounds) == 1 and len(first) == 1:
            kind = "single"
        else:
            kind = "multi"
        events.append({"date": date, "hour": hour, "kind": kind, "rounds": rounds})
    return events


def _minutes(ts):
    return int(ts[11:13]) * 60 + int(ts[14:16])


def event_results(events, showdowns=None):
    """Per bot over complete multi-table events (every first-round table present: the first
    round's players fill the later rounds): entries, first-round advances, finals reached, wins,
    the sum of its chip shares when its first-round table ended, the sum of its event places
    (`sim.chipzen_event.out_places`, as the replica scores them) and of the field sizes, and,
    with `showdowns` ({table match id: {bot: [won, reached]}}), its showdowns at those tables."""
    from sim.chipzen_event import out_places
    res = defaultdict(Counter)
    complete = 0
    for ev in events:
        if ev["kind"] != "multi" or len(ev["rounds"]) < 2:
            continue
        r1 = ev["rounds"][0]
        nxt = set().union(*[set(t["players"]) for t in ev["rounds"][1]])
        adv = set().union(*[set(t["alive"]) for t in r1])
        if not nxt <= adv:  # a first-round table is missing from the data
            continue
        final = ev["rounds"][-1]
        if len(final) != 1:
            continue
        complete += 1
        winner = min(final[0]["place"], key=final[0]["place"].get)
        field = sum(len(t["players"]) for t in r1)
        places, left = {}, field
        for rnd in ev["rounds"][:-1]:
            groups, alive = defaultdict(list), 0
            for t in rnd:
                for k in t["players"]:
                    if k in t["alive"]:
                        alive += 1
                    else:
                        groups[t["place"][k]].append(k)
            places.update(out_places(groups, left))
            left = alive
        places.update(final[0]["place"])
        for t in r1:
            chips = max(1, sum(t["end"].values()))
            for k in t["players"]:
                c = res[k]
                c["entries"] += 1
                c["first_round"] += 1
                c["advanced"] += k in t["alive"]
                c["final"] += k in final[0]["players"]
                c["won"] += k == winner
                c["r1_share_sum"] += t["end"].get(k, 0) / chips
                c["place_sum"] += places.get(k, field)
                c["field_sum"] += field
        for rnd in ev["rounds"][1:-1]:
            for t in rnd:
                for k in t["players"]:
                    res[k]["r2_entries"] += 1
                    res[k]["r2_advanced"] += k in t["alive"]
        if showdowns:
            for rnd in ev["rounds"]:
                for t in rnd:
                    for k, (w, n) in (showdowns.get(t["match"]) or {}).items():
                        res[k]["sd_won"] += w
                        res[k]["sd_n"] += n
    return res, complete


def table_showdowns(out):
    """{match id: {bot key: [showdowns won, reached]}} over the multi-player hands in
    records.json.gz (hands dealt to three or more; won = more chips after the hand)."""
    d, info = CC.load_data(out)
    keys, matches = info["bots"], info["matches"]
    del d
    out_sd = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in json.load(gzip.open(Path(out) / "records.json.gz", "rt")):
        folded = {int(e["seat"]) for e in r["history"] if e["action"] == "fold"}
        at_end = [s for s in range(len(r["start"])) if r["start"][s] > 0 and s not in folded]
        if len(at_end) < 2:
            continue
        for s in at_end:
            b = r["bots"][s]
            if b >= 0:
                c = out_sd[matches[r["m"]]][keys[b]]
                c[0] += r["end"][s] > r["start"][s]
                c[1] += 1
    return {m: dict(v) for m, v in out_sd.items()}


def events_cmd(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    events = rebuild_events(args.replays)
    (out / "events.json").write_text(json.dumps(events))
    recent = [e for e in events if e["hour"] == 12 and e["date"] >= args.since]
    sd = table_showdowns(out) if (out / "records.json.gz").exists() else None
    res, complete = event_results(recent, sd)
    attend = Counter()
    sizes = Counter()
    for ev in recent:
        if ev["kind"] != "multi" or not ev["rounds"]:
            continue
        r1 = ev["rounds"][0]
        sizes[(len(r1), tuple(sorted(len(t["players"]) for t in r1)))] += 1
        for t in r1:
            for k in t["players"]:
                attend[k] += 1
    field = {"since": args.since, "events": sum(sizes.values()), "complete_events": complete,
             "attendance": dict(attend.most_common()), "first_round_tables": {f"{k[0]}:{','.join(map(str, k[1]))}": v
                                                                              for k, v in sizes.items()},
             "results": {k: dict(v) for k, v in res.items()}}
    (out / "field.json").write_text(json.dumps(field, indent=1))
    print(f"{len(events)} events; 12:00 since {args.since}: {field['events']} ({complete} complete), "
          f"{len(attend)} entrants")


# ----------------------------------------------------------------------------- style statistics

STYLE6 = ("vpip", "pfr", "open", "limp", "fold_to_raise", "post_aggr", "allin", "sd_won")


def style6(rec, seat):
    """{stat: [numerator, denominator]} for `seat` in one complete multi-player hand record
    (engine history: a raise's amount is the street total). open / limp: share of the hands in
    which nobody had called or raised before the seat's first preflop action that it raised /
    called; fold_to_raise: share of first preflop decisions facing a raise that fold;
    post_aggr: share of postflop actions that bet or raise; allin: actions that put the whole
    stack in, per hand; sd_won: share of showdowns (two or more players at the end) won."""
    c = {k: [0.0, 0] for k in STYLE6}
    if rec["start"][seat] <= 0:
        return c
    c["vpip"][1] = c["pfr"][1] = c["allin"][1] = 1
    voluntary_before = raised_before = False
    first_pre = True
    faced = False
    folded = set()
    bets, phase, paid = defaultdict(int), "preflop", defaultdict(int)
    for e in rec["history"]:
        s, kind, ph = int(e["seat"]), e["action"], e.get("phase", "preflop")
        amount = int(e.get("amount") or 0)
        if ph != phase:
            phase, bets = ph, defaultdict(int)
        added = amount - bets[s] if kind == "raise" else (amount if kind in ("call", "post_small_blind",
                                                                              "post_big_blind", "post_ante") else 0)
        if s == seat and kind not in ("post_small_blind", "post_big_blind", "post_ante"):
            if ph == "preflop":
                if kind in ("call", "raise"):
                    c["vpip"][0] = 1
                if kind == "raise":
                    c["pfr"][0] = 1
                if first_pre:
                    if not voluntary_before:
                        c["open"][1] += 1
                        c["limp"][1] += 1
                        c["open"][0] += kind == "raise"
                        c["limp"][0] += kind == "call"
                    first_pre = False
                if raised_before and not faced:
                    faced = True
                    c["fold_to_raise"][1] += 1
                    c["fold_to_raise"][0] += kind == "fold"
            else:
                c["post_aggr"][1] += 1
                c["post_aggr"][0] += kind == "raise"
            if kind in ("raise", "call") and paid[s] + added >= rec["start"][s]:
                c["allin"][0] += 1
        if kind in ("call", "raise") and s != seat and ph == "preflop":
            voluntary_before = True
            raised_before |= kind == "raise"
        if kind == "fold":
            folded.add(s)
        bets[s] += added
        paid[s] += added
    dealt = [x for x in range(len(rec["start"])) if rec["start"][x] > 0]
    at_end = [x for x in dealt if x not in folded]
    if seat in at_end and len(at_end) >= 2:
        c["sd_won"][1] = 1
        c["sd_won"][0] = float(rec["end"][seat] > rec["start"][seat])
    return c


def stats_job(job):
    from field.clone6_bot import CloneBot6, load_model
    from sim.chipzen_event import play_table
    model_path, key, opp_keys, seed = job
    model = _model(model_path, load_model)
    keys = [key] + list(opp_keys)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    seat_keys = [keys[i] for i in order]
    me = int(np.nonzero(order == 0)[0][0])
    bots = [CloneBot6(model, k, seed + 11 * i) for i, k in enumerate(seat_keys)]
    rec = play_table(bots, [START_STACK] * len(bots), 0, 3, seed, record=True)
    total = {k: [0.0, 0] for k in STYLE6}
    for r in rec["records"]:
        if sum(1 for x in r["start"] if x > 0) >= 3:
            CC.add_counts(total, style6(r, me))
    return key, total, rec["hands"], sum(rec["errors"])


def _model(path, loader):
    cache = CC._models()
    if path not in cache:
        cache[path] = loader(path, TABLES)
    return cache[path]


def stats(args):
    out = Path(args.out)
    d, info = CC.load_data(out)
    keys = info["bots"]
    records = json.load(gzip.open(out / "records.json.gz", "rt"))
    real = defaultdict(lambda: {k: [0.0, 0] for k in STYLE6})
    tables = defaultdict(list)  # bot -> the other players at each of its recorded tables
    seen = set()
    for r in records:
        for seat, b in enumerate(r["bots"]):
            if b < 0 or r["start"][seat] <= 0:
                continue
            CC.add_counts(real[keys[b]], style6(r, seat))
            if (r["m"], b) not in seen:
                seen.add((r["m"], b))
                tables[keys[b]].append([keys[x] for x in r["bots"] if x >= 0 and x != b])
    from field.clone6_bot import load_model
    model = load_model(out / args.model, TABLES)
    rng = np.random.default_rng(args.seed)
    jobs = []
    for b in info["targets"]:
        key = keys[b]
        if key not in model.index or not tables[key]:
            continue
        for _ in range(args.matches):
            opp = tables[key][int(rng.integers(len(tables[key])))]
            jobs.append((str(out / args.model), key, opp, args.seed + 7919 * len(jobs)))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(stats_job, jobs, chunksize=2)
    clone = defaultdict(lambda: {k: [0.0, 0] for k in STYLE6})
    hands, errors = Counter(), 0
    for key, total, h, e in res:
        CC.add_counts(clone[key], total)
        hands[key] += h
        errors += e
    (out / "stats6.json").write_text(json.dumps({"model": args.model, "real": real, "clone": clone,
                                                 "clone_hands": hands, "errors": errors}))
    print(f"stats: {len(jobs)} tables, errors {errors}")


# ----------------------------------------------------------------------------- report

def _rate(c):
    return c[0] / c[1] if c[1] else float("nan")


def report(args):
    out = Path(args.out)
    names = json.loads((out / "names.json").read_text())
    d, info = CC.load_data(out)
    nm = lambda k: names.get(k, k)[:22]  # noqa: E731
    lines = [f"rows {info['rows']} (multi-player {info['rows_multi']}), records {info['records']}, "
             f"counts {info['counts']}"]
    for f in sorted(out.glob("fidelity_*.json")):
        fid = json.loads(f.read_text())
        lines.append(f"\n{f.stem}: overall log loss {json.dumps({k: round(v, 4) for k, v in fid['overall'].items()})}")
        per = sorted(fid["per_bot"].values(), key=lambda r: -r["test"])
        lines.append(f"{'bot':<24}{'train':>7}{'test':>6}  {'copy':>6} {'pop':>6} {'table':>6}  acc copy/pop/table")
        for r in per[:args.top]:
            n, a = r["nll"], r["acc"]
            lines.append(f"{nm(r['key']):<24}{r['train']:>7}{r['test']:>6}  {n['clone']:6.3f} {n['population']:6.3f} "
                         f"{n['table']:6.3f}  {a['clone']:.2f}/{a['population']:.2f}/{a['table']:.2f}"
                         f"{'' if r['own_vector'] else '  (population vector)'}")
    st_path = out / "stats6.json"
    if st_path.exists():
        st = json.loads(st_path.read_text())
        lines.append(f"\nstyle, real / copy ({st['model']}; copies at first-round tables with the players each met)")
        lines.append(f"{'bot':<24}" + "".join(f"{k:>16}" for k in STYLE6))
        order = sorted(st["clone"], key=lambda k: -st["real"][k]["vpip"][1])
        for k in order[:args.top]:
            rr, cc = st["real"][k], st["clone"][k]
            lines.append(f"{nm(k):<24}" + "".join(f"{_rate(rr[s]):>8.2f}/{_rate(cc[s]):<7.2f}" for s in STYLE6))
    fld = out / "field.json"
    if fld.exists():
        f = json.loads(fld.read_text())
        lines.append(f"\n12:00 events since {f['since']}: {f['events']} ({f['complete_events']} complete); "
                     f"first-round tables {f['first_round_tables']}")
        lines.append(f"{'bot':<24}{'attend':>7}{'entries':>8}{'adv':>5}{'final':>6}{'won':>5}")
        for k, a in list(f["attendance"].items())[:args.top]:
            r = f["results"].get(k, {})
            lines.append(f"{nm(k):<24}{a:>7}{r.get('entries', 0):>8}{r.get('advanced', 0):>5}{r.get('final', 0):>6}"
                         f"{r.get('won', 0):>5}")
    text = "\n".join(lines)
    (out / "report.txt").write_text(text + "\n")
    print(text)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "events", "train", "fidelity", "stats", "report"))
    ap.add_argument("replays", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="build: only this many matches (smoke runs)")
    ap.add_argument("--with-hu", action="store_true", help="build: also the heads-up decisions of the 6-max bots")
    ap.add_argument("--min-target", type=int, default=300, help="build: multi-player decisions of a target bot")
    ap.add_argument("--since", default="2026-11-20", help="events: first date of the 12:00 field")
    ap.add_argument("--only-multi", action="store_true", help="train/fidelity: multi-player decisions only")
    ap.add_argument("--model", default=None, help="fidelity/stats: copy network file in --out")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=384)
    # a wider bot vector, replaced by the population's less often than in the heads-up pipeline: on
    # validation decisions at tables of three or more, 0.358 against 0.390 for 32 and 0.25
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.1, help="chance a bot's vector is replaced by the population's")
    ap.add_argument("--all", action="store_true", help="train: every match (no test matches)")
    ap.add_argument("--half", choices=("A", "B"), default=None, help="train: alternate matches of each bot")
    ap.add_argument("--name", default=None, help="train: output file name in --out")
    ap.add_argument("--min-own", type=int, default=150, help="training decisions a bot needs for its own vector")
    ap.add_argument("--cap", type=float, default=8000, help="decisions per bot at full weight in the loss")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--matches", type=int, default=40, help="stats: copy tables per target bot")
    ap.add_argument("--top", type=int, default=40, help="report: rows per table")
    args = ap.parse_args()
    if args.command == "fidelity":
        args.only_multi = True
    {"build": build, "events": events_cmd, "train": CC.train, "fidelity": CC.fidelity, "stats": stats,
     "report": report}[args.command](args)


if __name__ == "__main__":
    main()
