# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A local replica of Chipzen's daily 12:00 UTC 6-max event, played by copies of its real field.

The event, as the recorded tables show (`training/chipzen_clone6.py events`):

- first-round tables of up to six players with 10,000 chips at 50/100 play until a fixed number
  remain, who carry their chips on: three each from two or four tables, two each from three;
- with four first-round tables, the twelve advancers play two middle-round tables that also
  stop at three;
- the six who are left play the final table to one winner;
- blinds rise every 20 hands on Chipzen's schedule (`training.tourney.TOURNEY_LEVELS`), and a
  round starts at the highest level any table of the previous round reached.

The entrants are the bot under test (the hero), the copy of one fixed bot (`--fixed`, given as
a key in the copies' run folder) and copies drawn from the event's recorded entrants in
proportion to how often each attended (`field.json`). The number and size of the first-round
tables follow the recorded events. Seats and tables are drawn at random. Every seat gets its
real display name at match start, so a hero with heads-up specialists uses them.

Each event's seed fixes its entrants, tables, seats and the cards of every table (by round and
table index), so runs with the same seeds compare event by event (`compare`). For the hero and
the fixed bot it reports, with 95% intervals: event wins, finals reached, first-round advances
and mean finishing place; for every copy it reports the same rates, to compare with the real
bots' records. `--format table` plays one winner-take-all table of six from 10,000 chips (the
00:00 event's usual form) with the same entrant draw instead.

    python -I sim/chipzen_event.py run --copies runs/chipzen_clone6 --models runs/chipzen_v63/bot/models \\
        --events 400 --out runs/chipzen_event/v63.json
    python -I sim/chipzen_event.py run --copies runs/chipzen_clone6 --no-hero --events 400 --out field.json
    python -I sim/chipzen_event.py compare a.json b.json
"""

import argparse
import json
import math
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

TABLES = HOLDEM / "bot" / "models" / "tables.npz"
START_STACK = 10000
HERO = "hero"
SEATS = 6


def _levels():
    from training.tourney import blinds, level_at
    return blinds, level_at


# ----------------------------------------------------------------------------- tables

def play_table(bots, stacks, start_level, stop, seed, names=None, first_dealer=None, record=False, max_hands=1500):
    """Play one table with `bots[s]` in seat s from `stacks` at level index `start_level` until
    at most `stop` players have chips. Returns the end stacks, each seat's place at the table
    (players left rank by chips; seats out in one hand rank by their chips at its start),
    the hands played, the level index the last hand was played at, the seats' decision errors
    and decision times, and with `record` each hand's start and end stacks, blinds, dealer,
    hole cards, board and history (the format `training/chipzen_clone6.py` reads)."""
    from chipzen import GameState  # noqa: F401  (the harness's seats need the SDK)

    from nlhe.engine import Hand, next_dealer
    from sim.harness import Seat, _deck, _seat_seeds, play_hand, stable_seed
    blinds, level_at = _levels()
    seats = [Seat(b, sd) for b, sd in zip(bots, _seat_seeds(seed, len(bots)))]
    stacks = [int(x) for x in stacks]
    live = [s for s, x in enumerate(stacks) if x > 0]
    sb0, bb0 = blinds(start_level)
    names = names or [f"seat{s}" for s in range(len(bots))]
    roster = [{"seat": s, "display_name": names[s], "participant_id": f"p_{s}"} for s in range(len(bots))]
    config = {"variant": "nlhe", "starting_stack": int(np.mean([stacks[s] for s in live])), "small_blind": sb0,
              "big_blind": bb0, "ante": 0, "num_players": len(bots)}
    for s, seat in enumerate(seats):
        seat.call("on_match_start", {"type": "match_start", "match_id": f"local-{seed}",
                                     "seats": [dict(r, is_self=(r["seat"] == s)) for r in roster],
                                     "game_config": config, "turn_timeout_ms": 5000, "your_seat": s})
    deck_rng = np.random.default_rng(stable_seed(seed, "deck"))
    dealer = live[(seed // 7) % len(live)] if first_dealer is None else first_dealer
    out_hand, out_chips = {}, {}
    showdowns = {s: [0, 0] for s in range(len(stacks))}  # [won, reached] in hands dealt to three or more
    records = []
    hands, level = 0, start_level
    while sum(1 for x in stacks if x > 0) > stop and hands < max_hands:
        hands += 1
        level = level_at(start_level, hands)
        sb, bb = blinds(level)
        hand = Hand(stacks, dealer, sb, bb, 0, _deck(deck_rng), hands)
        play_hand(hand, seats)
        for s in range(len(stacks)):
            if stacks[s] > 0 and hand.stacks[s] <= 0:
                out_hand[s], out_chips[s] = hands, stacks[s]
        at_end = [s for s in range(len(stacks)) if stacks[s] > 0 and s not in hand.folded]
        if len(at_end) >= 2 and sum(1 for x in stacks if x > 0) >= 3:
            for s in at_end:
                showdowns[s][0] += hand.stacks[s] > stacks[s]
                showdowns[s][1] += 1
        if record:
            records.append({"n": hands, "bb": bb, "dealer": dealer, "start": list(stacks), "end": list(hand.stacks),
                            "hole": {s: [int(c) for c in cs] for s, cs in hand.hole.items()},
                            "full_board": [int(c) for c in hand.full_board],
                            "history": [dict(e) for e in hand.history]})
        stacks = list(hand.stacks)
        dealer = next_dealer(stacks, dealer)
    for seat in seats:
        seat.call("on_match_end", {"type": "match_end", "final_stacks": stacks})
    alive = sorted((s for s in range(len(stacks)) if stacks[s] > 0), key=lambda s: -stacks[s])
    busted = sorted(out_hand, key=lambda s: (-out_hand[s], -out_chips[s]))
    place = {s: i + 1 for i, s in enumerate(alive + busted)}
    out = {"end": stacks, "place": place, "hands": hands, "level": level, "errors": [s.errors for s in seats],
           "decide_ms": [s.decide_ms for s in seats], "showdowns": showdowns}
    if record:
        out["records"] = records
    return out


# ----------------------------------------------------------------------------- event plan

def advance_count(n_tables):
    """Players each table of a round of `n_tables` sends on (two or four tables: three, three: two;
    one table: the final, played to one)."""
    if n_tables <= 1:
        return 1
    return 2 if n_tables == 3 else 3


def table_sizes(n, n_tables):
    """`n` players over `n_tables` tables as evenly as possible."""
    base, extra = divmod(n, n_tables)
    return [base + (i < extra) for i in range(n_tables)]


def draw_structure(rng, structures):
    """First-round table sizes drawn from the recorded events ({"4:6,6,6,6": count, ...}); only
    events with two or more tables."""
    keys = [k for k in structures if int(k.split(":")[0]) >= 2]
    p = np.array([structures[k] for k in keys], dtype=float)
    k = keys[int(rng.choice(len(keys), p=p / p.sum()))]
    return [int(x) for x in k.split(":")[1].split(",")]


def draw_entrants(rng, n, attendance, fixed, hero):
    """`n` entrants: the hero (if any), the fixed bot or bots (a key or a list of keys, if any)
    and others drawn without replacement in proportion to their recorded attendance."""
    fixed = [fixed] if isinstance(fixed, str) else list(fixed or [])
    out = ([HERO] if hero else []) + fixed
    pool = [k for k in attendance if k not in out]
    w = np.array([attendance[k] for k in pool], dtype=float)
    take = rng.choice(len(pool), size=n - len(out), replace=False, p=w / w.sum())
    return out + [pool[i] for i in take]


def out_places(groups, places_left):
    """Event places of the players out in a round: `groups` maps a table place to the players
    who finished there; `places_left` players started the round. They take the places below
    everyone still in, better table places first, sharing the places of their group (mean)."""
    out = {}
    nxt = places_left - sum(len(v) for v in groups.values())
    for tp in sorted(groups):
        group = groups[tp]
        for k in group:
            out[k] = nxt + 1 + (len(group) - 1) / 2
        nxt += len(group)
    return out


# ----------------------------------------------------------------------------- event

_CACHE = {}


def _copies(path):
    if path not in _CACHE:
        from field.clone6_bot import load_model
        _CACHE[path] = load_model(path, TABLES)
    return _CACHE[path]


def _bots(keys, spec, model_path, seed, strong=None):
    """The table's bots: the hero from `spec`, copies from `model_path`, and the keys listed in
    `strong` ({"model": path, "keys": [...]}) from that model instead."""
    from field.clone6_bot import CloneBot6
    from sim.evaluate import _bot_factory
    model = _copies(model_path)
    strong_keys = set(strong["keys"]) if strong else set()
    out = []
    for i, k in enumerate(keys):
        if k == HERO:
            out.append(_bot_factory(spec, seed + 101 * i)())
        elif k in strong_keys:
            out.append(CloneBot6(_copies(strong["model"]), k, seed + 101 * i))
        else:
            out.append(CloneBot6(model, k, seed + 101 * i))
    return out


def play_round_table(keys, chips, level, stop, seed, spec, model_path, names, strong=None, make_bots=None,
                     context=None, record=False):
    """Play one table of an event. `make_bots(keys, seed, context)`, when given, builds the bots
    (else `_bots`); `context` describes the table (round, final, stop, field chips)."""
    bots = make_bots(keys, seed, context) if make_bots else _bots(keys, spec, model_path, seed, strong)
    t = play_table(bots, chips, level, stop, seed, names=[names.get(k, k[:12]) if k != HERO else HERO for k in keys],
                   record=record)
    hero = keys.index(HERO) if HERO in keys else -1
    return t, hero


def run_event(job, make_bots=None, after_table=None):
    """One event. job: dict with seed, spec (hero bot spec or None), model, attendance,
    structures, fixed (a key or a list), names, format, and optionally strong ({"model": path,
    "keys": [...]}: those copies play that model). Returns each entrant's result and the hero's
    decision statistics.

    For training: `make_bots(keys, seed, context)` builds each table's bots, and
    `after_table(keys, table, context)` receives each table's result with its hand records."""
    seed, spec = job["seed"], job["spec"]
    rng = np.random.default_rng([seed, 7])
    t0 = time.time()
    if job["format"] == "table":
        sizes = [SEATS]
    else:
        sizes = draw_structure(rng, job["structures"])
    entrants = draw_entrants(rng, sum(sizes), job["attendance"], job["fixed"], spec is not None)
    order = rng.permutation(len(entrants))
    seated = [entrants[i] for i in order]
    res = {k: {"round": 1, "place": None, "advanced": False, "final": False, "won": False, "r1_share": None,
               "sd": [0, 0]} for k in entrants}
    hero_ms, hero_errors = [], 0
    tables, pos = [], 0
    for n in sizes:
        tables.append(seated[pos:pos + n])
        pos += n
    level, rnd, places_left = 0, 1, len(entrants)
    chips = {k: START_STACK for k in entrants}
    while True:
        n_tables = len(tables)
        final = n_tables == 1
        stop = 1 if final else advance_count(n_tables)
        results, next_level = [], level
        for ti, keys in enumerate(tables):
            context = {"round": rnd, "table": ti, "final": final, "stop": stop, "level": level,
                       "field_chips": START_STACK * len(entrants)}
            t, hero = play_round_table(keys, [chips[k] for k in keys], level, stop, seed * 1000 + rnd * 10 + ti,
                                       spec, job["model"], job["names"], strong=job.get("strong"),
                                       make_bots=make_bots, context=context, record=after_table is not None)
            if after_table is not None:
                after_table(keys, t, context)
            results.append((keys, t))
            next_level = max(next_level, t["level"])
            if hero >= 0:
                hero_ms += t["decide_ms"][hero]
                hero_errors += t["errors"][hero]
        out_by_table_place = defaultdict(list)
        advancers = []
        for keys, t in results:
            table_chips = max(1, sum(t["end"]))
            for s, k in enumerate(keys):
                chips[k] = t["end"][s]
                res[k]["round"] = rnd
                res[k]["sd"][0] += t["showdowns"][s][0]
                res[k]["sd"][1] += t["showdowns"][s][1]
                if rnd == 1:
                    res[k]["r1_share"] = t["end"][s] / table_chips
                if final:
                    res[k]["place"] = t["place"][s]
                    res[k]["final"] = True
                    res[k]["won"] = t["place"][s] == 1
                elif t["end"][s] > 0:
                    advancers.append(k)
                    if rnd == 1:
                        res[k]["advanced"] = True
                else:
                    out_by_table_place[t["place"][s]].append(k)
        if final:
            break
        for k, pl in out_places(out_by_table_place, places_left).items():
            res[k]["place"] = pl
        places_left = len(advancers)
        level, rnd = next_level, rnd + 1
        perm = rng.permutation(len(advancers))
        advancers = [advancers[i] for i in perm]
        n_next = max(1, math.ceil(len(advancers) / SEATS))
        sizes_next = table_sizes(len(advancers), n_next)
        tables, pos = [], 0
        for n in sizes_next:
            tables.append(advancers[pos:pos + n])
            pos += n
    return {"seed": seed, "sizes": sizes, "entrants": res, "hero_ms_max": float(max(hero_ms or [0.0])),
            "hero_ms_mean": float(np.mean(hero_ms)) if hero_ms else 0.0, "hero_decisions": len(hero_ms),
            "hero_errors": hero_errors, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- summaries

def _ci_rate(xs):
    xs = np.asarray(xs, dtype=float)
    if not len(xs):
        return float("nan"), float("nan")
    p = xs.mean()
    return float(p), float(1.96 * math.sqrt(max(p * (1 - p), 1e-12) / len(xs)))


def _ci_mean(xs):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()) if len(xs) else float("nan"), float("nan")
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / math.sqrt(len(xs)))


def summarize(events, key):
    rows = [e["entrants"][key] for e in events if key in e["entrants"]]
    if not rows:
        return None
    first = [e for e in events if key in e["entrants"] and len(e["sizes"]) > 1]
    return {"events": len(rows),
            "won": _ci_rate([r["won"] for r in rows]),
            "final": _ci_rate([r["final"] for r in rows]),
            "advanced": _ci_rate([e["entrants"][key]["advanced"] for e in first]),
            "won_given_final": _ci_rate([r["won"] for r in rows if r["final"]]),
            "place": _ci_mean([r["place"] for r in rows]),
            "field_size": float(np.mean([sum(e["sizes"]) for e in events if key in e["entrants"]]))}


def per_bot(events):
    c = defaultdict(Counter)
    for e in events:
        multi = len(e["sizes"]) > 1
        for k, r in e["entrants"].items():
            c[k]["entries"] += 1
            c[k]["advanced"] += r["advanced"] if multi else 0
            c[k]["first_round"] += multi
            c[k]["final"] += r["final"]
            c[k]["won"] += r["won"]
            c[k]["place_sum"] += r["place"]
            c[k]["field_sum"] += sum(e["sizes"])
            if multi and r.get("r1_share") is not None:
                c[k]["r1_share_sum"] += r["r1_share"]
            sd = r.get("sd") or [0, 0]
            c[k]["sd_won"] += sd[0]
            c[k]["sd_n"] += sd[1]
    return {k: dict(v) for k, v in c.items()}


METRICS = (("advance", "first-round advance"), ("r1_share", "chip share when a first-round table ends"),
           ("place", "mean place (per entrant)"), ("rel_place", "mean place / field size"),
           ("sd_won", "showdowns won (3+ players)"))


def bot_metrics(c):
    """Rates of one bot's counts (`per_bot`, or the real records in field.json)."""
    n = max(1, c.get("entries", 0))
    fr = max(1, c.get("first_round", c.get("entries", 0)))
    out = {"advance": c.get("advanced", 0) / fr, "r1_share": c.get("r1_share_sum", 0.0) / fr,
           "place": c.get("place_sum", 0.0) / n, "rel_place": c.get("place_sum", 0.0) / max(1, c.get("field_sum", 1)),
           "sd_won": c.get("sd_won", 0) / c["sd_n"] if c.get("sd_n") else float("nan"),
           "sd_n": c.get("sd_n", 0), "final": c.get("final", 0) / n, "won": c.get("won", 0) / n}
    return out


def real_vs_replica(real, replica, min_entries=5):
    """Rows (key, entries, real metrics, replica metrics) for bots with `min_entries` real
    entries that played in the replica, and per metric: Spearman correlation, mean gap (real
    minus replica) and mean absolute gap."""
    rows = []
    for k, r in real.items():
        if r.get("entries", 0) >= min_entries and k in replica:
            rows.append((k, r["entries"], bot_metrics(r), bot_metrics(replica[k])))
    summary = {}
    for m, _label in METRICS + (("final", ""), ("won", "")):
        pairs = [(a[m], b[m]) for _k, _n, a, b in rows if not (math.isnan(a[m]) or math.isnan(b[m]))]
        if len(pairs) >= 4:
            x, y = np.array(pairs).T
            summary[m] = {"spearman": _spearman(x, y), "gap": float((x - y).mean()), "abs_gap": float(np.abs(x - y).mean()),
                          "n": len(pairs)}
    if rows:
        won = sum(r[2]["sd_won"] * r[2]["sd_n"] for r in rows if r[2]["sd_n"])
        n = sum(r[2]["sd_n"] for r in rows)
        rep = [replica[k] for k, *_ in rows]
        summary["sd_pooled"] = {"real": won / max(1, n), "real_n": n,
                                "replica": sum(c.get("sd_won", 0) for c in rep) / max(1, sum(c.get("sd_n", 0) for c in rep))}
    return rows, summary


def _fmt(x, pct=True):
    if x is None:
        return "-"
    m, h = x
    return f"{100 * m:5.1f} ± {100 * h:4.1f}%" if pct else f"{m:5.2f} ± {h:4.2f}"


def report_lines(data, names=None, real=None):
    names = names or {}
    lines = [f"{data['format']} format, {len(data['events'])} events, copies {data['copies']}, hero {data.get('hero')}"]
    if data.get("strong"):
        lines.append(f"fine-tuned copies {data['strong']['model']} for {len(data['strong']['keys'])} bots: "
                     + ", ".join(names.get(k, k)[:20] for k in data["strong"]["keys"]))
    for label, key in (("hero", HERO), ("fixed bot", data.get("fixed"))):
        if not key:
            continue
        s = summarize(data["events"], key)
        if not s:
            continue
        if data["format"] == "table":
            lines.append(f"{label:<10} tables {s['events']}  won {_fmt(s['won'])}  "
                         f"place {_fmt(s['place'], False)} of {s['field_size']:.1f}")
            continue
        lines.append(f"{label:<10} events {s['events']}  won {_fmt(s['won'])}  final {_fmt(s['final'])}  "
                     f"first-round advance {_fmt(s['advanced'])}  won given final {_fmt(s['won_given_final'])}  "
                     f"place {_fmt(s['place'], False)} of {s['field_size']:.1f}")
    ev = data["events"]
    if any(e["hero_decisions"] for e in ev):
        lines.append(f"hero decisions {sum(e['hero_decisions'] for e in ev)}, errors {sum(e['hero_errors'] for e in ev)}, "
                     f"slowest {max(e['hero_ms_max'] for e in ev):.0f} ms, mean "
                     f"{np.average([e['hero_ms_mean'] for e in ev], weights=[max(1, e['hero_decisions']) for e in ev]):.0f} ms")
    pb = per_bot(ev)
    if real:
        rows, summary = real_vs_replica(real, pb)
        if rows:
            rows.sort(key=lambda x: -x[2]["advance"])
            lines.append(f"\nreal / replica, bots with 5+ recorded entries ({len(rows)}):")
            lines.append(f"{'bot':<22}{'entries':>8} {'advance':>12} {'r1 share':>12} {'place/field':>12} "
                         f"{'sd won (n real)':>20} {'final':>12} {'won':>12}")
            for k, n, a, b in rows:
                lines.append(f"{names.get(k, k)[:20]:<22}{n:>8} {a['advance']:5.2f}/{b['advance']:<6.2f} "
                             f"{a['r1_share']:5.2f}/{b['r1_share']:<6.2f} {a['rel_place']:5.2f}/{b['rel_place']:<6.2f} "
                             f"{a['sd_won']:5.2f}/{b['sd_won']:<5.2f}({a['sd_n']:>4}) "
                             f"{a['final']:5.2f}/{b['final']:<6.2f} {a['won']:5.2f}/{b['won']:<6.2f}")
            for m, label in METRICS + (("final", "finals reached"), ("won", "events won")):
                if m in summary:
                    x = summary[m]
                    lines.append(f"{label}: Spearman {x['spearman']:.2f}, mean gap real - replica {x['gap']:+.3f}, "
                                 f"mean absolute gap {x['abs_gap']:.3f} ({x['n']} bots)")
            if "sd_pooled" in summary:
                x = summary["sd_pooled"]
                lines.append(f"showdowns won, pooled over these bots: real {x['real']:.3f} ({x['real_n']} showdowns), "
                             f"replica {x['replica']:.3f}")
    return lines


def _spearman(x, y):
    from training.chipzen_clone import spearman
    return float(spearman(np.asarray(x, float), np.asarray(y, float)))


# ----------------------------------------------------------------------------- commands

def hero_spec(models, equity_samples):
    from training.tourney import hero_spec as spec
    return spec(models, equity_samples)


def cmd_run(args):
    copies = Path(args.copies)
    field = json.loads((copies / "field.json").read_text())
    names = json.loads((copies / "names.json").read_text())
    model = str(copies / args.model)
    from field.clone6_bot import load_model
    have = set(load_model(model, TABLES).bots)
    skip = {x.strip() for x in (args.exclude or "").split(",") if x.strip()}
    attendance = {k: v for k, v in field["attendance"].items() if names.get(k, k) not in skip}
    fixed = args.fixed or max((k for k in attendance), key=lambda k: field["results"].get(k, {}).get("won", 0))
    spec = None if args.no_hero else hero_spec(args.models, args.equity_samples)
    strong = None
    if args.strong_model:  # fine-tuned copies (training/copy_rl.py): its meta lists the keys it plays
        meta = json.loads(str(np.load(args.strong_model)["meta"]))
        strong = {"model": str(Path(args.strong_model).resolve()), "keys": list(meta.get("strong", []))}
    jobs = [{"seed": args.seed + i, "spec": spec, "model": model, "attendance": attendance,
             "structures": field["first_round_tables"], "fixed": fixed, "names": names, "format": args.format,
             "strong": strong}
            for i in range(args.events)]
    t = time.time()
    events = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, e in enumerate(pool.imap(run_event, jobs, chunksize=1)):
            events.append(e)
            if (i + 1) % max(1, args.events // 10) == 0:
                print(f"{i + 1}/{args.events} events, {time.time() - t:.0f} s", flush=True)
    data = {"format": args.format, "copies": str(copies / args.model), "hero": None if args.no_hero else args.models,
            "strong": strong,
            "equity_samples": args.equity_samples, "fixed": fixed, "seed": args.seed, "events": events,
            "own_vector": {k: k in have for k in attendance}, "seconds": round(time.time() - t, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data))
    real = field["results"] if args.format == "event" else None
    text = "\n".join(report_lines(data, names, real))
    Path(args.out).with_suffix(".txt").write_text(text + "\n")
    print(text)


def cmd_compare(args):
    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())
    eb = {e["seed"]: e for e in b["events"]}
    pairs = [(e, eb[e["seed"]]) for e in a["events"] if e["seed"] in eb]
    for key, label in ((HERO, "hero"), (a.get("fixed"), "fixed bot")):
        if not key:
            continue
        ps = [(x["entrants"][key], y["entrants"][key]) for x, y in pairs if key in x["entrants"] and key in y["entrants"]]
        if not ps:
            continue
        for m in ("won", "final", "advanced"):
            d = np.array([float(x[m]) - float(y[m]) for x, y in ps])
            print(f"{label} {m}: a - b {100 * d.mean():+.1f} ± {100 * 1.96 * d.std(ddof=1) / math.sqrt(len(d)):.1f} points "
                  f"({len(d)} paired events)")
        d = np.array([x["place"] - y["place"] for x, y in ps])
        print(f"{label} place: a - b {d.mean():+.2f} ± {1.96 * d.std(ddof=1) / math.sqrt(len(d)):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--copies", required=True, help="copies run folder (field.json, names.json, the network)")
    r.add_argument("--model", default="copy6_all.npz")
    r.add_argument("--strong-model", default=None,
                   help="fine-tuned copies (training/copy_rl.py) that replace the copies of the keys in its meta")
    r.add_argument("--models", default=str(HOLDEM / "training" / "runs" / "chipzen_v63" / "bot" / "models"))
    r.add_argument("--no-hero", action="store_true", help="copies only")
    r.add_argument("--fixed", default=None, help="key of the bot always entered (default: most recorded wins)")
    r.add_argument("--exclude", default=None, help="display names left out of the field (the hero's own bots)")
    r.add_argument("--format", choices=("event", "table"), default="event")
    r.add_argument("--events", type=int, default=200)
    r.add_argument("--equity-samples", type=int, default=1000)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--seed", type=int, default=7000)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
