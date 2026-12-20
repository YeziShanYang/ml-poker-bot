# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""6-max training tables drawn from the daily event, with copies of its field in the seats.

The daily 6-max event (`sim/chipzen_event.py`) seats its entrants at first-round tables of up to
six that stop when three remain (two when there are three tables); the players left carry their
chips to the next round, whose tables start at the highest blind level any earlier table
reached, and the final table plays to one. Training for that format needs tables like the
event's: who sits there, with what stacks, at what level, and when the table stops.

`pool` plays the event replica with the copies only and keeps every table's start: round, the
entrants and their stacks, the starting level, the stopping count and the event's chips. A
training table (`sample_table`) is one of those starts with the learner in a random entrant's
place and stack, so second-round and final tables have the stacks, levels and players (the
stronger copies reach them more often) the event produces. A share of tables are single tables
(the 00:00 event's form): a first-round start played as a final table. Final tables play to one,
the hands dealt to two players played by the deployed heads-up policy for the learner's and pool
seats (`selfplay.rollout` with cfg "hu_model"; those decisions are not trained on), so a final
pays the event win itself. The tournament objective (`training/tourney.py`) values the end of
an earlier table: carried chips by their chance of winning the event, with one edge for the rest
of the event fitted from the replica (`objective`: the starting policy's event wins by its share
of the event's chips after the first round).

`Event6Session` is the training table (`training/v7_rollout.V7Session` with format "event6",
used by `training/selfplay.rollout` and `training/ppo.py --event6-pool`): in a field session the
other entrants are 6-max copies (`field/clone6_bot.CloneBot6`) from the run's copy network,
with the fine-tuned copies (`training/copy_rl.py`) playing the keys they were trained for; in a
pool or self-play session the learner's past versions or the learner itself take their seats,
on the same stacks.

    python -I training/event6.py pool --copies training/runs/chipzen_clone6 \\
        --strong-model training/runs/copy_rl2/lam0.001/policy_00500.npz --events 400 \\
        --out training/runs/format6/tables.json
    python -I training/event6.py objective --base training/runs/sm_v7_s1061/fit0/tourney.json \\
        --replica training/runs/chipzen_event/v63_strong.json --out training/runs/format6/objective.json
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.v7_rollout import V7Session, V7Store  # noqa: E402

TABLES = HOLDEM / "bot" / "models" / "tables.npz"
START_STACK = 10000
SINGLE_SHARE = 0.15  # share of training tables that are single tables (first-round starts played to two)


# ----------------------------------------------------------------------------- table starts

def _record_tables(job):
    """One copies-only replica event; returns its tables' starts."""
    from sim import chipzen_event as EV
    starts = []

    def after_table(keys, table, context):
        first = table["records"][0] if table["records"] else None
        stacks = first["start"] if first else []
        if len(stacks) != len(keys):
            return
        starts.append({"round": int(context["round"]), "final": bool(context["final"]), "stop": int(context["stop"]),
                       "level": int(context["level"]), "field_chips": int(context["field_chips"]),
                       "keys": list(keys), "stacks": [int(x) for x in stacks]})

    EV.run_event(job, after_table=after_table)
    return starts


def strong_spec(path):
    """{"model": path, "keys": [...]} for a fine-tuned copy file (its meta lists the keys), or None."""
    if not path:
        return None
    meta = json.loads(str(np.load(path)["meta"]))
    return {"model": str(Path(path).resolve()), "keys": list(meta.get("strong", []))}


def cmd_pool(args):
    copies = Path(args.copies)
    field = json.loads((copies / "field.json").read_text())
    names = json.loads((copies / "names.json").read_text())
    attendance = field["attendance"]
    fixed = max(attendance, key=lambda k: field["results"].get(k, {}).get("won", 0))
    jobs = [{"seed": args.seed + i, "spec": None, "model": str(copies / args.model), "attendance": attendance,
             "structures": field["first_round_tables"], "fixed": fixed, "names": names, "format": "event",
             "strong": strong_spec(args.strong_model)} for i in range(args.events)]
    t = time.time()
    tables = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, starts in enumerate(pool.imap(_record_tables, jobs, chunksize=1)):
            tables.extend(starts)
            if (i + 1) % max(1, args.events // 10) == 0:
                print(f"{i + 1}/{args.events} events, {len(tables)} tables, {time.time() - t:.0f} s", flush=True)
    out = {"copies": str(copies / args.model), "strong": args.strong_model, "events": args.events, "seed": args.seed,
           "tables": tables}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    by = {}
    for x in tables:
        k = "final" if x["final"] else f"round {x['round']}"
        by[k] = by.get(k, 0) + 1
    print(f"{len(tables)} table starts from {args.events} events ({by}) -> {args.out}")


# ----------------------------------------------------------------------------- training tables

def sample_table(rng, tables, single_share=SINGLE_SHARE, final_to_one=False):
    """A training table: a recorded table start (dict: kind, keys, stacks, start_level, advance,
    final, field_chips), or with chance `single_share` a first-round start played as a single
    table. Final and single tables stop at two (the heads-up policy plays on), or with
    `final_to_one` play to one (the rollout plays the heads-up hands with the heads-up policy)."""
    last = 1 if final_to_one else 2
    if rng.random() < single_share:
        firsts = [x for x in tables if x["round"] == 1]
        x = firsts[int(rng.integers(len(firsts)))]
        return {"kind": "single_table", "keys": list(x["keys"]), "stacks": [START_STACK] * len(x["keys"]),
                "start_level": 0, "advance": last, "final": True, "field_chips": START_STACK * len(x["keys"])}
    x = tables[int(rng.integers(len(tables)))]
    if x["final"]:
        kind, advance = "final", last
    else:
        kind, advance = ("first_round" if x["round"] == 1 else "middle"), int(x["stop"])
    return {"kind": kind, "keys": list(x["keys"]), "stacks": [int(s) for s in x["stacks"]],
            "start_level": int(x["level"]), "advance": advance, "final": bool(x["final"]),
            "field_chips": int(x["field_chips"])}


_COPIES = {}


def copy_model(path):
    if path not in _COPIES:
        from field.clone6_bot import load_model
        _COPIES[path] = load_model(path, TABLES)
    return _COPIES[path]


def strong_keys(path):
    key = ("keys", path)
    if key not in _COPIES:
        _COPIES[key] = set(strong_spec(path)["keys"]) if path else set()
    return _COPIES[key]


class Event6Session(V7Session):
    """A training table drawn by `sample_table` (module notes). cfg: "event_pool" (the table
    starts), "copies6" (copy network path), "copies6_strong" (fine-tuned copy file or None),
    "single_share", "copy_mix_pool" (chance a copy's seat goes to a pool policy instead)."""

    def __init__(self, rng, cfg, n_pool, seed, objective):
        self.copies_path = cfg["copies6"]  # set before seating (V7Session.__init__ seats the table)
        self.strong_path = cfg.get("copies6_strong")
        self.copy_mix_pool = float(cfg.get("copy_mix_pool", 0.0))
        self.n_pool = n_pool
        super().__init__(rng, {**cfg, "format": "event6"}, n_pool, seed, objective)
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))

    def draw_episode(self, rng, cfg):
        return sample_table(rng, cfg["event_pool"], float(cfg.get("single_share", SINGLE_SHARE)),
                            final_to_one=bool(cfg.get("hu_model")))

    def _seat_episode(self, rng, episode, seed):
        """The learner takes a random entrant's place and stack; in a field session the other
        entrants are their copies, in a pool session pool policies, in self-play the learner."""
        from field.clone6_bot import CloneBot6
        keys, stacks_in = episode["keys"], episode["stacks"]
        n_play = len(stacks_in)
        order = [int(i) for i in rng.permutation(n_play)]  # entrant order[0] is the learner's place
        learners = [s for s in range(self.n) if self.agents[s][0] == "L"]
        others = [s for s in range(self.n) if self.agents[s][0] != "L"]
        rng.shuffle(learners)
        rng.shuffle(others)
        playing = (learners + others)[:n_play]
        stacks = [0] * self.n
        path, strong_path = self.copies_path, self.strong_path
        strong = strong_keys(strong_path)
        for s, i in zip(playing, order):
            stacks[s] = int(stacks_in[i])
            if self.agents[s][0] != "B":
                continue
            if self.n_pool and rng.random() < self.copy_mix_pool:
                self.agents[s] = ("P", int(rng.integers(self.n_pool)))
                self.names[s] = "pool"
                continue
            k = keys[i]
            model = copy_model(strong_path) if k in strong else copy_model(path)
            self.agents[s] = ("B", CloneBot6(model, k, seed * 31 + s))
            self.names[s] = "copy"
        self.stacks = stacks
        self.initial_stacks = list(stacks)
        self.tour = {k: v for k, v in episode.items() if k != "keys"}
        self.start_level = int(episode["start_level"])
        live = [s for s in range(self.n) if stacks[s] > 0]
        self.dealer = live[int(rng.integers(len(live)))]
        from training import tourney
        sb, bb = tourney.blinds(self.start_level)
        self._bot_hook_all("on_match_start", lambda s: {
            "type": "match_start", "match_id": f"train_{seed}", "your_seat": s,
            "seats": [{"seat": t, "display_name": f"seat{t}", "is_self": t == s} for t in range(self.n)],
            "game_config": {"small_blind": sb, "big_blind": bb, "starting_stack": max(stacks),
                            "num_players": len(live)}})

    def key(self, seat):
        return f"{self.kind}/{self.tour.get('kind', 'table')}"

    def finish_hand(self, rng, store):
        """Objective rewards at the hand's end (`V7Session.finish_v7_hand`)."""
        if not hasattr(store, "finish_run_lambda"):  # a persisted table played out with a throwaway store
            store = V7Store()
        self.finish_v7_hand(rng, store, {})


# ----------------------------------------------------------------------------- objective

def carry_rows(paths):
    """(share of the event's chips after the first round, won) of the hero's advancing entries in
    replica runs (sim/chipzen_event.py; the share from the hero's share of its table's chips)."""
    rows = []
    for path in paths:
        for e in json.loads(Path(path).read_text())["events"]:
            h = e["entrants"].get("hero")
            if h is None or len(e["sizes"]) < 2 or not h["advanced"]:
                continue
            rows.append((h["r1_share"] * float(np.mean(e["sizes"])) / sum(e["sizes"]), float(h["won"])))
    return rows


def fit_carry_scale(rows, grid=np.linspace(0.0, 40.0, 401)):
    """Maximum-likelihood edge k of W(s) = (1 - exp(-k s)) / (1 - exp(-k)) for (share, won) rows."""
    from training.objective import win_prob
    s = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    best, best_ll = 0.0, -np.inf
    for k in grid:
        p = np.clip(win_prob(s, k), 1e-6, 1 - 1e-6)
        ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
        if ll > best_ll:
            best, best_ll = float(k), ll
    return best


def cmd_objective(args):
    """The training objective: `--base`'s final-table edge and corrections, carried chips valued
    by the edge fitted on the replica runs, the first-round corrections reset (fitted to the old
    value of chips; they only shape rewards)."""
    from training.tourney import SixMaxTourney
    base = json.loads(Path(args.base).read_text())
    rows = carry_rows(args.replica)
    k = fit_carry_scale(rows)
    obj = SixMaxTourney(**{**{key: v for key, v in base.items() if key != "kind"}, "carry_scale": k,
                           "coef_table": [0.0] * len(base["coef_table"])})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(obj.to_dict(), indent=1))
    s = np.array([r[0] for r in rows])
    print(f"carry edge {k:.2f} from {len(rows)} advancing entries (mean share {s.mean():.3f}, "
          f"won {np.mean([r[1] for r in rows]):.3f}); value of 1/24 of the chips "
          f"{obj.carry_value(1, 24, 1):.3f} -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool", help="table starts from copies-only replica events")
    p.add_argument("--copies", required=True, help="copies run folder (field.json, names.json, the network)")
    p.add_argument("--model", default="copy6_all.npz")
    p.add_argument("--strong-model", default=None)
    p.add_argument("--events", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=9100)
    p.add_argument("--out", required=True)
    o = sub.add_parser("objective", help="the training objective with carried chips valued from replica runs")
    o.add_argument("--base", required=True, help="a tourney.json (training/tourney.py fit)")
    o.add_argument("--replica", nargs="+", required=True, help="replica runs with the starting policy as the hero")
    o.add_argument("--out", required=True)
    args = ap.parse_args()
    {"pool": cmd_pool, "objective": cmd_objective}[args.cmd](args)


if __name__ == "__main__":
    main()
