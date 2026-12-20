# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Recorded Chipzen matches as opponent-model data (`train_opponent.py --real`): heads-up
matches by default, tables of three to six players with `--format 6max`.

Each match is replayed through `nlhe.engine`. The shown hole cards and the board are dealt
as recorded and the cards nobody saw are random, which changes none of the actions. A
hand is dropped when the replay disagrees with the record: a seat acting out of turn or
after the hand ended, an action the engine does not accept as sent, a different amount,
or (when the cards that decided the pot are known) different stacks afterwards.

Replays fetched without a login list hole cards only for the seats shown at showdown
(`hole_cards_hidden`); a logged-in fetch lists every seat's. Only cards a player could have
seen live (those of the players still in when the replay reaches a showdown) go into the
hand records and match memory; every known card labels the rows. A row is `direct` when its hand came with every seat's cards: the target's
combo is known at each of its decisions however the hand ended, so training can score the
reply given the true combo. Otherwise only showdown hands carry a combo (`shown_public`),
and training sums the reply over the hidden cards.

For every target bot in a match, from each other seat's point of view (the observer; heads-up
there is one):

- one hand record per hand (`opponent_model.hand_record`: the target's play, its cards
  when shown), for the target's running state;
- one row at each of the observer's decisions while the target is still in the hand: the
  opponent model's inputs (no hole cards, board-only suit labels; our cards for masking only
  when they were shown), the observer's action, the target's reply when the target acts next
  on the same street, and the target's combo when it was shown. When the observer's and the
  target's cards were shown, the row also holds the shipped range model's inputs
  (hole-labelled cards, tracked tendencies of the opponents in the hand as the bot computes
  them, match memory) so the two can be compared on the same rows.

The replay JSON is untrusted: run this with `python -I`, from outside the data folder.

    python -I training/chipzen_real.py <replay dir> <out.npz> [--workers 8] [--format 6max]
"""

import argparse
import gzip
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe.engine import PHASES, Hand  # noqa: E402
from nlhe.memory import MatchMemory  # noqa: E402
from nlhe.obs import observe, opponents_in_hand  # noqa: E402
from nlhe.opponent_model import hand_record, spectator_buckets, spectator_cards  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.range_model import canonical_combo_index, target_inputs  # noqa: E402
from nlhe.ranges import observed_action  # noqa: E402
from sim.chipzen_replay import BLIND_ACTIONS, _dealer, _deck  # noqa: E402

N_ACTIONS = 7


def _tables():
    from training.selfplay import tables
    return tables()


def parse_match(job):
    """Rows, hand records and counts for one match file. job: (path, match index,
    {seat: (bot index, name)} for the target seats, seed[, format]). With format "6max",
    hands dealt to only two players are skipped: the heads-up model plays those, and Chipzen
    keeps the table's button order when a table is down to two (the small blind can act first
    after the flop), which the engine's heads-up order does not reproduce."""
    path, mi, target_seats, seed = job[:4]
    min_live = 3 if len(job) > 4 and job[4] == "6max" else 2
    out_rows, out_hands = [], []
    counts = {"hands": 0, "dropped": 0, "out_of_turn": 0, "rejected": 0, "amount": 0, "stacks": 0, "unfinished": 0,
              "heads_up_skipped": 0}
    try:
        data = json.loads(gzip.open(path).read())
    except (OSError, ValueError):
        counts["unreadable"] = 1
        return out_rows, out_hands, counts
    players = data.get("metadata", {}).get("players") or []
    if len(players) < 2 or not target_seats:
        return out_rows, out_hands, counts
    n = max(int(p.get("seat", i)) for i, p in enumerate(players)) + 1
    rng = np.random.default_rng(seed)
    pre = _tables().preflop
    memory = MatchMemory(pre)
    tracker = Tracker()
    for hj in data.get("hands") or []:
        stacks = [0] * n
        for s in hj.get("starting_stacks") or []:
            if isinstance(s.get("seat"), int) and 0 <= s["seat"] < n:
                stacks[s["seat"]] = int(s["starting_stack"])
        live = [s for s in range(n) if stacks[s] > 0]
        if len(live) < 2:
            continue
        if len(live) < min_live:
            counts["heads_up_skipped"] += 1
            continue
        counts["hands"] += 1
        try:
            deck, shown = _deck(hj, n, rng)  # every known card (all seats' with a logged-in fetch)
            full = hj.get("hole_cards_hidden") is False and all(s in shown for s in live)
            dealer = _dealer(hj, live)
            hand = Hand(stacks, dealer, int(hj["blinds"]["small_blind"]), int(hj["blinds"]["big_blind"]), 0,
                        deck, int(hj["hand_number"]))
        except (KeyError, ValueError, TypeError, IndexError):
            counts["dropped"] += 1
            continue
        bb = hand.bb
        rows, waiting, problem = [], {}, None
        for street in hj.get("streets") or []:
            for a in street.get("actions") or []:
                kind = a.get("action_type")
                if kind in BLIND_ACTIONS:
                    continue
                s = a.get("seat")
                if hand.done or s != hand.actor:
                    problem = "out_of_turn"
                    break
                amount = hand.bet[s] + int(a.get("amount", 0)) if kind == "raise" else 0
                gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
                view = observe(gs, bb)
                # one row per target bot still in the hand (heads-up: the other seat)
                new = []
                for t in sorted(target_seats):
                    if t != s and t in hand.live and t not in hand.folded:
                        row = _row(view, s, t, hand, shown, memory, tracker, rng, mi, target_seats[t])
                        row["direct"] = full
                        new.append((t, row))
                usable = hand.act(s, kind, amount)
                entry = hand.history[-1]
                if not usable:
                    problem = "rejected"
                    break
                if (kind == "raise" and entry["amount"] != amount) or (
                        kind == "call" and entry["amount"] != int(a.get("amount", 0))):
                    problem = "amount"
                    break
                for r_i in waiting.pop(s, []):
                    if rows[r_i]["_phase"] == entry["phase"] and rows[r_i]["_index"] == len(hand.history) - 1:
                        rows[r_i]["response"] = observed_action(view, entry)
                ours = observed_action(view, entry)
                for t, row in new:
                    row["our_action"] = ours
                    rows.append(row)
                    if not hand.done and hand.actor == t and PHASES[hand.street] == entry["phase"]:
                        row["_phase"], row["_index"] = entry["phase"], len(hand.history)
                        waiting.setdefault(t, []).append(len(rows) - 1)
            if problem:
                break
        if problem is None and not hand.done:
            problem = "unfinished"
        after = hj.get("stacks_after") or {}
        if problem is None and after:
            went_to_showdown = len(hand._active()) >= 2
            known = all(s in shown for s in hand._active()) if went_to_showdown else True
            actual = [int(after.get(str(i), after.get(i, -1 if stacks[i] > 0 else 0))) for i in range(n)]
            if known and actual != list(hand.stacks):
                problem = "stacks"
        if problem is not None:
            counts["dropped"] += 1
            counts[problem] += 1
            continue
        actual = [int(after.get(str(i), after.get(i, hand.stacks[i]))) for i in range(n)] if after else list(hand.stacks)
        # cards a player saw live: only those of the players still in when the replay reached a
        # showdown. A logged-in record also lists the remaining player's cards after a fold in
        # `showdown` (with no hand rank), which nobody saw at the table. Where the record ranks
        # the showdown hands, a seat it does not rank (mucked) is left out.
        public = {}
        if len(hand._active()) >= 2:
            ranked = {int(e["seat"]) for e in (hj.get("showdown") or []) if e.get("best_hand") or e.get("hand_rank")}
            public = {s: shown[s] for s in hand._active() if s in shown and (not ranked or s in ranked)}
        for r in rows:
            t = r["target_seat"]
            r["shown_public"] = t in public
            r.pop("_phase", None)
            r.pop("_index", None)
            if t in shown:
                a_, b_ = shown[t]
                r["combo_s"] = int(r.pop("_canon_s")[C.COMBO_INDEX[a_, b_]])
                canon_h = r.pop("_canon_h")
                r["opp_combo"] = int(canon_h[C.COMBO_INDEX[a_, b_]]) if canon_h is not None else -1
            else:
                r.pop("_canon_s")
                r.pop("_canon_h")
                r["combo_s"], r["opp_combo"] = -1, -1
            out_rows.append(r)
        for t in target_seats:
            if t not in hand.live:
                continue
            for observer in hand.live:
                if observer == t:
                    continue
                cards, numeric, actions, valid = hand_record(
                    hand.history, hand.start_stacks, hand.dealer, bb, list(hand.board), observer, t,
                    public.get(t), actual[t] - hand.start_stacks[t])
                out_hands.append({"session": mi, "observer": observer, "target_seat": t,
                                  "hand_number": hand.hand_number, "cards": cards.astype(np.int8),
                                  "numeric": numeric, "actions": actions.astype(np.float16), "valid": valid,
                                  "shown": t in public})
        result = dict(hand.result)
        result["showdown"] = [e for e in (result.get("showdown") or []) if e.get("seat") in public]
        memory.update(result, hand.dealer, -1, bb, board=[C.name(c) for c in hand.full_board])
        tracker.update(hand.history)
    return out_rows, out_hands, counts


def _row(view, observer, target, hand, shown, memory, tracker, rng, mi, bot):
    """The row at the observer's decision (labels filled in later)."""
    hero_known = observer in shown
    cards_s, hero_s, canon_s = spectator_cards(view.board, view.hole if hero_known else ())
    if hero_known:
        eq = F.equity_batch([F.equity_request(view)], _tables(), rng)[0]
    else:
        eq = (0.0, 0.0)
    # the opponents' tendencies as the bot computes them (heads-up: the target's alone)
    enc = F.encode(view, eq[0], eq[1], tracker.features(opponents_in_hand(view)),
                   seats=tracker.seat_rows([s for s in view.live if s != view.seat]))
    flags, tgt = target_inputs(view, target)
    mem, mem_valid = memory.tokens(target)
    return {"cards": enc[0].astype(np.int8), "numeric": enc[1], "actions": enc[2].astype(np.float16),
            "action_valid": enc[3], "street": view.street, "target_flags": flags, "target": tgt,
            "memory": mem.astype(np.float16), "memory_valid": mem_valid,
            "buckets": spectator_buckets(cards_s), "session": mi, "observer": observer, "target_seat": target,
            "hand_number": hand.hand_number, "opp_name": f"real:{bot[1]}", "our_action": -1, "response": -1,
            "cards_s": cards_s.astype(np.int8), "hero_s": hero_s.astype(np.int8), "hero_known": hero_known,
            "bot": bot[0], "_canon_s": canon_s,
            "_canon_h": canonical_combo_index(view.hole, view.board) if hero_known else None}


def build(replay_dir, workers=8, seed=0, max_matches=None, fmt="hu"):
    """All matches of the format in `replay_dir` (with its manifest.json): heads-up matches
    (`fmt` "hu") or tables of three or more seats ("6max"). Returns (rows dict, hands dict, info)."""
    if fmt not in ("hu", "6max"):
        raise ValueError(f"format must be hu or 6max, not {fmt!r}")
    replay_dir = Path(replay_dir)
    manifest = json.loads((replay_dir / "manifest.json").read_text())
    targets = manifest["targets"]
    bot_ids = sorted(targets)
    bot_index = {b: i for i, b in enumerate(bot_ids)}
    keep = (lambda v: v.get("seats") == 2) if fmt == "hu" else (lambda v: (v.get("seats") or 0) >= 3)
    matches = sorted((m for m, v in manifest["matches"].items() if keep(v)),
                     key=lambda m: manifest["matches"][m].get("completed_at") or "")
    if max_matches:
        matches = matches[::max(1, len(matches) // max_matches)][:max_matches]
    jobs = []
    match_info = []
    for mi, m in enumerate(matches):
        path = replay_dir / f"{m}.json.gz"
        if not path.exists():
            continue
        v = manifest["matches"][m]
        ts = {}
        for seat, bid, name, _net in v["players"]:
            if bid in bot_index:
                ts[int(seat)] = (bot_index[bid], targets[bid]["name"])
        if ts:
            jobs.append((str(path), mi, ts, seed * 100003 + mi, fmt))
            match_info.append((mi, m, v.get("completed_at") or ""))
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(parse_match, jobs, chunksize=4)
    rows = [r for res in results for r in res[0]]
    hands = [h for res in results for h in res[1]]
    counts = {}
    for res in results:
        for k, v in res[2].items():
            counts[k] = counts.get(k, 0) + v
    times = {mi: t for mi, _m, t in match_info}
    for r in rows:
        r["time"] = times.get(r["session"], "")
    row_arrays = {k: np.stack([r[k] for r in rows]) if isinstance(rows[0][k], np.ndarray) else np.array([r[k] for r in rows])
                  for k in rows[0]} if rows else {}
    hand_arrays = {k: np.stack([h[k] for h in hands]) if isinstance(hands[0][k], np.ndarray) else np.array([h[k] for h in hands])
                   for k in hands[0]} if hands else {}
    info = {"format": fmt, "matches": len(jobs), "counts": counts, "bots": [targets[b]["name"] for b in bot_ids],
            "bot_tags": [targets[b].get("why", []) for b in bot_ids],
            "rows": len(rows), "hand_records": len(hands)}
    return row_arrays, hand_arrays, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replays")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-matches", type=int, default=None, help="an evenly spaced subset (smoke tests)")
    ap.add_argument("--format", choices=("hu", "6max"), default="hu",
                    help="heads-up matches, or tables of three to six seats")
    args = ap.parse_args()
    rows, hands, info = build(args.replays, args.workers, args.seed, args.max_matches, args.format)
    np.savez(args.out, **{f"r_{k}": v for k, v in rows.items()}, **{f"h_{k}": v for k, v in hands.items()},
             info=np.array(json.dumps(info)))
    print(json.dumps({k: v for k, v in info.items() if k != "bots"}, indent=1))


if __name__ == "__main__":
    main()
