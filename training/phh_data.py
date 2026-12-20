# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Real hands from the PHH dataset as rows for opponent prediction.

The PHH dataset (Zenodo record 13997158, github.com/uoftcprg/phh-dataset) holds 21.6
million no-limit hold'em hands from six online sites in July 2009 (HandHQ, $0.25 to
$10 big blinds, hole cards known only when shown down) and the 10,000 hands Pluribus
played against five professionals (every player's cards known). This script reads
the zip as published, keeps no-limit hold'em hands with 2 to 6 players dealt (and,
for HandHQ, tables of at most 6 seats), and replays each through `nlhe.engine`.

At each voluntary decision it can emit one row, from the public view of that decision:
the inputs `nlhe.features.encode` builds for the actor, with the actor's hole cards
removed (card slots empty, equity, made-hand and read features zeroed, suits
canonicalized on the board alone), plus `range_model.target_inputs` with the actor as
the target. Labels are the action, mapped to the bot's six actions (a raise goes to the
nearest legal size among 1/3, 3/4 and 5/4 pot or all-in, by log distance of the raise
amount), and the actor's hole cards when known.

Rows are sampled: every decision of a player whose cards are known is kept with
probability `--keep-known` (`--keep-pluribus` for Pluribus hands, all kept by default),
the rest with `--keep-unknown`, and decisions that start a tracked line (below) are
always kept. Each row carries a hand id so splits can keep a hand's rows together.

Tracked lines, for comparing real players with the bot's read:
- a preflop 4-bet or more (the actor makes the third or later raise) with at least 40
  big blinds at the start of the hand;
- a river bet or raise by a player who also bet or raised on the flop and the turn.
With `--reads models/range.npz`, the bot's range model reads the actor at the next
decision of another player, as the live bot would (no match memory, no calibration),
and the share of that read in a strong class is stored: QQ+ or AK for the 4-bet, two
pair or better for the river line. It is stored for the model's read alone and with the
live bot's 4-bet prior (`nlhe.raise_prior`) for an opponent not yet seen 4-betting.

    python training/phh_data.py poker-hand-histories.zip --out runs/phh/shards \
        --workers 32 --reads bot/models/range.npz
    python training/phh_data.py sample.zip --out /tmp/shards --limit-files 20
"""

import argparse
import json
import math
import multiprocessing as mp
import re
import sys
import time
import tomllib
import zipfile
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.obs import opponents_in_hand  # noqa: E402
from nlhe.range_model import canonical_combo_index, empty_memory, target_inputs  # noqa: E402

SCALE = 100  # chips per currency unit: HandHQ stacks have cents
SITES = {"ABS": 0, "FTP": 1, "IPN": 2, "ONG": 3, "PS": 4, "PTY": 5, "pluribus": 6}
HIDDEN = list(range(26, 37)) + [40, 52, 53, 54]  # state features that depend on the hole cards
LINE_FOURBET, LINE_RIVER = 0, 1
DEEP_BB = 40


def members(zf, sites=None):
    """No-limit hold'em members: HandHQ .phhs files and Pluribus .phh files."""
    out = []
    for name in zf.namelist():
        if name.endswith(".phhs") and "/handhq/" in name:
            site = name.split("/handhq/")[1].split("-")[0]
        elif name.endswith(".phh") and "/pluribus/" in name:
            site = "pluribus"
        else:
            continue
        if sites is None or site in sites:
            out.append(name)
    return sorted(out)


def site_of(name):
    return "pluribus" if "/pluribus/" in name else name.split("/handhq/")[1].split("-")[0]


def stakes_of(name):
    m = re.search(r"_(\d+)NLH", name)
    return int(m.group(1)) if m else 0


def parse(text):
    """The hands in one PHH (one hand) or PHHS (sections [1], [2], ...) document."""
    doc = tomllib.loads(text)
    if "actions" in doc:
        return [doc]
    return [v for v in doc.values() if isinstance(v, dict) and "actions" in v]


def _cards(text):
    if "?" in text:
        return None
    return [C.parse(text[i:i + 2]) for i in range(0, len(text), 2)]


def prepare(h):
    """The hand as plain data, or (None, reason) when it is out of scope."""
    if h.get("variant") != "NT":
        return None, "variant"
    raw = [float(x) for x in h["starting_stacks"]]
    if not all(math.isfinite(x) for x in raw):
        return None, "stack unknown"
    stacks = [int(round(x * SCALE)) for x in raw]
    n = len(stacks)
    if not 2 <= n <= 6:
        return None, "players"
    if h.get("seat_count", n) > 6:
        return None, "table size"
    if any(float(x) for x in h.get("antes", [])):
        return None, "antes"
    blinds = [int(round(float(x) * SCALE)) for x in h["blinds_or_straddles"]]
    if len(blinds) != n or any(blinds[2:]) or not (blinds[0] and blinds[1]):
        return None, "straddle"
    sb, bb = min(blinds[0], blinds[1]), max(blinds[0], blinds[1])
    if min(stacks) <= 0:
        return None, "stack"
    holes, board, acts = {}, [], []
    for a in h["actions"]:
        parts = a.split()
        if parts[0] == "d":
            if parts[1] == "dh":
                cards = _cards(parts[3])
                if cards:
                    holes[int(parts[2][1:]) - 1] = tuple(cards)
            elif parts[1] == "db":
                board += _cards(parts[2]) or []
            else:
                return None, "deal"
            continue
        seat = int(parts[0][1:]) - 1
        kind = parts[1]
        if kind == "f":
            acts.append((seat, "fold", 0))
        elif kind == "cc":
            acts.append((seat, "cc", 0))
        elif kind == "cbr":
            acts.append((seat, "raise", int(round(float(parts[2]) * SCALE))))
        elif kind == "sm":
            if len(parts) > 2:
                cards = _cards(parts[2])
                if cards:
                    holes[seat] = tuple(cards)
        else:
            return None, f"action {kind}"
    # Heads-up, the blinds are listed reversed (the first player posts the second
    # amount) and the small blind has the button; otherwise the first two players post
    # the blinds and the last has the button.
    if n == 2:
        dealer = 0 if blinds[1] < blinds[0] else 1
    else:
        dealer = n - 1
    return {"n": n, "stacks": stacks, "sb": sb, "bb": bb, "dealer": dealer, "holes": holes,
            "board": board, "actions": acts}, None


def deck_for(p, rng):
    used = set(p["board"]) | {c for cards in p["holes"].values() for c in cards}
    if len(used) != len(p["board"]) + 2 * len(p["holes"]):
        return None
    spare = [int(c) for c in rng.permutation(52) if c not in used]
    deck = []
    for s in range(p["n"]):
        deck += list(p["holes"].get(s) or (spare.pop(), spare.pop()))
    deck += p["board"] + [spare.pop() for _ in range(5 - len(p["board"]))]
    return deck + spare


# The predictor's action set: the bot's first six actions (no 2x size). Human raises
# map to the nearest of 1/3, 3/4 and 5/4 pot or all-in, so stored rows stay six wide.
PHH_ACTIONS = 6


def raise_class(o, total):
    """The bot's action nearest to a raise to `total`."""
    if total >= o.max_raise:
        return A.ALLIN
    mask = A.legal_mask(o, PHH_ACTIONS)
    base = max(1, o.current_bet)
    best, best_d = A.ALLIN, abs(math.log(max(1, total - base + 1)) - math.log(max(1, o.max_raise - base + 1)))
    for action, t in zip(A.SIZE_ACTIONS, A.raise_totals(o)):
        if action < PHH_ACTIONS and mask[action]:
            d = abs(math.log(max(1, total - base + 1)) - math.log(max(1, t - base + 1)))
            if d < best_d:
                best, best_d = action, d
    return best


def public_encoding(o):
    """`features.encode` for the actor with its hole cards hidden."""
    mapping = F.suit_map((), o.board)
    cards = np.full(F.N_CARD_SLOTS, F.NO_CARD, dtype=np.int8)
    for i, c in enumerate(o.board):
        cards[2 + i] = F.canonical(c, mapping)
    numeric = F.state_vector(o, 0.0, 0.0, None, None)
    numeric[HIDDEN] = 0.0
    actions = np.zeros((F.MAX_ACTIONS, F.F_ACTION), dtype=np.float16)
    valid = np.zeros(F.MAX_ACTIONS, dtype=bool)
    rows = F.action_rows(o)[-F.MAX_ACTIONS:]
    if rows:
        actions[:len(rows)] = rows
        valid[:len(rows)] = True
    return cards, numeric, actions, valid, A.legal_mask(o, PHH_ACTIONS), mapping


def strong_preflop_mask():
    rank = C.COMBOS // 4
    hi, lo = rank.max(1), rank.min(1)
    return ((hi == lo) & (hi >= 10)) | ((hi == 12) & (lo == 11))


QQ_AK = strong_preflop_mask()


def two_pair_plus(board):
    values = E.combo_values(board)
    return (values >= 0) & ((values >> 20) >= 2)


class ReadModel:
    """The bot's range model as the live bot calls it, for the tracked lines."""

    def __init__(self, path):
        from nlhe.range_model import RangeModel
        self.model = RangeModel(path)
        self.tables = F.Tables(HOLDEM / "bot" / "models" / "tables.npz")
        from nlhe.memory import F_MEMORY, MAX_MEMORY
        self.empty = (np.zeros((MAX_MEMORY, F_MEMORY), dtype=np.float32), np.zeros(MAX_MEMORY, dtype=bool))

    def read(self, o, target, rng):
        from nlhe.reads import read_batch
        eq_multi, eq_hu = F.equity_pair(o, self.tables, rng)
        enc = F.encode(o, eq_multi, eq_hu, None)
        ranges, _ = read_batch(self.model, [(o, enc, lambda t: self.empty, None)], rng)[0]
        raw = ranges.get(target)
        if raw is None:
            return None, None
        from nlhe.raise_prior import blend
        shipped, _ = blend(o, target, raw, 0, 0)  # the live bot's 4-bet prior, for an opponent not seen 4-betting yet
        return raw, shipped


class Rows:
    def __init__(self):
        self.cols = {}

    def add(self, **kw):
        for k, v in kw.items():
            self.cols.setdefault(k, []).append(v)

    def __len__(self):
        return len(self.cols.get("act", []))

    def arrays(self):
        return {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in self.cols.items()}


_TABLES = None


def _tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = F.Tables(HOLDEM / "bot" / "models" / "tables.npz")
    return _TABLES


def range_rows(range_out, o, p, rng, site, hand_id, last_line, keep_range):
    """Range-model training rows at a decision of a player whose cards are known: one per
    opponent in the hand whose cards are also known, in the format of
    `selfplay.range_records` (the observer's full encoding, the opponent as target, no
    match memory). Rows where an opponent's latest action this street started a tracked
    line, and all Pluribus rows, are always kept; the rest with probability
    `keep_range`. `keep` records that probability for weighting."""
    if o.seat not in p["holes"]:
        return
    opps = [y for y in opponents_in_hand(o) if y in p["holes"]]
    if not opps:
        return
    lines = {y: last_line[y][0] if y in last_line and last_line[y][1] == o.street else -1 for y in opps}
    always = site == "pluribus" or any(v >= 0 for v in lines.values())
    if not always and rng.random() >= keep_range:
        return
    from training.selfplay import combo_buckets
    eq_multi, eq_hu = F.equity_pair(o, _tables(), rng)
    enc = F.encode(o, eq_multi, eq_hu, None)
    canon = canonical_combo_index(o.hole, o.board)
    buckets = combo_buckets(enc[0])
    memory, valid = empty_memory()
    n_opp = len(opponents_in_hand(o))
    for y in opps:
        flags, target = target_inputs(o, y)
        a, b = p["holes"][y]
        range_out.add(cards=enc[0].astype(np.int8), numeric=enc[1].astype(np.float32),
                      actions=enc[2].astype(np.float16), action_valid=enc[3], street=o.street,
                      opp_combo=int(canon[C.COMBO_INDEX[a, b]]), target_flags=flags,
                      target=target.astype(np.float32), memory=memory.astype(np.float16), memory_valid=valid,
                      session=hand_id, opp_kind=4, n_opponents=n_opp, buckets=buckets,
                      keep=np.float32(1.0 if always else keep_range), line=lines[y], site=SITES[site])


def replay(p, rng, rows, events, site, stakes, keep_known, keep_unknown, reader=None, hand_id=0,
           range_out=None, keep_range=0.0):
    """Replay one prepared hand, adding sampled decision rows and tracked-line events
    (and, with `range_out`, range-model rows: `range_rows`).

    Returns None, or a reason the engine disagreed with the history."""
    deck = deck_for(p, rng)
    if deck is None:
        return "duplicate cards"
    hand = Hand(p["stacks"], p["dealer"], p["sb"], p["bb"], 0, deck, 1)
    bb = p["bb"]
    aggression = {}  # seat -> set of streets where it bet or raised
    pending = []     # tracked lines waiting for the next decision of another player
    last_line = {}   # seat -> (tracked line its latest action started, street)
    for seat, kind, amount in p["actions"]:
        if hand.done:
            return "actions after the end"
        if seat != hand.actor:
            return "actor"
        gs = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
        o = observe(gs, bb)
        if range_out is not None:
            range_rows(range_out, o, p, rng, site, hand_id, last_line, keep_range)
        if kind == "cc":
            name = "check" if "check" in o.valid else "call"
            label = A.CALL
        elif kind == "fold":
            if "fold" not in o.valid:
                return "fold without a bet"  # some sites allow it; the engine does not
            name, label = "fold", A.FOLD
        else:
            name = "raise"
            if "raise" not in o.valid:
                return "raise not legal"
            label = raise_class(o, amount)
        if pending and reader is not None:
            for ev in pending:
                if ev["actor"] != seat:
                    raw, shipped = reader.read(o, ev["actor"], rng)
                    if raw is not None:
                        mask = QQ_AK if ev["kind"] == LINE_FOURBET else two_pair_plus(list(o.board))
                        ev["read_share"] = float(raw[mask].sum() / max(1e-12, raw.sum()))
                        ev["read_share_prior"] = float(shipped[mask].sum() / max(1e-12, shipped.sum()))
            pending = [ev for ev in pending if ev["actor"] == seat and "read_share" not in ev]
        line = -1
        if name == "raise":
            if o.street == 0 and o.raises_street >= 2 and o.start_stacks[seat] >= DEEP_BB * bb \
                    and min(o.start_stacks[s] for s in o.active) >= DEEP_BB * bb:
                line = LINE_FOURBET
            elif o.street == 3 and {1, 2} <= aggression.get(seat, set()):
                line = LINE_RIVER
        known = seat in p["holes"]
        keep = line >= 0 or rng.random() < (keep_known if known else keep_unknown)
        if keep:
            cards, numeric, actions, valid, legal, mapping = public_encoding(o)
            flags, target = target_inputs(o, seat)
            combo, combo_real = -1, -1
            if known:
                a, b = p["holes"][seat]
                combo_real = int(C.COMBO_INDEX[a, b])
                combo = int(C.COMBO_INDEX[F.canonical(a, mapping), F.canonical(b, mapping)])
            facing_allin = o.to_call > 0 and any(o.stacks[s] == 0 and o.bets[s] >= o.current_bet
                                                 for s in o.active if s != seat)
            raised_pre = any(h[0] == seat and h[2] == "raise" and h[5] == 0 for h in o.history)
            if line >= 0:
                ev = {"actor": seat, "kind": line, "row": len(rows), "known": known,
                      "strong": -1, "site": SITES[site]}
                if known:
                    if line == LINE_FOURBET:
                        ev["strong"] = int(QQ_AK[combo_real])
                    else:
                        value = E.evaluate_one(list(p["holes"][seat]) + p["board"][:5])
                        ev["strong"] = int(E.category(value) >= 2)
                events.append(ev)
                pending.append(ev)
            rows.add(cards=cards, numeric=numeric.astype(np.float32), actions=actions, action_valid=valid,
                     legal=legal, target_flags=flags, target=target.astype(np.float32), act=label,
                     combo=combo, combo_real=combo_real, known=known, street=o.street,
                     n_players=p["n"], site=SITES[site], stakes=stakes,
                     depth_bb=np.float32(min(o.start_stacks[s] for s in o.active) / bb),
                     to_call_bb=np.float32(o.to_call / bb), pot_bb=np.float32(o.pot / bb),
                     facing_allin=facing_allin, raised_pre=raised_pre,
                     raises_street=o.raises_street, line=line, hand=hand_id)
        if name == "raise":
            aggression.setdefault(seat, set()).add(o.street)
        if line >= 0:
            last_line[seat] = (line, o.street)
        else:
            last_line.pop(seat, None)
        hand.act(seat, name, amount if name == "raise" else 0)
        if name == "raise" and hand.bet[seat] != amount and hand.stacks[seat] > 0:
            return "raise size"
    return None


def convert(job):
    """One chunk of zip members -> one shard file. Returns counts."""
    zip_path, names, out_dir, index, cfg = job
    rng = np.random.default_rng(cfg["seed"] + index)
    reader = ReadModel(cfg["reads"]) if cfg.get("reads") else None
    rows, events, counts, hand_id = Rows(), [], {}, 0
    range_out = Rows() if cfg.get("range_rows") else None
    with zipfile.ZipFile(zip_path) as zf:
        for name in names:
            site, stakes = site_of(name), stakes_of(name)
            try:
                hands = parse(zf.read(name).decode("utf-8", "replace"))
            except Exception:  # noqa: BLE001 - a malformed file is skipped and counted
                counts["parse error"] = counts.get("parse error", 0) + 1
                continue
            for h in hands:
                try:
                    p, reason = prepare(h)
                except Exception:  # noqa: BLE001
                    p, reason = None, "malformed"
                if p is None:
                    counts[reason] = counts.get(reason, 0) + 1
                    continue
                before_rows, before_events = len(rows), len(events)
                before_range = len(range_out.cols.get("street", [])) if range_out is not None else 0
                hand_id += 1
                keep_known = cfg["keep_pluribus"] if site == "pluribus" else cfg["keep_known"]
                keep_unknown = cfg["keep_unknown"]
                if range_out is not None:  # range mode writes no predictor rows
                    keep_known = keep_unknown = 0.0
                try:
                    reason = replay(p, rng, rows, events, site, stakes, keep_known,
                                    keep_unknown, reader, index * 10_000_000 + hand_id,
                                    range_out, cfg.get("keep_range", 0.0))
                except Exception:  # noqa: BLE001
                    reason = "engine error"
                if reason is not None:
                    _truncate(rows, before_rows)
                    if range_out is not None:
                        _truncate(range_out, before_range)
                    del events[before_events:]
                    counts[reason] = counts.get(reason, 0) + 1
                else:
                    counts["kept"] = counts.get("kept", 0) + 1
    if range_out is not None:
        n = len(range_out.cols.get("street", []))
        if n:
            np.savez_compressed(Path(out_dir) / f"rshard_{index:05d}.npz", **range_out.arrays())
        counts["range rows"] = n
        return counts
    if len(rows):
        arrays = rows.arrays()
        for key in ("actor", "kind", "row", "known", "strong", "site", "read_share", "read_share_prior"):
            arrays["ev_" + key] = np.array([ev.get(key, np.nan) for ev in events], dtype=np.float32)
        np.savez_compressed(Path(out_dir) / f"shard_{index:05d}.npz", **arrays)
    counts["rows"] = len(rows)
    counts["events"] = len(events)
    return counts


def _truncate(rows, n):
    for v in rows.cols.values():
        del v[n:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files-per-shard", type=int, default=20)
    ap.add_argument("--limit-files", type=int, default=0, help="use only this many members (0: all)")
    ap.add_argument("--every", type=int, default=1, help="use every k-th HandHQ file (all Pluribus files are kept)")
    ap.add_argument("--keep-known", type=float, default=0.25)
    ap.add_argument("--keep-unknown", type=float, default=0.03)
    ap.add_argument("--keep-pluribus", type=float, default=1.0, help="Pluribus hands show every player's cards")
    ap.add_argument("--reads", default=None, help="range model .npz: read the tracked lines as the bot would")
    ap.add_argument("--range-rows", action="store_true",
                    help="write range-model rows (rshard_*.npz: observer with known cards, opponent with known "
                         "cards) instead of predictor rows")
    ap.add_argument("--keep-range", type=float, default=0.15,
                    help="with --range-rows: keep rate for HandHQ rows outside tracked lines")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        names = members(zf)
    hq = [n for n in names if "/handhq/" in n][::args.every]
    plur = [n for n in names if "/pluribus/" in n]
    names = plur + hq
    if args.limit_files:
        names = names[:args.limit_files]
    # Pluribus files hold one hand each: group them more coarsely.
    chunks, i = [], 0
    while i < len(names):
        size = args.files_per_shard * (100 if "/pluribus/" in names[i] else 1)
        chunk = names[i:i + size]
        chunk = [n for n in chunk if ("/pluribus/" in n) == ("/pluribus/" in chunk[0])]
        chunks.append(chunk)
        i += len(chunk)
    cfg = {"seed": args.seed, "keep_known": args.keep_known, "keep_unknown": args.keep_unknown,
           "keep_pluribus": args.keep_pluribus,
           "reads": args.reads, "range_rows": args.range_rows, "keep_range": args.keep_range}
    jobs = [(args.zip, c, str(out), k, cfg) for k, c in enumerate(chunks)]
    totals, start = {}, time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, counts in enumerate(pool.imap_unordered(convert, jobs), 1):
            for key, v in counts.items():
                totals[key] = totals.get(key, 0) + v
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} shards, {time.time() - start:.0f} s: {totals}", flush=True)
    (out / "summary.json").write_text(json.dumps({"files": len(names), "shards": len(jobs), "counts": totals,
                                                  "args": vars(args)}, indent=1))


if __name__ == "__main__":
    main()
