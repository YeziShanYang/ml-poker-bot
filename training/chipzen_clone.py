# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Copy recorded Chipzen heads-up bots into playable opponents (`field/clone_bot.py`), and measure
how well the copies match the real bots.

The recorded matches list every seat's hole cards, so each player's decisions can be fitted
directly: inputs are the player's own cards and the situation, the label is what it did.

Subcommands, in pipeline order (each writes into the run folder `--out`):

    build    replays -> data.npz (one row per decision of every seat with known cards) and
             records.json.gz (complete hands, for style statistics)
    train    data.npz -> clone[_<frac>].npz. One network with a vector per bot that has at
             least --min-own training decisions; the rest share a population vector, which
             training also teaches by replacing a bot's vector with it at random. --frac
             trains on that share of each bot's training matches (data-scaling check).
    fidelity held-out action log loss and accuracy per bot for the copy, the population copy
             and per-bot frequency tables, how deterministic each bot looks, and the
             data-scaling curve -> fidelity.json
    stats    each copy plays copies of the real bot's actual opponents; its style statistics
             against the real ones -> stats.json
    play     a hero policy against the best copies, duplicate freezeouts on Chipzen's blind
             levels -> play.json
    robin    round robin among the best copies, against their Chipzen ratings -> robin.json
    report   report.txt (bot names read from the manifest at run time)
    split    usable copies divided into training opponents and held-out test opponents for
             policy training (`split_copies`) -> --split-out (default split.json)

Splits: each bot's latest 20% of matches are its test matches (bots with 5+ matches); a few
whole target bots are held out (`HOLDOUT`), so their decisions test the population vector;
5% of the remaining matches are validation. The replay JSON is untrusted: run with
`python -I`, from outside the data folder.

    python -I training/chipzen_clone.py build <replays> --out runs/chipzen_clone
    python -I training/chipzen_clone.py train --out runs/chipzen_clone [--frac 0.5]
    python -I training/chipzen_clone.py fidelity --out runs/chipzen_clone
    python -I training/chipzen_clone.py stats --out runs/chipzen_clone
    python -I training/chipzen_clone.py play --out runs/chipzen_clone --models <dir>
    python -I training/chipzen_clone.py robin --out runs/chipzen_clone --ratings ratings.json
    python -I training/chipzen_clone.py report <replays> --out runs/chipzen_clone
    python -I training/chipzen_clone.py split <replays> --out runs/chipzen_clone \
        --force-meta runs/opp1c/M/train_meta.json --n-heldout 11
"""

import argparse
import gzip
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

from field.clone_bot import (ALLIN, CLASS_NAMES, EQ_COL, EQUITY_SAMPLES, FIRST_RAISE,  # noqa: E402
                             HIST, HIST_F, N_CLASSES, N_NUM, POPULATION, CloneBot, CloneModel,
                             facing_bucket, features, label, legal, raise_fraction,
                             strength_percentile)

TABLES = HOLDEM / "bot" / "models" / "tables.npz"
HOLDOUT = 6          # whole target bots held out
TEST_SHARE = 0.2
STARTING_STACK = 1000
HU_PHASE_FROM = "2026-11-08"  # build --hu-phase: first multi-seat matches with heads-up order


# ----------------------------------------------------------------------------- build

def _pre_eq():
    return np.load(TABLES)["preflop_equity"][:, 0]


def _heads_up_view(hj, live, seat_bots):
    """The hand with its two live seats renumbered 0 and 1 (in seat order), and {0/1: bot index}.
    Heads-up matches already use seats 0 and 1; at a multi-seat table this is a hand dealt to the
    last two players."""
    if live == [0, 1]:
        return hj, seat_bots
    m = {live[0]: 0, live[1]: 1}
    hj = dict(hj)
    hj["starting_stacks"] = [dict(s, seat=m[int(s["seat"])]) for s in hj.get("starting_stacks") or []
                             if int(s.get("seat", -1)) in m]
    hj["streets"] = [dict(st, actions=[dict(a, seat=m.get(a.get("seat"), a.get("seat"))) for a in st.get("actions") or []])
                     for st in hj.get("streets") or []]
    hj["hole_cards"] = {str(m[int(k)]): v for k, v in (hj.get("hole_cards") or {}).items() if int(k) in m}
    if hj.get("stacks_after"):
        hj["stacks_after"] = {str(m[int(k)]): v for k, v in hj["stacks_after"].items() if int(k) in m}
    return hj, {m[s]: b for s, b in seat_bots.items() if s in m}


def parse_match(job):
    """Rows and complete-hand records for one match. job: (path, match index, {seat: bot index}, seed)."""
    from chipzen import GameState

    from nlhe import features as F
    from nlhe.engine import Hand
    from nlhe.obs import observe
    from sim.chipzen_replay import BLIND_ACTIONS, _dealer, _deck

    path, mi, seat_bots, seed = job
    counts = Counter()
    rows, records = [], []
    try:
        data = json.loads(gzip.open(path).read())
    except (OSError, ValueError):
        counts["unreadable"] += 1
        return rows, records, counts
    rng = np.random.default_rng(seed)
    pre_eq = _pre_eq()
    start_bb = None
    for hj in data.get("hands") or []:
        try:
            live = sorted(int(s["seat"]) for s in hj.get("starting_stacks") or [] if int(s.get("starting_stack") or 0) > 0)
            if len(live) != 2:
                counts["not_heads_up"] += len(live) > 2
                continue
            hj, hand_bots = _heads_up_view(hj, live, seat_bots)
            stacks = [0, 0]
            for s in hj["starting_stacks"]:
                stacks[s["seat"]] = int(s["starting_stack"])
            counts["hands"] += 1
            bb = int(hj["blinds"]["big_blind"])
            start_bb = start_bb or bb
            deck, shown = _deck(hj, 2, rng)
            dealer = _dealer(hj, [0, 1])
            hand = Hand(stacks, dealer, int(hj["blinds"]["small_blind"]), bb, 0, deck, int(hj["hand_number"]))
        except (KeyError, ValueError, TypeError, IndexError):
            counts["dropped"] += 1
            continue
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
                if s in shown and s in hand_bots:
                    gs = GameState.from_turn_request(hand.request(s), your_seat=s, dealer_seat=hand.dealer)
                    o = observe(gs, 0)
                    num, cls, hist = features(o, start_bb, hand.hand_number, 0.0, pre_eq)
                    lab = label(o, kind, total)
                    mask = legal(o)
                    mask[lab] = True
                    frac = raise_fraction(o, total) if FIRST_RAISE <= lab < ALLIN else np.nan
                    hand_rows.append({"num": num, "cls": cls, "hist": hist.astype(np.float16), "mask": mask,
                                      "label": lab, "frac": frac, "bot": hand_bots[s], "seat": s,
                                      "street": o.street, "facing": facing_bucket(o), "hand": hand.hand_number,
                                      "match": mi, "_eq": (o.hole, o.board) if o.board else None})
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
            showdown = len(hand._active()) >= 2
            known = all(s in shown for s in hand._active()) if showdown else True
            actual = [int(after.get(str(i), after.get(i, -1))) for i in (0, 1)]
            if known and actual != list(hand.stacks):
                problem = "stacks"
        if problem is not None:
            counts["dropped"] += 1
            counts[problem] += 1
            continue
        rows += hand_rows
        if len(shown) == 2:
            records.append({"m": mi, "bots": [hand_bots.get(0, -1), hand_bots.get(1, -1)], "n": hand.hand_number,
                            "bb": bb, "dealer": dealer, "start": list(hand.start_stacks),
                            "end": list(hand.stacks), "hole": {s: [int(c) for c in shown[s]] for s in shown},
                            "full_board": [int(c) for c in hand.full_board],
                            "history": [dict(e) for e in hand.history]})
    need = [i for i, r in enumerate(rows) if r["_eq"] is not None]
    if need:
        eq = F.equity_batch([(rows[i]["_eq"][0], rows[i]["_eq"][1], 1) for i in need], F.Tables(TABLES), rng,
                            EQUITY_SAMPLES)[:, 1]
        for i, e in zip(need, eq):
            rows[i]["num"][EQ_COL] = e
    for r in rows:
        r.pop("_eq")
    counts["rows"] += len(rows)
    return rows, records, counts


def build(args):
    replays = Path(args.replays)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((replays / "manifest.json").read_text())
    # Multi-seat tables reduced to two players acted in dead-button order (small blind first after
    # the flop) until early November 2026 and in heads-up order since; only the later ones are used.
    matches = sorted((m for m, v in manifest["matches"].items()
                      if v.get("seats") == 2 or (args.hu_phase and (v.get("seats") or 0) > 2
                                                 and (v.get("completed_at") or "") >= HU_PHASE_FROM)),
                     key=lambda m: manifest["matches"][m].get("completed_at") or "")
    if args.limit:
        matches = matches[:: max(1, len(matches) // args.limit)][: args.limit]
    bots, index = [], {}
    jobs, match_ids = [], []
    for m in matches:
        path = replays / f"{m}.json.gz"
        if not path.exists():
            continue
        seats = {}
        for seat, bid, _name, _net in manifest["matches"][m]["players"]:
            if bid not in index:
                index[bid] = len(bots)
                bots.append(bid)
            seats[int(seat)] = index[bid]
        jobs.append((str(path), len(match_ids), seats, args.seed * 100003 + len(match_ids)))
        match_ids.append(m)
    t = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(parse_match, jobs, chunksize=2)
    rows = [r for res in results for r in res[0]]
    records = [r for res in results for r in res[1]]
    counts = Counter()
    for res in results:
        counts.update(res[2])
    arrays = {k: np.stack([r[k] for r in rows]) if isinstance(rows[0][k], np.ndarray) else np.array([r[k] for r in rows])
              for k in rows[0]}
    for k, dt in (("cls", np.int16), ("label", np.int8), ("frac", np.float32), ("bot", np.int32), ("seat", np.int8),
                  ("street", np.int8), ("facing", np.int8), ("hand", np.int16), ("match", np.int32)):
        arrays[k] = arrays[k].astype(dt)
    targets = sorted(index[b] for b in manifest["targets"] if b in index)
    info = {"bots": bots, "targets": targets, "matches": match_ids, "counts": dict(counts),
            "rows": len(rows), "records": len(records), "seconds": round(time.time() - t, 1)}
    np.savez(out / "data.npz", **arrays, info=np.array(json.dumps(info)))
    with gzip.open(out / "records.json.gz", "wt") as f:
        json.dump(records, f)
    print(json.dumps({k: v for k, v in info.items() if k not in ("bots", "matches", "targets")}))


def load_data(out):
    d = np.load(Path(out) / "data.npz", allow_pickle=False)
    info = json.loads(str(d["info"]))
    return {k: d[k] for k in d.files if k != "info"}, info


def make_splits(d, info):
    """Per row: 0 train, 1 validation, 2 test (the bot's latest matches), 3 held-out bot.
    Returns (split, held-out bot indices)."""
    bots, match = d["bot"], d["match"]
    counts = np.bincount(bots, minlength=len(info["bots"]))
    tg = sorted(info["targets"], key=lambda b: (-counts[b], b))
    tg = [b for b in tg if counts[b] > 0]
    holdout = int(info.get("holdout", HOLDOUT))  # whole target bots held out (0 for none)
    pick = sorted({tg[i] for i in np.round(np.linspace(3, len(tg) - 4, holdout)).astype(int)}) \
        if holdout and len(tg) >= holdout + 8 else []
    split = np.zeros(len(bots), dtype=np.int8)
    for b in np.unique(bots):
        rows = bots == b
        if b in pick:
            split[rows] = 3
            continue
        ms = np.unique(match[rows])  # match indices increase with completion time
        k = int(math.ceil(TEST_SHARE * len(ms))) if len(ms) >= 5 else 0
        if k:
            split[rows & np.isin(match, ms[-k:])] = 2
    val = ((match.astype(np.int64) * 2654435761) % 20 == 0) & (split == 0)
    split[val] = 1
    return split, pick


# ----------------------------------------------------------------------------- train

def _net(n_bots, width, emb, n_num=N_NUM, hist_in=HIST * HIST_F):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls_emb = nn.Embedding(169, 16)
            self.bot_emb = nn.Embedding(n_bots + 1, emb)
            self.hist = nn.Linear(hist_in, 64)
            self.l1 = nn.Linear(n_num + 16 + 64 + emb, width)
            self.l2 = nn.Linear(width + emb, width)
            self.l3 = nn.Linear(width, N_CLASSES)

        def forward(self, num, cls, hist, bot):
            e = self.bot_emb(bot)
            h = torch.relu(self.hist(hist.flatten(1)))
            z = torch.relu(self.l1(torch.cat([num, self.cls_emb(cls), h, e], 1)))
            z = torch.relu(self.l2(torch.cat([z, e], 1)))
            return self.l3(z)

    return Net()


def deploy_split(d, half=None):
    """Splits for copies that are played against rather than scored: no test matches and no
    held-out bots, 5% of matches for validation. half "A" or "B" keeps alternate matches of each
    bot (in completion order), so two copies of a bot fitted on disjoint data can check that a
    policy trained against one also beats the other. Rows left out get split 4."""
    bots, match = d["bot"], d["match"]
    split = np.zeros(len(bots), dtype=np.int8)
    if half:
        for b in np.unique(bots):
            rows = bots == b
            ms = np.unique(match[rows])
            keep = ms[0::2] if half == "A" else ms[1::2]
            split[rows & ~np.isin(match, keep)] = 4
    val = ((match.astype(np.int64) * 2654435761) % 20 == 0) & (split == 0)
    split[val] = 1
    return split, []


def train(args):
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    d, info = load_data(out)
    split, pick = deploy_split(d, args.half) if (args.all or args.half) else make_splits(d, info)
    nb = len(info["bots"])
    tr = split == 0
    if "multi" in d:  # 6-max data (chipzen_clone6.py): validate on decisions with three or more players left
        split = np.where((split == 1) & (d["multi"] != 1), 4, split)
        if getattr(args, "only_multi", False):
            tr &= d["multi"] == 1
    if args.frac < 1:
        keep = ((d["match"].astype(np.int64) * 40503 + 7) % 1000) < args.frac * 1000
        tr &= keep
    n_tr = np.bincount(d["bot"][tr], minlength=nb)
    own = [b for b in range(nb) if n_tr[b] >= args.min_own and b not in pick]
    bot_map = np.full(nb, len(own), dtype=np.int64)
    bot_map[own] = np.arange(len(own))
    idx = bot_map[d["bot"]]
    num = d["num"].astype(np.float32)
    mean = num[tr].mean(0)
    std = np.maximum(num[tr].std(0), 1e-3)
    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)  # noqa: E731
    t_num = T((num - mean) / std)
    t_cls = T(d["cls"], torch.long)
    t_hist = T(d["hist"].astype(np.float32))
    t_mask = T(d["mask"], torch.bool)
    t_lab = T(d["label"], torch.long)
    t_idx = T(idx, torch.long)
    w = np.minimum(1.0, args.cap / np.maximum(n_tr[d["bot"]], 1)).astype(np.float32)
    t_w = T(w)
    net = _net(len(own), args.width, args.emb, n_num=num.shape[1], hist_in=int(np.prod(d["hist"].shape[1:])))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    train_rows = np.nonzero(tr)[0]
    val_rows = torch.as_tensor(np.nonzero(split == 1)[0])
    steps = args.epochs * math.ceil(len(train_rows) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps), pct_start=0.1)
    pop = len(own)

    def loss_on(rows, bots):
        logits = net(t_num[rows], t_cls[rows], t_hist[rows], bots)
        logits = logits.masked_fill(~t_mask[rows], -1e9)
        return torch.nn.functional.cross_entropy(logits, t_lab[rows], reduction="none")

    best, best_state, curve = math.inf, None, []
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        perm = torch.as_tensor(rng.permutation(train_rows))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            rows = perm[i:i + args.batch]
            bots = t_idx[rows].clone()
            drop = torch.rand(len(rows)) < args.drop
            bots[drop] = pop
            loss = (loss_on(rows, bots) * t_w[rows]).sum() / t_w[rows].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(rows)
        net.eval()
        with torch.no_grad():
            v = float(torch.cat([loss_on(val_rows[j:j + 8192], t_idx[val_rows[j:j + 8192]])
                                 for j in range(0, len(val_rows), 8192)]).mean()) if len(val_rows) else 0.0
        curve.append((ep + 1, round(total / len(train_rows), 4), round(v, 4)))
        print(f"epoch {ep + 1} train {total / len(train_rows):.4f} val {v:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if v < best:
            best = v
            best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    sizes = defaultdict(list)
    keys = info["bots"]
    frac, lab, bot = d["frac"], d["label"], d["bot"]
    pre = d["street"] == 0
    for r in np.nonzero(tr & (lab >= FIRST_RAISE) & (lab < ALLIN))[0]:
        for k in ((keys[bot[r]] if bot_map[bot[r]] < pop else None), POPULATION):
            if k is not None:
                sizes[f"{k}:{int(pre[r])}:{int(lab[r])}"].append(round(float(frac[r]), 3))
    sz = {}
    for k, xs in sizes.items():
        xs = np.array(xs)
        sz[k] = (xs if len(xs) <= 64 else rng.choice(xs, 64, replace=False)).tolist()
    sd = {k: x.numpy() for k, x in net.state_dict().items()}
    meta = {"bots": [keys[b] for b in own], "sizes": sz, "classes": CLASS_NAMES, "frac": args.frac,
            "curve": curve, "min_own": args.min_own, "cap": args.cap, "held_out": [keys[b] for b in pick],
            "train_rows": int(tr.sum()), "data": "all" if args.all and not args.half else (f"half {args.half}" if args.half else "split")}
    name = args.name or ("clone.npz" if args.frac >= 1 else f"clone_{args.frac:g}.npz")
    np.savez(out / name, cls_emb=sd["cls_emb.weight"], bot_emb=sd["bot_emb.weight"],
             hist_w=sd["hist.weight"].T, hist_b=sd["hist.bias"], w1=sd["l1.weight"].T, b1=sd["l1.bias"],
             w2=sd["l2.weight"].T, b2=sd["l2.bias"], w3=sd["l3.weight"].T, b3=sd["l3.bias"],
             num_mean=mean, num_std=std, meta=np.array(json.dumps(meta)))
    print(f"saved {out / name}: {len(own)} bots with their own vector, best val {best:.4f}")


# ----------------------------------------------------------------------------- fidelity

def _log_probs(logits, mask):
    z = np.where(mask, logits, -np.inf)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def model_log_probs(model, d, rows, bot_index):
    out = np.zeros((len(rows), N_CLASSES), dtype=np.float32)
    for i in range(0, len(rows), 16384):
        r = rows[i:i + 16384]
        logits = model.logits(d["num"][r], d["cls"][r], d["hist"][r].astype(np.float32), bot_index[r])
        out[i:i + len(r)] = _log_probs(logits, d["mask"][r])
    return out


def freq_log_probs(d, train, rows, alpha=5.0):
    """Per-bot frequency table by street x bet faced, smoothed toward the population's table."""
    key = d["street"].astype(np.int64) * 5 + d["facing"]
    nb = int(d["bot"].max()) + 1
    pop = np.ones((20, N_CLASSES)) * 0.1
    np.add.at(pop, (key[train], d["label"][train]), 1.0)
    per = np.zeros((nb, 20, N_CLASSES))
    np.add.at(per, (d["bot"][train], key[train], d["label"][train]), 1.0)
    k, b = key[rows], d["bot"][rows]
    popp = pop[k] / pop[k].sum(1, keepdims=True)
    cnt = per[b, k]
    p = (cnt + alpha * popp) / (cnt.sum(1, keepdims=True) + alpha)
    p = np.where(d["mask"][rows], p, 0.0)
    p = np.maximum(p / p.sum(1, keepdims=True), 1e-6)
    return np.log(p), np.log(np.maximum(np.where(d["mask"][rows], popp, 0) /
                                        np.where(d["mask"][rows], popp, 0).sum(1, keepdims=True), 1e-6))


def fidelity(args):
    out = Path(args.out)
    d, info = load_data(out)
    split, pick = make_splits(d, info)
    keys = info["bots"]
    name = getattr(args, "model", None)
    model = CloneModel(out / (name or "clone.npz"), TABLES)
    test = split >= 2
    if getattr(args, "only_multi", False) and "multi" in d:
        test &= d["multi"] == 1
    rows = np.nonzero(test)[0]
    lab = d["label"][rows]
    own = np.array([model.bot_index(keys[b]) for b in d["bot"]])
    lp_own = model_log_probs(model, d, rows, own)
    lp_pop = model_log_probs(model, d, rows, np.full(len(d["bot"]), model.population))
    fit_rows = (split == 0) & (d["multi"] == 1) if getattr(args, "only_multi", False) and "multi" in d else split == 0
    lp_freq, lp_popfreq = freq_log_probs(d, fit_rows, rows)
    scaling = {}
    for f in ([] if name else sorted(out.glob("clone_*.npz"))):
        m2 = CloneModel(f, TABLES)
        idx2 = np.array([m2.bot_index(keys[b]) for b in d["bot"]])
        lp2 = model_log_probs(m2, d, rows, idx2)
        scaling[f.stem.split("_")[1]] = (lp2, m2)
    n_train = np.bincount(d["bot"][fit_rows], minlength=len(keys))
    pick_set = set(pick)
    per_bot = {}
    take = lambda lp: -lp[np.arange(len(lp)), lab]  # noqa: E731
    nll = {"clone": take(lp_own), "population": take(lp_pop), "table": take(lp_freq),
           "population_table": take(lp_popfreq)}
    acc = {k: (v.argmax(1) == lab) for k, v in (("clone", lp_own), ("population", lp_pop), ("table", lp_freq),
                                                ("population_table", lp_popfreq))}
    top = np.exp(lp_own.max(1))
    sc_nll = {k: take(v[0]) for k, v in scaling.items()}
    bots_r = d["bot"][rows]
    for b in np.unique(bots_r):
        sel = bots_r == b
        conf = top[sel] > 0.9
        rec = {"key": keys[b], "target": b in info["targets"], "held_out": b in pick_set,
               "own_vector": keys[b] in model.index, "train": int(n_train[b]), "test": int(sel.sum()),
               "nll": {k: float(v[sel].mean()) for k, v in nll.items()},
               "acc": {k: float(v[sel].mean()) for k, v in acc.items()},
               "confident": float(conf.mean()), "confident_acc": float(acc["clone"][sel][conf].mean()) if conf.any() else None,
               "mean_top": float(top[sel].mean()),
               "scaling": {k: float(v[sel].mean()) for k, v in sc_nll.items()}}
        rec["scaling"]["1"] = rec["nll"]["clone"]
        rec["scaling_own"] = {k: keys[b] in v[1].index for k, v in scaling.items()}
        # per class: share of decisions and the clone's mean probability of the chosen class
        rec["classes"] = Counter(int(x) for x in lab[sel])
        per_bot[keys[b]] = rec
    overall = {k: float(v.mean()) for k, v in nll.items()}
    Path(out / (f"fidelity_{Path(name).stem}.json" if name else "fidelity.json")).write_text(json.dumps({"per_bot": per_bot, "overall": overall,
                                                       "held_out": [keys[b] for b in pick],
                                                       "curve": model.meta.get("curve")}, default=int))
    print(json.dumps(overall))


# ----------------------------------------------------------------------------- style statistics

STYLE = ("vpip", "pfr", "threebet", "cbet", "fold_small", "fold_large", "aggr_flop", "aggr_turn", "aggr_river",
         "sd_strength")


def style_counts(rec, seat):
    """{stat: [numerator, denominator]} for `seat` in one complete hand record (heads-up)."""
    c = {k: [0.0, 0] for k in STYLE}
    opp = 1 - seat
    hist = rec["history"]
    c["vpip"][1] = c["pfr"][1] = 1
    bets, pot, phase = {0: 0, 1: 0}, 0, "preflop"
    pre_raiser, opp_raised_pre, three_seen, cbet_seen = -1, False, False, False
    faced = set()
    folded = False
    for e in hist:
        s, kind, amount, ph = int(e["seat"]), e["action"], int(e.get("amount") or 0), e.get("phase", "preflop")
        if ph != phase:
            phase, bets = ph, {0: 0, 1: 0}
        to_call = bets[opp] - bets[s] if s in (0, 1) else 0
        if s == seat and kind not in ("post_small_blind", "post_big_blind", "post_ante"):
            if ph == "preflop":
                if kind in ("call", "raise"):
                    c["vpip"][0] = 1
                if kind == "raise":
                    c["pfr"][0] = 1
                if opp_raised_pre and not three_seen:
                    three_seen = True
                    c["threebet"][1] += 1
                    c["threebet"][0] += kind == "raise"
            else:
                st = "aggr_" + ph
                c[st][1] += 1
                c[st][0] += kind == "raise"
                if ph == "flop" and pre_raiser == seat and not cbet_seen and to_call == 0:
                    cbet_seen = True
                    c["cbet"][1] += 1
                    c["cbet"][0] += kind == "raise"
                if to_call > 0 and ph not in faced:
                    faced.add(ph)
                    f = to_call / max(1, pot - to_call)
                    k = "fold_small" if f <= 0.6 else ("fold_large" if f >= 0.9 else None)
                    if k:
                        c[k][1] += 1
                        c[k][0] += kind == "fold"
        if kind == "raise":
            added = amount - bets.get(s, 0)
            bets[s] = amount
            if ph == "preflop":
                pre_raiser = s
                if s == opp:
                    opp_raised_pre = True
        elif kind in ("call", "post_small_blind", "post_big_blind"):
            added = amount
            bets[s] = bets.get(s, 0) + amount
        else:
            added = amount if kind == "post_ante" else 0
        if kind == "fold":
            folded = True
        pot += added
    hole = rec["hole"].get(seat) or rec["hole"].get(str(seat))
    if not folded and hole:
        c["sd_strength"][0] = strength_percentile(hole, rec["full_board"])[0]
        c["sd_strength"][1] = 1
    return c


def add_counts(total, c):
    for k, (a, b) in c.items():
        total[k][0] += a
        total[k][1] += b


def _models():
    global _MODEL
    if "_MODEL" not in globals():
        _MODEL = {}
    return _MODEL


def _clone_model(path):
    cache = _models()
    if path not in cache:
        cache[path] = CloneModel(path, TABLES)
    return cache[path]


def stats_job(job):
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, play_match
    model_path, key, opp_key, seed = job
    model = _clone_model(model_path)
    seat = seed % 2
    bots = [CloneBot(model, key, seed), CloneBot(model, opp_key, seed + 1)]
    if seat == 1:
        bots.reverse()
    m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=400, first_dealer=0, record=True,
                   escalate_every=CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
    total = {k: [0.0, 0] for k in STYLE}
    for r in m["hand_records"]:
        add_counts(total, style_counts(r, seat))
    return key, total, m["hands"], sum(m["errors"])


def stats(args):
    out = Path(args.out)
    d, info = load_data(out)
    keys = info["bots"]
    records = json.load(gzip.open(out / "records.json.gz", "rt"))
    real = defaultdict(lambda: {k: [0.0, 0] for k in STYLE})
    opponents = defaultdict(dict)
    for r in records:
        for seat in (0, 1):
            b = r["bots"][seat]
            if b < 0:
                continue
            add_counts(real[keys[b]], style_counts(r, seat))
            o = r["bots"][1 - seat]
            if o >= 0:
                opponents[keys[b]][r["m"]] = keys[o]
    rng = np.random.default_rng(args.seed)
    jobs = []
    for b in info["targets"]:
        key = keys[b]
        opp = list(opponents[key].values())
        if not opp:
            continue
        for i in range(args.matches):
            jobs.append((str(out / "clone.npz"), key, opp[rng.integers(len(opp))], args.seed + 7919 * len(jobs)))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(stats_job, jobs, chunksize=4)
    clone = defaultdict(lambda: {k: [0.0, 0] for k in STYLE})
    hands, errors = Counter(), 0
    for key, total, h, e in res:
        add_counts(clone[key], total)
        hands[key] += h
        errors += e
    Path(out / "stats.json").write_text(json.dumps({"real": real, "clone": clone, "clone_hands": hands,
                                                    "errors": errors}))
    print(f"stats: {len(jobs)} matches, errors {errors}")


# ----------------------------------------------------------------------------- play

def hero_spec(models):
    m = Path(models)
    return {"kind": "transformer", "policy": None, "solver": False, "fixed_work": True, "query_ranges": None,
            "tournament": 0.02, "tournament_model": str(m / "tournament.npz"),
            "tournament_table": str(m / "tournament_table.npz"), "tournament_check": True, "guards": False,
            "raise_prior": True, "equity_samples": 8000, "models": str(m), "tendency_inputs": True,
            "allin_rule": None}


def play_job(job):
    from sim.evaluate import _bot_factory
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, play_match
    from sim.match_risk import match_summary
    model_path, hero, key, seed = job
    model = _clone_model(model_path)
    make_hero = _bot_factory(hero, seed) if hero.get("kind") == "transformer" else None
    out = []
    for hero_seat in (0, 1):
        h = make_hero() if make_hero else CloneBot(model, hero["key"], seed)
        bots = [h, CloneBot(model, key, seed + 1)]
        if hero_seat == 1:
            bots.reverse()
        m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=1000, first_dealer=0, record=True,
                       escalate_every=CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
        s = match_summary(m, hero_seat)
        out.append({"won": s["won"], "luck": s["luck"], "hands": m["hands"], "errors": m["errors"]})
    return key, out


def _pair_stats(pairs):
    raw = np.array([(a["won"] + b["won"]) / 2 for a, b in pairs])
    adj = np.array([sum(g["won"] - g["luck"] / (2 * STARTING_STACK) for g in p) / 2 for p in pairs])
    half = lambda x: float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0  # noqa: E731
    return {"pairs": len(pairs), "won": float(raw.mean()), "won_ci": half(raw), "adj": float(adj.mean()),
            "adj_ci": half(adj), "hands": float(np.mean([g["hands"] for p in pairs for g in p])),
            "errors": int(sum(sum(g["errors"]) for p in pairs for g in p))}


def best_clones(out, n, need_rating=None):
    """Target bots' keys ranked by how well they were copied (usable first, then the gain over
    their frequency table)."""
    fid = json.loads((Path(out) / "fidelity.json").read_text())["per_bot"]
    st = json.loads((Path(out) / "stats.json").read_text()) if (Path(out) / "stats.json").exists() else None
    rows = []
    for k, r in fid.items():
        if not r["target"] or not r["own_vector"]:
            continue
        if need_rating is not None and k not in need_rating:
            continue
        ok = verdict(r, st)[0]
        rows.append((not ok, -(r["nll"]["table"] - r["nll"]["clone"]), k))
    rows.sort()
    return [k for _, _, k in rows[:n]]


def play(args):
    out = Path(args.out)
    keys = best_clones(out, args.clones) + [POPULATION]  # the population copy: a generic recorded bot
    hero = hero_spec(args.models)
    jobs = [(str(out / "clone.npz"), hero, k, args.seed + 7919 * i) for k in keys for i in range(args.pairs)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(play_job, jobs, chunksize=1)
    by = defaultdict(list)
    for k, pair in res:
        by[k].append(pair)
    summary = {k: _pair_stats(v) for k, v in by.items()}
    Path(out / "play.json").write_text(json.dumps({"hero": args.models, "summary": summary}))
    for k, s in summary.items():
        print(k[:8], f"{100 * s['adj']:.1f} ± {100 * s['adj_ci']:.1f}%")


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")


def robin(args):
    out = Path(args.out)
    ratings = json.loads(Path(args.ratings).read_text()) if args.ratings else {}
    keys = best_clones(out, args.clones, need_rating=ratings or None)
    jobs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            for j in range(args.pairs):
                jobs.append((str(out / "clone.npz"), {"kind": "clone", "key": a}, b, args.seed + 7919 * len(jobs)))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(play_job, jobs, chunksize=2)
    score = defaultdict(list)
    for (_, hero, b, _), (_, pair) in zip(jobs, res):
        w = sum(g["won"] - g["luck"] / (2 * STARTING_STACK) for g in pair) / 2
        score[hero["key"]].append(w)
        score[b].append(1 - w)
    table = {k: float(np.mean(v)) for k, v in score.items()}
    rated = [k for k in keys if k in ratings]
    rho = spearman([table[k] for k in rated], [ratings[k] for k in rated]) if len(rated) > 2 else None
    Path(out / "robin.json").write_text(json.dumps({"score": table, "ratings": {k: ratings.get(k) for k in keys},
                                                    "spearman": rho, "pairs": args.pairs}))
    print(f"round robin of {len(keys)} copies, Spearman with ratings {rho}")


# ----------------------------------------------------------------------------- report

TOL = {"vpip": 0.07, "pfr": 0.07, "threebet": 0.08, "cbet": 0.10, "fold_small": 0.10, "fold_large": 0.10,
       "aggr_flop": 0.08, "aggr_turn": 0.08, "aggr_river": 0.08, "sd_strength": 0.05}
MIN_DEN = 30
MIN_TEST = 200


def _rate(c):
    return c[0] / c[1] if c[1] else None


def verdict(r, st):
    """(usable, reasons). Usable: enough test decisions, held-out log loss below the bot's
    frequency table by 0.02+ and no worse than the population copy, and every style statistic
    with 30+ chances on both sides within its tolerance (TOL)."""
    why = []
    if r["test"] < MIN_TEST:
        why.append(f"only {r['test']} test decisions")
    if r["nll"]["clone"] > r["nll"]["table"] - 0.02:
        why.append("not better than its frequency table")
    if r["nll"]["clone"] > r["nll"]["population"] + 1e-9:
        why.append("not better than the population copy")
    if st is not None:
        real, clone = st["real"].get(r["key"]), st["clone"].get(r["key"])
        if real and clone:
            for k, tol in TOL.items():
                if real[k][1] >= MIN_DEN and clone[k][1] >= MIN_DEN and abs(_rate(real[k]) - _rate(clone[k])) > tol:
                    why.append(f"{k} {_rate(clone[k]):.2f} vs {_rate(real[k]):.2f}")
        else:
            why.append("no style statistics")
    return not why, why


def report(args):
    out = Path(args.out)
    manifest = json.loads((Path(args.replays) / "manifest.json").read_text())
    names = {b: t["name"] for b, t in manifest["targets"].items()}
    for v in manifest["matches"].values():
        for _s, bid, name, _n in v["players"]:
            names.setdefault(bid, name)
    names[POPULATION] = "(population copy)"
    nm = lambda k: (names.get(k) or k[:8])[:22]  # noqa: E731
    d, info = load_data(out)
    fid = json.loads((out / "fidelity.json").read_text())
    st = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else None
    pl = json.loads((out / "play.json").read_text()) if (out / "play.json").exists() else None
    rr = json.loads((out / "robin.json").read_text()) if (out / "robin.json").exists() else None
    per = fid["per_bot"]
    tg = sorted((r for r in per.values() if r["target"] and not r["held_out"]), key=lambda r: -r["train"])
    ho = [r for r in per.values() if r["held_out"]]
    L = []
    ok = [r for r in tg if verdict(r, st)[0]]
    gain = np.array([r["nll"]["table"] - r["nll"]["clone"] for r in tg])
    pgain = np.array([r["nll"]["population"] - r["nll"]["clone"] for r in tg])
    L.append("Copies of recorded Chipzen heads-up bots")
    L.append("=" * 40)
    L.append(f"Data: {info['rows']:,} decisions with the player's own cards from {len(info['matches']):,} heads-up "
             f"matches; {len(info['targets'])} target bots, {len(info['bots']) - len(info['targets'])} other players. "
             f"Replay problems: {info['counts']}.")
    L.append("")
    L.append("SUMMARY")
    L.append(f"- Usable copies: {len(ok)} of {len(tg)} target bots with test matches (rule below).")
    L.append(f"- Held-out log loss per decision (lower is better), mean over target bots: copy "
             f"{np.mean([r['nll']['clone'] for r in tg]):.3f}, population copy "
             f"{np.mean([r['nll']['population'] for r in tg]):.3f}, per-bot frequency table "
             f"{np.mean([r['nll']['table'] for r in tg]):.3f}. The copy beats the bot's table for "
             f"{int((gain > 0.02).sum())} bots and its own vector beats the population for {int((pgain > 0.01).sum())}.")
    sc = defaultdict(list)
    for r in tg:
        if len(r["scaling"]) >= 2:
            for k, v in r["scaling"].items():
                sc[k].append(v)
    if len(sc) >= 2:
        parts = ", ".join(f"{float(k) * 100:.0f}% {np.mean(v):.3f}" for k, v in sorted(sc.items(), key=lambda kv: float(kv[0])))
        L.append(f"- Enough data? Mean held-out loss by share of each bot's training matches: {parts}.")
        small = [r for r in tg if r["train"] < 2000]
        big = [r for r in tg if r["train"] >= 2000]
        if small and big:
            L.append(f"  Gain over the frequency table: bots with under 2,000 training decisions "
                     f"{np.mean([r['nll']['table'] - r['nll']['clone'] for r in small]):+.3f}, with 2,000 or more "
                     f"{np.mean([r['nll']['table'] - r['nll']['clone'] for r in big]):+.3f}.")
    conf = np.array([r["confident"] for r in tg])
    cacc = np.array([r["confident_acc"] or 0 for r in tg])
    acc = np.array([r["acc"]["clone"] for r in tg])
    L.append(f"- Rule-like play: the copy's top choice gets over 90% probability on a median "
             f"{100 * np.median(conf):.0f}% of a bot's test decisions (range {100 * conf.min():.0f}-{100 * conf.max():.0f}%), "
             f"and on those the bot did exactly that {100 * np.mean(cacc):.0f}% of the time. Top-choice accuracy "
             f"overall: median {100 * np.median(acc):.0f}%. {int(((conf > 0.6) & (cacc > 0.95)).sum())} bots look "
             f"near-deterministic (over 60% of decisions confident, over 95% right when confident).")
    if ho:
        L.append(f"- Held-out whole bots (population copy only): loss {np.mean([r['nll']['population'] for r in ho]):.3f} "
                 f"vs population frequency table {np.mean([r['nll']['population_table'] for r in ho]):.3f}.")
    if pl:
        L.append("- v6 heads-up against the best copies (duplicate freezeouts, Chipzen levels, luck-adjusted match wins):")
        for k, s in sorted(pl["summary"].items(), key=lambda kv: -kv[1]["adj"]):
            L.append(f"    {nm(k):22s} {100 * s['adj']:5.1f} ± {100 * s['adj_ci']:4.1f}%  (raw {100 * s['won']:.1f}%, "
                     f"{s['pairs']} pairs, {s['hands']:.0f} hands/match, errors {s['errors']})")
    if rr:
        L.append(f"- Round robin of {len(rr['score'])} copies: Spearman with Chipzen ratings "
                 f"{rr['spearman'] if rr['spearman'] is None else round(rr['spearman'], 2)} ({rr['pairs']} pairs per matchup).")
    L.append("")
    L.append(f"Usable rule: {MIN_TEST}+ test decisions; held-out loss at least 0.02 below the bot's frequency table "
             f"(street x bet faced, smoothed toward the population) and no worse than the population copy; and "
             f"each style statistic with {MIN_DEN}+ chances within tolerance {TOL}.")
    L.append("")
    L.append("PER BOT (target bots; test = latest 20% of each bot's matches)")
    L.append(f"{'bot':22s} {'train':>6s} {'test':>5s} {'copy':>6s} {'pop':>6s} {'table':>6s} {'acc':>4s} "
             f"{'conf':>4s} {'c.acc':>5s} {'25%':>6s} {'50%':>6s}  verdict")
    for r in tg:
        v, why = verdict(r, st)
        s = r["scaling"]
        L.append(f"{nm(r['key']):22s} {r['train']:6d} {r['test']:5d} {r['nll']['clone']:6.3f} "
                 f"{r['nll']['population']:6.3f} {r['nll']['table']:6.3f} {100 * r['acc']['clone']:4.0f} "
                 f"{100 * r['confident']:4.0f} {100 * (r['confident_acc'] or 0):5.0f} "
                 f"{s.get('0.25', float('nan')):6.3f} {s.get('0.5', float('nan')):6.3f}  "
                 f"{'usable' if v else 'no: ' + '; '.join(why)}")
    if ho:
        L.append("")
        L.append("HELD-OUT BOTS (never trained on; population copy vs population table)")
        for r in ho:
            L.append(f"{nm(r['key']):22s} test {r['test']:6d}  population copy {r['nll']['population']:.3f}  "
                     f"population table {r['nll']['population_table']:.3f}  acc {100 * r['acc']['population']:.0f}%")
    if st:
        L.append("")
        L.append("STYLE: real / copy (copy plays copies of the bot's actual opponents)")
        L.append(f"{'bot':22s} " + " ".join(f"{k[:10]:>11s}" for k in STYLE))
        for r in tg:
            real, clone = st["real"].get(r["key"]), st["clone"].get(r["key"])
            if not real or not clone:
                continue
            cell = lambda k: (f"{_rate(real[k]):.2f}/{_rate(clone[k]):.2f}"  # noqa: E731
                              if real[k][1] and clone[k][1] else "-")
            L.append(f"{nm(r['key']):22s} " + " ".join(f"{cell(k):>11s}" for k in STYLE))
        L.append(f"copy matches: errors {st['errors']}")
    if rr:
        L.append("")
        L.append("ROUND ROBIN (luck-adjusted match win share) and Chipzen rating")
        for k, v in sorted(rr["score"].items(), key=lambda kv: -kv[1]):
            L.append(f"{nm(k):22s} {100 * v:5.1f}%  rating {rr['ratings'].get(k)}")
    L.append("")
    L.append(f"Training curve (epoch, train, validation): {fid.get('curve')}")
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))


# ----------------------------------------------------------------------------- split

def _alternate(keys, ratings, k):
    """Up to `k` of `keys`, every other one down the rating order (highest first; unrated last),
    then the skipped ones in order if alternating leaves too few."""
    order = sorted(keys, key=lambda x: (-ratings.get(x, -math.inf), x))
    picked = order[0::2][:k]
    return picked + [x for x in order if x not in picked][:k - len(picked)]


def split_copies(usable, ratings, best, forced, n_heldout):
    """Divide the usable copies into policy-training opponents and held-out test opponents.

    Held out: every usable copy in `forced` (bots another model already holds out), then enough
    of the `best` copies (those the reference policy was tested against), alternating down the
    rating order, to hold out half of them, then the other usable copies the same way until
    `n_heldout` are held out. Training: the remaining usable copies. Alternating keeps the two
    groups alike in strength."""
    usable = list(usable)
    held = [k for k in dict.fromkeys(forced) if k in usable]
    best = [k for k in best if k in usable]
    need = max(0, round(len(best) / 2) - sum(k in held for k in best))
    held += _alternate([k for k in best if k not in held], ratings, need)
    rest = [k for k in usable if k not in held and k not in best]
    held += _alternate(rest, ratings, max(0, n_heldout - len(held)))
    return {"heldout": held, "train": [k for k in usable if k not in held],
            "forced_not_usable": [k for k in dict.fromkeys(forced) if k not in usable],
            "best_tested": best}


def split(args):
    out = Path(args.out)
    manifest = json.loads((Path(args.replays) / "manifest.json").read_text())
    names = {b: t["name"] for b, t in manifest["targets"].items()}
    by_name = {v: k for k, v in names.items()}
    fid = json.loads((out / "fidelity.json").read_text())["per_bot"]
    st = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else None
    usable = [k for k, r in fid.items() if r["target"] and r["own_vector"] and verdict(r, st)[0]]
    ratings = json.loads(Path(args.ratings or out / "ratings.json").read_text())
    played = json.loads((out / "play.json").read_text())["summary"] if (out / "play.json").exists() else {}
    best = [k for k in played if k != POPULATION]
    forced = []
    if args.force_meta:  # the held-out real bots of an opponent-model run (train_opponent.py meta)
        forced = [by_name.get(n, n) for n in json.loads(Path(args.force_meta).read_text())["real"]["heldout_bots"]]
    res = split_copies(usable, ratings, best, forced, args.n_heldout)
    res.update(names={k: names.get(k, k) for k in usable + res["forced_not_usable"]},
               ratings={k: ratings.get(k) for k in usable}, model=str(out / "clone.npz"),
               rule="held out: usable copies of the forced bots, then half the tested best copies and the "
                    "rest of the target count alternating down the rating order; training: the other usable "
                    "copies; the population copy and copies that are not usable are in neither group")
    dest = Path(args.split_out or out / "split.json")
    dest.write_text(json.dumps(res, indent=1))
    print(f"split: {len(res['heldout'])} held out, {len(res['train'])} training copies; forced but not usable: "
          f"{len(res['forced_not_usable'])} -> {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "train", "fidelity", "stats", "play", "robin", "report", "split"))
    ap.add_argument("replays", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="build: only this many matches (smoke runs)")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--drop", type=float, default=0.25, help="chance a bot's vector is replaced by the population's")
    ap.add_argument("--hu-phase", action="store_true",
                    help="build: also use hands dealt to the last two players of multi-seat matches")
    ap.add_argument("--all", action="store_true", help="train: every match (no test matches or held-out bots)")
    ap.add_argument("--half", choices=("A", "B"), default=None,
                    help="train: alternate matches of each bot (implies no test matches or held-out bots)")
    ap.add_argument("--name", default=None, help="train: output file name in --out")
    ap.add_argument("--min-own", type=int, default=150, help="training decisions a bot needs for its own vector")
    ap.add_argument("--cap", type=float, default=8000, help="decisions per bot at full weight in the loss")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--matches", type=int, default=150, help="stats: copy matches per target bot")
    ap.add_argument("--models", default=None, help="play: hero model folder")
    ap.add_argument("--clones", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--force-meta", default=None,
                    help="split: hold out the real held-out bots of this opponent-model run (train_meta.json)")
    ap.add_argument("--n-heldout", type=int, default=11, help="split: copies to hold out")
    ap.add_argument("--split-out", default=None, help="split: output file (default <out>/split.json)")
    args = ap.parse_args()
    {"build": build, "train": train, "fidelity": fidelity, "stats": stats, "play": play, "robin": robin,
     "report": report, "split": split}[args.command](args)


if __name__ == "__main__":
    main()
