# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Train and evaluate the opponent model (`nlhe/opponent_model.py`) on simulated heads-up
sessions and, with `--real`, recorded Chipzen matches (`training/chipzen_real.py`). With
`--format 6max` the same model is trained on tables of three to six players (the v6 6-max
training mix, a held-out set of the rival and the Chipzen-like 6-max bots, and the recorded
6-max matches): each (observer, target) pair has its own opponent state, and the range
transformer reads the target's facts and the target flags on the action tokens, so nothing
in the network depends on the number of players.

The model's inputs never include our hole cards (`opponent_model.spectator_cards`); our
cards only mask combos in the loss, as the bot masks them in play.

1. Generate data with the rollout workers (`selfplay.rollout` with record_range and
   record_opponent). The training mix is the v6 heads-up one (`training/v6.sh MODE=hu`):
   30% self-play, 25% past policies, 45% rule-bot tables (population archetypes, agent
   bots on 35% of those seats, style and SDK bots on 20%), 60% freezeouts. A held-out set
   seats only opponents outside that mix: the rival and the four styled CFR bots. Each
   learner decision gives one row per opponent (their real cards, the learner's action,
   the opponent's reply when it comes next on the same street); each finished hand gives
   one record per learner and opponent. With `counterfactual` in the mix, every learner
   decision also records the opponent's reply to each action the learner could have taken
   (`selfplay.counterfactual_replies`), and `pop_mixed` gives that share of population bots
   independently drawn parameters instead of an archetype's.
2. Split training data by session into train, validation and test.
3. Train the per-hand encoder and the range transformer together. A step draws whole
   (session, observer, target) groups, encodes every hand record of those groups, and
   builds each row's opponent state as the mean over the group's hands before the row's
   hand. 15% of hand records are dropped from a step's means, 20% of rows see an empty
   state and 30% see only the session's first k earlier hands (k uniform). Loss: combo
   cross-entropy + 0.3 x made-hand-class cross-entropy + reply cross-entropy (the reply
   given the opponent's real combo and our action) + counterfactual reply cross-entropy
   (each candidate action's recorded reply distribution, at the real combo).
   Stage B (`--real`) continues from that model with recorded matches mixed in. A real row
   from a hand with every seat's cards is scored like a simulated one. Otherwise its reply
   is scored summed over the target's hidden cards, P(reply) = sum over combos of
   P(combo) x P(reply | combo, our action), and its combo only when shown at showdown
   (weighted by `--real-shown-weight`, since showdown hands are a selected subset). Each
   real bot's rows are capped at an equal share. Some whole bots are held out, and each
   remaining bot's latest 20% of matches.
4. Evaluate on the test and held-out rows: combo cross-entropy against uniform, against
   the same model with an empty opponent state and against the shipped heads-up range
   model (raw, and with the read calibrator replayed in order), by opponent type, by hands
   already seen, on the river and facing big bets; the response head against running
   reply frequencies; and how much the opponent state matters as hands accumulate. On real
   rows: each reply's log loss summed over hidden cards for the stage-A and stage-B models
   against running reply frequencies, and combo log loss where the combo is known.

    python training/train_opponent.py --decisions 150000 --out training/runs/opponent_v1
    python training/train_opponent.py --data <dir>/data_train.npz --heldout-data <dir>/data_heldout.npz \
        --real training/runs/chipzen_top/real.npz --out training/runs/opponent_v2
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe.calibration import PRIOR, TEMPERATURES  # noqa: E402
from nlhe.features import CAND_START, F_CAND  # noqa: E402
from nlhe.opponent_model import N_ACTIONS  # noqa: E402
from nlhe.range_model import RangeModel  # noqa: E402
from nlhe.reads import UNIFORM_SHARE  # noqa: E402
from training.opponent_torch import OpponentNet, export_opponent_npz  # noqa: E402
from training.train_range import build_cfg  # noqa: E402

RUNS = HOLDEM / "training" / "runs"
DEFAULT_POLICY = RUNS / "v6_hu_s616" / "cand_models" / "policy.npz"
DEFAULT_RANGE = RUNS / "v6_hu_s616" / "range.npz"
SHIPPED_HU_RANGE = RUNS / "chipzen_v6" / "bot" / "models" / "hu" / "range.npz"
DEFAULT_POLICY_6MAX = RUNS / "v6_6max_s616" / "cand_models" / "policy.npz"
DEFAULT_RANGE_6MAX = RUNS / "v6_6max_s616" / "range.npz"
SHIPPED_6MAX_RANGE = RUNS / "chipzen_v6" / "bot" / "models" / "range.npz"
FORMAT_DEFAULTS = {"hu": (DEFAULT_POLICY, DEFAULT_RANGE, SHIPPED_HU_RANGE),
                   "6max": (DEFAULT_POLICY_6MAX, DEFAULT_RANGE_6MAX, SHIPPED_6MAX_RANGE)}
POOL = ["bot/models/policy.npz", "training/runs/v5_s515/cand_models/policy.npz",
        "training/runs/v5_s515/policy/policy_0300.npz", "training/runs/v2/policy_0150.npz",
        "training/runs/v4/policy_latest.npz", "training/runs/refine/policy/policy_latest.npz"] + \
       [f"training/runs/league/r{i}/policy/policy_latest.npz" for i in range(1, 6)] + \
       [f"training/runs/league/r{i}/exploiter/policy_latest.npz" for i in range(3, 6)] + \
       ["training/runs/exploit_v4/policy_latest.npz"]
TRAIN_MIX = dict(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                 agent_bots="ehs_bot,cfr_bot,sim_bot=0.3,exploit_bot=0.3", agent_share=0.35, style_share=0.2,
                 tilt_extreme=0.25, freezeout=0.6, deep_share=0.5, p_self=0.30, p_pool=0.25, tables=40,
                 counterfactual=True, pop_mixed=0.5)
HELD_OUT_MIX = dict(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                    agent_bots="rival,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff", agent_share=1.0,
                    style_share=0.0, tilt_extreme=0.0, freezeout=0.6, deep_share=0.5, p_self=0.0, p_pool=0.0,
                    tables=40)
ROW_KEYS = ("cards", "numeric", "actions", "action_valid", "target_flags", "target", "memory", "memory_valid",
            "opp_combo", "buckets", "session", "observer", "target_seat", "hand_number", "opp_name",
            "our_action", "response", "street", "cards_s", "hero_s", "combo_s")
OPTIONAL_ROW_KEYS = ("cf_reply", "opp_params", "opp_has_params")
EXTRA_MIX_KEYS = ("counterfactual", "pop_mixed", "session_hands", "rebuy")
# Long sessions (phase 1c): cash sessions of 150-450 hands that restore the starting stacks when
# a player busts, so the opponent state sees hundreds of hands of one opponent; 30% freezeouts
# on Chipzen's schedule; fewer tables per worker so each runs longer within its share.
LONG_MIX = dict(TRAIN_MIX, freezeout=0.3, tables=24, session_hands=(150, 450), rebuy=True)
LONG_HELD_OUT_MIX = dict(HELD_OUT_MIX, freezeout=0.3, tables=24, session_hands=(150, 450), rebuy=True)
# Copies of recorded Chipzen bots (phase 1d): every session's opponent is a copy from the
# network at $CLONE_BOT_MODEL (`field/clone_bot.make`: a uniformly drawn copied bot, or the
# population vector on 15% of seats), in the long-session format; the copies answer every
# action we could take like the other rule bots. `--extra-data` mixes such data into a
# training set at a chosen share.
COPIES_MIX = dict(LONG_MIX, p_self=0.0, p_pool=0.0, agent_bots="clone_bot", agent_share=1.0, style_share=0.0,
                  pop_mixed=0.0)
# 6-max: the v6 6-max training mix (`training/v6.sh MODE=6max`: tables of three to six, 70% of
# six, sessions end when two players are left, as in 6-max training), without counterfactual
# replies. The held-out set seats only the rival and the Chipzen-like 6-max bots, which no
# training mix uses.
SIXMAX_MIX = dict(format="6max", p_six=0.7, population=True, mix_pool=0.3,
                  pop_weights="nit=0.32,reg=0.18,lag=0.10,overbettor=0.08,station=0.12,maniac=0.08,limper=0.12",
                  agent_bots="ehs_bot,cfr_bot,sim_bot=0.2,exploit_bot=0.3", agent_share=0.3, style_share=0.15,
                  tilt_extreme=0.25, freezeout=0.6, deep_share=0.5, p_self=0.30, p_pool=0.25, tables=40,
                  pop_mixed=0.5)
SIXMAX_HELD_OUT_MIX = dict(format="6max", p_six=0.7, population=True, mix_pool=0.0, pop_weights=None,
                           agent_bots="rival,znit,zreg,zstation", agent_share=1.0, style_share=0.0,
                           tilt_extreme=0.0, freezeout=0.6, deep_share=0.5, p_self=0.0, p_pool=0.0, tables=40)
N_FOLD_SIZES = 5  # our actions 2-6: raise 0.33, 0.75, 1.25 pot, all in, 2x pot
HAND_KEYS = ("session", "observer", "target_seat", "hand_number", "cards", "numeric", "actions", "valid", "shown")
SEEN_BINS = (0, 1, 2, 5, 10, 20, 30, 50, 100, 200)
REPLY_GATE_BINS = ((0, 5), (5, 20), (20, 50), (50, 100), (100, 200), (200, 10**6))  # hands seen
BUCKET_WEIGHT = 0.3
N_BUCKETS = 7


# ---------------------------------------------------------------- data

def generate(policy, range_model, pool, decisions, workers, seed, mix, chunks=1):
    """Simulated rows and hand records; `chunks` rounds of `workers` jobs, so a large run
    holds one round's worker results at a time."""
    from training.selfplay import rollout
    extra = {k: mix[k] for k in EXTRA_MIX_KEYS if k in mix}
    cfg = build_cfg(argparse.Namespace(**{k: v for k, v in mix.items() if k not in extra},
                                       policy_range_model=str(range_model)))
    cfg["record_opponent"] = True
    cfg["record_counterfactual"] = bool(extra.get("counterfactual"))
    cfg["pop_mixed"] = float(extra.get("pop_mixed", 0.0))
    if "session_hands" in extra:
        cfg["session_hands"] = tuple(extra["session_hands"])
    cfg["rebuy"] = bool(extra.get("rebuy"))
    policy_bytes = Path(policy).read_bytes()
    pool_bytes = [Path(HOLDEM / p).read_bytes() for p in pool if (HOLDEM / p).exists()]
    rng = np.random.default_rng(seed)
    rows, hands = {}, {}
    for c in range(chunks):
        jobs = [(policy_bytes, pool_bytes, int(rng.integers(2**31)), decisions // (workers * chunks), cfg)
                for _ in range(workers)]
        with mp.get_context("spawn").Pool(workers) as p:
            results = p.map(rollout, jobs)
        keys = ROW_KEYS + tuple(k for k in OPTIONAL_ROW_KEYS if k in results[0][0]["range"])
        for k in keys:
            rows.setdefault(k, []).append(np.concatenate([r[0]["range"][k] for r in results]))
        for k in HAND_KEYS:
            hands.setdefault(k, []).append(np.concatenate([r[0]["opp_hands"][k] for r in results]))
        del results
        print(f"  generated chunk {c + 1}/{chunks}", flush=True)
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    hands = {k: np.concatenate(v) for k, v in hands.items()}
    return rows, hands


def save(path, rows, hands):
    np.savez(path, **{f"r_{k}": v for k, v in rows.items()}, **{f"h_{k}": v for k, v in hands.items()})


def load(path):
    z = np.load(path, allow_pickle=False)
    rows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
    hands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    return rows, hands


def split_sessions(sessions, seed, val=0.1, test=0.1):
    """(validation sessions, test sessions) of the unique session ids `sessions`, as
    `Groups.split` assigns them."""
    perm = np.random.default_rng(seed).permutation(np.unique(sessions))
    n_val, n_test = int(len(perm) * val), int(len(perm) * test)
    return set(perm[:n_val].tolist()), set(perm[n_val:n_val + n_test].tolist())


def drop_test_sessions(rows, hands, seed):
    """`rows`, `hands` without the sessions `Groups(rows, hands).split(seed)` puts in test
    (what `opponent_compare.py prepare --seed` writes as the evaluation file)."""
    _, test = split_sessions(np.concatenate([rows["session"], hands["session"]]), seed)
    t = np.array(sorted(test), dtype=rows["session"].dtype)
    rk, hk = ~np.isin(rows["session"], t), ~np.isin(hands["session"], t)
    return {k: v[rk] for k, v in rows.items()}, {k: v[hk] for k, v in hands.items()}


def _session_subset(row_sessions, target_rows, rng):
    """Whole sessions in random order until their rows reach `target_rows`."""
    uniq, counts = np.unique(row_sessions, return_counts=True)
    order = rng.permutation(len(uniq))
    take = order[:int(np.searchsorted(np.cumsum(counts[order]), target_rows) + 1)]
    return uniq[take]


def merge_share(base, extra, share, seed):
    """Base data and extra data ((rows, hands) each) mixed so the extra rows are `share` of
    the result: all of the scarcer side and whole sessions of the other. Extra session ids
    that collide with base ones are renumbered. Returns (rows, hands, summary)."""
    (br, bh), (xr, xh) = base, extra
    rng = np.random.default_rng([seed, 77])
    nb, nx = len(br["session"]), len(xr["session"])
    if nx / max(1, nb + nx) > share:
        keep_x = _session_subset(xr["session"], share / (1 - share) * nb, rng)
        xr_k, xh_k = np.isin(xr["session"], keep_x), np.isin(xh["session"], keep_x)
        br_k, bh_k = np.ones(nb, bool), np.ones(len(bh["session"]), bool)
    else:
        keep_b = _session_subset(br["session"], (1 - share) / share * nx, rng)
        br_k, bh_k = np.isin(br["session"], keep_b), np.isin(bh["session"], keep_b)
        xr_k, xh_k = np.ones(nx, bool), np.ones(len(xh["session"]), bool)
    xs_r, xs_h = xr["session"][xr_k].astype(np.int64), xh["session"][xh_k].astype(np.int64)
    if np.isin(np.unique(xs_r), br["session"]).any() or np.isin(np.unique(xs_h), bh["session"]).any():
        top = int(max(br["session"].max(), bh["session"].max())) + 1
        uniq, inv_r = np.unique(xs_r, return_inverse=True)
        xs_r = top + inv_r
        xs_h = top + np.searchsorted(uniq, xs_h)
    keys_r = [k for k in br if k in xr]
    keys_h = [k for k in bh if k in xh]
    dropped = sorted((set(br) ^ set(xr)) | (set(bh) ^ set(xh)))
    rows = {k: np.concatenate([br[k][br_k], xs_r if k == "session" else xr[k][xr_k]]) for k in keys_r}
    hands = {k: np.concatenate([bh[k][bh_k], xs_h if k == "session" else xh[k][xh_k]]) for k in keys_h}
    summary = {"share": share, "base_rows": int(br_k.sum()), "extra_rows": int(xr_k.sum()),
               "base_sessions": int(len(np.unique(br["session"][br_k]))),
               "extra_sessions": int(len(np.unique(xs_r))), "dropped_keys": dropped}
    return rows, hands, summary


class Groups:
    """Rows and hand records indexed by (session, observer, target)."""

    def __init__(self, rows, hands):
        self.rows, self.hands = rows, hands
        rk = rows["session"].astype(np.int64) * 64 + rows["observer"].astype(np.int64) * 8 + rows["target_seat"]
        hk = hands["session"].astype(np.int64) * 64 + hands["observer"].astype(np.int64) * 8 + hands["target_seat"]
        keys, inv = np.unique(np.concatenate([rk, hk]), return_inverse=True)
        self.n = len(keys)
        self.row_group = inv[:len(rk)]
        hg = inv[len(rk):]
        order = np.lexsort((hands["hand_number"], hg))
        self.hand_order = order
        hg_sorted = hg[order]
        g = np.arange(self.n)
        self.g_start = np.searchsorted(hg_sorted, g, "left")
        self.g_end = np.searchsorted(hg_sorted, g, "right")
        big = np.int64(10**7)
        hc = hg_sorted.astype(np.int64) * big + hands["hand_number"][order]
        rc = self.row_group.astype(np.int64) * big + rows["hand_number"]
        self.prior = np.searchsorted(hc, rc, "left") - self.g_start[self.row_group]
        ro = np.lexsort((np.arange(len(rk)), rows["hand_number"], self.row_group))
        rg_sorted = self.row_group[ro]
        rs, re = np.searchsorted(rg_sorted, g, "left"), np.searchsorted(rg_sorted, g, "right")
        self.rows_of = [ro[a:b] for a, b in zip(rs, re)]
        self.session_of = np.zeros(self.n, dtype=np.int64)
        self.session_of[self.row_group] = rows["session"]
        self.session_of[hg] = hands["session"]
        self.name_of = np.array([""] * self.n, dtype=object)
        self.name_of[self.row_group] = rows["opp_name"]

    def split(self, seed, val=0.1, test=0.1):
        v, t = split_sessions(self.session_of, seed, val, test)
        part = {"val": v, "test": t}
        out = {"train": [], "val": [], "test": []}
        for g in range(self.n):
            s = self.session_of[g]
            out["val" if s in part["val"] else "test" if s in part["test"] else "train"].append(g)
        return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


def _t(x, device, dtype=None):
    t = torch.as_tensor(np.ascontiguousarray(x), device=device)
    return t.to(dtype) if dtype is not None else t


class Batcher:
    def __init__(self, groups, device, preflop_strength):
        self.G, self.device = groups, device
        self.cic = _t(np.vstack([C.CARD_IN_COMBO, np.zeros((1, C.N_COMBOS), bool)]), device)
        self.strength = _t(preflop_strength.astype(np.float32), device)
        self.combo_cards = _t(C.COMBOS.astype(np.int64), device)
        self.real = "direct" in groups.rows
        self.fold_target, self.fold_mask = group_fold_targets(groups)

    def hand_tensors(self, rec):
        h = self.G.hands
        d = self.device
        return (_t(h["cards"][rec].astype(np.int64), d), _t(h["numeric"][rec], d, torch.float32),
                _t(h["actions"][rec], d, torch.float32), _t(h["valid"][rec], d))

    def build(self, groups, rng=None, rows_per_group=None, hand_drop=0.0, hide=0.0, truncate=0.0):
        """Hand records and rows for `groups`: (hand indices, keep (M,), row indices,
        start (R,), end (R,), hide (R,)). With `truncate`, that share of rows sees only the
        session's first k earlier hands, k uniform from 0 to all of them (the state the
        row would have had earlier in the session), so short histories get more training."""
        G = self.G
        recs, rows, starts, ends = [], [], [], []
        off = 0
        for g in groups:
            rec = G.hand_order[G.g_start[g]:G.g_end[g]]
            r = G.rows_of[g]
            if rows_per_group is not None and len(r) > rows_per_group:
                r = rng.choice(r, rows_per_group, replace=False)
            recs.append(rec)
            rows.append(r)
            starts.append(np.full(len(r), off))
            ends.append(off + G.prior[r])
            off += len(rec)
        rec = np.concatenate(recs) if recs else np.zeros(0, np.int64)
        rows = np.concatenate(rows)
        starts, ends = np.concatenate(starts), np.concatenate(ends)
        if truncate:
            cut = rng.random(len(rows)) < truncate
            k = np.floor(rng.random(len(rows)) * (ends - starts + 1)).astype(np.int64)
            ends = np.where(cut, starts + k, ends)
        keep = np.ones(len(rec), np.float32) if not hand_drop else (rng.random(len(rec)) >= hand_drop).astype(np.float32)
        hid = np.zeros(len(rows), bool) if not hide else rng.random(len(rows)) < hide
        return rec, keep, rows, starts, ends, hid

    def encode(self, model, rec):
        if not len(rec):
            return torch.zeros(0, model.d_state, device=self.device)
        return model.encode_hands(*self.hand_tensors(rec))

    def state_from_vec(self, model, vec, keep, start, end, hid, b=None):
        """Opponent state for rows whose earlier hands are vec[start:end] (rows of `vec` with
        keep 0 left out; hidden rows get the no-history state). Attention pooling needs the
        rows' tensors `b` for its query."""
        d = self.device
        kt = _t(keep, d)
        h = _t(hid, d)
        if model.pool == "mean":
            if len(vec):
                v = vec * kt[:, None]
                cz = torch.cat([torch.zeros(1, v.shape[1], device=d), v.cumsum(0)])
                kz = torch.cat([torch.zeros(1, device=d), kt.cumsum(0)])
                s, e = _t(start, d), _t(end, d)
                total = cz[e] - cz[s]
                n = kz[e] - kz[s]
            else:
                total = torch.zeros(len(start), model.d_state, device=d)
                n = torch.zeros(len(start), device=d)
            n = torch.where(h, torch.zeros_like(n), n)
            mean = torch.where(h[:, None], torch.zeros_like(total), total / n.clamp(min=1.0)[:, None])
            return torch.cat([mean, (torch.log1p(n) / 5.0)[:, None]], dim=1), n
        lens = np.maximum(np.asarray(end) - np.asarray(start), 0)
        L = max(1, int(lens.max()) if len(lens) else 1)
        idx = np.asarray(start)[:, None] + np.arange(L)[None]
        valid = np.arange(L)[None] < lens[:, None]
        idx = np.where(valid, idx, 0)
        mask = _t(valid, d) & ~h[:, None]
        if len(vec):
            it = _t(idx, d)
            mask = mask & (kt[it] > 0)
            K, V = model.kv(vec)
            hk, hv = K[it], V[it]
        else:
            hk = hv = torch.zeros(len(start), L, model.d_state, device=d)
            mask = torch.zeros_like(mask)
        state = model.attend_kv(model.num_in(b["numeric"], b["target"]), hk, hv, mask)
        return state, mask.sum(1).float()

    def states(self, model, rec, keep, start, end, hid, b=None):
        return self.state_from_vec(model, self.encode(model, rec), keep, start, end, hid, b)

    def row_tensors(self, rows):
        """Inputs and labels: the opponent model's card slots (`cards_s`, no hole cards), our
        cards for masking (`hero_s`), the combo in that labelling (-1 when unknown), the
        recorded counterfactual replies (simulated rows) and whether the true combo may be
        used for the reply (simulated rows, and real hands with every seat's cards)."""
        r = self.G.rows
        d = self.device
        out = {"cards": _t(r["cards_s"][rows].astype(np.int64), d),
               "hero": _t(r["hero_s"][rows].astype(np.int64), d),
               "numeric": _t(r["numeric"][rows], d, torch.float32),
               "actions": _t(r["actions"][rows], d, torch.float32),
               "action_valid": _t(r["action_valid"][rows], d),
               "target_flags": _t(r["target_flags"][rows], d),
               "target": _t(r["target"][rows], d, torch.float32),
               "y": _t(r["combo_s"][rows].astype(np.int64), d),
               "buckets": _t(r["buckets"][rows].astype(np.int64), d),
               "a": _t(r["our_action"][rows].astype(np.int64), d),
               "resp": _t(r["response"][rows].astype(np.int64), d)}
        out["cf"] = _t(r["cf_reply"][rows], d, torch.float32) if "cf_reply" in r else None
        if self.real:
            out["direct"] = _t(r["direct"][rows], d)
        else:
            out["direct"] = torch.ones(len(rows), dtype=torch.bool, device=d)
        return out

    def combo_feats(self, cards, buckets):
        """`nlhe.opponent_model.combo_features` in torch: (B, 1326, F_COMBO)."""
        B = cards.shape[0]
        idx = torch.where(buckets == 255, torch.full_like(buckets, 7), buckets.clamp(max=6))
        f = Fn.one_hot(idx, 8).float()
        s = self.strength[None].expand(B, -1)
        board = cards[:, 2:7]
        valid = board < 52
        counts = (Fn.one_hot(board % 4, 4) * valid[..., None]).sum(1)
        top_n, top = counts.max(1)
        n_board = valid.sum(1)
        cc = self.combo_cards
        match = (cc[None, :, 0] % 4 == top[:, None]).long() + (cc[None, :, 1] % 4 == top[:, None]).long()
        flop_on = (n_board >= 3)[:, None]
        suit = Fn.one_hot(match, 3).float() * flop_on[..., None]
        draw = (((top_n[:, None] + match) == 4) & flop_on & (n_board < 5)[:, None]).float()
        return torch.cat([f, s[..., None], suit, draw[..., None]], dim=-1)


def group_fold_targets(G):
    """Each (session, observer, target) group's fold rate to our bet sizes (actions 2-6),
    from the counterfactual replies over all its rows, and which sizes have any; zeros for
    data without counterfactual replies. A description of the opponent for the auxiliary loss."""
    R = G.rows
    out = np.zeros((G.n, N_FOLD_SIZES), np.float32)
    mask = np.zeros((G.n, N_FOLD_SIZES), bool)
    if "cf_reply" not in R:
        return out, mask
    total = np.zeros((G.n, N_FOLD_SIZES))
    count = np.zeros((G.n, N_FOLD_SIZES))
    for k in range(0, len(R["cf_reply"]), 200000):
        cf = R["cf_reply"][k:k + 200000, 2:7].astype(np.float32)
        has = cf.sum(-1) > 0
        g = G.row_group[k:k + 200000]
        np.add.at(total, g, np.where(has, cf[..., 0], 0.0))
        np.add.at(count, g, has.astype(float))
    mask = count >= 3
    out = np.where(mask, total / np.maximum(count, 1), 0.0).astype(np.float32)
    return out, mask


def aux_loss(model, state, b, rows, batcher, hid):
    """Mean squared error of the predicted opponent description: population parameters
    (rows of population bots) and fold rate by our bet size (groups with enough counterfactual
    replies), on rows whose state is not hidden. None when there is no target."""
    G = batcher.G
    d = batcher.device
    pred = model.aux(state)
    keep = ~_t(hid, d)
    terms = []
    if "opp_params" in G.rows:
        tp = _t(G.rows["opp_params"][rows], d, torch.float32)
        mp = _t(G.rows["opp_has_params"][rows], d) & keep
        if mp.any():
            terms.append(((pred[:, :tp.shape[1]] - tp) ** 2).mean(1)[mp].mean())
    g = G.row_group[rows]
    tf = _t(batcher.fold_target[g], d)
    mf = _t(batcher.fold_mask[g], d) & keep[:, None]
    if mf.any():
        pf = pred[:, -N_FOLD_SIZES:]
        terms.append(((pf - tf) ** 2)[mf].mean())
    return sum(terms) if terms else None


def combo_losses(logits, b, cic):
    """Masked log-probabilities (board cards and our cards removed), combo and made-hand
    class cross-entropy where the combo is known, and the uniform reference."""
    blocked = cic[b["cards"]].any(dim=1) | cic[b["hero"]].any(dim=1)
    logits = logits.masked_fill(blocked, -1e9)
    logp = Fn.log_softmax(logits, dim=-1)
    y = b["y"]
    known = y >= 0
    yc = y.clamp(min=0)
    combo_ce = -logp.gather(1, yc[:, None])[:, 0]
    bk = b["buckets"]
    valid = bk != 255
    p = logp.exp() * valid
    pb = torch.zeros(len(bk), N_BUCKETS, device=bk.device).scatter_add_(1, bk.clamp(max=N_BUCKETS - 1), p)
    label = bk.gather(1, yc[:, None])[:, 0]
    has = (label != 255) & known
    lab = label.clamp(max=N_BUCKETS - 1)
    bucket_ce = -torch.log(pb.gather(1, lab[:, None])[:, 0] / pb.sum(1).clamp(min=1e-9) + 1e-9)
    uniform = torch.log((~blocked).sum(dim=1).float())
    return logp, combo_ce, bucket_ce, has, uniform, known


def _cand(numeric):
    return numeric[:, CAND_START:CAND_START + N_ACTIONS * F_CAND].reshape(-1, N_ACTIONS, F_CAND)


def response_cond(model, z, b, cf, numeric):
    """-log P(reply | true combo, our action) for rows with a reply and a known combo that
    may be used (`direct`), and that mask."""
    has = (b["resp"] >= 0) & (b["y"] >= 0) & b["direct"]
    combos = b["y"].clamp(min=0)[:, None]
    feats = torch.gather(cf, 1, combos[..., None].expand(-1, -1, cf.shape[-1]))
    logits = model.response(z, _cand(numeric), feats, combos, b["a"].clamp(min=0)[:, None])[:, 0]
    ce = Fn.cross_entropy(logits, b["resp"].clamp(min=0), reduction="none")
    return ce, has


def response_counterfactual(model, z, b, cf):
    """Cross-entropy of each candidate action's recorded reply distribution at the true
    combo, averaged over the actions that have one; and the rows that have any."""
    w = b["cf"]
    if w is None:
        return None, None
    combos = b["y"].clamp(min=0)[:, None].expand(-1, N_ACTIONS)
    feats = torch.gather(cf, 1, combos[..., None].expand(-1, -1, cf.shape[-1]))
    acts = torch.arange(N_ACTIONS, device=z.device)[None].expand(len(z), -1)
    logq = Fn.log_softmax(model.response(z, _cand(b["numeric"]), feats, combos, acts), dim=-1)
    mass = w.sum(-1)
    ce = -(w * logq).sum(-1)
    n = (mass > 0).sum(1)
    return (ce * (mass > 0)).sum(1) / n.clamp(min=1), n > 0


def response_marginal(model, z, b, cf, logp, rows_mask, chunk=128):
    """-log sum over combos of P(combo) x P(reply | combo, our action) for `rows_mask`,
    and the predicted fold probability (for all rows of the mask; others NaN)."""
    nll = torch.full((len(z),), float("nan"), device=z.device)
    pfold = nll.clone()
    idx = torch.nonzero(rows_mask)[:, 0]
    if not len(idx):
        return nll, pfold
    cand = _cand(b["numeric"])
    allc = torch.arange(C.N_COMBOS, device=z.device)
    for k in range(0, len(idx), chunk):
        sl = idx[k:k + chunk]
        acts = b["a"][sl].clamp(min=0)[:, None].expand(-1, C.N_COMBOS)
        lq = Fn.log_softmax(model.response(z[sl], cand[sl], cf[sl], allc[None].expand(len(sl), -1), acts), dim=-1)
        lr = torch.logsumexp(logp[sl][..., None] + lq, dim=1)  # (n, N_ACTIONS): log P(reply)
        lr = lr - torch.logsumexp(lr, dim=1, keepdim=True)
        nll[sl] = -lr.gather(1, b["resp"][sl].clamp(min=0)[:, None])[:, 0]
        pfold[sl] = lr[:, 0].exp()
    return nll, pfold


def step_losses(model, batcher, groups, rng, args, real=False):
    rec, keep, rows, start, end, hid = batcher.build(groups, rng, args.rows_per_group, 0.15, 0.2, args.truncate)
    b = batcher.row_tensors(rows)
    state, _ = batcher.states(model, rec, keep, start, end, hid, b)
    cf = batcher.combo_feats(b["cards"], b["buckets"])
    logits, z = model(b["cards"], b["numeric"], b["actions"], b["action_valid"], b["target_flags"],
                      b["target"], state, cf)
    logp, combo_ce, bucket_ce, has, _, known = combo_losses(logits, b, batcher.cic)
    rce, rhas = response_cond(model, z, b, cf, b["numeric"])
    direct = b["direct"]
    w_combo = torch.where(direct, torch.ones_like(combo_ce), torch.full_like(combo_ce, args.real_shown_weight))
    w_combo = w_combo * known
    l_combo = (combo_ce * w_combo).sum() / known.sum().clamp(min=1)
    l_bucket = (bucket_ce * has * w_combo).sum() / has.sum().clamp(min=1)
    l_resp = (rce * rhas).sum() / rhas.sum().clamp(min=1)
    loss = l_combo + BUCKET_WEIGHT * l_bucket + args.response_weight * l_resp
    parts = [l_combo.item(), l_bucket.item(), l_resp.item(), 0.0, 0.0, 0.0]
    if getattr(model, "has_aux", False) and getattr(args, "aux_weight", 0.0) > 0 and not real:
        la = aux_loss(model, state, b, rows, batcher, hid)
        if la is not None:
            loss = loss + args.aux_weight * la
            parts[5] = la.item()
    if not real:
        cce, chas = response_counterfactual(model, z, b, cf)
        if cce is not None and chas.any():
            l_cf = (cce * chas).sum() / chas.sum()
            loss = loss + args.cf_weight * l_cf
            parts[3] = l_cf.item()
    else:
        marg_rows = (b["resp"] >= 0) & ~direct
        nll, _ = response_marginal(model, z, b, cf, logp, marg_rows)
        if marg_rows.any():
            l_marg = nll[marg_rows].mean()
            loss = loss + args.response_weight * l_marg
            parts[4] = l_marg.item()
    return loss, parts


# ---------------------------------------------------------------- training

def group_weights(G, groups, cap_bots=False):
    """Sampling weights for `groups`: their row counts, with each real bot's total capped
    at an equal share of all real rows (`cap_bots`)."""
    w = np.array([len(G.rows_of[g]) for g in groups], dtype=float)
    if cap_bots and len(groups):
        bots = np.array([G.rows["bot"][G.rows_of[g][0]] if len(G.rows_of[g]) else -1 for g in groups])
        totals = {b_: w[bots == b_].sum() for b_ in np.unique(bots)}
        share = w.sum() / max(1, len(totals))
        for b_, t in totals.items():
            if t > share:
                w[bots == b_] *= share / t
    return w / w.sum()


def train(G, splits, device, args, preflop_strength, real=None, init=None, epochs=None):
    """Stage A (simulated rows) or, with `real` = (real Groups, real splits), stage B from
    `init`. Returns (model, batcher, history)."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + (1 if real is not None else 0))
    model = OpponentNet(pool=getattr(args, "pool", "mean"), aux=getattr(args, "aux_weight", 0.0) > 0).to(device)
    if init is not None:
        model.load_state_dict(init.state_dict())
    deadline = getattr(args, "deadline_b" if real is not None else "deadline_a", None)
    lr = args.lr if real is None else args.lr * args.stage_b_lr_scale
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    batcher = Batcher(G, device, preflop_strength)
    train_g = splits["train"]
    weights = group_weights(G, train_g)
    n_rows = int(sum(len(G.rows_of[g]) for g in train_g))
    per_step = args.groups * args.rows_per_group
    steps = max(1, int(n_rows / per_step * args.passes))
    if real is not None:
        RG, rsplits = real
        rbatcher = Batcher(RG, device, preflop_strength)
        rweights = group_weights(RG, rsplits["train"], cap_bots=True)
    best, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(epochs or args.epochs):
        model.train()
        t0 = time.time()
        tot = np.zeros(6)
        rtot = np.zeros(6)
        for _ in range(steps):
            gs = rng.choice(train_g, args.groups, replace=False, p=weights)
            loss, parts = step_losses(model, batcher, gs, rng, args)
            tot += parts
            if real is not None:
                rgs = rng.choice(rsplits["train"], args.real_groups, replace=False, p=rweights)
                rloss, rparts = step_losses(model, rbatcher, rgs, rng, args, real=True)
                loss = loss + args.real_weight * rloss
                rtot += rparts
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ev = evaluate(model, G, splits["val"], batcher, empty_state=False, response_marginal=False)
        has = ev["resp_has"]
        score = np.nanmean(ev["combo"]) + args.response_weight * np.nanmean(np.where(has, ev["resp_cond"], np.nan))
        entry = {"epoch": epoch, "train": (tot / steps).tolist(), "val_combo": float(np.nanmean(ev["combo"])),
                 "val_uniform": float(ev["uniform"].mean()), "val_resp": float(np.nanmean(ev["resp_cond"][has])),
                 "seconds": time.time() - t0}
        msg = (f"  epoch {epoch}: train combo {tot[0] / steps:.4f} class {tot[1] / steps:.4f} reply "
               f"{tot[2] / steps:.4f} cf {tot[3] / steps:.4f} aux {tot[5] / steps:.4f} | val combo {entry['val_combo']:.4f} "
               f"(uniform {entry['val_uniform']:.4f}) reply {entry['val_resp']:.4f}")
        if real is not None:
            rev = evaluate(model, RG, rsplits["val"], rbatcher, empty_state=False, response_marginal=True)
            rh = rev["resp_has"]
            rscore = float(np.nanmean(rev["resp_marg"][rh]))
            entry["real_train"] = (rtot / steps).tolist()
            entry["real_val_reply_marginal"] = rscore
            entry["real_val_combo_known"] = float(np.nanmean(rev["combo"]))
            score = score + args.real_weight * rscore
            msg += (f" | real train shown {rtot[0] / steps:.4f} marg {rtot[4] / steps:.4f} val marg {rscore:.4f}"
                    f" combo(known) {entry['real_val_combo_known']:.4f}")
        history.append(entry)
        print(msg + f" ({time.time() - t0:.0f} s)", flush=True)
        if score < best - 1e-4:
            best, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if getattr(args, "checkpoint", None):  # the best weights so far survive a killed job
                torch.save(best_state, args.checkpoint)
        else:
            patience += 1
            if patience >= args.patience:
                break
        if deadline and time.time() + (time.time() - t0) > deadline:
            print(f"  stopping: another epoch would pass the deadline", flush=True)
            break
    model.load_state_dict(best_state)
    return model, batcher, history


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, G, groups, batcher, empty_state=True, response_marginal=True, chunk_groups=48):
    """Per-row results for every row of `groups`, in the order of `rows`. Combo results
    are NaN where the combo is unknown; replies are scored given the true combo where it
    may be used (`resp_cond`) and summed over the combos (`resp_marg`)."""
    model.eval()
    out = {k: [] for k in ("rows", "combo", "combo_empty", "kl", "uniform", "resp_has", "resp_cond",
                           "resp_cond_empty", "resp_marg", "resp_marg_empty", "pfold", "pfold_empty", "seen")}
    for i in range(0, len(groups), chunk_groups):
        gs = groups[i:i + chunk_groups]
        rec, keep, rows, start, end, hid = batcher.build(gs)
        if not len(rows):
            continue
        vec = batcher.encode(model, rec)
        for j in range(0, len(rows), 1024):
            sl = slice(j, j + 1024)
            b = batcher.row_tensors(rows[sl])
            st, n_sl = batcher.state_from_vec(model, vec, keep, start[sl], end[sl], hid[sl], b)
            res = _eval_rows(model, b, st, batcher, response_marginal)
            if empty_state:
                empty = torch.zeros_like(st)
                res_e = _eval_rows(model, b, empty, batcher, response_marginal)
                kl = (res["p"] * (res["logp"] - res_e["logp"])).sum(1)
            else:
                nan = torch.full_like(res["combo"], float("nan"))
                res_e = {k: nan for k in ("combo", "resp_cond", "resp_marg", "pfold")}
                kl = nan
            out["rows"].append(rows[sl])
            out["combo"].append(res["combo"].cpu().numpy())
            out["combo_empty"].append(res_e["combo"].cpu().numpy())
            out["kl"].append(kl.cpu().numpy())
            out["uniform"].append(res["uniform"].cpu().numpy())
            out["resp_has"].append(res["resp_has"].cpu().numpy())
            out["resp_cond"].append(res["resp_cond"].cpu().numpy())
            out["resp_cond_empty"].append(res_e["resp_cond"].cpu().numpy())
            out["resp_marg"].append(res["resp_marg"].cpu().numpy())
            out["resp_marg_empty"].append(res_e["resp_marg"].cpu().numpy())
            out["pfold"].append(res["pfold"].cpu().numpy())
            out["pfold_empty"].append(res_e["pfold"].cpu().numpy())
            out["seen"].append(n_sl.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def _eval_rows(model, b, state, batcher, response_marginal):
    cf = batcher.combo_feats(b["cards"], b["buckets"])
    logits, z = model(b["cards"], b["numeric"], b["actions"], b["action_valid"], b["target_flags"],
                      b["target"], state, cf)
    logp, combo_ce, _, _, uniform, known = combo_losses(logits, b, batcher.cic)
    rce, rhas = response_cond(model, z, b, cf, b["numeric"])
    nan = torch.full_like(combo_ce, float("nan"))
    resp_rows = b["resp"] >= 0
    if response_marginal:
        marg, pfold = response_marginal_fn(model, z, b, cf, logp, resp_rows)
    else:
        marg, pfold = nan.clone(), nan.clone()
    return {"combo": torch.where(known, combo_ce, nan), "uniform": uniform, "resp_has": resp_rows,
            "resp_cond": torch.where(rhas, rce, nan), "resp_marg": marg, "pfold": pfold, "logp": logp,
            "p": logp.exp()}


response_marginal_fn = response_marginal


def old_model_eval(G, groups, path):
    """The shipped range model on the same rows: raw read (as `reads.predicted_ranges`
    builds it) and the read after replaying `calibration.ReadCalibrator` in order.
    Both scored on the actual combo; returns (rows, raw nll, calibrated nll)."""
    model = RangeModel(path)
    R = G.rows
    rows_all, raw_all, cal_all = [], [], []
    temps = np.array(TEMPERATURES)
    for g in groups:
        rows = G.rows_of[g]
        if not len(rows):
            continue
        logits = np.concatenate([model.forward(
            R["cards"][rows[k:k + 512]].astype(np.int64), R["numeric"][rows[k:k + 512]].astype(np.float32),
            R["actions"][rows[k:k + 512]].astype(np.float32), R["action_valid"][rows[k:k + 512]],
            R["target_flags"][rows[k:k + 512]], R["target"][rows[k:k + 512]].astype(np.float32),
            R["memory"][rows[k:k + 512]].astype(np.float32), R["memory_valid"][rows[k:k + 512]])
            for k in range(0, len(rows), 512)])
        cards = R["cards"][rows].astype(np.int64)
        blocked = np.zeros((len(rows), C.N_COMBOS), bool)
        for s in range(7):
            c = cards[:, s]
            ok = c < 52
            blocked[ok] |= C.CARD_IN_COMBO[c[ok]]
        live = ~blocked
        lg = np.where(live, logits, -np.inf)
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p = (1 - UNIFORM_SHARE) * p + UNIFORM_SHARE * live / live.sum(1, keepdims=True)
        y = R["opp_combo"][rows].astype(np.int64)
        yk = y >= 0  # real rows: the shipped model is scored only where both players' cards are known
        y = np.where(yk, y, 0)
        raw = -np.log(np.maximum(p[np.arange(len(rows)), y], 1e-12))
        raw[~yk] = np.nan
        # tempered versions of every read, at the actual combo
        logp = np.log(np.where(live, p, 1.0))
        tempered_y = np.zeros((len(rows), len(temps)))
        for k, t in enumerate(temps):
            if t == 0.0:
                q_y = 1.0 / live.sum(1)
            else:
                e = np.where(live, np.exp(t * logp), 0.0)
                q_y = e[np.arange(len(rows)), y] / e.sum(1)
            tempered_y[:, k] = q_y
        hn = R["hand_number"][rows]
        rec = G.hand_order[G.g_start[g]:G.g_end[g]]
        shown = dict(zip(G.hands["hand_number"][rec].tolist(), G.hands["shown"][rec].tolist()))
        loglik = np.zeros(len(temps))
        cal = np.zeros(len(rows))
        k = 0
        while k < len(rows):
            j = k
            while j < len(rows) and hn[j] == hn[k]:
                j += 1
            logw = np.log(PRIOR) + loglik
            w = np.exp(logw - logw.max())
            w /= w.sum()
            for r in range(k, j):
                cal[r] = -np.log(max(tempered_y[r, 0] if w[0] > 0.999 else float(w @ tempered_y[r]), 1e-12))
            if shown.get(int(hn[k]), False) and yk[k:j].any():
                loglik += np.log(np.maximum(tempered_y[k:j][yk[k:j]], 1e-12)).mean(0)
            k = j
        cal[~yk] = np.nan
        rows_all.append(rows)
        raw_all.append(raw)
        cal_all.append(cal)
    return np.concatenate(rows_all), np.concatenate(raw_all), np.concatenate(cal_all)


def response_baseline(G, train_groups, eval_groups, prior_n=4.0):
    """-log P(reply) under (a) the training rows' reply frequencies for the same kind of
    action of ours, and (b) the same prior updated by this opponent's earlier replies to
    that kind of action in the session. Returns {row: (global nll, running nll, global
    P(fold), running P(fold))} as arrays over rows with a reply."""
    R = G.rows

    def key(rows):
        facing = R["facing"][rows] if "facing" in R else R["numeric"][rows, 14] > 0
        return R["our_action"][rows].astype(np.int64) * 4 + facing * 2 + (R["street"][rows] == 0)

    tr = np.concatenate([G.rows_of[g] for g in train_groups])
    tr = tr[R["response"][tr] >= 0]
    counts = np.ones((N_ACTIONS * 4, N_ACTIONS)) * 0.5
    np.add.at(counts, (key(tr), R["response"][tr].astype(np.int64)), 1.0)
    glob = counts / counts.sum(1, keepdims=True)
    out_rows, g_nll, r_nll, g_fold, r_fold = [], [], [], [], []
    for g in eval_groups:
        rows = G.rows_of[g]
        rows = rows[R["response"][rows] >= 0]
        if not len(rows):
            continue
        ks = key(rows)
        run = {}
        for r, k in zip(rows, ks):
            y = int(R["response"][r])
            c = run.get(k, np.zeros(N_ACTIONS))
            p = (glob[k] * prior_n + c) / (prior_n + c.sum())
            out_rows.append(r)
            g_nll.append(-np.log(glob[k, y]))
            r_nll.append(-np.log(p[y]))
            g_fold.append(glob[k, 0])
            r_fold.append(p[0])
            c = c.copy()
            c[y] += 1
            run[k] = c
    return (np.array(out_rows, dtype=np.int64), np.array(g_nll), np.array(r_nll), np.array(g_fold),
            np.array(r_fold))


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return total / max(1, len(p))


def facing_big_bet(R, rows):
    """The target's last action this street was a bet or raise adding at least 1x the pot."""
    acts = R["actions"][rows].astype(np.float32)
    valid = R["action_valid"][rows]
    flags = R["target_flags"][rows]
    street = R["street"][rows]
    out = np.zeros(len(rows), bool)
    for i in range(len(rows)):
        n = int(valid[i].sum())
        for k in range(n - 1, -1, -1):
            if not flags[i, k]:
                continue
            if acts[i, k, 6 + street[i]] < 0.5:
                break
            out[i] = acts[i, k, 15] > 0.5 and acts[i, k, 16] >= 0.5
            break
    return out


def family(name):
    if name == "L":
        return "policy copy"
    if name == "pool":
        return "past policy"
    if name.startswith("pop_"):
        return name
    return name


def seen_bin(n):
    edges = np.array(SEEN_BINS)
    return np.searchsorted(edges, n, "right") - 1


def bin_label(i):
    lo = SEEN_BINS[i]
    hi = SEEN_BINS[i + 1] if i + 1 < len(SEEN_BINS) else None
    if hi is None:
        return f"{lo}+"
    return str(lo) if hi == lo + 1 else f"{lo}-{hi - 1}"


def summarize(G, ev, old=None, base=None):
    """Tables over the evaluated rows."""
    R = G.rows
    rows = ev["rows"]
    names = np.array([family(n) for n in R["opp_name"][rows]])
    pos = {int(r): i for i, r in enumerate(rows)}
    old_raw = old_cal = None
    if old is not None:
        old_raw = np.full(len(rows), np.nan)
        old_cal = np.full(len(rows), np.nan)
        for r, a, c in zip(*old):
            old_raw[pos[int(r)]] = a
            old_cal[pos[int(r)]] = c
    base_g = base_r = base_fg = base_fr = None
    if base is not None:
        base_g, base_r, base_fg, base_fr = (np.full(len(rows), np.nan) for _ in range(4))
        for r, a, b, c, d in zip(*base):
            i = pos.get(int(r))
            if i is not None:
                base_g[i], base_r[i], base_fg[i], base_fr[i] = a, b, c, d
    seen = ev["seen"].astype(int)
    river = R["street"][rows] == 3
    big = facing_big_bet(R, rows)

    def combo_row(mask):
        m = mask & ~np.isnan(ev["combo"])
        d = {"rows": int(m.sum()), "uniform": float(ev["uniform"][m].mean()), "new": float(ev["combo"][m].mean()),
             "new_empty_state": float(np.nanmean(ev["combo_empty"][m]))}
        if old_raw is not None:
            d["shipped_raw"] = float(np.nanmean(old_raw[m]))
            d["shipped_calibrated"] = float(np.nanmean(old_cal[m]))
        return d

    out = {"combo": {"all": combo_row(np.ones(len(rows), bool)), "river": combo_row(river),
                     "facing big bet": combo_row(big)}}
    out["combo_by_opponent"] = {n: combo_row(names == n) for n in sorted(set(names)) if (names == n).sum() >= 50}
    b = np.array([seen_bin(s) for s in seen])
    out["combo_by_seen"] = {bin_label(i): combo_row(b == i) for i in range(len(SEEN_BINS)) if (b == i).sum() >= 50}
    has = ev["resp_has"].astype(bool)
    resp = {"rows": int(has.sum()), "cond": float(ev["resp_cond"][has].mean()),
            "cond_empty_state": float(np.nanmean(ev["resp_cond_empty"][has])),
            "marginal": float(np.nanmean(ev["resp_marg"][has])),
            "marginal_empty_state": float(np.nanmean(ev["resp_marg_empty"][has]))}
    if base_g is not None:
        m = has & ~np.isnan(base_g)
        resp.update(baseline_global=float(base_g[m].mean()), baseline_running=float(base_r[m].mean()),
                    marginal_same_rows=float(np.nanmean(ev["resp_marg"][m])))
        bet = m & np.isin(R["our_action"][rows], [2, 3, 4, 5, 6])
        yfold = (R["response"][rows] == 0).astype(float)
        resp["fold_ece_on_our_bets"] = {
            "rows": int(bet.sum()), "model": float(ece(ev["pfold"][bet], yfold[bet])),
            "baseline_global": float(ece(base_fg[bet], yfold[bet])),
            "baseline_running": float(ece(base_fr[bet], yfold[bet])),
            "observed_fold_rate": float(yfold[bet].mean()), "model_mean_pfold": float(ev["pfold"][bet].mean())}
    out["response"] = resp
    out["response_by_opponent"] = {}
    for n in sorted(set(names)):
        m = has & (names == n)
        if m.sum() < 50:
            continue
        d = {"rows": int(m.sum()), "marginal": float(np.nanmean(ev["resp_marg"][m])),
             "marginal_empty_state": float(np.nanmean(ev["resp_marg_empty"][m])),
             "cond": float(ev["resp_cond"][m].mean())}
        if base_g is not None:
            mm = m & ~np.isnan(base_g)
            d.update(baseline_global=float(base_g[mm].mean()), baseline_running=float(base_r[mm].mean()))
        out["response_by_opponent"][n] = d
    # how many hands it takes for the opponent state to matter
    matter = {}
    for n in ["all"] + sorted(set(names)):
        sel = np.ones(len(rows), bool) if n == "all" else names == n
        if sel.sum() < 50:
            continue
        row = {}
        for i in range(len(SEEN_BINS)):
            m = sel & (b == i)
            if m.sum() < 30:
                continue
            mr = m & has
            row[bin_label(i)] = {
                "rows": int(m.sum()),
                "combo_gain": float(np.nanmean(ev["combo_empty"][m] - ev["combo"][m])) if (
                    m & ~np.isnan(ev["combo"])).any() else float("nan"),
                "kl": float(np.nanmean(ev["kl"][m])),
                "reply_rows": int(mr.sum()),
                "reply_gain": float(np.nanmean(ev["resp_marg_empty"][mr] - ev["resp_marg"][mr])) if mr.sum() >= 10 else None}
        matter[n] = row
    out["state_by_seen"] = matter
    return out


def showdown_rates(G, groups):
    H = G.hands
    out = {}
    for g in groups:
        rec = G.hand_order[G.g_start[g]:G.g_end[g]]
        if not len(rec):
            continue
        n = family(G.name_of[g]) if G.name_of[g] else "?"
        a = out.setdefault(n, [0, 0])
        a[0] += int(H["shown"][rec].sum())
        a[1] += len(rec)
    return {k: {"hands": v[1], "shown_per_hand": v[0] / max(1, v[1])} for k, v in sorted(out.items())}


def format_report(name, s, sd):
    lines = [f"== {name}"]
    cols = ["rows", "uniform", "new", "new_empty_state", "shipped_raw", "shipped_calibrated"]

    def table(title, d):
        lines.append(f"-- {title} (combo cross-entropy, nats; lower is better)")
        lines.append(f"{'':24s}" + "".join(f"{c:>19s}" for c in cols))
        for k, v in d.items():
            lines.append(f"{k:24s}" + "".join(f"{v.get(c, float('nan')):19.4f}" if c != "rows" else f"{v[c]:19d}"
                                              for c in cols))

    table("overall", s["combo"])
    table("by opponent", s["combo_by_opponent"])
    table("by hands already seen against this opponent", s["combo_by_seen"])
    r = s["response"]
    lines.append("-- replies (log loss of the opponent's reply to our action, nats)")
    lines.append("   " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()
                                    if not isinstance(v, dict)))
    if "fold_ece_on_our_bets" in r:
        lines.append("   fold calibration on our bets: " + ", ".join(
            f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r["fold_ece_on_our_bets"].items()))
    lines.append("-- replies by opponent")
    for k, v in s["response_by_opponent"].items():
        lines.append(f"   {k:22s} " + ", ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}"
                                                for a, b in v.items()))
    lines.append("-- opponent state by hands already seen: combo gain over an empty state (nats), mean KL "
                 "from the empty-state read, reply log-loss gain over the empty state")
    for n, row in s["state_by_seen"].items():
        cells = []
        for k, v in row.items():
            rg = f"{v['reply_gain']:+.3f}" if v["reply_gain"] is not None else "  -  "
            cells.append(f"{k}: {v['combo_gain']:+.3f}/{v['kl']:.3f}/{rg} (n={v['rows']})")
        lines.append(f"   {n:22s} " + "  ".join(cells))
    lines.append("-- cards shown at showdown per hand, by opponent")
    for k, v in sd.items():
        lines.append(f"   {k:22s} {v['shown_per_hand']:.3f} over {v['hands']} hands")
    return "\n".join(lines)


# ---------------------------------------------------------------- real data

def real_splits(RG, info, seed, n_hold=8, later=0.2, val=0.1, min_rows=300):
    """Held-out whole bots (half from the leaderboard, half from season placings), and for
    every other bot its latest `later` share of matches (evaluation) and a random `val`
    share of the rest (validation). Returns ({train, val, later, heldout}, held-out bot indices)."""
    R = RG.rows
    rng = np.random.default_rng(seed)
    gbot = np.array([R["bot"][RG.rows_of[g][0]] if len(RG.rows_of[g]) else -1 for g in range(RG.n)])
    gtime = np.array([R["time"][RG.rows_of[g][0]] if len(RG.rows_of[g]) else "" for g in range(RG.n)])
    counts = {int(b_): int(sum(len(RG.rows_of[g]) for g in np.nonzero(gbot == b_)[0])) for b_ in np.unique(gbot)
              if b_ >= 0}
    tags = info.get("bot_tags") or [[] for _ in info["bots"]]
    big = [b_ for b_, c in counts.items() if c >= min_rows]
    lb = [b_ for b_ in big if any(t.startswith("lb#") for t in tags[b_])]
    season = [b_ for b_ in big if any(t.startswith("s") and ("#" in t or "champion" in t or "runner" in t)
                                       for t in tags[b_]) and b_ not in lb]
    hold = list(rng.permutation(lb)[:n_hold // 2]) + list(rng.permutation(season)[:n_hold - n_hold // 2])
    rest = [b_ for b_ in big if b_ not in hold]
    hold += list(rng.permutation(rest)[:max(0, n_hold - len(hold))])
    hold = sorted(int(h) for h in hold)
    out = {"train": [], "val": [], "later": [], "heldout": []}
    for b_ in np.unique(gbot):
        gs = np.nonzero(gbot == b_)[0]
        if b_ in hold:
            out["heldout"] += gs.tolist()
            continue
        sessions = sorted(set(RG.session_of[gs].tolist()), key=lambda m: gtime[gs][RG.session_of[gs] == m][0])
        n_later = int(round(len(sessions) * later)) if len(sessions) >= 5 else 0
        late = set(sessions[len(sessions) - n_later:]) if n_later else set()
        early = [m for m in sessions if m not in late]
        vset = set(rng.permutation(early)[:int(round(len(early) * val))].tolist()) if len(early) >= 5 else set()
        for g in gs:
            m = RG.session_of[g]
            out["later" if m in late else "val" if m in vset else "train"].append(int(g))
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}, hold


def response_baseline_bot(G, train_groups, eval_groups, prior_n=4.0):
    """Running reply frequencies within each match, starting from that bot's frequencies in
    the training matches (blended with the global ones): what a lookup of a known bot gives."""
    R = G.rows

    def key(rows):
        return R["our_action"][rows].astype(np.int64) * 4 + (R["numeric"][rows, 14] > 0) * 2 + (R["street"][rows] == 0)

    tr = np.concatenate([G.rows_of[g] for g in train_groups])
    tr = tr[R["response"][tr] >= 0]
    glob = np.ones((N_ACTIONS * 4, N_ACTIONS)) * 0.5
    np.add.at(glob, (key(tr), R["response"][tr].astype(np.int64)), 1.0)
    glob /= glob.sum(1, keepdims=True)
    per_bot = {}
    for b_ in np.unique(R["bot"][tr]):
        m = tr[R["bot"][tr] == b_]
        c = np.zeros((N_ACTIONS * 4, N_ACTIONS))
        np.add.at(c, (key(m), R["response"][m].astype(np.int64)), 1.0)
        per_bot[int(b_)] = (glob * prior_n + c) / (prior_n + c.sum(1, keepdims=True))
    out_rows, nll = [], []
    for g in eval_groups:
        rows = G.rows_of[g]
        rows = rows[R["response"][rows] >= 0]
        if not len(rows):
            continue
        prior = per_bot.get(int(R["bot"][rows[0]]), glob)
        run = {}
        for r, k in zip(rows, key(rows)):
            y = int(R["response"][r])
            c = run.get(k, np.zeros(N_ACTIONS))
            p = (prior[k] * prior_n + c) / (prior_n + c.sum())
            out_rows.append(r)
            nll.append(-np.log(p[y]))
            c = c.copy()
            c[y] += 1
            run[k] = c
    return np.array(out_rows, dtype=np.int64), np.array(nll)


def real_summary(RG, info, evs, old, base, base_bot):
    """Tables for real rows. `evs`: {label: evaluate() output} on the same groups."""
    R = RG.rows
    ev0 = next(iter(evs.values()))
    rows = ev0["rows"]
    pos = {int(r): i for i, r in enumerate(rows)}

    def align(pairs):
        a = np.full(len(rows), np.nan)
        for r, v in pairs:
            i = pos.get(int(r))
            if i is not None:
                a[i] = v
        return a

    b_run = align(zip(base[0], base[2])) if base is not None else None
    b_bot = align(zip(*base_bot)) if base_bot is not None else None
    old_raw = align(zip(old[0], old[1])) if old is not None else None
    old_cal = align(zip(old[0], old[2])) if old is not None else None
    resp = ev0["resp_has"].astype(bool)
    out = {"rows": int(len(rows)), "reply_rows": int(resp.sum())}
    rep_ = {k: float(np.nanmean(ev["resp_marg"][resp])) for k, ev in evs.items()}
    if b_run is not None:
        m = resp & ~np.isnan(b_run)
        rep_["baseline_running"] = float(b_run[m].mean())
        for k, ev in evs.items():
            rep_[f"{k}_same_rows"] = float(np.nanmean(ev["resp_marg"][m]))
    if b_bot is not None:
        m = resp & ~np.isnan(b_bot)
        rep_["baseline_bot_history"] = float(b_bot[m].mean())
    out["reply_log_loss"] = rep_
    if b_run is not None:  # the reply gate: model against the running count, by hands seen
        m = resp & ~np.isnan(b_run)
        seen_n = ev0["seen"].astype(int)
        by = {}
        for lo, hi in REPLY_GATE_BINS:
            mm = m & (seen_n >= lo) & (seen_n < hi)
            if mm.sum() < 30:
                continue
            by[f"{lo}-{hi - 1}" if hi < 10**6 else f"{lo}+"] = {
                "rows": int(mm.sum()), "baseline_running": float(b_run[mm].mean()),
                **{k: float(np.nanmean(ev["resp_marg"][mm])) for k, ev in evs.items()}}
        out["reply_vs_running_by_seen"] = by
    bet = resp & np.isin(R["our_action"][rows], [2, 3, 4, 5, 6])
    yfold = (R["response"][rows] == 0).astype(float)
    out["fold_on_our_bets"] = {"rows": int(bet.sum()), "observed": float(yfold[bet].mean()) if bet.any() else None}
    for k, ev in evs.items():
        if bet.any():
            out["fold_on_our_bets"][k] = {"mean_pfold": float(np.nanmean(ev["pfold"][bet])),
                                          "ece": float(ece(np.nan_to_num(ev["pfold"][bet]), yfold[bet]))}
    known = ~np.isnan(ev0["combo"])
    direct = R["direct"][rows].astype(bool)
    combo = {"known_rows": int(known.sum()), "direct_rows": int((known & direct).sum()),
             "uniform": float(ev0["uniform"][known].mean()) if known.any() else None}
    for k, ev in evs.items():
        combo[k] = float(np.nanmean(ev["combo"][known])) if known.any() else None
    if old_raw is not None:
        m = known & ~np.isnan(old_raw)
        combo["both_cards_known_rows"] = int(m.sum())
        if m.any():
            combo["on_those_rows"] = {"uniform": float(ev0["uniform"][m].mean()),
                                      "shipped_raw": float(old_raw[m].mean()),
                                      "shipped_calibrated": float(old_cal[m].mean()),
                                      **{k: float(np.nanmean(ev["combo"][m])) for k, ev in evs.items()}}
    out["combo_log_loss_known"] = combo
    # opponent state by hands seen (last model in evs)
    evb = list(evs.values())[-1]
    b = np.array([seen_bin(x) for x in evb["seen"].astype(int)])
    seen = {}
    for i in range(len(SEEN_BINS)):
        m = b == i
        if m.sum() < 30:
            continue
        mr = m & resp
        mk = m & known
        seen[bin_label(i)] = {"rows": int(m.sum()),
                              "reply_gain": float(np.nanmean(evb["resp_marg_empty"][mr] - evb["resp_marg"][mr]))
                              if mr.sum() >= 10 else None,
                              "combo_gain": float(np.nanmean(evb["combo_empty"][mk] - evb["combo"][mk]))
                              if mk.sum() >= 10 else None,
                              "kl": float(np.nanmean(evb["kl"][m]))}
    out["state_by_seen"] = seen
    names = info["bots"]
    by_bot = {}
    bots = R["bot"][rows]
    for b_ in np.unique(bots):
        m = (bots == b_) & resp
        if m.sum() < 100:
            continue
        d = {"reply_rows": int(m.sum())}
        for k, ev in evs.items():
            d[k] = float(np.nanmean(ev["resp_marg"][m]))
            d[f"{k}_empty_state"] = float(np.nanmean(ev["resp_marg_empty"][m]))
        if b_run is not None:
            d["baseline_running"] = float(np.nanmean(b_run[m]))
        if b_bot is not None:
            d["baseline_bot_history"] = float(np.nanmean(b_bot[m]))
        by_bot[names[int(b_)]] = d
    out["by_bot"] = by_bot
    # the same by hands seen for the bots with the most replies, in coarse bins
    coarse = ((0, 5), (5, 20), (20, 50), (50, 10**6))
    seen_n = evb["seen"].astype(int)
    top = sorted(by_bot, key=lambda k: -by_bot[k]["reply_rows"])[:4]
    out["by_bot_seen"] = {}
    for name in top:
        b_ = names.index(name)
        row = {}
        for lo, hi in coarse:
            m = (bots == b_) & resp & (seen_n >= lo) & (seen_n < hi)
            if m.sum() >= 20:
                row[f"{lo}-{hi - 1}" if hi < 10**6 else f"{lo}+"] = {
                    "rows": int(m.sum()), "reply_gain": float(np.nanmean(evb["resp_marg_empty"][m] - evb["resp_marg"][m]))}
        out["by_bot_seen"][name] = row
    return out


def format_real(name, s):
    lines = [f"== {name}: {s['rows']} rows, {s['reply_rows']} with a reply"]
    lines.append("-- reply log loss, summed over the target's hidden cards (nats; lower is better)")
    lines.append("   " + ", ".join(f"{k} {v:.4f}" for k, v in s["reply_log_loss"].items()))
    f = s["fold_on_our_bets"]
    lines.append(f"-- fold to our bets: rows {f['rows']}, observed {f['observed']}"
                 + "".join(f"; {k} predicted {v['mean_pfold']:.3f} (calibration error {v['ece']:.3f})"
                           for k, v in f.items() if isinstance(v, dict)))
    c = s["combo_log_loss_known"]
    lines.append("-- combo log loss where the target's combo is known (showdown hands are a selected subset "
                 "unless direct)")
    lines.append("   " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in c.items()
                                    if not isinstance(v, dict)))
    if "on_those_rows" in c:
        lines.append("   rows with both players' cards known: " + ", ".join(
            f"{k} {v:.4f}" for k, v in c["on_those_rows"].items()))
    lines.append("-- opponent state by hands seen (last model): reply gain / combo gain over an empty state, mean KL")
    for k, v in s["state_by_seen"].items():
        rg = f"{v['reply_gain']:+.3f}" if v["reply_gain"] is not None else "  -  "
        cg = f"{v['combo_gain']:+.3f}" if v["combo_gain"] is not None else "  -  "
        lines.append(f"   {k:>8s}: {rg} / {cg} / {v['kl']:.3f} (n={v['rows']})")
    lines.append("-- reply gain from the opponent state by hands seen, bots with the most replies")
    for k, row in s.get("by_bot_seen", {}).items():
        lines.append(f"   {k:24s} " + "  ".join(f"{b}: {v['reply_gain']:+.3f} (n={v['rows']})" for b, v in row.items()))
    lines.append("-- by bot (reply log loss)")
    for k, v in sorted(s["by_bot"].items(), key=lambda kv: -kv[1]["reply_rows"]):
        lines.append(f"   {k:24s} " + ", ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}"
                                                for a, b in v.items()))
    return "\n".join(lines)


# ---------------------------------------------------------------- known-bot prefill

def name_family(name):
    """A bot name without version marks (case, separators, leading or trailing version
    numbers), so a renamed or newer version of the same bot shares the key."""
    import re
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    for _ in range(3):
        key = re.sub(r"(v?\d+[a-z]?)$", "", key)
        key = re.sub(r"^(v\d+)", "", key)
    return key or name.lower()


@torch.no_grad()
def prefill_eval(model, RG, rsplits, info, batcher, caps=(50, 200, None), stale_cap=200):
    """The live bot learns each opponent's display name at match start, so it could open a
    match with that bot's earlier hands already in the opponent state. On known bots'
    later matches, compare the empty start with a state prefilled from the bot's most
    recent `cap` hands in earlier (training and validation) matches, encoded as live play
    sees them (cards only when shown at showdown), and, for bots with another version in
    the data (same `name_family`, different bot id), a prefill from that other version.
    Equal weight per hand throughout. Returns per-row results by setting."""
    model.eval()
    R, H = RG.rows, RG.hands
    d = batcher.device
    gbot = np.array([R["bot"][RG.rows_of[g][0]] if len(RG.rows_of[g]) else -1 for g in range(RG.n)])
    gtime = np.array([R["time"][RG.rows_of[g][0]] if len(RG.rows_of[g]) else "" for g in range(RG.n)])
    vec = np.concatenate([model.encode_hands(*batcher.hand_tensors(np.arange(k, min(k + 4096, len(H["session"])))))
                          .cpu().numpy() for k in range(0, len(H["session"]), 4096)]) if len(H["session"]) else None
    vec_t = _t(vec.astype(np.float32), d)
    if model.pool == "attn":
        K_all, V_all = model.kv(vec_t)
    # each bot's hand records in earlier matches, oldest first
    earlier = {}
    for g in np.concatenate([rsplits["train"], rsplits["val"]]):
        rec = RG.hand_order[RG.g_start[g]:RG.g_end[g]]
        earlier.setdefault(int(gbot[g]), []).append((gtime[g], rec))
    every = {}
    for g in range(RG.n):
        rec = RG.hand_order[RG.g_start[g]:RG.g_end[g]]
        every.setdefault(int(gbot[g]), []).append((gtime[g], rec))

    def history(table, b_):
        parts = sorted(table.get(b_, []), key=lambda x: x[0])
        return np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int64)

    names = info["bots"]
    family = {}
    for b_, nm in enumerate(names):
        family.setdefault(name_family(nm), []).append(b_)
    siblings = {b_: [o for o in family[name_family(nm)] if o != b_] for b_, nm in enumerate(names)}
    settings = ["empty"] + [f"prefill_{c if c else 'all'}" for c in caps] + ["own_200_where_sibling", "sibling_200"]
    out = {k: {"combo": [], "reply": [], "rows": [], "seen": [], "prefill_n": []} for k in settings}
    for g in rsplits["later"]:
        rows = RG.rows_of[g]
        if not len(rows):
            continue
        b_ = int(gbot[g])
        rec = RG.hand_order[RG.g_start[g]:RG.g_end[g]]
        cur = np.concatenate([np.zeros((1, vec.shape[1])), np.cumsum(vec[rec], 0)]) if len(rec) else np.zeros((1, vec.shape[1]))
        prior = RG.prior[rows]
        own = history(earlier, b_)
        sib = np.concatenate([history(every, o) for o in siblings[b_]]) if siblings[b_] else np.zeros(0, np.int64)
        prefills = {"empty": np.zeros(0, np.int64)}
        for c in caps:
            prefills[f"prefill_{c if c else 'all'}"] = own[-c:] if c else own
        if len(sib):
            prefills["own_200_where_sibling"] = own[-stale_cap:]
            prefills["sibling_200"] = sib[-stale_cap:]
        for name, pre in prefills.items():
            if model.pool == "mean":
                pre_sum = vec[pre].sum(0) if len(pre) else np.zeros(vec.shape[1])
                n_tot = prior + len(pre)
                total = cur[prior] + pre_sum[None]
                mean = np.where(n_tot[:, None] > 0, total / np.maximum(n_tot, 1)[:, None], 0.0)
                state = np.concatenate([mean, (np.log1p(n_tot) / 5.0)[:, None]], axis=1).astype(np.float32)
                chunks = [(np.arange(len(rows)), _t(state, d))]
            else:
                chunks = []
                L = len(pre) + int(prior.max()) if len(prior) else max(1, len(pre))
                step = max(1, int(2e7 // (max(1, L) * vec.shape[1])))
                for k in range(0, len(rows), step):
                    sel = np.arange(k, min(k + step, len(rows)))
                    idx = np.zeros((len(sel), max(1, L)), np.int64)
                    mask = np.zeros((len(sel), max(1, L)), bool)
                    for i, r_i in enumerate(sel):
                        ids = np.concatenate([pre, rec[:prior[r_i]]]).astype(np.int64)
                        idx[i, :len(ids)] = ids
                        mask[i, :len(ids)] = True
                    bs = batcher.row_tensors(rows[sel])
                    it = _t(idx, d)
                    st = model.attend_kv(model.num_in(bs["numeric"], bs["target"]), K_all[it], V_all[it], _t(mask, d))
                    chunks.append((sel, st))
            combo = np.full(len(rows), np.nan)
            reply = np.full(len(rows), np.nan)
            for sel, st in chunks:
                for k in range(0, len(sel), 1024):
                    ss = sel[k:k + 1024]
                    res = _eval_rows(model, batcher.row_tensors(rows[ss]), st[k:k + 1024], batcher, True)
                    combo[ss] = res["combo"].cpu().numpy()
                    reply[ss] = res["resp_marg"].cpu().numpy()
            out[name]["combo"].append(combo)
            out[name]["reply"].append(reply)
            out[name]["rows"].append(rows)
            out[name]["seen"].append(prior)
            out[name]["prefill_n"].append(np.full(len(rows), len(pre)))
    return {k: {kk: np.concatenate(vv) if vv else np.zeros(0) for kk, vv in v.items()} for k, v in out.items()}


def prefill_summary(RG, info, res):
    R = RG.rows
    names = info["bots"]
    coarse = ((0, 1), (1, 5), (5, 20), (20, 50), (50, 10**6))

    def cell(r, m):
        c, y = r["combo"][m], r["reply"][m]
        return {"rows": int(m.sum()), "combo": float(np.nanmean(c)) if np.isfinite(c).any() else None,
                "reply": float(np.nanmean(y)) if np.isfinite(y).any() else None}

    out = {}
    main = [k for k in res if not k.startswith(("own_200", "sibling"))]
    base = res["empty"]
    if not len(base["rows"]):
        return out
    out["overall"] = {k: cell(res[k], np.ones(len(res[k]["rows"]), bool)) for k in main}
    out["by_seen"] = {}
    for lo, hi in coarse:
        label = f"{lo}" if hi == lo + 1 else (f"{lo}-{hi - 1}" if hi < 10**6 else f"{lo}+")
        out["by_seen"][label] = {k: cell(res[k], (res[k]["seen"] >= lo) & (res[k]["seen"] < hi)) for k in main}
    bots = R["bot"][base["rows"]]
    replies = R["response"][base["rows"]] >= 0
    top = [b_ for b_, _ in sorted(((b_, int((replies & (bots == b_)).sum())) for b_ in np.unique(bots)),
                                  key=lambda x: -x[1])[:4]]
    out["by_bot"] = {}
    for b_ in top:
        row = {}
        for k in main:
            kb = R["bot"][res[k]["rows"]] == b_
            row[k] = cell(res[k], kb)
        row["earlier_hands_available"] = int(res["prefill_all"]["prefill_n"][R["bot"][res["prefill_all"]["rows"]] == b_].max())
        out["by_bot"][names[int(b_)]] = row
    if len(res["sibling_200"]["rows"]):
        sib_rows = res["sibling_200"]["rows"]
        m_e = np.isin(base["rows"], sib_rows)
        out["stale_profile"] = {"rows": int(len(sib_rows)),
                                "bots": sorted({names[int(b_)] for b_ in np.unique(R["bot"][sib_rows])}),
                                "empty": cell(base, m_e),
                                "own_200": cell(res["own_200_where_sibling"], np.ones(len(sib_rows), bool)),
                                "other_version_200": cell(res["sibling_200"], np.ones(len(sib_rows), bool))}
        early = {}
        for k, r in (("empty", base), ("own_200", res["own_200_where_sibling"]), ("other_version_200", res["sibling_200"])):
            m = (np.isin(r["rows"], sib_rows) if k == "empty" else np.ones(len(r["rows"]), bool)) & (r["seen"] < 5)
            early[k] = cell(r, m)
        out["stale_profile"]["first_5_hands"] = early
    return out


def format_prefill(s):
    if not s:
        return "== known-bot prefill: no rows"
    lines = ["== known-bot prefill on known bots' later matches: combo cross-entropy / reply log loss (summed over "
             "hidden cards), nats"]

    def fmt(c):
        cs = f"{c['combo']:.4f}" if c["combo"] is not None else "-"
        rs = f"{c['reply']:.4f}" if c["reply"] is not None else "-"
        return f"{cs} / {rs} (n={c['rows']})"

    lines.append("-- overall: " + "; ".join(f"{k} {fmt(v)}" for k, v in s["overall"].items()))
    lines.append("-- by hands into the current match")
    for b, row in s["by_seen"].items():
        lines.append(f"   {b:>6s}: " + "; ".join(f"{k} {fmt(v)}" for k, v in row.items()))
    lines.append("-- bots with the most data")
    for name, row in s["by_bot"].items():
        avail = row.get("earlier_hands_available")
        lines.append(f"   {name} (earlier hands available {avail}): " + "; ".join(
            f"{k} {fmt(v)}" for k, v in row.items() if isinstance(v, dict)))
    if "stale_profile" in s:
        st = s["stale_profile"]
        lines.append(f"-- stale profile (prefill from another version of the bot), {st['rows']} rows, bots {st['bots']}")
        lines.append("   all hands: " + "; ".join(f"{k} {fmt(st[k])}" for k in ("empty", "own_200", "other_version_200")))
        lines.append("   first 5 hands: " + "; ".join(f"{k} {fmt(v)}" for k, v in st["first_5_hands"].items()))
    else:
        lines.append("-- stale profile: no bot in the later matches has another version in the data")
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", choices=("hu", "6max"), default="hu",
                    help="heads-up sessions, or tables of three to six players (SIXMAX_MIX)")
    ap.add_argument("--policy", default=None, help="the learner seat's policy (default: v6 of the format)")
    ap.add_argument("--policy-range-model", default=None, help="its range model (default: v6 of the format)")
    ap.add_argument("--baseline", default=None, help="shipped range model to compare with (default: the format's)")
    ap.add_argument("--decisions", type=int, default=150000)
    ap.add_argument("--heldout-decisions", type=int, default=30000)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--seed", type=int, default=4100)
    ap.add_argument("--data", default=None, help="reuse a data_train.npz")
    ap.add_argument("--heldout-data", default=None, help="reuse a data_heldout.npz")
    ap.add_argument("--real", default=None, help="recorded matches from chipzen_real.py (stage B)")
    ap.add_argument("--real-holdout-bots", type=int, default=8)
    ap.add_argument("--real-seed", type=int, default=None,
                    help="seed of the real-data split (default --seed); keep it fixed to compare runs")
    ap.add_argument("--real-groups", type=int, default=8, help="real (match, observer, target) groups per step")
    ap.add_argument("--real-weight", type=float, default=1.0)
    ap.add_argument("--real-shown-weight", type=float, default=0.5,
                    help="weight of the combo loss on real rows whose combo is known only from a showdown")
    ap.add_argument("--stage-b-epochs", type=int, default=6)
    ap.add_argument("--stage-b-lr-scale", type=float, default=0.5)
    ap.add_argument("--reuse-stage-a", action="store_true", help="load stage_a.pt from --out if it exists")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--passes", type=float, default=1.0, help="row passes per epoch")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--groups", type=int, default=24)
    ap.add_argument("--rows-per-group", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--truncate", type=float, default=0.3, help="share of training rows with a shortened history")
    ap.add_argument("--response-weight", type=float, default=1.0)
    ap.add_argument("--cf-weight", type=float, default=1.0, help="weight of the counterfactual reply loss")
    ap.add_argument("--pool", choices=("mean", "attn"), default="mean", help="how earlier hands form the state")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="weight of the auxiliary loss predicting the opponent's parameters and fold rates")
    ap.add_argument("--mix", choices=("v1b", "long", "copies"), default="v1b",
                    help="simulated data mix for generation (copies: every opponent a copy, see COPIES_MIX)")
    ap.add_argument("--drop-test", action="store_true",
                    help="remove the test sessions of --data and --extra-data (the evaluation files of "
                         "opponent_compare.py prepare with the same --seed) before training")
    ap.add_argument("--extra-data", default=None, help="a second data_train.npz mixed in at --extra-share")
    ap.add_argument("--extra-share", type=float, default=0.3, help="share of training rows from --extra-data")
    ap.add_argument("--test-share", type=float, default=0.1, help="share of sessions in the test split")
    ap.add_argument("--deadline-a", type=float, default=None, help="unix time: stage A starts no epoch it cannot finish")
    ap.add_argument("--deadline-b", type=float, default=None, help="unix time: the same for stage B")
    ap.add_argument("--reuse-stage-b", action="store_true", help="load stage_b.pt from --out if it exists")
    ap.add_argument("--train-only", action="store_true", help="train and save the stages, skip the evaluation")
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--generate-only", action="store_true", help="write the data files and stop")
    args = ap.parse_args()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    policy_d, range_d, baseline_d = FORMAT_DEFAULTS[args.format]
    args.policy = args.policy or str(policy_d)
    args.policy_range_model = args.policy_range_model or str(range_d)
    args.baseline = args.baseline or str(baseline_d)
    if args.format == "6max":
        if args.mix != "v1b":
            raise SystemExit("--format 6max uses its own mix (SIXMAX_MIX); --mix applies to heads-up")
        train_mix, held_mix = SIXMAX_MIX, SIXMAX_HELD_OUT_MIX
    else:
        train_mix, held_mix = {"long": (LONG_MIX, LONG_HELD_OUT_MIX),
                               "copies": (COPIES_MIX, LONG_HELD_OUT_MIX)}.get(args.mix, (TRAIN_MIX, HELD_OUT_MIX))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args)}

    t0 = time.time()
    if args.data:
        rows, hands = load(args.data)
    else:
        rows, hands = generate(args.policy, args.policy_range_model, POOL, args.decisions, args.workers,
                               args.seed, train_mix, args.chunks)
        save(out / "data_train.npz", rows, hands)
    if args.drop_test:
        rows, hands = drop_test_sessions(rows, hands, args.seed)
    if args.extra_data:
        xrows, xhands = load(args.extra_data)
        if args.drop_test:
            xrows, xhands = drop_test_sessions(xrows, xhands, args.seed)
        rows, hands, meta["extra_data"] = merge_share((rows, hands), (xrows, xhands), args.extra_share, args.seed)
        del xrows, xhands
        print(f"mixed in {args.extra_data}: {meta['extra_data']}", flush=True)
    meta["train_data"] = {"rows": int(len(rows["session"])), "hand_records": int(len(hands["session"])),
                          "sessions": int(len(np.unique(rows["session"]))), "seconds": time.time() - t0}
    print(f"train data: {meta['train_data']}", flush=True)
    t1 = time.time()
    if args.heldout_data:
        hrows, hhands = load(args.heldout_data)
    elif args.heldout_decisions > 0:
        hrows, hhands = generate(args.policy, args.policy_range_model, [], args.heldout_decisions, args.workers,
                                 args.seed + 1, held_mix)
        save(out / "data_heldout.npz", hrows, hhands)
    else:
        hrows = None
    if hrows is not None:
        meta["heldout_data"] = {"rows": int(len(hrows["session"])), "hand_records": int(len(hhands["session"])),
                                "seconds": time.time() - t1}
        print(f"held-out data: {meta['heldout_data']}", flush=True)
    if args.generate_only:
        (out / "data_meta.json").write_text(json.dumps(meta, indent=1, default=float))
        return
    from training.selfplay import tables
    strength = tables().preflop[C.COMBO_CLASS.astype(np.int64), 0]
    device = torch.device(args.device)
    G = Groups(rows, hands)
    splits = G.split(args.seed, test=args.test_share)
    meta["splits"] = {k: {"groups": int(len(v)), "rows": int(sum(len(G.rows_of[g]) for g in v))}
                      for k, v in splits.items()}
    print(f"splits: {meta['splits']}", flush=True)
    t2 = time.time()
    stage_a = out / "stage_a.pt"

    def fresh_model():
        return OpponentNet(pool=args.pool, aux=args.aux_weight > 0).to(device)

    if args.reuse_stage_a and stage_a.exists():
        model_a = fresh_model()
        model_a.load_state_dict(torch.load(stage_a, map_location=device))
        batcher = Batcher(G, device, strength)
        meta["history_a"] = "reused"
    else:
        args.checkpoint = str(out / "stage_a_best.pt")
        model_a, batcher, history = train(G, splits, device, args, strength)
        torch.save(model_a.state_dict(), stage_a)
        meta["history_a"] = history
    meta["train_seconds_a"] = time.time() - t2
    if args.pool == "mean":
        export_opponent_npz(model_a, out / "opponent_sim.npz")
    model = model_a
    real = None
    if args.real:
        z = np.load(args.real, allow_pickle=False)
        rrows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
        rhands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
        info = json.loads(str(z["info"]))
        RG = Groups(rrows, rhands)
        rsplits, hold = real_splits(RG, info, args.real_seed if args.real_seed is not None else args.seed,
                                    args.real_holdout_bots)
        meta["real"] = {"info": {k: v for k, v in info.items() if k not in ("bots", "bot_tags")},
                        "splits": {k: {"groups": int(len(v)), "rows": int(sum(len(RG.rows_of[g]) for g in v))}
                                   for k, v in rsplits.items()},
                        "heldout_bots": [info["bots"][h] for h in hold]}
        print(f"real splits: {meta['real']['splits']}; held-out bots: {len(hold)}", flush=True)
        t3 = time.time()
        if args.reuse_stage_b and (out / "stage_b.pt").exists():
            model = fresh_model()
            model.load_state_dict(torch.load(out / "stage_b.pt", map_location=device))
            meta["history_b"] = "reused"
        else:
            args.checkpoint = str(out / "stage_b_best.pt")
            model, batcher, history_b = train(G, splits, device, args, strength, real=(RG, rsplits), init=model_a,
                                              epochs=args.stage_b_epochs)
            torch.save(model.state_dict(), out / "stage_b.pt")
            meta["history_b"] = history_b
        meta["train_seconds_b"] = time.time() - t3
        real = (RG, rsplits, info)
    if args.pool == "mean":
        export_opponent_npz(model, out / "opponent.npz")
    if args.train_only:
        (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=float))
        print("trained; evaluation skipped (--train-only)", flush=True)
        return

    reports = []
    for name, data_g, groups, train_groups in ((("test sessions", G, splits["test"], splits["train"]),)
                                               if len(splits["test"]) else ()) + (
            (("held-out opponents", Groups(hrows, hhands), None, None),) if hrows is not None else ()):
        if groups is None:
            groups = np.arange(data_g.n)
            batcher_e = Batcher(data_g, device, strength)
        else:
            batcher_e = batcher
        t4 = time.time()
        ev = evaluate(model, data_g, groups, batcher_e)
        old = old_model_eval(data_g, groups, args.baseline) if Path(args.baseline).exists() else None
        if train_groups is None:  # held-out: global reply frequencies from the training rows
            base = response_baseline_cross(G, splits["train"], data_g, groups)
        else:
            base = response_baseline(G, train_groups, groups)
        s = summarize(data_g, ev, old, base)
        if real is not None:
            ev_a = evaluate(model_a, data_g, groups, batcher_e, empty_state=False, response_marginal=False)
            s["stage_a_combo_all"] = float(np.nanmean(ev_a["combo"]))
        sd = showdown_rates(data_g, groups)
        s["showdown_rates"] = sd
        s["eval_seconds"] = time.time() - t4
        meta[name] = s
        text = format_report(name, s, sd)
        if "stage_a_combo_all" in s:
            text += f"\n-- stage A (simulated only) model, combo cross-entropy on all rows: {s['stage_a_combo_all']:.4f}"
        reports.append(text)
    if real is not None:
        RG, rsplits, info = real
        rb = Batcher(RG, device, strength)
        for name, key in (("real: held-out bots", "heldout"), ("real: later matches of known bots", "later")):
            groups = rsplits[key]
            if not len(groups):
                continue
            t5 = time.time()
            evs = {"stage_A_sim_only": evaluate(model_a, RG, groups, rb),
                   "stage_B_sim_plus_real": evaluate(model, RG, groups, rb)}
            old = old_model_eval(RG, groups, args.baseline) if Path(args.baseline).exists() else None
            base = response_baseline(RG, rsplits["train"], groups)
            base_bot = response_baseline_bot(RG, rsplits["train"], groups) if key == "later" else None
            s = real_summary(RG, info, evs, old, base, base_bot)
            s["eval_seconds"] = time.time() - t5
            meta[name] = s
            reports.append(format_real(name, s))
        t6 = time.time()
        pre = prefill_summary(RG, info, prefill_eval(model, RG, rsplits, info, rb))
        pre["eval_seconds"] = time.time() - t6
        meta["known-bot prefill"] = pre
        reports.append(format_prefill(pre))
    text = "\n\n".join(reports)
    (out / "report.txt").write_text(text + "\n")
    (out / "metrics.json").write_text(json.dumps(meta, indent=1, default=float))
    print(text)


def response_baseline_cross(G_train, train_groups, G_eval, eval_groups, prior_n=4.0):
    """`response_baseline` with the global frequencies from one data set and the rows of another."""
    merged = _Merged(G_train, train_groups, G_eval)
    return response_baseline(merged, merged.train_groups, eval_groups, prior_n)


class _Merged:
    """Rows of G_eval, with the training rows of G_train appended for the global frequencies."""

    def __init__(self, G_train, train_groups, G_eval):
        tr = np.concatenate([G_train.rows_of[g] for g in train_groups])
        keys = ("our_action", "street", "response")
        n_eval = len(G_eval.rows["response"])
        self.rows = {k: np.concatenate([G_eval.rows[k], G_train.rows[k][tr]]) for k in keys}
        self.rows["facing"] = np.concatenate([G_eval.rows["numeric"][:, 14] > 0, G_train.rows["numeric"][tr, 14] > 0])
        self.rows_of = list(G_eval.rows_of) + [np.arange(n_eval, n_eval + len(tr))]
        self.train_groups = np.array([len(self.rows_of) - 1])


if __name__ == "__main__":
    main()
