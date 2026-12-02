"""Train and evaluate the opponent model (`nlhe/opponent_model.py`) on simulated heads-up
sessions.

1. Generate data with the rollout workers (`selfplay.rollout` with record_range and
   record_opponent). The training mix is the v6 heads-up one (`training/v6.sh MODE=hu`):
   30% self-play, 25% past policies, 45% rule-bot tables (population archetypes, agent
   bots on 35% of those seats, style and SDK bots on 20%), 60% freezeouts. A held-out set
   seats only opponents outside that mix: the rival and the four styled CFR bots. Each
   learner decision gives one row per opponent (their real cards, the learner's action,
   the opponent's reply when it comes next on the same street); each finished hand gives
   one record per learner and opponent.
2. Split training data by session into train, validation and test.
3. Train the per-hand encoder and the range transformer together. A step draws whole
   (session, observer, target) groups, encodes every hand record of those groups, and
   builds each row's opponent state as the mean over the group's hands before the row's
   hand. 15% of hand records are dropped from a step's means, 20% of rows see an empty
   state and 30% see only the session's first k earlier hands (k uniform). Loss: combo cross-entropy + 0.3 x made-hand-class cross-entropy + response
   cross-entropy (the reply given the opponent's real combo and our action).
4. Evaluate on the test and held-out rows: combo cross-entropy against uniform, against
   the same model with an empty opponent state and against the shipped heads-up range
   model (raw, and with the read calibrator replayed in order), by opponent type, by hands
   already seen, on the river and facing big bets; the response head against running
   reply frequencies; and how much the opponent state matters as hands accumulate.

    python holdem/training/train_opponent.py --decisions 150000 --out holdem/training/runs/opponent_v1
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
POOL = ["bot/models/policy.npz", "training/runs/v5_s515/cand_models/policy.npz",
        "training/runs/v5_s515/policy/policy_0300.npz", "training/runs/v2/policy_0150.npz",
        "training/runs/v4/policy_latest.npz", "training/runs/refine/policy/policy_latest.npz"] + \
       [f"training/runs/league/r{i}/policy/policy_latest.npz" for i in range(1, 6)] + \
       [f"training/runs/league/r{i}/exploiter/policy_latest.npz" for i in range(3, 6)] + \
       ["training/runs/exploit_v4/policy_latest.npz"]
TRAIN_MIX = dict(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                 agent_bots="ehs_bot,cfr_bot,sim_bot=0.3,exploit_bot=0.3", agent_share=0.35, style_share=0.2,
                 tilt_extreme=0.25, freezeout=0.6, deep_share=0.5, p_self=0.30, p_pool=0.25, tables=40)
HELD_OUT_MIX = dict(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                    agent_bots="rival,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff", agent_share=1.0,
                    style_share=0.0, tilt_extreme=0.0, freezeout=0.6, deep_share=0.5, p_self=0.0, p_pool=0.0,
                    tables=40)
ROW_KEYS = ("cards", "numeric", "actions", "action_valid", "target_flags", "target", "memory", "memory_valid",
            "opp_combo", "buckets", "session", "observer", "target_seat", "hand_number", "opp_name",
            "our_action", "response", "street")
HAND_KEYS = ("session", "observer", "target_seat", "hand_number", "cards", "numeric", "actions", "valid", "shown")
SEEN_BINS = (0, 1, 2, 5, 10, 20, 30, 50, 100, 200)
BUCKET_WEIGHT = 0.3
N_BUCKETS = 7


# ---------------------------------------------------------------- data

def generate(policy, range_model, pool, decisions, workers, seed, mix):
    from training.selfplay import rollout
    cfg = build_cfg(argparse.Namespace(**mix, policy_range_model=str(range_model)))
    cfg["record_opponent"] = True
    policy_bytes = Path(policy).read_bytes()
    pool_bytes = [Path(HOLDEM / p).read_bytes() for p in pool if (HOLDEM / p).exists()]
    rng = np.random.default_rng(seed)
    jobs = [(policy_bytes, pool_bytes, int(rng.integers(2**31)), decisions // workers, cfg)
            for _ in range(workers)]
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(rollout, jobs)
    rows = {k: np.concatenate([r[0]["range"][k] for r in results]) for k in ROW_KEYS}
    hands = {k: np.concatenate([r[0]["opp_hands"][k] for r in results]) for k in HAND_KEYS}
    return rows, hands


def save(path, rows, hands):
    np.savez(path, **{f"r_{k}": v for k, v in rows.items()}, **{f"h_{k}": v for k, v in hands.items()})


def load(path):
    z = np.load(path, allow_pickle=False)
    rows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
    hands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    return rows, hands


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
        sessions = np.unique(self.session_of)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(sessions)
        n_val, n_test = int(len(perm) * val), int(len(perm) * test)
        part = {"val": set(perm[:n_val]), "test": set(perm[n_val:n_val + n_test])}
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

    def states(self, model, rec, keep, start, end, hid):
        d = self.device
        if len(rec):
            vec = model.encode_hands(*self.hand_tensors(rec)) * _t(keep, d)[:, None]
            cz = torch.cat([torch.zeros(1, vec.shape[1], device=d), vec.cumsum(0)])
            kz = torch.cat([torch.zeros(1, device=d), _t(keep, d).cumsum(0)])
            s, e = _t(start, d), _t(end, d)
            total = cz[e] - cz[s]
            n = kz[e] - kz[s]
        else:
            total = torch.zeros(len(start), model.d_state, device=d)
            n = torch.zeros(len(start), device=d)
        h = _t(hid, d)
        n = torch.where(h, torch.zeros_like(n), n)
        mean = torch.where(h[:, None], torch.zeros_like(total), total / n.clamp(min=1.0)[:, None])
        return torch.cat([mean, (torch.log1p(n) / 5.0)[:, None]], dim=1), n

    def row_tensors(self, rows):
        r = self.G.rows
        d = self.device
        return {"cards": _t(r["cards"][rows].astype(np.int64), d),
                "numeric": _t(r["numeric"][rows], d, torch.float32),
                "actions": _t(r["actions"][rows], d, torch.float32),
                "action_valid": _t(r["action_valid"][rows], d),
                "target_flags": _t(r["target_flags"][rows], d),
                "target": _t(r["target"][rows], d, torch.float32),
                "y": _t(r["opp_combo"][rows].astype(np.int64), d),
                "buckets": _t(r["buckets"][rows].astype(np.int64), d),
                "a": _t(r["our_action"][rows].astype(np.int64), d),
                "resp": _t(r["response"][rows].astype(np.int64), d)}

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


def combo_losses(logits, b, cic):
    blocked = cic[b["cards"]].any(dim=1)
    logits = logits.masked_fill(blocked, -1e9)
    logp = Fn.log_softmax(logits, dim=-1)
    combo_ce = -logp.gather(1, b["y"][:, None])[:, 0]
    bk = b["buckets"]
    valid = bk != 255
    p = logp.exp() * valid
    pb = torch.zeros(len(bk), N_BUCKETS, device=bk.device).scatter_add_(1, bk.clamp(max=N_BUCKETS - 1), p)
    label = bk.gather(1, b["y"][:, None])[:, 0]
    has = label != 255
    lab = label.clamp(max=N_BUCKETS - 1)
    bucket_ce = -torch.log(pb.gather(1, lab[:, None])[:, 0] / pb.sum(1).clamp(min=1e-9) + 1e-9)
    uniform = torch.log((~blocked).sum(dim=1).float())
    return logp, combo_ce, bucket_ce, has, uniform


def response_cond(model, z, b, cf, numeric):
    """-log P(reply | real combo, our action) for rows with a reply, and the mask."""
    has = b["resp"] >= 0
    cand = numeric[:, CAND_START:CAND_START + N_ACTIONS * F_CAND].reshape(-1, N_ACTIONS, F_CAND)
    combos = b["y"][:, None]
    feats = torch.gather(cf, 1, combos[..., None].expand(-1, -1, cf.shape[-1]))
    logits = model.response(z, cand, feats, combos, b["a"][:, None])[:, 0]
    ce = Fn.cross_entropy(logits, b["resp"].clamp(min=0), reduction="none")
    return ce, has


# ---------------------------------------------------------------- training

def train(G, splits, device, args, preflop_strength):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = OpponentNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batcher = Batcher(G, device, preflop_strength)
    train_g = splits["train"]
    weights = np.array([len(G.rows_of[g]) for g in train_g], dtype=float)
    weights /= weights.sum()
    n_rows = int(sum(len(G.rows_of[g]) for g in train_g))
    per_step = args.groups * args.rows_per_group
    steps = max(1, int(n_rows / per_step * args.passes))
    best, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        tot = np.zeros(3)
        for _ in range(steps):
            gs = rng.choice(train_g, args.groups, replace=False, p=weights)
            rec, keep, rows, start, end, hid = batcher.build(gs, rng, args.rows_per_group, 0.15, 0.2, args.truncate)
            state, _ = batcher.states(model, rec, keep, start, end, hid)
            b = batcher.row_tensors(rows)
            cf = batcher.combo_feats(b["cards"], b["buckets"])
            logits, z = model(b["cards"], b["numeric"], b["actions"], b["action_valid"], b["target_flags"],
                              b["target"], state, cf)
            _, combo_ce, bucket_ce, has, _ = combo_losses(logits, b, batcher.cic)
            rce, rhas = response_cond(model, z, b, cf, b["numeric"])
            l_combo = combo_ce.mean()
            l_bucket = (bucket_ce * has).sum() / has.sum().clamp(min=1)
            l_resp = (rce * rhas).sum() / rhas.sum().clamp(min=1)
            loss = l_combo + BUCKET_WEIGHT * l_bucket + args.response_weight * l_resp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += [l_combo.item(), l_bucket.item(), l_resp.item()]
        ev = evaluate(model, G, splits["val"], batcher, empty_state=False, response_marginal=False)
        score = ev["combo"].mean() + args.response_weight * np.nanmean(np.where(ev["resp_has"], ev["resp_cond"], np.nan))
        history.append({"epoch": epoch, "train": (tot / steps).tolist(), "val_combo": float(ev["combo"].mean()),
                        "val_uniform": float(ev["uniform"].mean()),
                        "val_resp": float(ev["resp_cond"][ev["resp_has"]].mean()), "seconds": time.time() - t0})
        print(f"  epoch {epoch}: train combo {tot[0] / steps:.4f} class {tot[1] / steps:.4f} reply {tot[2] / steps:.4f}"
              f" | val combo {ev['combo'].mean():.4f} (uniform {ev['uniform'].mean():.4f}) reply "
              f"{ev['resp_cond'][ev['resp_has']].mean():.4f} ({time.time() - t0:.0f} s)", flush=True)
        if score < best - 1e-4:
            best, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, batcher, history


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate(model, G, groups, batcher, empty_state=True, response_marginal=True, chunk_groups=48):
    """Per-row results for every row of `groups`, in the order of `rows`."""
    model.eval()
    out = {k: [] for k in ("rows", "combo", "combo_empty", "kl", "uniform", "resp_has", "resp_cond",
                           "resp_cond_empty", "resp_marg", "resp_marg_empty", "pfold", "pfold_empty", "seen")}
    for i in range(0, len(groups), chunk_groups):
        gs = groups[i:i + chunk_groups]
        rec, keep, rows, start, end, hid = batcher.build(gs)
        if not len(rows):
            continue
        state, n = batcher.states(model, rec, keep, start, end, hid)
        for j in range(0, len(rows), 1024):
            sl = slice(j, j + 1024)
            b = batcher.row_tensors(rows[sl])
            st = state[sl]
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
            out["seen"].append(n[sl].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def _eval_rows(model, b, state, batcher, response_marginal):
    cf = batcher.combo_feats(b["cards"], b["buckets"])
    logits, z = model(b["cards"], b["numeric"], b["actions"], b["action_valid"], b["target_flags"],
                      b["target"], state, cf)
    logp, combo_ce, _, _, uniform = combo_losses(logits, b, batcher.cic)
    rce, rhas = response_cond(model, z, b, cf, b["numeric"])
    nan = torch.full_like(combo_ce, float("nan"))
    marg, pfold = nan.clone(), nan.clone()
    if response_marginal and rhas.any():
        idx = torch.nonzero(rhas)[:, 0]
        cand = b["numeric"][idx, CAND_START:CAND_START + N_ACTIONS * F_CAND].reshape(-1, N_ACTIONS, F_CAND)
        p = logp[idx].exp()
        allc = torch.arange(C.N_COMBOS, device=p.device)[None].expand(len(idx), -1)
        acts = b["a"][idx, None].expand(-1, C.N_COMBOS)
        for k in range(0, len(idx), 128):
            s = slice(k, k + 128)
            lg = model.response(z[idx[s]], cand[s], cf[idx[s]], allc[s], acts[s])
            pr = (p[s][..., None] * lg.softmax(-1)).sum(1).clamp(min=1e-9)
            pr = pr / pr.sum(1, keepdim=True)
            marg[idx[s]] = -torch.log(pr.gather(1, b["resp"][idx[s], None])[:, 0])
            pfold[idx[s]] = pr[:, 0]
    return {"combo": combo_ce, "uniform": uniform, "resp_has": rhas, "resp_cond": torch.where(rhas, rce, nan),
            "resp_marg": marg, "pfold": pfold, "logp": logp, "p": logp.exp()}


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
        raw = -np.log(np.maximum(p[np.arange(len(rows)), y], 1e-12))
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
            if shown.get(int(hn[k]), False):
                loglik += np.log(np.maximum(tempered_y[k:j], 1e-12)).mean(0)
            k = j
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
        m = mask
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
                "combo_gain": float(np.nanmean(ev["combo_empty"][m] - ev["combo"][m])),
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


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--policy-range-model", default=str(DEFAULT_RANGE))
    ap.add_argument("--baseline", default=str(SHIPPED_HU_RANGE))
    ap.add_argument("--decisions", type=int, default=150000)
    ap.add_argument("--heldout-decisions", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--seed", type=int, default=4100)
    ap.add_argument("--data", default=None, help="reuse a data_train.npz")
    ap.add_argument("--heldout-data", default=None, help="reuse a data_heldout.npz")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--passes", type=float, default=1.0, help="row passes per epoch")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--groups", type=int, default=24)
    ap.add_argument("--rows-per-group", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--truncate", type=float, default=0.3, help="share of training rows with a shortened history")
    ap.add_argument("--response-weight", type=float, default=1.0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--generate-only", action="store_true", help="write the data files and stop")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args)}

    t0 = time.time()
    if args.data:
        rows, hands = load(args.data)
    else:
        rows, hands = generate(args.policy, args.policy_range_model, POOL, args.decisions, args.workers,
                               args.seed, TRAIN_MIX)
        save(out / "data_train.npz", rows, hands)
    meta["train_data"] = {"rows": int(len(rows["session"])), "hand_records": int(len(hands["session"])),
                          "sessions": int(len(np.unique(rows["session"]))), "seconds": time.time() - t0}
    print(f"train data: {meta['train_data']}", flush=True)
    t1 = time.time()
    if args.heldout_data:
        hrows, hhands = load(args.heldout_data)
    elif args.heldout_decisions > 0:
        hrows, hhands = generate(args.policy, args.policy_range_model, [], args.heldout_decisions, args.workers,
                                 args.seed + 1, HELD_OUT_MIX)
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
    G = Groups(rows, hands)
    splits = G.split(args.seed)
    meta["splits"] = {k: {"groups": int(len(v)), "rows": int(sum(len(G.rows_of[g]) for g in v))}
                      for k, v in splits.items()}
    print(f"splits: {meta['splits']}", flush=True)
    t2 = time.time()
    model, batcher, history = train(G, splits, torch.device(args.device), args, strength)
    meta["train_seconds"] = time.time() - t2
    meta["history"] = history
    export_opponent_npz(model, out / "opponent.npz")

    reports = []
    for name, data_g, groups, train_groups in (("test sessions", G, splits["test"], splits["train"]),) + (
            (("held-out opponents", Groups(hrows, hhands), None, None),) if hrows is not None else ()):
        if groups is None:
            groups = np.arange(data_g.n)
            batcher_e = Batcher(data_g, torch.device(args.device), strength)
        else:
            batcher_e = batcher
        t3 = time.time()
        ev = evaluate(model, data_g, groups, batcher_e)
        old = old_model_eval(data_g, groups, args.baseline) if Path(args.baseline).exists() else None
        if train_groups is None:  # held-out: global reply frequencies from the training rows
            base = response_baseline_cross(G, splits["train"], data_g, groups)
        else:
            base = response_baseline(G, train_groups, groups)
        s = summarize(data_g, ev, old, base)
        sd = showdown_rates(data_g, groups)
        s["showdown_rates"] = sd
        s["eval_seconds"] = time.time() - t3
        meta[name] = s
        reports.append(format_report(name, s, sd))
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
