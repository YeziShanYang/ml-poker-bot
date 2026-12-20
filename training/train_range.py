# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Train the range transformer on simulated hands with known opponent cards.

1. Generate data with rollout workers: the policy plays sessions (heads-up and up to
   six seats) against itself, tilted copies of itself and of earlier checkpoints, and
   rule bots. At each decision, one row per opponent in the hand records that
   opponent's actual cards, their match memory and the made-hand class of every combo
   on the board (`selfplay.rollout` with record_range).
2. Split by session into train, validation (early stopping) and test (reported).
3. Loss: cross-entropy of the actual combo plus cross-entropy of its made-hand class
   (one pair, two pair, set, ...), with class probabilities summed from the combo
   distribution. The second term rewards getting the strength picture right even
   when the exact cards are uncertain.
4. Train with match memory (randomly hidden in training) and without it.
5. Report on the test sessions: combo and class cross-entropy against base rates,
   coverage (how often the actual combo lies in the smallest set holding 50% or 80%
   of the predicted probability, and how large that set is), and the strong-action
   check (predicted vs actual frequency of two pair or better when the opponent has
   bet or raised on the current street).

With `--phh-rows`, rows from real hands are mixed in (`phh_data.py --range-rows`:
the observer's cards and the opponent's cards both known, no match memory). They
carry `--phh-share` of the total loss weight, split between HandHQ (cards known only
at showdown, so these lean strong) and Pluribus (every hand shown) by
`--phh-handhq-share`, and within each source by 1 / keep probability. The report adds
the self-play test loss of `--baseline` (the shipped range model) on the same rows,
and, on real-hand test rows facing a tracked line (a deep preflop 4-bet, a river third
barrel), the predicted share of QQ+/AK or two pair or better against the actual share,
for the new model and the baseline.

Opponent population. By default the data come from the fixed mix above (160 tables,
30% self-play, 50% earlier checkpoints, 20% rule bots, 60% heads-up). The flags below
rebuild the rollout config that `ppo.py` / `v5.sh` train against, so a range model can
be retrained for the opponents the policy now meets:

    --format hu|6max|both   hu: every session heads-up. 6max: no heads-up sessions, most
                            multiway ones six-handed (--p-six, default 0.7). both: the
                            fixed mix's 60% heads-up (default).
    --population            rule-bot seats are the field/population.py archetypes
    --pop-weights nit=0.3,reg=0.2,...   archetype weights, `ppo.py` syntax
    --agent-bots ehs_bot,exploit_bot,sim_bot=0.2   field/ bots for some population seats
    --agent-share 0.3       share of population seats the agent bots take
    --mix-pool 0.3          chance a population seat is a past checkpoint instead
    --tilt-extreme 0.25     share of tilted checkpoints with extreme personalities
    --freezeout 0.6 --freezeout-level-hands 20   freezeout sessions on Chipzen's blinds
    --deep-share 0.5        share of sessions at a common depth around 100 bb
    --p-self 0.35 --p-pool 0.30   session mix (the rest are rule-bot or population tables)
    --tables N              tables per worker (default 160). A worker stops at its decision
                            budget, so with many tables most sessions end in their first
                            hands; fewer tables give the late-session slice more rows.
    --policy-range-model PATH    range model the policy itself reads while generating

Pass `--pool` with the earlier checkpoints: without it, "checkpoint" seats are copies of
`--policy`. Unset flags keep the fixed mix's behavior.

Slice report. After training, the test split's self-play rows (real-hand rows are left
out) are scored by the new model, by the new model with every memory token hidden, and
by `--baseline` if given, on the same rows. Each slice reports the row count, combo
cross-entropy (with the uniform reference over unblocked combos) and made-hand-class
cross-entropy (with the board's base rate): (a) the target's last action this street was
a bet or raise adding at least 1x the pot before it; (b) pots with two or more preflop
raises, preflop and postflop; (c) multiway; (d) hand 50+ of the session against hands
before 20; (e) opponent type: policy copy, checkpoint, each population archetype, each
agent bot; (f) street. Written as `slice_report.txt` and `slice_report.json` in `--out`
(the JSON is also under "slices" in `metrics.json`). `--no-ablation` skips the second
model trained without memory; the hidden-memory scoring of the first model always runs.
The preflop raise count and the last bet size are read from the policy's action tokens,
which keep only the last 32 actions of a hand.

    python training/train_range.py --policy bot/models/policy.npz \
        --decisions 900000 --out training/runs/range_v2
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

from nlhe.cards import CARD_IN_COMBO  # noqa: E402
from training.model_torch import RangeTransformer, export_range_npz  # noqa: E402
from training.selfplay import N_BUCKETS, rollout  # noqa: E402

KIND_NAMES = {0: "policy", 1: "tilted", 2: "checkpoint", 3: "rule bot", 4: "real player (PHH)"}


def _qq_ak():
    from nlhe.cards import COMBOS
    rank = COMBOS // 4
    hi, lo = rank.max(1), rank.min(1)
    return torch.as_tensor(((hi == lo) & (hi >= 10)) | ((hi == 12) & (lo == 11)))


QQ_AK_T = _qq_ak()
BUCKET_NAMES = ("high card", "pair", "two pair", "trips", "straight", "flush", "boat+")
INPUTS = ("cards", "numeric", "actions", "action_valid", "target_flags", "target", "memory",
          "memory_valid")


def parse_weights(text):
    """"nit=0.4,reg=0.2" -> {"nit": 0.4, "reg": 0.2} (ppo.py's --pop-weights syntax)."""
    return {k: float(v) for k, v in (kv.split("=") for kv in text.split(","))} if text else None


def parse_agent_bots(text):
    """"ehs_bot,sim_bot=0.5" -> {"ehs_bot": 1.0, "sim_bot": 0.5} (ppo.py's --agent-bots)."""
    return ({kv.split("=")[0]: float(kv.split("=")[1]) if "=" in kv else 1.0
             for kv in text.split(",")} if text else None)


def build_cfg(args):
    """Rollout config. Without the new flags this is the original fixed mix."""
    g = lambda name: getattr(args, name, None)  # noqa: E731
    cfg = {"tables": 160, "p_self": 0.3, "p_pool": 0.5, "p_heads_up": 0.6, "tilt": True,
           "record_range": True, "session_hands": (40, 200)}
    fmt = g("format") or "both"
    if fmt == "hu":
        cfg["p_heads_up"] = 1.0
    elif fmt == "6max":
        cfg["p_heads_up"] = 0.0
        cfg["p_six"] = g("p_six") if g("p_six") is not None else 0.7
        cfg["end_at_heads_up"] = True  # as in 6-max training: the heads-up policy plays from two players
    elif g("p_six") is not None:
        cfg["p_six"] = g("p_six")
    agent_bots = parse_agent_bots(g("agent_bots"))
    pop_weights = parse_weights(g("pop_weights"))
    if (agent_bots or pop_weights or g("mix_pool")) and not g("population"):
        raise SystemExit("--pop-weights, --agent-bots and --mix-pool need --population")
    if g("population"):
        cfg.update(population=True, pop_weights=pop_weights, mix_pool=g("mix_pool") or 0.0,
                   agent_bots=agent_bots, agent_share=(g("agent_share") or 0.0) if agent_bots else 0.0,
                   style_share=g("style_share") or 0.0)
    for key in ("tables", "p_self", "p_pool", "tilt_extreme", "freezeout", "freezeout_level_hands", "deep_share"):
        if g(key) is not None:
            cfg[key] = g(key)
    if cfg["p_self"] + cfg["p_pool"] > 1.0:
        raise SystemExit("--p-self + --p-pool must not exceed 1")
    if g("policy_range_model"):
        cfg["range_model"] = Path(g("policy_range_model")).read_bytes()
    return cfg


def generate(policy_bytes, pool, decisions, workers, seed, cfg=None):
    """Rollout rows from `workers` processes. Returns (rows, opponent name table): the
    string `opp_name` each worker records becomes the integer `opp_name_code`, an index
    into the table."""
    cfg = cfg or build_cfg(argparse.Namespace())
    rng = np.random.default_rng(seed)
    jobs = [(policy_bytes, pool, int(rng.integers(2**31)), decisions // workers, cfg)
            for _ in range(workers)]
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(rollout, jobs)
    keys = results[0][0]["range"].keys()
    data = {k: np.concatenate([r[0]["range"][k] for r in results]) for k in keys}
    return encode_names(data)


def encode_names(data):
    names, codes = np.unique(data.pop("opp_name"), return_inverse=True)
    data["opp_name_code"] = codes.astype(np.int16)
    return data, [str(n) for n in names]


def batch_to(data, idx, device, use_memory, train=False, rng=None):
    b = {}
    for k in INPUTS:
        v = data[k][idx]
        if v.dtype == np.float16:
            v = v.astype(np.float32)
        if k == "cards":
            v = v.astype(np.int64)
        b[k] = torch.as_tensor(v, device=device)
    if not use_memory:
        b["memory_valid"] = torch.zeros_like(b["memory_valid"])
    elif train:
        # Hide all memory for 30% of rows and single memory tokens 15% of the time,
        # so the model cannot lean on a memory sequence as a session fingerprint.
        keep = rng.random(data["memory_valid"][idx].shape) > 0.15
        keep &= (rng.random(len(idx)) > 0.3)[:, None]
        valid = data["memory_valid"][idx] & keep
        valid = np.sort(valid, axis=1)[:, ::-1].copy()  # keep tokens left-aligned
        mem = data["memory"][idx].astype(np.float32)
        order = np.argsort(~(data["memory_valid"][idx] & keep), axis=1, kind="stable")
        mem = np.take_along_axis(mem, order[..., None], axis=1)
        b["memory"] = torch.as_tensor(mem, device=device)
        b["memory_valid"] = torch.as_tensor(valid, device=device)
    b["y"] = torch.as_tensor(data["opp_combo"][idx].astype(np.int64), device=device)
    b["buckets"] = torch.as_tensor(data["buckets"][idx].astype(np.int64), device=device)
    return b


def forward_losses(model, b, cic):
    logits = model(*(b[k] for k in INPUTS))
    blocked = cic[b["cards"]].any(dim=1)
    logits = logits.masked_fill(blocked, -1e9)
    logp = Fn.log_softmax(logits, dim=-1)
    combo_ce = -logp.gather(1, b["y"][:, None])[:, 0]
    uniform = torch.log((~blocked).sum(dim=1).float())
    bk = b["buckets"]
    has = bk[:, 0] >= 0  # placeholder, replaced below
    valid = bk != 255
    p = logp.exp() * valid
    pb = torch.zeros(len(bk), N_BUCKETS, device=bk.device).scatter_add_(
        1, bk.clamp(max=N_BUCKETS - 1), p)
    prior = torch.zeros_like(pb).scatter_add_(1, bk.clamp(max=N_BUCKETS - 1), valid.float())
    label = bk.gather(1, b["y"][:, None])[:, 0]
    has = label != 255
    lab = label.clamp(max=N_BUCKETS - 1)
    bucket_ce = -torch.log(pb.gather(1, lab[:, None])[:, 0] / pb.sum(1).clamp(min=1e-9) + 1e-9)
    prior_ce = -torch.log(prior.gather(1, lab[:, None])[:, 0] / prior.sum(1).clamp(min=1e-9) + 1e-9)
    return logp, combo_ce, uniform, bucket_ce, prior_ce, has, pb / pb.sum(1, keepdim=True).clamp(min=1e-9), lab


def train(data, splits, device, use_memory, max_epochs, batch_size, lr, seed, bucket_weight):
    w_all = torch.as_tensor(data["w"], dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RangeTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    cic = torch.as_tensor(np.vstack([CARD_IN_COMBO, np.zeros((1, CARD_IN_COMBO.shape[1]), bool)]),
                          device=device)
    train_idx, val_idx = splits["train"], splits["val"]
    best, best_state, patience = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(train_idx)
        total, n = 0.0, 0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            part = order[start:start + batch_size]
            b = batch_to(data, part, device, use_memory, True, rng)
            _, combo_ce, _, bucket_ce, _, has, _, _ = forward_losses(model, b, cic)
            w = w_all[part]
            loss = (combo_ce * w).sum() / w.sum() + bucket_weight * (bucket_ce * has * w).sum() / (has * w).sum().clamp(min=1e-9)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            n += 1
        val = evaluate(model, data, val_idx, device, use_memory, cic)
        score = val["w_combo_ce"] + bucket_weight * val["w_bucket_ce"]
        print(f"  {'memory' if use_memory else 'no memory'} epoch {epoch}: train {total / n:.4f} "
              f"val combo {val['combo_ce']:.4f} (uniform {val['uniform_ce']:.4f}) "
              f"class {val['bucket_ce']:.4f} (base rate {val['prior_ce']:.4f})", flush=True)
        if score < best - 1e-4:
            best, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 2:
                break
    model.load_state_dict(best_state)
    return model, cic


@torch.no_grad()
def evaluate(model, data, idx, device, use_memory, cic, detail=False, chunk=2048):
    model.eval()
    acc = {k: [] for k in ("combo_ce", "uniform", "bucket_ce", "prior_ce", "has", "cov50",
                           "cov80", "size50", "size80", "p_strong", "strong", "label")}
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk]
        b = batch_to(data, part, device, use_memory)
        logp, combo_ce, uniform, bucket_ce, prior_ce, has, pb, lab = forward_losses(model, b, cic)
        acc["combo_ce"].append(combo_ce.cpu())
        acc["uniform"].append(uniform.cpu())
        acc["bucket_ce"].append(bucket_ce.cpu())
        acc["prior_ce"].append(prior_ce.cpu())
        acc["has"].append(has.cpu())
        acc["label"].append(lab.cpu())
        acc["p_strong"].append(pb[:, 2:].sum(1).cpu())
        acc["strong"].append((lab >= 2).cpu())
        if detail:
            p = logp.exp()
            acc.setdefault("p_qqak", []).append((p * QQ_AK_T.to(p.device)).sum(1).cpu())
            acc.setdefault("is_qqak", []).append(QQ_AK_T.to(p.device)[b["y"]].cpu())
            sorted_p, order = p.sort(dim=1, descending=True)
            cum = sorted_p.cumsum(1)
            rank = (order == b["y"][:, None]).float().argmax(1)
            for q, name in ((0.5, "50"), (0.8, "80")):
                size = (cum < q).sum(1) + 1
                acc["cov" + name].append((rank < size).cpu())
                acc["size" + name].append(size.float().cpu())
    out = {k: torch.cat(v).numpy() for k, v in acc.items() if v}
    has = out["has"]
    w = data["w"][idx] if "w" in data else np.ones(len(idx))
    summary = {"combo_ce": float(out["combo_ce"].mean()), "uniform_ce": float(out["uniform"].mean()),
               "bucket_ce": float(out["bucket_ce"][has].mean()) if has.any() else 0.0,
               "prior_ce": float(out["prior_ce"][has].mean()) if has.any() else 0.0,
               "w_combo_ce": float((out["combo_ce"] * w).sum() / w.sum()),
               "w_bucket_ce": float((out["bucket_ce"] * w)[has].sum() / max(1e-9, w[has].sum())) if has.any() else 0.0}
    if detail:
        summary["arrays"] = out
    return summary


def report(data, idx, ev):
    a = ev["arrays"]
    has = a["has"]
    lines = {}

    def row(name, sel):
        if sel.sum() == 0:
            return
        h = sel & has
        lines[name] = {
            "n": int(sel.sum()),
            "combo_ce": round(float(a["combo_ce"][sel].mean()), 3),
            "uniform_ce": round(float(a["uniform"][sel].mean()), 3),
            "coverage50": round(float(a["cov50"][sel].mean()), 3),
            "set50": round(float(a["size50"][sel].mean()), 1),
            "coverage80": round(float(a["cov80"][sel].mean()), 3),
            "set80": round(float(a["size80"][sel].mean()), 1),
            "class_ce": round(float(a["bucket_ce"][h].mean()), 3) if h.any() else None,
            "class_base_ce": round(float(a["prior_ce"][h].mean()), 3) if h.any() else None,
        }

    street = data["street"][idx]
    kind = data["opp_kind"][idx]
    n_opp = data["n_opponents"][idx]
    mem = data["memory_valid"][idx].sum(1)
    row("all", np.ones(len(idx), bool))
    for s, nm in enumerate(("preflop", "flop", "turn", "river")):
        row(nm, street == s)
    for k, nm in KIND_NAMES.items():
        row(f"vs {nm}", kind == k)
    row("heads-up", n_opp == 1)
    row("multiway", n_opp > 1)
    row("memory 0-3", mem <= 3)
    row("memory 12+", mem >= 12)
    # Strong-action check: target bet or raised on the current street (postflop).
    flags = data["target_flags"][idx]
    actions = data["actions"][idx].astype(np.float32)
    raised_now = np.zeros(len(idx), bool)
    for i in range(len(idx)):
        if street[i] == 0:
            continue
        cur = actions[i, :, 6 + street[i]] > 0
        raised_now[i] = bool((flags[i] & cur & (actions[i, :, 15] > 0)).any())
    strong = {}
    for nm, sel in (("bet or raised this street", raised_now & has),
                    ("did not bet this street", ~raised_now & has & (street > 0))):
        if sel.any():
            strong[nm] = {"n": int(sel.sum()),
                          "predicted_two_pair_plus": round(float(a["p_strong"][sel].mean()), 3),
                          "actual_two_pair_plus": round(float(a["strong"][sel].mean()), 3)}
    return lines, strong


LARGE_BET_POT = 1.0  # a bet or raise adding at least this many pots (before it) is "large"
TYPE_LABELS = {"L": "policy copy", "pool": "checkpoint"}


def action_facts(data, idx, chunk=20000):
    """Per row of `idx`, read from the action tokens (layout: features.action_rows):
    whether the target's last action this street was a bet or raise, how many pots it
    added, and the number of raises on the preflop street so far."""
    n = len(idx)
    last_bet = np.zeros(n, bool)
    last_size = np.zeros(n)
    pf_raises = np.zeros(n, np.int64)
    eye = np.eye(4, dtype=bool)
    for s in range(0, n, chunk):
        part = idx[s:s + chunk]
        act = data["actions"][part].astype(np.float32)
        flags = data["target_flags"][part].astype(bool)
        street = data["street"][part].astype(np.int64)
        cur = (act[:, :, 6:10] > 0) & eye[np.clip(street, 0, 3)][:, None, :]
        mine = flags & cur.any(2)
        pos = np.where(mine, np.arange(act.shape[1])[None, :], -1).max(1)
        r = np.arange(len(part))
        has = pos >= 0
        row = act[r, np.maximum(pos, 0)]
        sl = slice(s, s + len(part))
        last_bet[sl] = has & (row[:, 15] > 0)
        last_size[sl] = row[:, 16] * 2.0  # token stores min(6, added / pot_before) / 2
        pf_raises[sl] = ((act[:, :, 6] > 0) & (act[:, :, 15] > 0)).sum(1)
    return last_bet, last_size, pf_raises


def slice_masks(data, idx, names):
    """{slice name: bool mask over idx} for the slice report. Real-hand rows (site >= 0)
    are excluded; `names` is the opponent name table behind `opp_name_code`."""
    base = data["site"][idx] < 0
    street = data["street"][idx].astype(np.int64)
    last_bet, size, pf = action_facts(data, idx)
    large = last_bet & (size >= LARGE_BET_POT - 1e-3)
    hand = data["hand_number"][idx]
    code = data["opp_name_code"][idx].astype(np.int64)
    masks = {"all": np.ones(len(idx), bool),
             "large bet (>= 1x pot) this street": large,
             "large bet, postflop": large & (street > 0),
             "3-bet+ pot (2+ preflop raises)": pf >= 2,
             "3-bet+ pot, preflop": (pf >= 2) & (street == 0),
             "3-bet+ pot, postflop": (pf >= 2) & (street > 0),
             "multiway (2+ opponents)": data["n_opponents"][idx] > 1,
             "heads-up": data["n_opponents"][idx] == 1,
             "late session (hand 50+)": hand >= 50,
             "early session (hand < 20)": (hand >= 0) & (hand < 20)}
    for s, nm in enumerate(("preflop", "flop", "turn", "river")):
        masks[f"street: {nm}"] = street == s
    for c, nm in enumerate(names):
        if nm.startswith("pop_"):
            label = f"opponent: population {nm[4:]}"
        elif nm in TYPE_LABELS:
            label = f"opponent: {TYPE_LABELS[nm]}"
        else:
            label = f"opponent: {nm}"
        masks[label] = code == c
    return {k: v & base for k, v in masks.items()}


def slice_report(data, idx, masks, variants):
    """Per slice and per variant ({name: per-row arrays}): rows, combo and class loss with
    their references (uniform over unblocked combos, board base rate of the class)."""
    out = {}
    for name, sel in masks.items():
        n = int(sel.sum())
        if n == 0:
            continue
        entry = {"n": n}
        for vn, a in variants.items():
            h = sel & a["has"]
            entry[vn] = {"combo_ce": float(a["combo_ce"][sel].mean()),
                         "class_ce": float(a["bucket_ce"][h].mean()) if h.any() else None}
        first = next(iter(variants.values()))
        h = sel & first["has"]
        entry["uniform_ce"] = float(first["uniform"][sel].mean())
        entry["class_base_ce"] = float(first["prior_ce"][h].mean()) if h.any() else None
        entry["n_class"] = int(h.sum())
        out[name] = entry
    return out


def format_slices(slices, variants):
    f = lambda v: "   -  " if v is None else f"{v:6.3f}"  # noqa: E731
    head = (f"{'slice':<36}{'rows':>8}{'uniform':>8} | combo: " + " ".join(f"{v[:9]:>9}" for v in variants)
            + f" | {'base rate':>9} class: " + " ".join(f"{v[:9]:>9}" for v in variants))
    lines = [head]
    for name, e in slices.items():
        flag = "  (few rows)" if e["n"] < 500 else ""
        lines.append(f"{name:<36}{e['n']:>8}{e['uniform_ce']:>8.3f} | {'':>7}"
                     + " ".join(f"{f(e[v]['combo_ce']):>9}" for v in variants)
                     + f" | {f(e['class_base_ce']):>9} {'':>6}"
                     + " ".join(f"{f(e[v]['class_ce']):>9}" for v in variants) + flag)
    return "\n".join(lines)


def add_phh_rows(data, args):
    """Self-play rows plus real-hand rows, with the loss weights `w` described above."""
    n = len(data["opp_combo"])
    data["w"] = np.ones(n, dtype=np.float32)
    data["line"] = np.full(n, -1, dtype=np.int8)
    data["site"] = np.full(n, -1, dtype=np.int8)
    if not args.phh_rows:
        return data
    import glob
    files = sorted(glob.glob(str(Path(args.phh_rows) / "rshard_*.npz")))
    if not files:
        raise SystemExit(f"no rshard_*.npz in {args.phh_rows}")
    parts = [np.load(f) for f in files]
    m = sum(len(p["opp_combo"]) for p in parts)
    phh = {k: np.concatenate([p[k] for p in parts]) if k in parts[0].files else np.full(m, -1, data[k].dtype)
           for k in data if k not in ("w",)}  # session number and opponent name are unknown for real hands
    phh["session"] = -1 - phh["session"].astype(np.int64)  # disjoint from self-play session ids
    keep = np.concatenate([p["keep"] for p in parts]).astype(np.float64)
    plur = phh["site"] == 6
    inv = 1.0 / keep
    total = args.phh_share / max(1e-9, 1 - args.phh_share) * n
    w = np.zeros(len(keep))
    for sel, share in ((~plur, args.phh_handhq_share), (plur, 1 - args.phh_handhq_share)):
        if sel.any():
            w[sel] = inv[sel] / inv[sel].sum() * share * total
    if not plur.any() or plur.all():  # one source only: it takes the whole real-hand weight
        w = inv / inv.sum() * total
    phh["w"] = w.astype(np.float32)
    print(f"real-hand rows: {len(keep):,} ({plur.sum():,} Pluribus), weight {w.sum():,.0f} vs self-play {n:,}",
          flush=True)
    out = {}
    for k in data:
        a, b = data[k], phh[k]
        out[k] = np.concatenate([a, b.astype(a.dtype) if a.dtype != b.dtype and k != "session" else b])
    return out


def baseline_eval(data, idx, baseline, chunk=2048):
    """Per-row losses of a shipped (numpy) range model on rows `idx`, defined as in
    `forward_losses`."""
    from nlhe.cards import CARD_IN_COMBO
    from nlhe.range_model import RangeModel
    model = RangeModel(baseline)
    cic = np.vstack([CARD_IN_COMBO, np.zeros((1, CARD_IN_COMBO.shape[1]), bool)])
    qq = QQ_AK_T.numpy()
    acc = {k: [] for k in ("combo_ce", "uniform", "bucket_ce", "prior_ce", "has", "p_strong", "p_qqak")}
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk]
        arrays = []
        for k in INPUTS:
            v = data[k][part]
            v = v.astype(np.int64) if k == "cards" else (v.astype(np.float32) if v.dtype == np.float16 else v)
            arrays.append(v)
        logits = model.forward(*arrays)
        blocked = cic[data["cards"][part].astype(np.int64)].any(axis=1)
        logits = np.where(blocked, -np.inf, logits)
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        y = data["opp_combo"][part].astype(np.int64)
        rows = np.arange(len(part))
        acc["combo_ce"].append(-np.log(np.maximum(p[rows, y], 1e-12)))
        acc["uniform"].append(np.log((~blocked).sum(1)))
        bk = data["buckets"][part]
        valid = bk != 255
        pb = np.stack([(p * (valid & (bk == c))).sum(1) for c in range(N_BUCKETS)], axis=1)
        prior = np.stack([(valid & (bk == c)).sum(1) for c in range(N_BUCKETS)], axis=1).astype(np.float64)
        label = bk[rows, y]
        has = label != 255
        lab = np.minimum(label, N_BUCKETS - 1).astype(np.int64)
        acc["bucket_ce"].append(-np.log(pb[rows, lab] / np.maximum(pb.sum(1), 1e-9) + 1e-9))
        acc["prior_ce"].append(-np.log(prior[rows, lab] / np.maximum(prior.sum(1), 1e-9) + 1e-9))
        acc["has"].append(has)
        acc["p_strong"].append(pb[:, 2:].sum(1) / np.maximum(1e-12, pb.sum(1)))
        acc["p_qqak"].append((p * qq).sum(1))
    out = {k: np.concatenate(v) for k, v in acc.items()}
    out["ce"] = out["combo_ce"]
    return out


def compare_baseline(data, idx, ev, base):
    """Self-play test loss against the baseline model (`base` from `baseline_eval`, or None),
    and tracked-line shares on real hands."""
    a = ev["arrays"]
    sp = data["site"][idx] < 0
    text, out = [], {}
    if base is not None:
        out["self_play_combo_ce"] = {"new": float(a["combo_ce"][sp].mean()), "baseline": float(base["ce"][sp].mean()),
                                     "rows": int(sp.sum())}
        text.append(f"self-play test combo loss: new {out['self_play_combo_ce']['new']:.4f}, baseline "
                    f"{out['self_play_combo_ce']['baseline']:.4f} ({int(sp.sum()):,} rows)")
    line = data["line"][idx]
    site = data["site"][idx]
    for k, name, pred, actual, bkey in ((0, "deep preflop 4-bet: QQ+/AK", a.get("p_qqak"), a.get("is_qqak"), "p_qqak"),
                                        (1, "river third barrel: two pair or better", a["p_strong"], a["strong"], "p_strong")):
        for src, sm in (("Pluribus", site == 6), ("HandHQ", (site >= 0) & (site < 6))):
            m = (line == k) & sm
            if pred is None or not m.any():
                continue
            row = {"rows": int(m.sum()), "actual": float(actual[m].mean()), "new": float(pred[m].mean())}
            if base is not None:
                row["baseline"] = float(base[bkey][m].mean())
            out[f"{name}, {src}"] = row
            text.append(f"{name}, {src} ({row['rows']:,} test rows): actual {row['actual']:.0%}, new {row['new']:.0%}"
                        + (f", baseline {row['baseline']:.0%}" if "baseline" in row else ""))
    out["text"] = text
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(HOLDEM / "bot" / "models" / "policy.npz"))
    ap.add_argument("--pool", default="", help="comma-separated earlier policies for opponents")
    ap.add_argument("--decisions", type=int, default=900000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bucket-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-ablation", action="store_true", help="skip the no-memory model")
    ap.add_argument("--phh-rows", default=None, help="directory of rshard_*.npz from phh_data.py --range-rows")
    ap.add_argument("--phh-share", type=float, default=0.25, help="share of the loss weight on real-hand rows")
    ap.add_argument("--phh-handhq-share", type=float, default=0.5,
                    help="share of the real-hand weight on HandHQ rows (the rest on Pluribus)")
    ap.add_argument("--baseline", default=None, help="range model .npz to compare on the same test rows")
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--format", choices=("hu", "6max", "both"), default="both",
                    help="hu: heads-up sessions only; 6max: multiway only, mostly six-handed; both: 60%% heads-up")
    ap.add_argument("--population", action="store_true", help="rule-bot seats are field/population.py archetypes")
    ap.add_argument("--pop-weights", default=None, help="archetype weights, e.g. nit=0.4,reg=0.2")
    ap.add_argument("--agent-bots", default=None, help="field/ bot modules, e.g. ehs_bot,exploit_bot,sim_bot=0.2")
    ap.add_argument("--agent-share", type=float, default=0.0, help="share of population seats the agent bots take")
    ap.add_argument("--style-share", type=float, default=0.0,
                    help="with --population: share of rule-bot seats that are the style/SDK bots")
    ap.add_argument("--mix-pool", type=float, default=None, help="chance a population seat is a past checkpoint")
    ap.add_argument("--tilt-extreme", type=float, default=None, help="share of extreme tilted checkpoints")
    ap.add_argument("--freezeout", type=float, default=None, help="share of freezeout sessions")
    ap.add_argument("--freezeout-level-hands", type=int, default=None)
    ap.add_argument("--deep-share", type=float, default=None, help="share of sessions at ~100 bb depth")
    ap.add_argument("--tables", type=int, default=None,
                    help="tables per worker (default 160); fewer tables play each session longer")
    ap.add_argument("--p-self", type=float, default=None)
    ap.add_argument("--p-pool", type=float, default=None)
    ap.add_argument("--p-six", type=float, default=None, help="chance a multiway session has six seats")
    ap.add_argument("--policy-range-model", default=None, help="range model the policy reads while generating")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.time()
    policy = Path(args.policy).read_bytes()
    pool = [policy] + [Path(p).read_bytes() for p in args.pool.split(",") if p]
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    cfg = build_cfg(args)
    data, names = generate(policy, pool, args.decisions, args.workers, args.seed, cfg)
    gen_s = time.time() - t0
    print(f"{len(data['opp_combo'])} rows in {gen_s:.0f} s ({args.decisions / gen_s:.0f} decisions/s "
          f"requested, {args.workers} workers)", flush=True)
    data = add_phh_rows(data, args)

    sessions = np.unique(data["session"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(sessions)
    n = len(sessions)
    part = {s: (0 if i < 0.8 * n else (1 if i < 0.9 * n else 2)) for i, s in enumerate(sessions)}
    which = np.array([part[s] for s in data["session"]])
    splits = {"train": np.flatnonzero(which == 0), "val": np.flatnonzero(which == 1),
              "test": np.flatnonzero(which == 2)}
    print({k: len(v) for k, v in splits.items()}, flush=True)

    result = {"policy": args.policy, "rows": int(len(data["opp_combo"])), "models": {},
              "generation": {"cfg": {k: v for k, v in cfg.items() if k != "range_model"},
                             "decisions": args.decisions, "workers": args.workers, "seconds": round(gen_s, 1)},
              "opp_names": names}
    base = baseline_eval(data, splits["test"], args.baseline) if args.baseline else None
    for use_memory in ((True,) if args.no_ablation else (True, False)):
        name = "memory" if use_memory else "no_memory"
        model, cic = train(data, splits, device, use_memory, args.epochs, args.batch, args.lr,
                           args.seed, args.bucket_weight)
        ev = evaluate(model, data, splits["test"], device, use_memory, cic, detail=True)
        lines, strong = report(data, splits["test"], ev)
        result["models"][name] = {"breakdown": lines, "strong_action": strong}
        if use_memory:
            # Select the range model on validation sessions; reserve test sessions
            # for reporting rather than choosing which model PPO will receive.
            val_ev = evaluate(model, data, splits["val"], device, use_memory, cic, detail=True)
            val_base = baseline_eval(data, splits["val"], args.baseline) if args.baseline else None
            result["models"][name]["selection"] = compare_baseline(data, splits["val"], val_ev, val_base)
            result["models"][name]["comparison"] = compare_baseline(data, splits["test"], ev, base)
            hidden = evaluate(model, data, splits["test"], device, False, cic, detail=True)["arrays"]
            variants = {"new": ev["arrays"], "new, no memory": hidden}
            if base is not None:
                variants["baseline"] = base
            masks = slice_masks(data, splits["test"], names)
            slices = slice_report(data, splits["test"], masks, variants)
            text = format_slices(slices, variants)
            result["slices"] = slices
            (out / "slice_report.txt").write_text(text + "\n")
            (out / "slice_report.json").write_text(json.dumps({"slices": slices, "opp_names": names}, indent=2))
            print("\nslice report (test split, self-play rows; cross-entropy in nats, lower is better):\n" + text)
            for line in result["models"][name]["comparison"]["text"]:
                print("  " + line)
        export_range_npz(model.cpu(), out / f"range_{name}.npz")
        print(f"\n{name}:")
        for g, v in lines.items():
            print(f"  {g:>12}: combo {v['combo_ce']} (uniform {v['uniform_ce']}) | class "
                  f"{v['class_ce']} (base {v['class_base_ce']}) | 50% set {v['set50']} combos "
                  f"holds the hand {v['coverage50']:.0%} | 80% set {v['set80']} holds "
                  f"{v['coverage80']:.0%}  (n={v['n']})")
        for g, v in strong.items():
            print(f"  {g}: predicted two pair+ {v['predicted_two_pair_plus']:.1%}, actual "
                  f"{v['actual_two_pair_plus']:.1%} (n={v['n']})")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
