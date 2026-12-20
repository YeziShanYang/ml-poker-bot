# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Distill the current policy into the hand-query network.

1. Rollout workers play with the teacher policy (the shipped transformer, with its
   range reads and the usual mix of self-play, tilted checkpoints and rule bots) and
   store, for each decision, the hand-query inputs and the teacher's full action
   distribution (`selfplay.rollout` with record_query).
2. Split by session into train, validation and test.
3. Train the student to match the teacher's distribution (cross-entropy against the
   teacher's probabilities over legal actions) and to predict the hand's return.
   Both hand heads are trained on the same data and budget: cross-attention to the
   public tokens ("attn") and a late-fusion MLP ("mlp").
4. Report held-out agreement: KL(teacher || student), total-variation distance and
   how often the most likely action matches, by street.

    python training/train_query.py --decisions 1500000 --out training/runs/query_v1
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

from training.model_torch import HandQueryPolicy, export_query_npz  # noqa: E402
from training.selfplay import rollout  # noqa: E402

INPUTS = ("board", "pub", "actions", "action_valid", "hand_cards", "hand_feats")


def generate(teacher, pool, range_model, decisions, workers, seed):
    cfg = {"tables": 160, "record_query": True, "range_model": range_model, "tilt": True}
    rng = np.random.default_rng(seed)
    jobs = [(teacher, pool, int(rng.integers(2**31)), decisions // workers, cfg) for _ in range(workers)]
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(rollout, jobs)
    data = {}
    for k in ("actions", "action_valid", "mask", "ret", "street"):
        data[k] = np.concatenate([r[0][k] for r in results])
    for k in results[0][0]["query"]:
        data[k] = np.concatenate([r[0]["query"][k] for r in results])
    return data


READ_DROPOUT = 0.3  # share of training rows whose range read is hidden


def to_device(data, idx, device, rng=None):
    out = {}
    for k in INPUTS + ("mask", "teacher", "ret"):
        v = data[k][idx]
        if k == "hand_feats" and rng is not None:
            # Hide the read on some rows (slot back to equity vs a random hand, flag 0) so
            # the network also plays without one, as when it models an opponent's past
            # decisions for range estimation.
            v = v.copy()
            hide = rng.random(len(v)) < READ_DROPOUT
            v[hide, 12] = v[hide, 1]
            v[hide, 13] = 0.0
            v[hide, 14] = 0.0
        if v.dtype == np.float16:
            v = v.astype(np.float32)
        if k in ("board", "hand_cards"):
            v = v.astype(np.int64)
        out[k] = torch.as_tensor(v, device=device)
    return out


def losses(model, b):
    logits, value = model(*(b[k] for k in INPUTS))
    logits = logits.masked_fill(~b["mask"], -1e9)
    logp = Fn.log_softmax(logits, -1)
    t = b["teacher"]
    ce = -(t * logp).sum(-1)
    kl = (t * (torch.log(t.clamp(min=1e-9)) - logp)).masked_fill(t <= 0, 0).sum(-1)
    p = logp.exp()
    tv = 0.5 * (p - t).abs().sum(-1)
    agree = (p.argmax(-1) == t.argmax(-1)).float()
    vl = Fn.smooth_l1_loss(value, b["ret"], reduction="none")
    return ce, kl, tv, agree, vl


@torch.no_grad()
def evaluate(model, data, idx, device, chunk=8192):
    model.eval()
    acc = {k: [] for k in ("kl", "tv", "agree", "vl")}
    for s in range(0, len(idx), chunk):
        _, kl, tv, agree, vl = losses(model, to_device(data, idx[s:s + chunk], device))
        for k, v in zip(("kl", "tv", "agree", "vl"), (kl, tv, agree, vl)):
            acc[k].append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in acc.items()}


def train(data, splits, device, head, epochs, batch, lr, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HandQueryPolicy(hand_head=head).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(splits["train"]) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    best, best_state = float("inf"), None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(splits["train"])
        for start in range(0, len(order) - batch + 1, batch):
            ce, _, _, _, vl = losses(model, to_device(data, order[start:start + batch], device, rng))
            loss = ce.mean() + 0.5 * vl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val = evaluate(model, data, splits["val"], device)
        print(f"  {head} epoch {epoch}: val KL {val['kl'].mean():.4f} TV {val['tv'].mean():.4f} "
              f"top-1 agreement {val['agree'].mean():.3f} value loss {val['vl'].mean():.4f}", flush=True)
        if val["kl"].mean() < best:
            best = val["kl"].mean()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(HOLDEM / "bot" / "models" / "policy.npz"))
    ap.add_argument("--range-model", default=str(HOLDEM / "bot" / "models" / "range.npz"))
    ap.add_argument("--pool", default="", help="comma-separated earlier policies used as opponents")
    ap.add_argument("--decisions", type=int, default=1500000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--heads", default="attn,mlp")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    teacher = Path(args.teacher).read_bytes()
    pool = [teacher] + [Path(p).read_bytes() for p in args.pool.split(",") if p]
    range_model = Path(args.range_model).read_bytes() if args.range_model else None

    t0 = time.time()
    data = generate(teacher, pool, range_model, args.decisions, args.workers, args.seed)
    print(f"{len(data['teacher'])} decisions in {time.time() - t0:.0f} s", flush=True)
    sessions = np.unique(data["session"])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(sessions)
    n = len(sessions)
    part = {s: (0 if i < 0.8 * n else (1 if i < 0.9 * n else 2)) for i, s in enumerate(sessions)}
    which = np.array([part[s] for s in data["session"]])
    splits = {"train": np.flatnonzero(which == 0), "val": np.flatnonzero(which == 1),
              "test": np.flatnonzero(which == 2)}
    print({k: len(v) for k, v in splits.items()}, flush=True)

    report = {"teacher": args.teacher, "decisions": int(len(data["teacher"])), "models": {}}
    for head in args.heads.split(","):
        model = train(data, splits, device, head, args.epochs, args.batch, args.lr, args.seed)
        test = evaluate(model, data, splits["test"], device)
        street = data["street"][splits["test"]]
        params = sum(p.numel() for p in model.parameters())
        rows = {"all": slice(None)}
        rows.update({nm: street == s for s, nm in enumerate(("preflop", "flop", "turn", "river"))})
        res = {nm: {"kl": round(float(test["kl"][sel].mean()), 4),
                    "tv": round(float(test["tv"][sel].mean()), 4),
                    "top1": round(float(test["agree"][sel].mean()), 3)} for nm, sel in rows.items()}
        report["models"][head] = {"params": int(params), "test": res}
        export_query_npz(model.cpu(), out / f"query_{head}.npz")
        print(f"\n{head} ({params} parameters), held-out:")
        for nm, r in res.items():
            print(f"  {nm:>8}: KL {r['kl']:.4f}  TV {r['tv']:.4f}  top-1 agreement {r['top1']:.1%}")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
