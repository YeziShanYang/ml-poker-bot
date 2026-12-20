# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Distill a policy into a new architecture before PPO.

A model with a different architecture (opponent tokens, a candidate-action head, a
different width) starts from an existing policy instead of from scratch:

1. Rollout workers play the training tables with the teacher as the learner, using
   the same table flags as `ppo.py` (`ppo.add_rollout_args`), and keep the learner's
   model inputs for every decision of a finished hand.
2. The teacher's action distribution and value are computed on those inputs (NumPy,
   the inference code path). The teacher reads only the leading state columns it was
   trained on, so it can be an older policy.
3. The student starts from the teacher's weights where shapes allow
   (`model_torch.load_widened`), then trains to minimize KL(teacher || student) over
   legal actions plus a value-regression term toward the teacher's value.
4. Held-out decisions (a random 5%) report KL, total-variation distance and how often
   the most likely action matches, by street.

The student is written as <out>/student.npz for `ppo.py --init-from` with the same
architecture flags. A teacher trained with the all-in rule (`ppo.py --allin-rule`) plays
the rollouts with it, its targets use the same masks, and the student keeps the rule.

    python training/distill.py --teacher bot/models/policy.npz \
        --range-model bot/models/range.npz --seat-tokens --cand-head \
        --decisions 2000000 --workers 32 --out training/runs/distill_hu --p-heads-up 1.0 ...
"""

import argparse
import io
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

from nlhe.transformer import Transformer, masked_softmax  # noqa: E402
from training.model_torch import PolicyTransformer, export_policy, load_widened, npz_state_dict  # noqa: E402
from training.ppo import add_rollout_args, parse_weights, rollout_cfg  # noqa: E402
from training.selfplay import rollout  # noqa: E402

INPUTS = ("cards", "numeric", "actions", "action_valid")
STREETS = ("preflop", "flop", "turn", "river")


def generate(args, teacher_bytes, pool):
    """Learner decisions from rollouts with the teacher: the model inputs, legal masks
    and streets, concatenated over workers."""
    range_bytes = Path(args.range_model).read_bytes() if args.range_model else None
    cfg = rollout_cfg(args, range_bytes, None, None, parse_weights(args.pop_weights),
                      parse_weights(args.agent_bots))
    cfg["privileged"] = False
    rng = np.random.default_rng(args.seed)
    per_worker = args.decisions // args.workers
    jobs = [(teacher_bytes, pool, int(rng.integers(2**31)), per_worker, cfg) for _ in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as p:
        results = p.map(rollout, jobs)
    keep = INPUTS + ("mask", "street", "players")
    return {k: np.concatenate([r[0][k] for r in results]) for k in keep}


def teacher_targets(teacher, data, chunk=4096):
    """(probabilities over the student's actions, value) from the teacher's NumPy forward."""
    n = len(data["street"])
    n_actions = data["mask"].shape[1]
    probs = np.zeros((n, n_actions), dtype=np.float32)
    values = np.zeros(n, dtype=np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        logits, value = teacher.forward(data["cards"][sl].astype(np.int64), data["numeric"][sl],
                                        data["actions"][sl].astype(np.float32), data["action_valid"][sl])
        p = masked_softmax(logits, data["mask"][sl])
        probs[sl, :p.shape[1]] = p
        values[sl] = value
    return probs, values


def batch(data, idx, device):
    out = {
        "cards": torch.as_tensor(data["cards"][idx].astype(np.int64), device=device),
        "numeric": torch.as_tensor(data["numeric"][idx], device=device),
        "actions": torch.as_tensor(data["actions"][idx].astype(np.float32), device=device),
        "action_valid": torch.as_tensor(data["action_valid"][idx], device=device),
        "mask": torch.as_tensor(data["mask"][idx], device=device),
        "probs": torch.as_tensor(data["probs"][idx], device=device),
        "value": torch.as_tensor(data["value"][idx], device=device),
    }
    return out


def losses(model, b):
    logits, value = model(b["cards"], b["numeric"], b["actions"], b["action_valid"])
    logits = logits.masked_fill(~b["mask"], -1e9)
    logq = Fn.log_softmax(logits, dim=-1)
    p = b["probs"]
    kl = (p * (torch.log(p.clamp_min(1e-12)) - logq)).masked_fill(~b["mask"], 0.0).sum(-1)
    return kl, Fn.smooth_l1_loss(value, b["value"], reduction="none"), logq


@torch.no_grad()
def evaluate(model, data, idx, device, chunk=8192):
    """KL, total variation, top-action agreement and value error on `idx`, overall and by street."""
    model.eval()
    rows = {"kl": [], "tv": [], "top": [], "vl": []}
    for s in range(0, len(idx), chunk):
        b = batch(data, idx[s:s + chunk], device)
        kl, vl, logq = losses(model, b)
        q = logq.exp()
        rows["kl"].append(kl.cpu().numpy())
        rows["tv"].append((0.5 * (q - b["probs"]).abs().masked_fill(~b["mask"], 0.0).sum(-1)).cpu().numpy())
        rows["top"].append((q.argmax(-1) == b["probs"].argmax(-1)).float().cpu().numpy())
        rows["vl"].append(vl.cpu().numpy())
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    street = data["street"][idx]
    report = {"all": {k: float(v.mean()) for k, v in rows.items()}, "n": int(len(idx))}
    for k, name in enumerate(STREETS):
        sel = street == k
        if sel.any():
            report[name] = {m: float(v[sel].mean()) for m, v in rows.items()} | {"n": int(sel.sum())}
    model.train()
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="policy .npz to copy")
    ap.add_argument("--pool-init", default=None, help="comma-separated earlier policies for pool seats")
    ap.add_argument("--decisions", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--n-actions", type=int, default=7)
    ap.add_argument("--seat-tokens", action="store_true")
    ap.add_argument("--cand-head", action="store_true")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--out", required=True)
    add_rollout_args(ap)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    teacher_bytes = Path(args.teacher).read_bytes()
    pool = [Path(f).read_bytes() for f in args.pool_init.split(",")] if args.pool_init else []
    t0 = time.time()
    data = generate(args, teacher_bytes, pool)
    t1 = time.time()
    teacher = Transformer(io.BytesIO(teacher_bytes))
    data["probs"], data["value"] = teacher_targets(teacher, data)
    n = len(data["street"])
    print(f"{n:,} decisions in {t1 - t0:.0f}s; teacher targets in {time.time() - t1:.0f}s", flush=True)

    model = PolicyTransformer(d=args.d, heads=args.heads, layers=args.layers, ff=args.ff,
                              n_actions=args.n_actions, seat_tokens=args.seat_tokens,
                              cand_head=args.cand_head).to(device)
    if teacher.allin_rule:  # the rollout masks and targets used the teacher's all-in rule; the student keeps it
        model.cfg["allin_rule"] = teacher.allin_rule
    teacher_state = npz_state_dict(io.BytesIO(teacher_bytes))
    teacher_state = {k: v for k, v in teacher_state.items() if not k.startswith("pval_")}
    same_arch = (teacher_state["card_emb.weight"].shape[1] == args.d
                 and sum(k.endswith("ln1.weight") for k in teacher_state) == args.layers)
    if same_arch:
        load_widened(model, teacher_state)

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    n_test = max(1, n // 20)
    test, train = order[:n_test], order[n_test:]
    report = {"decisions": n, "generate_s": round(t1 - t0, 1), "warm_start": same_arch,
              "start": evaluate(model, data, test, device), "epochs": []}
    print(f"start: {json.dumps(report['start']['all'])}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps), pct_start=0.05)
    best, best_state = None, None
    for epoch in range(args.epochs):
        perm = rng.permutation(train)
        te = time.time()
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            b = batch(data, perm[s:s + args.batch], device)
            kl, vl, _ = losses(model, b)
            loss = kl.mean() + args.value_weight * vl.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        ev = evaluate(model, data, test, device)
        report["epochs"].append(ev)
        print(f"epoch {epoch} ({time.time() - te:.0f}s): {json.dumps(ev['all'])}", flush=True)
        if best is None or ev["all"]["kl"] < best:
            best = ev["all"]["kl"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    export_policy(model, out / "student.npz")
    report["best_kl"] = best
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"student written to {out / 'student.npz'} (held-out KL {best:.4f})", flush=True)


if __name__ == "__main__":
    main()
