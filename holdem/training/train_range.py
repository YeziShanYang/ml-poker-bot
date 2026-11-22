"""Train the range transformer on simulated heads-up hands with known opponent cards.

1. Generate data with rollout workers: the policy plays heads-up sessions against
   itself, tilted copies of itself and rule bots, recording at each decision the
   opponent's actual cards and the match memory (`selfplay.rollout`, record_range).
2. Split by session (whole matches go to train or held-out), so no match leaks.
3. Train two models on the same data and budget: with match memory, and with the
   memory removed, to measure what the memory adds.
4. Report held-out cross-entropy (nats) against a uniform guess over the combos not
   blocked by our cards, by street, opponent type and memory length.

    python holdem/training/train_range.py --policy holdem/bot/models/policy.npz \
        --samples 640000 --out holdem/training/runs/range_v1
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
from training.selfplay import rollout  # noqa: E402

KEYS = ("cards", "numeric", "actions", "action_valid", "memory", "memory_valid", "opp_combo",
        "session", "opp_kind", "street")
KIND_NAMES = {0: "policy", 1: "tilted policy", 2: "checkpoint", 3: "rule bot"}


def generate(policy_bytes, pool, samples, workers, seed):
    cfg = {"tables": 160, "p_self": 0.3, "p_pool": 0.5, "p_heads_up": 1.0, "tilt": True,
           "record_range": True, "session_hands": (40, 200)}
    per = samples // workers
    rng = np.random.default_rng(seed)
    jobs = [(policy_bytes, pool, int(rng.integers(2**31)), per, cfg) for _ in range(workers)]
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(rollout, jobs)
    data = {k: np.concatenate([r[0][k] for r in results]) for k in KEYS}
    keep = data["opp_combo"] >= 0
    return {k: v[keep] for k, v in data.items()}


def to_torch(data, idx, device, use_memory=True):
    out = {
        "cards": torch.as_tensor(data["cards"][idx].astype(np.int64), device=device),
        "numeric": torch.as_tensor(data["numeric"][idx], device=device),
        "actions": torch.as_tensor(data["actions"][idx].astype(np.float32), device=device),
        "action_valid": torch.as_tensor(data["action_valid"][idx], device=device),
        "memory": torch.as_tensor(data["memory"][idx].astype(np.float32), device=device),
        "memory_valid": torch.as_tensor(data["memory_valid"][idx], device=device),
        "y": torch.as_tensor(data["opp_combo"][idx].astype(np.int64), device=device),
    }
    if not use_memory:
        out["memory_valid"] = torch.zeros_like(out["memory_valid"])
    return out


def blocked(cards, card_in_combo):
    """(B, 1326) bool: canonical combos that use one of our canonical cards."""
    return card_in_combo[cards].any(dim=1)


def losses(model, batch, card_in_combo):
    logits = model(batch["cards"], batch["numeric"], batch["actions"], batch["action_valid"],
                   batch["memory"], batch["memory_valid"])
    mask = blocked(batch["cards"], card_in_combo)
    logits = logits.masked_fill(mask, -1e9)
    ce = Fn.cross_entropy(logits, batch["y"], reduction="none")
    uniform = torch.log((~mask).sum(dim=1).float())
    return ce, uniform


def train(data, train_idx, test_idx, device, use_memory, epochs, batch_size, lr, seed):
    torch.manual_seed(seed)
    model = RangeTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    cic = torch.as_tensor(np.vstack([CARD_IN_COMBO, np.zeros((1, CARD_IN_COMBO.shape[1]), bool)]),
                          device=device)
    steps = epochs * (len(train_idx) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    rng = np.random.default_rng(seed)
    test = to_torch(data, test_idx, device, use_memory)
    history = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        total, n = 0.0, 0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            b = to_torch(data, order[start:start + batch_size], device, use_memory)
            ce, _ = losses(model, b, cic)
            loss = ce.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * batch_size
            n += batch_size
        ce_test, uniform = evaluate(model, test, cic)
        history.append({"epoch": epoch, "train_ce": total / n, "test_ce": float(ce_test.mean()),
                        "uniform": float(uniform.mean())})
        print(f"  {'memory' if use_memory else 'no memory'} epoch {epoch}: train {total / n:.4f} "
              f"held-out {ce_test.mean():.4f} (uniform {uniform.mean():.4f})", flush=True)
    return model, history, cic


@torch.no_grad()
def evaluate(model, test, cic, chunk=4096):
    model.eval()
    ces, unis = [], []
    n = len(test["y"])
    for s in range(0, n, chunk):
        part = {k: v[s:s + chunk] for k, v in test.items()}
        ce, uni = losses(model, part, cic)
        ces.append(ce.cpu())
        unis.append(uni.cpu())
    return torch.cat(ces).numpy(), torch.cat(unis).numpy()


def breakdown(data, test_idx, ce, uniform):
    out = {}
    street = data["street"][test_idx]
    kind = data["opp_kind"][test_idx]
    mem = data["memory_valid"][test_idx].sum(axis=1)
    groups = {f"street {s}": street == s for s in range(4)}
    groups.update({f"vs {KIND_NAMES[k]}": kind == k for k in KIND_NAMES})
    groups.update({"memory 0": mem == 0, "memory 1-7": (mem >= 1) & (mem <= 7),
                   "memory 8-23": (mem >= 8) & (mem <= 23), "memory 24": mem == 24})
    for name, sel in groups.items():
        if sel.sum():
            out[name] = {"n": int(sel.sum()), "ce": round(float(ce[sel].mean()), 4),
                         "uniform": round(float(uniform[sel].mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(HOLDEM / "bot" / "models" / "policy.npz"))
    ap.add_argument("--pool", default="", help="comma-separated earlier policy files for opponents")
    ap.add_argument("--samples", type=int, default=640000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None, help="reuse a saved dataset (.npz) instead of generating")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.time()
    if args.data:
        loaded = np.load(args.data)
        data = {k: loaded[k] for k in KEYS}
    else:
        policy = Path(args.policy).read_bytes()
        pool = [policy] + [Path(p).read_bytes() for p in args.pool.split(",") if p]
        data = generate(policy, pool, args.samples, args.workers, args.seed)
        np.savez(out / "data.npz", **data)
    print(f"{len(data['opp_combo'])} decisions in {time.time() - t0:.0f} s", flush=True)

    sessions = np.unique(data["session"])
    rng = np.random.default_rng(args.seed)
    held = set(rng.choice(sessions, size=max(1, len(sessions) // 10), replace=False).tolist())
    is_test = np.array([s in held for s in data["session"]])
    train_idx, test_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    print(f"train {len(train_idx)} / held-out {len(test_idx)} decisions "
          f"({len(sessions) - len(held)} / {len(held)} sessions)", flush=True)

    report = {"policy": args.policy, "samples": int(len(data["opp_combo"])), "models": {}}
    for use_memory in (True, False):
        model, history, cic = train(data, train_idx, test_idx, device, use_memory, args.epochs,
                                    args.batch, args.lr, args.seed)
        test = to_torch(data, test_idx, device, use_memory)
        ce, uniform = evaluate(model, test, cic)
        name = "memory" if use_memory else "no_memory"
        report["models"][name] = {"history": history, "held_out_ce": round(float(ce.mean()), 4),
                                  "uniform_ce": round(float(uniform.mean()), 4),
                                  "breakdown": breakdown(data, test_idx, ce, uniform)}
        export_range_npz(model.cpu(), out / f"range_{name}.npz")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    for name, m in report["models"].items():
        print(f"{name}: held-out {m['held_out_ce']} nats vs uniform {m['uniform_ce']}")
        for g, v in m["breakdown"].items():
            print(f"   {g:>14}: {v['ce']:.3f} (uniform {v['uniform']:.3f}, n={v['n']})")


if __name__ == "__main__":
    main()
