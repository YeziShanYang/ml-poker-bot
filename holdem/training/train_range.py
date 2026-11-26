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

    python holdem/training/train_range.py --policy holdem/bot/models/policy.npz \
        --decisions 900000 --out holdem/training/runs/range_v2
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


def generate(policy_bytes, pool, decisions, workers, seed):
    cfg = {"tables": 160, "p_self": 0.3, "p_pool": 0.5, "p_heads_up": 0.6, "tilt": True,
           "record_range": True, "session_hands": (40, 200)}
    rng = np.random.default_rng(seed)
    jobs = [(policy_bytes, pool, int(rng.integers(2**31)), decisions // workers, cfg)
            for _ in range(workers)]
    with mp.get_context("spawn").Pool(workers) as p:
        results = p.map(rollout, jobs)
    keys = results[0][0]["range"].keys()
    return {k: np.concatenate([r[0]["range"][k] for r in results]) for k in keys}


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
    phh = {k: np.concatenate([p[k] for p in parts]) for k in data if k not in ("w",)}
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


def compare_baseline(data, idx, ev, baseline):
    """Self-play test loss against the baseline model, and tracked-line shares on real hands."""
    a = ev["arrays"]
    sp = data["site"][idx] < 0
    text, out = [], {}
    base = None
    if baseline:
        from nlhe.cards import CARD_IN_COMBO
        from nlhe.range_model import RangeModel
        model = RangeModel(baseline)
        cic = np.vstack([CARD_IN_COMBO, np.zeros((1, CARD_IN_COMBO.shape[1]), bool)])
        ce, p_strong, p_qq = [], [], []
        for s in range(0, len(idx), 2048):
            part = idx[s:s + 2048]
            logits = model.forward(*(data[k][part].astype(np.int64) if k == "cards" else
                                     data[k][part].astype(np.float32) if data[k].dtype == np.float16 else
                                     data[k][part] for k in INPUTS))
            blocked = cic[data["cards"][part].astype(np.int64)].any(axis=1)
            logits = np.where(blocked, -np.inf, logits)
            logits -= logits.max(1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(1, keepdims=True)
            y = data["opp_combo"][part].astype(np.int64)
            ce.append(-np.log(np.maximum(p[np.arange(len(part)), y], 1e-12)))
            bk = data["buckets"][part]
            p_strong.append((p * ((bk >= 2) & (bk != 255))).sum(1) / np.maximum(1e-12, (p * (bk != 255)).sum(1)))
            p_qq.append((p * QQ_AK_T.numpy()).sum(1))
        base = {"ce": np.concatenate(ce), "p_strong": np.concatenate(p_strong), "p_qqak": np.concatenate(p_qq)}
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
    data = generate(policy, pool, args.decisions, args.workers, args.seed)
    print(f"{len(data['opp_combo'])} rows in {time.time() - t0:.0f} s", flush=True)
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

    result = {"policy": args.policy, "rows": int(len(data["opp_combo"])), "models": {}}
    for use_memory in ((True,) if args.no_ablation else (True, False)):
        name = "memory" if use_memory else "no_memory"
        model, cic = train(data, splits, device, use_memory, args.epochs, args.batch, args.lr,
                           args.seed, args.bucket_weight)
        ev = evaluate(model, data, splits["test"], device, use_memory, cic, detail=True)
        lines, strong = report(data, splits["test"], ev)
        result["models"][name] = {"breakdown": lines, "strong_action": strong}
        if use_memory:
            result["models"][name]["comparison"] = compare_baseline(data, splits["test"], ev, args.baseline)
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
