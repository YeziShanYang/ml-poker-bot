# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""v7 training: init, distill, ppo (`--format hu`, the default, or `6max`; separate models).

    init     a V7Net with the public trunk loaded from a trained opponent model and a fresh
             policy trunk (`--pub`); writes OUT/init.pt and OUT/init.npz.
    distill  rollouts in which a v6 policy (the teacher) plays the training mix; each of its
             decisions is stored with v7's inputs, its action probabilities and the match
             objective's returns. The policy trunk learns the teacher's mix and the value head
             the returns, and Phi is refit to the teacher's episodes (OUT/objective.json).
             The standing decision for a new architecture: start from the best existing policy.
    ppo      PPO on the match objective with the card-prediction loss: rollout workers play with
             the current weights (`v7_rollout`), the learner runs clipped-PPO epochs on the
             policy and value heads, and predicting each opponent's actual combo from the public
             trunk (simulated hands from the rollouts, and recorded real hands with every hole
             card from `--real`, whose per-hand encoder states are computed with gradient) keeps
             the public trunk grounded. Snapshots join the opponent pool every `--snapshot`
             iterations; checkpoints resume.

Rollout flags are `ppo.py`'s (`add_rollout_args`). Heads-up: every session is a heads-up
freezeout. 6-max: every session is a tournament table (`training/tourney.py`, `v7_rollout`
notes), up to five opponents are read per decision, the objective is `tourney.SixMaxTourney`
(`--objective`, e.g. `tourney.py fit`'s tourney.json), final tables draw their carried stacks
from `--finals` (fit's finals.json), and the potential's corrections can be refit from the
training episodes every `--refit-every` PPO iterations.
"""

import argparse
import json
import multiprocessing as mp
import os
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
from nlhe.actions import N_ACTIONS  # noqa: E402
from nlhe.features import Tables  # noqa: E402
from nlhe.opponent_model import spectator_buckets  # noqa: E402
from nlhe.v7 import preflop_strength  # noqa: E402
from training import objective as OBJ  # noqa: E402
from training import tourney  # noqa: E402,F401  (registers the 6-max objective with OBJ.from_dict)
from training import v7_net  # noqa: E402
from training.ppo import (action_mix, add_rollout_args, anchor_range_models, bot_weights, check_clone_bots,  # noqa: E402
                          draw_pool, parse_adaptive, parse_anchors, parse_weights, rollout_cfg, summarize_stats,
                          update_balance)
from training.selfplay import SEAT_HANDS, update_bot_ema  # noqa: E402
from training.v7_rollout import rollout  # noqa: E402

TABLES = HOLDEM / "bot" / "models" / "tables.npz"
MATCH_PREFIX = "match:"


# ---------------------------------------------------------------- data

def to_tensors(data, device, keys):
    out = {}
    for k in keys:
        if k not in data:
            continue
        v = data[k]
        if k == "buckets":
            pass  # kept as uint8 (1,326 per decision); the card loss widens the rows it uses
        elif k in ("cards", "pub_cards", "hero_s", "tslot", "act", "combo_s"):
            v = v.astype(np.int64)
        elif v.dtype in (np.float16, np.float64):
            v = v.astype(np.float32)
        out[k] = torch.as_tensor(np.ascontiguousarray(v), device=device)
    return out


class CardLoss:
    """Combo cross-entropy of the public trunk's range for the opponent's actual cards: on stored
    rollout decisions (`sim`) and on recorded real hands (`real`)."""

    def __init__(self, device, real_path=None, real_seed=4200, exclude=(), max_rows=None, groups=8, rows=48,
                 holdout_bots=8):
        self.device = device
        self.holdout_bots = int(holdout_bots)
        self.strength = preflop_strength(Tables(TABLES))
        self.feats = v7_net.ComboFeatures(self.strength).to(device)
        cic = np.vstack([C.CARD_IN_COMBO, np.zeros((1, C.N_COMBOS), bool)])
        self.cic = torch.as_tensor(cic, device=device)
        self.real = None
        self.groups, self.rows = groups, rows
        if real_path:
            self._load_real(real_path, real_seed, set(exclude))

    def _load_real(self, path, seed, exclude):
        from training.train_opponent import Batcher, Groups, group_weights, real_splits
        z = np.load(path, allow_pickle=False)
        rows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
        hands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
        info = json.loads(str(z["info"]))
        RG = Groups(rows, hands)
        splits, hold = real_splits(RG, info, seed, self.holdout_bots)
        names = info["bots"]
        gbot = np.array([RG.rows["bot"][RG.rows_of[g][0]] if len(RG.rows_of[g]) else -1 for g in range(RG.n)])
        train = np.array([g for g in splits["train"] if gbot[g] < 0 or names[int(gbot[g])] not in exclude],
                         dtype=np.int64)
        if not len(train):
            return
        self.real = {"G": RG, "train": train, "weights": group_weights(RG, train, cap_bots=True),
                     "batcher": Batcher(RG, self.device, self.strength),
                     "held_out_bots": sorted({names[h] for h in hold} | (exclude & set(names)))}

    def sim_loss(self, net, zs, present, data, idx, max_rows=64):
        """Mean combo cross-entropy over up to `max_rows` stored decisions of `idx` whose opponent's
        combo is known, from the z the policy forward already computed."""
        combo = data["combo_s"][idx]
        ok = present & (combo >= 0)
        if not ok.any():
            return None
        bi, si = torch.nonzero(ok, as_tuple=True)
        if len(bi) > max_rows:
            pick = torch.randperm(len(bi), device=bi.device)[:max_rows]
            bi, si = bi[pick], si[pick]
        rows = idx[bi]
        cards = data["pub_cards"][rows]
        buckets = data["buckets"][rows].long() if "buckets" in data else torch.as_tensor(
            np.stack([spectator_buckets(c) for c in cards.cpu().numpy()]).astype(np.int64), device=cards.device)
        logits = v7_net.pub_combo_logits(net.pub, zs[bi, si], self.feats(cards, buckets))
        blocked = self.cic[cards].any(dim=1) | self.cic[data["hero_s"][rows]].any(dim=1)
        logp = Fn.log_softmax(logits.masked_fill(blocked, -1e9), dim=-1)
        return -logp.gather(1, combo[bi, si][:, None])[:, 0].mean()

    def real_loss(self, net, rng):
        if self.real is None:
            return None
        from training.train_opponent import BUCKET_WEIGHT, combo_losses
        R = self.real
        gs = rng.choice(R["train"], min(self.groups, len(R["train"])), replace=False, p=R["weights"])
        b_ = R["batcher"]
        rec, keep, rows, start, end, hid = b_.build(gs, rng, self.rows, 0.15, 0.2, 0.3)
        b = b_.row_tensors(rows)
        state, _ = b_.states(net.pub, rec, keep, start, end, hid, b)
        cf = b_.combo_feats(b["cards"], b["buckets"])
        logits, _ = net.pub(b["cards"], b["numeric"], b["actions"], b["action_valid"], b["target_flags"], b["target"],
                            state, cf)
        _, combo_ce, bucket_ce, has, _, known = combo_losses(logits, b, b_.cic)
        w = torch.where(b["direct"], torch.ones_like(combo_ce), torch.full_like(combo_ce, 0.5)) * known
        l_combo = (combo_ce * w).sum() / known.sum().clamp(min=1)
        l_bucket = (bucket_ce * has * w).sum() / has.sum().clamp(min=1)
        self.last_real_ce = float(combo_ce[known].mean().item()) if known.any() else float("nan")
        return l_combo + BUCKET_WEIGHT * l_bucket


def card_loss_from_args(args, device, split=None):
    exclude = ()
    if split and Path(split).exists():
        s = json.loads(Path(split).read_text())
        exclude = [s["names"][k] for k in s.get("heldout", []) if k in s.get("names", {})]
    return CardLoss(device, getattr(args, "real", None), getattr(args, "real_seed", 4200), exclude,
                    groups=getattr(args, "real_groups", 8), holdout_bots=getattr(args, "real_holdout_bots", 8))


# ---------------------------------------------------------------- PPO update

def ppo_update(net, opt, data, args, entropy_coef, cards, rng):
    """Clipped-PPO epochs over `data` plus the card-prediction losses (see the module notes)."""
    n = len(data["act"])
    adv = data["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    lengths = data["action_valid"].sum(1)
    parts = max(1, args.micro_batches)
    has_priv = "priv" in data
    stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "card_sim": 0.0, "card_real": 0.0, "steps": 0}
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=adv.device)
        epoch_kl, batches = 0.0, 0
        for start in range(0, n, args.minibatch):
            idx = perm[start:start + args.minibatch]
            if parts > 1:
                idx = idx[torch.argsort(lengths[idx], stable=True)]
            m = len(idx)
            opt.zero_grad()
            step = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "card_sim": 0.0}
            for i in torch.tensor_split(idx, min(parts, m)):
                w = len(i) / m
                inputs = [data[k][i] for k in v7_net.INPUTS]
                if has_priv:
                    logits, value, pvalue, zs, present = net(*inputs, priv=data["priv"][i], return_z=True)
                else:
                    logits, value, zs, present = net(*inputs, return_z=True)
                    pvalue = None
                logits = logits.masked_fill(~data["mask"][i], -1e9)
                logp_all = Fn.log_softmax(logits, dim=-1)
                logp = logp_all.gather(1, data["act"][i][:, None])[:, 0]
                ratio = torch.exp(logp - data["logp"][i])
                a = adv[i]
                pl = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vl = Fn.smooth_l1_loss(value, data["ret"][i])
                value_loss = vl + (Fn.smooth_l1_loss(pvalue, data["ret"][i]) if pvalue is not None else 0.0)
                p = logp_all.exp()
                ent = -(p * logp_all).masked_fill(~data["mask"][i], 0.0).sum(-1).mean()
                loss = pl + args.vf * value_loss - entropy_coef * ent
                if args.card_weight > 0:
                    lc = cards.sim_loss(net, zs, present, data, i)
                    if lc is not None:
                        loss = loss + args.card_weight * lc
                        step["card_sim"] += w * lc.item()
                (loss * w).backward()
                with torch.no_grad():
                    step["pl"] += w * pl.item()
                    step["vl"] += w * vl.item()
                    step["ent"] += w * ent.item()
                    step["kl"] += w * (data["logp"][i] - logp).mean().item()
                    step["clip"] += w * ((ratio - 1).abs() > args.clip).float().mean().item()
            if args.real_weight > 0:
                lr_ = cards.real_loss(net, rng)
                if lr_ is not None:
                    (args.real_weight * lr_).backward()
                    stats["card_real"] += cards.last_real_ce
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            for key, v in step.items():
                stats[key] += v
            stats["steps"] += 1
            epoch_kl += step["kl"]
            batches += 1
        if epoch_kl / max(1, batches) > args.target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: v / k for key, v in stats.items()}


def make_optimizer(net, lr, pub_scale):
    return torch.optim.Adam([{"params": net.pol.parameters(), "lr": lr, "scale": 1.0},
                             {"params": net.pub.parameters(), "lr": lr * pub_scale, "scale": pub_scale}], lr=lr)


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr * g.get("scale", 1.0)


def save_ck(path, net, opt, it, pool, objective, **state):
    torch.save({"model": net.state_dict(), "opt": opt.state_dict() if opt is not None else None, "iter": it,
                "pool": pool, "cfg": net.cfg, "objective": objective.to_dict(), **state}, path)


def load_ck(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = v7_net.build(ck["cfg"])
    net.load_state_dict(ck["model"])
    return net, ck


def match_results(stats):
    """{opponent key: [matches, wins]} from the rollout stats' match: entries."""
    out = {}
    for key, (n, wins, _, _) in stats.items():
        if key.startswith(MATCH_PREFIX):
            out[key[len(MATCH_PREFIX):]] = [n, wins]
    return out


def merge_stats(all_stats):
    merged = {}
    for st in all_stats:
        for key, vals in st.items():
            m = merged.setdefault(key, [0, 0.0, 0.0, 0])
            for j in range(4):
                m[j] += vals[j]
    return merged


def outcome_samples(outcomes):
    """[(state, seat, payoff)] from rollout outcomes: (stacks, bb, seat, payoff) heads-up, plus the
    table's tournament facts (advance, final, field chips, ...) at 6-max."""
    out = []
    for o in outcomes:
        st, bb, seat, y = o[:4]
        if len(o) > 4 and o[4]:
            t = dict(o[4])
            adv, final = int(t.pop("advance")), bool(t.pop("final"))
            state = OBJ.TourneyState(tuple(int(x) for x in st), int(bb), adv, final, t)
        else:
            state = OBJ.TourneyState(tuple(st), int(bb))
        out.append((state, int(seat), float(y)))
    return out


def load_finals(path):
    """Final-table starting stacks and levels for 6-max episodes (`tourney.py fit`'s finals.json)."""
    if not path or not Path(path).exists():
        return None
    return [(list(map(int, st)), int(lv)) for st, lv in json.loads(Path(path).read_text())]


# ---------------------------------------------------------------- commands

def cmd_init(args):
    torch.manual_seed(args.seed)
    net = v7_net.V7Net(d=args.d, heads=args.heads, layers=args.layers, ff=args.ff, head=args.head)
    if args.pub:
        v7_net.load_pub(net, args.pub)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_ck(out / "init.pt", net, None, -1, [], OBJ.MatchWin())
    v7_net.export_v7(net, out / "init.npz")
    print(json.dumps({"params": v7_net.param_counts(net)}), flush=True)


def common_cfg(args, range_bytes, pop_weights, agent_bots, objective):
    cfg = rollout_cfg(args, range_bytes, None, None, pop_weights, agent_bots)
    cfg.update(freezeout=1.0, cross_hand=True, p_heads_up=1.0, objective=objective.to_dict(),
               pairs_path=str(Path(args.pairs).resolve()), privileged=True, max_targets=1)
    if getattr(args, "format", "hu") == "6max":
        cfg.update(format="6max", p_heads_up=0.0, max_targets=5, end_at_heads_up=False,
                   finals_pool=load_finals(getattr(args, "finals", None)))
    return cfg


def cmd_distill(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    net, ck = load_ck(args.init)
    if args.objective:
        objective = OBJ.from_dict(json.loads(Path(args.objective).read_text()))
    else:
        objective = OBJ.from_dict(ck["objective"]) if ck.get("objective") else OBJ.MatchWin()
    public = v7_net.v7_bytes(net)
    teacher = Path(args.teacher).read_bytes()
    range_bytes = Path(args.range_model).read_bytes() if args.range_model else None
    pop_weights = parse_weights(args.pop_weights)
    agent_bots = parse_weights(args.agent_bots)
    check_clone_bots(agent_bots, args.clone_model)
    anchors = [(Path(f).read_bytes(), Path(r).read_bytes() if r else None) for f, r in parse_anchors(args.pool_anchors)]
    rng = np.random.default_rng(args.seed)
    data_path = out / "data.npz"
    if not data_path.exists():
        chunks, outcomes, got, t0 = [], [], 0, time.time()
        with mp.get_context("spawn").Pool(args.workers) as workers:
            while got < args.decisions:
                chosen = [anchors[int(i)] for i in rng.choice(len(anchors), min(2, len(anchors)), replace=False)] \
                    if anchors else []
                cfg = common_cfg(args, range_bytes, pop_weights, agent_bots, objective)
                cfg.update(teacher=True, v7_public=public, persist=True,  # whole matches, for the Phi refit
                           pool_range_models=[r for _, r in chosen] if any(r for _, r in chosen) else None)
                jobs = [(teacher, [w for w, _ in chosen], int(rng.integers(2**31)), args.samples, cfg)
                        for _ in range(args.workers)]
                for d, _, oc in workers.map(rollout, jobs):
                    chunks.append(d)
                    outcomes.extend(oc)
                    got += len(d["act"])
                print(f"distill data: {got:,} decisions, {len(outcomes):,} hand starts with outcomes, "
                      f"{time.time() - t0:.0f}s", flush=True)
        data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        np.savez(data_path, **data)
        (out / "outcomes.json").write_text(json.dumps(outcomes))
    data = dict(np.load(data_path))
    outcomes = outcome_samples(json.loads((out / "outcomes.json").read_text()))
    fitted = objective.fit(outcomes)
    fit_info = {"before": objective.to_dict(), "after": fitted.to_dict(), "samples": len(outcomes),
                "log_loss_before": OBJ.log_loss(objective, outcomes), "log_loss_after": OBJ.log_loss(fitted, outcomes)}
    (out / "objective.json").write_text(json.dumps(fitted.to_dict()))
    (out / "phi_fit.json").write_text(json.dumps(fit_info, indent=2))
    print(f"Phi refit: {json.dumps(fit_info)}", flush=True)
    # value targets: returns of decisions whose match ended, rescaled to the refit Phi is not needed
    # for the policy; the value head is refit by PPO's first iterations under the new Phi.
    n = len(data["act"])
    order = np.random.default_rng(args.seed).permutation(n)
    n_val = max(1, int(0.05 * n))
    val, train = order[:n_val], order[n_val:]
    keys = v7_net.INPUTS + ("mask", "teacher", "ret", "complete", "priv", "combo_s", "hero_s", "buckets")
    T = to_tensors(data, device, keys)
    cards = card_loss_from_args(args, device, args.split)
    opt = make_optimizer(net, args.lr, args.pub_lr_scale)
    log = open(out / "distill_log.jsonl", "a")
    best, best_epoch = None, -1
    deadline = args.deadline or None
    for epoch in range(args.epochs):
        if deadline and time.time() > deadline:
            print("distill: deadline reached", flush=True)
            break
        net.train()
        perm = torch.as_tensor(np.random.default_rng(args.seed + epoch).permutation(train))
        tot = {"kl": 0.0, "vl": 0.0, "card_sim": 0.0, "card_real": 0.0, "steps": 0}
        frac = epoch / max(1, args.epochs - 1)
        set_lr(opt, args.lr + frac * (args.lr_end - args.lr))
        for s in range(0, len(perm), args.minibatch):
            i = perm[s:s + args.minibatch]
            opt.zero_grad()
            logits, value, pvalue, zs, present = net(*(T[k][i] for k in v7_net.INPUTS), priv=T["priv"][i],
                                                     return_z=True)
            logits = logits.masked_fill(~T["mask"][i], -1e9)
            logp = Fn.log_softmax(logits, dim=-1)
            tp = T["teacher"][i] * T["mask"][i]
            tp = tp / tp.sum(1, keepdim=True).clamp(min=1e-9)
            kl = (tp * (torch.log(tp.clamp(min=1e-9)) - logp)).sum(1).mean()
            comp = T["complete"][i].float()
            vl = ((Fn.smooth_l1_loss(value, T["ret"][i], reduction="none")
                   + Fn.smooth_l1_loss(pvalue, T["ret"][i], reduction="none")) * comp).sum() / comp.sum().clamp(min=1)
            loss = kl + args.vf * vl
            lc = cards.sim_loss(net, zs, present, T, i) if args.card_weight > 0 else None
            if lc is not None:
                loss = loss + args.card_weight * lc
                tot["card_sim"] += lc.item()
            loss.backward()
            if args.real_weight > 0:
                lr_ = cards.real_loss(net, rng)
                if lr_ is not None:
                    (args.real_weight * lr_).backward()
                    tot["card_real"] += cards.last_real_ce
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            tot["kl"] += kl.item()
            tot["vl"] += vl.item()
            tot["steps"] += 1
        net.eval()
        with torch.no_grad():
            vk, agree = [], []
            for s in range(0, len(val), 4096):
                i = torch.as_tensor(val[s:s + 4096])
                lg, _ = net(*(T[k][i] for k in v7_net.INPUTS))
                lg = lg.masked_fill(~T["mask"][i], -1e9)
                lp = Fn.log_softmax(lg, dim=-1)
                tp = T["teacher"][i] * T["mask"][i]
                tp = tp / tp.sum(1, keepdim=True).clamp(min=1e-9)
                vk.append((tp * (torch.log(tp.clamp(min=1e-9)) - lp)).sum(1))
                agree.append((lg.argmax(1) == tp.argmax(1)).float())
            val_kl = torch.cat(vk).mean().item()
            val_agree = torch.cat(agree).mean().item()
        k = max(1, tot.pop("steps"))
        row = {"epoch": epoch, **{a: round(b / k, 5) for a, b in tot.items()}, "val_kl": round(val_kl, 5),
               "val_top1": round(val_agree, 4)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"distill epoch {epoch}: {row}", flush=True)
        if best is None or val_kl < best:
            best, best_epoch = val_kl, epoch
            save_ck(out / "student.pt", net, None, -1, [], fitted, distill={"val_kl": val_kl, "val_top1": val_agree,
                                                                          "epoch": epoch})
            v7_net.export_v7(net, out / "student.npz")
        elif epoch - best_epoch >= args.patience:
            break
    print(f"distill: best val KL {best:.4f} at epoch {best_epoch}", flush=True)


def cmd_ppo(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    resume = args.resume and Path(args.resume).exists()
    net, ck = load_ck(args.resume if resume else args.init)
    if args.objective:
        objective = OBJ.from_dict(json.loads(Path(args.objective).read_text()))
    else:
        objective = OBJ.from_dict(ck["objective"]) if ck.get("objective") else OBJ.MatchWin()
    opt = make_optimizer(net, args.lr, args.pub_lr_scale)
    start_iter, pool = 0, []
    if resume:
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
        start_iter, pool = ck["iter"] + 1, ck.get("pool", [])
        objective = OBJ.from_dict(ck["objective"])
    (out / "config.json").write_text(json.dumps({**vars(args), "objective": objective.to_dict()}, indent=2))
    anchor_specs = parse_anchors(args.pool_anchors)
    anchors = [Path(f).read_bytes() for f, _ in anchor_specs]
    anchor_ranges = [Path(r).read_bytes() if r else None for _, r in anchor_specs]
    anchor_names = args.pool_anchors.split(",") if args.pool_anchors else []
    range_bytes = Path(args.range_model).read_bytes() if args.range_model else None
    pop_weights = parse_weights(args.pop_weights)
    agent_bots = parse_weights(args.agent_bots)
    clones = check_clone_bots(agent_bots, args.clone_model)
    if clones:
        print(f"{len(clones)} copied bots among the agent bots, network {os.environ.get('CLONE_MODEL')}", flush=True)
    if (args.balance_hands or args.adaptive_bots) and args.population:
        from field.population import DEFAULT_WEIGHTS
        pop_weights = dict(DEFAULT_WEIGHTS, **(pop_weights or {}))
    adaptive = parse_adaptive(args.adaptive_bots) if args.adaptive_bots else None
    bot_names = ([f"pop_{k}" for k in pop_weights or {}] if args.population else []) + list(agent_bots or {})
    state = ck if resume else {}
    balance = dict(state.get("balance", {}))
    seat_ema = dict(state.get("seat_ema", {}))
    bot_ema = dict(state.get("bot_ema", {}))
    bot_hands = dict(state.get("bot_hands", {}))
    entropy_state = state.get("entropy_coef", args.entropy_start)
    cards = card_loss_from_args(args, device, args.split)
    if cards.real is not None:
        print(f"card loss on recorded hands: {len(cards.real['train'])} groups; held-out bots excluded: "
              f"{len(cards.real['held_out_bots'])}", flush=True)
    rng = np.random.default_rng(args.seed + start_iter)
    run_start = time.time()
    last_it = saved_it = None
    refit_buf = []  # episode samples since the last refit of the potential (--refit-every)
    with mp.get_context("spawn").Pool(args.workers) as workers:
        for it in range(start_iter, args.iters):
            t0 = time.time()
            weights = v7_net.v7_bytes(net)
            chosen, picked = draw_pool(rng, pool, anchors, args.anchor_picks)
            pop_now, agents_now, balance_targets = bot_weights(
                pop_weights if args.population else None, agent_bots, balance,
                ({k: v for k, v in bot_ema.items() if bot_hands.get(k, 0.0) >= args.adaptive_min_hands}
                 if adaptive else None), *(adaptive or ()))
            cfg = common_cfg(args, range_bytes, pop_now, agents_now, objective)
            cfg["pool_range_models"] = anchor_range_models(picked, len(chosen), anchor_ranges)
            cfg["gae_lambda"] = args.gae_lambda
            jobs = [(weights, chosen, int(rng.integers(2**31)), args.samples, cfg) for _ in range(args.workers)]
            results = workers.map(rollout, jobs)
            t1 = time.time()
            data = {k: np.concatenate([r[0][k] for r in results]) for k in results[0][0]}
            stats = merge_stats([r[1] for r in results])
            outcomes = outcome_samples([o for r in results for o in r[2]])
            refit_buf.extend(outcomes)
            frac = min(1.0, it / max(1, args.iters - 1))
            if args.time_limit_s:
                frac = max(frac, min(1.0, (time.time() - run_start) / args.time_limit_s))
            entropy_coef = entropy_state
            set_lr(opt, args.lr if args.lr_end is None else args.lr + frac * (args.lr_end - args.lr))
            net.train()
            keys = v7_net.INPUTS + ("mask", "act", "logp", "adv", "ret", "priv", "combo_s", "hero_s", "buckets")
            upd = ppo_update(net, opt, to_tensors(data, device, keys), args, entropy_coef, cards, rng)
            t2 = time.time()
            results_bb = summarize_stats([{k: v for k, v in stats.items() if not k.startswith(MATCH_PREFIX)}])
            matches = match_results(stats)
            record = {"iter": it, "samples": int(len(data["act"])), "rollout_s": round(t1 - t0, 1),
                      "learn_s": round(t2 - t1, 1), "entropy_coef": round(entropy_coef, 5),
                      **{k: round(v, 4) for k, v in upd.items()},
                      "ret_mean": round(float(data["ret"].mean()), 4), "adv_std": round(float(data["adv"].std()), 4),
                      "results": results_bb, "matches": matches, "mix": action_mix(data),
                      "phi_log_loss": round(OBJ.log_loss(objective, outcomes), 4) if outcomes else None,
                      "outcomes": len(outcomes)}
            if anchors:
                record["anchor_picks"] = [anchor_names[i] for i in picked]
                record["snapshots_in_pool"] = len(pool)
            step = args.entropy_gain * (args.entropy_target - upd["ent"]) / args.entropy_target
            entropy_state = float(np.clip(entropy_coef * np.exp(step), args.entropy_min, args.entropy_max))
            if args.balance_hands:
                balance, seat_ema = update_balance(balance, seat_ema, results_bb, balance_targets, gain=args.balance_gain)
                record["balance"] = {k: round(v, 3) for k, v in balance.items()}
            if adaptive:
                record["bot_weights"] = {k: round(w, 4) for group in balance_targets for k, w in group.items()}
                bot_ema, bot_hands = update_bot_ema(bot_ema, bot_hands, results_bb, args.adaptive_decay, names=bot_names)
                record["bot_ema"] = {k: round(v, 1) for k, v in bot_ema.items()}
            if args.refit_every and (it + 1) % args.refit_every == 0 and len(refit_buf) >= 200:
                before = OBJ.log_loss(objective, refit_buf)
                objective = objective.fit(refit_buf)
                record["refit"] = {"samples": len(refit_buf), "log_loss_before": round(before, 4),
                                   "log_loss_after": round(OBJ.log_loss(objective, refit_buf), 4),
                                   "objective": objective.to_dict()}
                refit_buf = []
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            won = {k: f"{v[1] / max(1, v[0]):.2f}/{v[0]}" for k, v in sorted(matches.items())}
            print(f"it {it} n={record['samples']} roll {record['rollout_s']}s learn {record['learn_s']}s "
                  f"ent {upd['ent']:.3f} kl {upd['kl']:.4f} vl {upd['vl']:.3f} card {upd['card_sim']:.3f}/"
                  f"{upd['card_real']:.3f} | matches {won}", flush=True)
            snap_state = dict(balance=balance, seat_ema=seat_ema, bot_ema=bot_ema, bot_hands=bot_hands,
                              entropy_coef=entropy_state)
            if (it + 1) % args.snapshot == 0:
                pool.append(weights)
                pool = pool[-args.pool_size:]
                v7_net.export_v7(net, out / f"policy_{it + 1:04d}.npz")
                save_ck(out / "checkpoint.pt", net, opt, it, pool, objective, **snap_state)
                saved_it = it
            v7_net.export_v7(net, out / "policy_latest.npz")
            last_it = it
            if args.time_limit_s and time.time() - run_start >= args.time_limit_s:
                print(f"time limit of {args.time_limit_s:.0f}s reached after iteration {it}", flush=True)
                break
    if last_it is not None and saved_it != last_it:
        save_ck(out / "checkpoint.pt", net, opt, last_it, pool, objective, **snap_state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("init", "distill", "ppo"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=None)
    # init
    ap.add_argument("--pub", default=None, help="init: opponent-model checkpoint for the public trunk")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--head", type=int, default=256)
    # distill / ppo
    ap.add_argument("--init", default=None, help="checkpoint to start from (init.pt or student.pt)")
    ap.add_argument("--teacher", default=None, help="distill: v6 policy whose play is copied")
    ap.add_argument("--decisions", type=int, default=200000, help="distill: teacher decisions to collect")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--deadline", type=float, default=0.0, help="distill: epoch seconds after which no epoch starts")
    ap.add_argument("--format", choices=("hu", "6max"), default="hu", help="heads-up or 6-max tournament tables")
    ap.add_argument("--objective", default=None,
                    help="distill / ppo: objective JSON (distill's objective.json, tourney.py fit's tourney.json)")
    ap.add_argument("--finals", default=None, help="6-max: final-table stacks and levels (tourney.py fit's finals.json)")
    ap.add_argument("--refit-every", type=int, default=0,
                    help="ppo: refit the potential from the training episodes every this many iterations (0: never)")
    ap.add_argument("--real-holdout-bots", type=int, default=8,
                    help="whole bots the real-data split holds out (heads-up 8; the 6-max opponent model uses 6)")
    ap.add_argument("--pairs", default=str(HOLDEM / "training" / "runs" / "v7_tables" / "preflop_pairs.npz"))
    ap.add_argument("--real", default=None, help="recorded real hands (chipzen_real.py output) for the card loss")
    ap.add_argument("--real-seed", type=int, default=4200, help="the real-data split whose held-out bots stay out")
    ap.add_argument("--real-groups", type=int, default=8)
    ap.add_argument("--split", default=None, help="copy split JSON: its held-out bots' real hands stay out too")
    ap.add_argument("--card-weight", type=float, default=0.5)
    ap.add_argument("--real-weight", type=float, default=0.5)
    ap.add_argument("--pub-lr-scale", type=float, default=0.3)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--micro-batches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-end", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--entropy-start", type=float, default=0.008)
    ap.add_argument("--entropy-target", type=float, default=0.5)
    ap.add_argument("--entropy-gain", type=float, default=0.2)
    ap.add_argument("--entropy-min", type=float, default=0.001)
    ap.add_argument("--entropy-max", type=float, default=0.02)
    ap.add_argument("--balance-hands", action="store_true")
    ap.add_argument("--balance-gain", type=float, default=0.05)
    ap.add_argument("--snapshot", type=int, default=5)
    ap.add_argument("--pool-size", type=int, default=40)
    ap.add_argument("--pool-anchors", default=None)
    ap.add_argument("--anchor-picks", type=int, default=2)
    ap.add_argument("--adaptive-bots", nargs="?", const="300,0.25", default=None)
    ap.add_argument("--adaptive-decay", type=float, default=0.97)
    ap.add_argument("--adaptive-min-hands", type=float, default=2000.0)
    ap.add_argument("--time-limit-s", type=float, default=None)
    add_rollout_args(ap)
    args = ap.parse_args()
    {"init": cmd_init, "distill": cmd_distill, "ppo": cmd_ppo}[args.command](args)


if __name__ == "__main__":
    main()
