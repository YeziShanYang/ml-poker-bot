# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Strengthen chosen 6-max copies by reinforcement learning while keeping them close to their
cloned play.

Behaviour cloning (`training/chipzen_clone6.py`) copies how often a recorded bot takes each
action, not how well it chooses, so in the event replica (`sim/chipzen_event.py`) the copies of
the strongest real bots finish far below their real records. This fine-tunes those copies with
PPO on the replica's events while a KL penalty keeps each near its cloned policy (piKL-style
regularized RL). At every decision s of a fine-tuned bot the policy maximizes

    E_pi[ P(win the event) | s, a ] - lam * KL(pi(.|s) || pi_clone(.|s)),

so pi(a|s) is proportional to pi_clone(a|s) * exp(Q(s, a) / lam): lam is the gain in event wins
that buys one nat of drift at one decision. The KL is a term of the policy loss at each visited
decision, not a reward. As a reward it would add up over the decisions left in the event, and a
copy could lower its total penalty by making fewer decisions: shoving and busting out early.
Charged per decision in the loss, the price of drift does not depend on how long the bot lasts.

The event win is shaped per hand by the change in the bot's share of the event's chips: every
chip ends at the final table, so the share is 1 for the winner and 0 for everyone else at the
end, and the shaped rewards of an event add up to the win minus the starting share (a potential,
so the best policy is unchanged). With equal skill the share is also the chance of winning a
winner-take-all event, so the potential prices chips at their chip value.

One network serves all the fine-tuned bots (their own vectors, a shared trunk), started from the
copy network; the other copies keep the original network. The fine-tuned bots play every
training event, so they meet each other the way the strongest real bots meet in finals, and
every event gives each of them data. Rollouts run in worker processes; the learner updates when
enough events have finished, so a long event never stalls the others (importance ratios use the
policy that played).

    python -I training/copy_rl.py select --copies runs/chipzen_clone6 \\
        --replica runs/chipzen_event/field_only.json --out runs/copy_rl
    python -I training/copy_rl.py train --copies runs/chipzen_clone6 --strong runs/copy_rl/strong.json \\
        --lam 0.01 --out runs/copy_rl/lam0.01 --workers 9 --hours 9
    python -I sim/chipzen_event.py run --copies runs/chipzen_clone6 --no-hero \\
        --strong-model runs/copy_rl/lam0.01/final.npz --events 400 --out runs/copy_rl/lam0.01/eval_final.json
    python -I training/copy_rl.py summary --copies runs/chipzen_clone6 --out runs/copy_rl
"""

import argparse
import bisect
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from field.clone6_bot import CloneBot6, load_model  # noqa: E402
from nlhe.copy_model import N_CLASSES, legal, masked_probs  # noqa: E402
from nlhe.obs import observe  # noqa: E402

TABLES = HOLDEM / "bot" / "models" / "tables.npz"
N_EXTRA = 7  # value-only inputs (`LearnerBot6.extra`)
STYLE_KEYS = ("vpip", "pfr", "open", "limp", "fold_to_raise", "post_aggr", "allin", "sd_won")

# Strong-bot selection (`select`): recorded entries, chip share when a first-round table ends
# (bots that build stacks rather than survive by folding), and the real record's lead over the
# copy's replica record: 2 x chip share + finals + wins.
MIN_ENTRIES = 4
MIN_SHARE = 0.2
MIN_LEAD = 0.15


# ----------------------------------------------------------------------------- selection

def select_strong(real, replica, have, min_entries=MIN_ENTRIES, min_share=MIN_SHARE, min_lead=MIN_LEAD):
    """Keys whose real record beats their copy's replica record (see the constants), with the
    rows behind the choice. `real`: field.json results; `replica`: `chipzen_event.per_bot` of a
    copies-only replica run; `have`: keys with their own vector in the copy network."""
    from sim.chipzen_event import bot_metrics
    rows, keys = [], []
    for k, r in real.items():
        if r.get("entries", 0) < min_entries or k not in replica or k not in have:
            continue
        a, b = bot_metrics(r), bot_metrics(replica[k])
        d_share, d_final, d_won = a["r1_share"] - b["r1_share"], a["final"] - b["final"], a["won"] - b["won"]
        lead = 2 * d_share + d_final + d_won
        chosen = a["r1_share"] >= min_share and d_share > 0 and lead >= min_lead
        rows.append({"key": k, "entries": r["entries"], "real": a, "replica": b, "lead": lead, "chosen": chosen})
        if chosen:
            keys.append(k)
    rows.sort(key=lambda x: -x["lead"])
    return sorted(keys, key=lambda k: -next(x["lead"] for x in rows if x["key"] == k)), rows


def cmd_select(args):
    from sim.chipzen_event import per_bot
    copies = Path(args.copies)
    field = json.loads((copies / "field.json").read_text())
    names = json.loads((copies / "names.json").read_text())
    replica = per_bot(json.loads(Path(args.replica).read_text())["events"])
    have = set(load_model(copies / args.model, TABLES).bots)
    keys, rows = select_strong(field["results"], replica, have)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "strong.json").write_text(json.dumps({"keys": keys, "criteria": {
        "min_entries": MIN_ENTRIES, "min_share": MIN_SHARE, "min_lead": MIN_LEAD}, "replica": args.replica,
        "rows": rows}, indent=1))
    for r in rows:
        a, b = r["real"], r["replica"]
        print(f"{'*' if r['chosen'] else ' '} {names.get(r['key'], r['key'])[:20]:<20} n {r['entries']:>2}  lead {r['lead']:+.2f}  "
              f"share {a['r1_share']:.2f}/{b['r1_share']:.2f}  final {a['final']:.2f}/{b['final']:.2f}  "
              f"won {a['won']:.2f}/{b['won']:.2f}  advance {a['advance']:.2f}/{b['advance']:.2f}")
    print(f"{len(keys)} strong bots -> {out / 'strong.json'}")


# ----------------------------------------------------------------------------- rollouts

class LearnerBot6(CloneBot6):
    """A copy playing the network being trained. Records every decision: its inputs, the legal
    classes, the class played and its probability, the KL from the cloned policy at this
    decision, value-only inputs about the table and the event, and the cloned policy's log
    probabilities (for the KL term of the loss)."""

    def __init__(self, model, clone, key, seed, sink, context):
        super().__init__(model, key, seed)
        self.clone = clone
        self.clone_bot = clone.bot_index(self.key)
        self.sink = sink
        self.context = context

    def extra(self, o):
        fc = max(1, self.context["field_chips"])
        return [o.start_stacks[o.seat] / fc, o.pot / fc, float(self.context["final"]), self.context["stop"] / 6,
                len(o.live) / 6, math.log(fc / max(1, o.bb)) / 10, self.context["round"] / 3]

    def decide(self, state):
        o = observe(state, 0)
        num, cls, hist = self.inputs(o)
        mask = legal(o)
        p = masked_probs(self.model.logits(num[None], [cls], hist[None], [self.bot])[0], mask)
        q = masked_probs(self.clone.logits(num[None], [cls], hist[None], [self.clone_bot])[0], mask)
        c = int(self.rng.choice(N_CLASSES, p=p))
        logq = np.log(np.maximum(q, 1e-12)).astype(np.float32)
        kl = float(np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-12)) - logq), 0.0)))
        self.sink.append((self.context["round"], self.hand_number, num, cls, hist, self.bot, mask, c,
                          math.log(max(p[c], 1e-12)), kl, self.extra(o), logq))
        return self.action(o, c)


def assemble(decisions, hand_rewards):
    """One fine-tuned bot's transitions in one event. `decisions`: `LearnerBot6` records in play
    order; `hand_rewards`: (round, hand, change in the event-chip share). A hand's reward goes to
    the bot's last decision at or before that hand (hands before its first decision are
    dropped). The reward is the task alone; the KL to the cloned policy is kept for the loss
    and the log. The last decision ends the episode."""
    n = len(decisions)
    order = [(d[0], d[1]) for d in decisions]
    task = np.zeros(n, dtype=np.float32)
    for rnd, hand, r in hand_rewards:
        i = bisect.bisect_right(order, (rnd, hand)) - 1
        if i >= 0:
            task[i] += r
    kl = np.array([d[9] for d in decisions], dtype=np.float32)
    done = np.zeros(n, dtype=bool)
    done[-1] = True
    return {"num": np.stack([d[2] for d in decisions]).astype(np.float32),
            "cls": np.array([d[3] for d in decisions], dtype=np.int64),
            "hist": np.stack([d[4] for d in decisions]).astype(np.float32),
            "bot": np.array([d[5] for d in decisions], dtype=np.int64),
            "mask": np.stack([d[6] for d in decisions]).astype(bool),
            "act": np.array([d[7] for d in decisions], dtype=np.int64),
            "logp": np.array([d[8] for d in decisions], dtype=np.float32),
            "kl": kl, "extra": np.array([d[10] for d in decisions], dtype=np.float32),
            "logq": np.stack([d[11] for d in decisions]).astype(np.float32),
            "task": task, "reward": task, "done": done}


_LEARNER = {}


def _learner(path):
    if path not in _LEARNER:
        _LEARNER.clear()
        _LEARNER[path] = load_model(path, TABLES)
    return _LEARNER[path]


def rollout(job):
    """One training event: the fine-tuned bots (`job["strong"]`) play the learner network at
    `job["learner"]`, the other copies the copy network. Returns the event's results, each
    fine-tuned bot's transitions and its style counts at tables of three or more."""
    from sim import chipzen_event as EV
    from training.chipzen_clone import add_counts
    from training.chipzen_clone6 import style6
    t0 = time.time()
    model = EV._copies(job["model"])
    learner = _learner(job["learner"])
    strong = set(job["strong"])
    sinks, rewards = defaultdict(list), defaultdict(list)
    style = defaultdict(lambda: {k: [0.0, 0] for k in STYLE_KEYS})

    def make_bots(keys, seed, context):
        return [LearnerBot6(learner, model, k, seed + 101 * i, sinks[k], context) if k in strong
                else CloneBot6(model, k, seed + 101 * i) for i, k in enumerate(keys)]

    def after_table(keys, table, context):
        fc = context["field_chips"]
        for s, k in enumerate(keys):
            if k not in strong:
                continue
            for r in table["records"]:
                if r["start"][s] <= 0:
                    continue
                rewards[k].append((context["round"], r["n"], (r["end"][s] - r["start"][s]) / fc))
                if sum(1 for x in r["start"] if x > 0) >= 3:
                    add_counts(style[k], style6(r, s))

    event = {"seed": job["seed"], "spec": None, "model": job["model"], "attendance": job["attendance"],
             "structures": job["structures"], "fixed": list(job["strong"]), "names": job["names"], "format": "event"}
    ev = EV.run_event(event, make_bots, after_table)
    trans = {k: assemble(sinks[k], rewards[k]) for k in job["strong"] if sinks[k]}
    return {"seed": job["seed"], "version": job["version"], "entrants": ev["entrants"], "sizes": ev["sizes"],
            "trans": trans, "style": {k: dict(v) for k, v in style.items()}, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- networks

def policy_from_npz(path):
    """The copy network as a torch module (`training.chipzen_clone._net`) with the file's
    weights, its input normalization and metadata."""
    import torch
    from training.chipzen_clone import _net
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    n_bots = d["bot_emb"].shape[0] - 1
    net = _net(n_bots, d["w1"].shape[1], d["bot_emb"].shape[1], n_num=d["num_mean"].shape[0],
               hist_in=d["hist_w"].shape[0])
    sd = {"cls_emb.weight": d["cls_emb"], "bot_emb.weight": d["bot_emb"], "hist.weight": d["hist_w"].T,
          "hist.bias": d["hist_b"], "l1.weight": d["w1"].T, "l1.bias": d["b1"], "l2.weight": d["w2"].T,
          "l2.bias": d["b2"], "l3.weight": d["w3"].T, "l3.bias": d["b3"]}
    net.load_state_dict({k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32) for k, v in sd.items()})
    return net, d["num_mean"].astype(np.float32), d["num_std"].astype(np.float32), meta


def save_policy(net, mean, std, meta, path):
    """Write the torch copy network in the copy file layout (`nlhe.copy_model.CloneModel`)."""
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, cls_emb=sd["cls_emb.weight"], bot_emb=sd["bot_emb.weight"], hist_w=sd["hist.weight"].T,
             hist_b=sd["hist.bias"], w1=sd["l1.weight"].T, b1=sd["l1.bias"], w2=sd["l2.weight"].T, b2=sd["l2.bias"],
             w3=sd["l3.weight"].T, b3=sd["l3.bias"], num_mean=mean, num_std=std, meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def value_net(n_num, hist_in, width=256):
    from torch import nn
    return nn.Sequential(nn.Linear(n_num + N_EXTRA + hist_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 1))


def gae(reward, value, done, lam_gae):
    """Advantages and returns with no discount; `done` ends an episode (value 0 after it)."""
    n = len(reward)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for i in range(n - 1, -1, -1):
        nxt = 0.0 if done[i] else value[i + 1]
        delta = reward[i] + nxt - value[i]
        last = delta + (0.0 if done[i] else lam_gae * last)
        adv[i] = last
    return adv, adv + value


def concat(batches):
    keys = batches[0].keys()
    return {k: np.concatenate([b[k] for b in batches]) for k in keys}


def ppo_update(policy, value, opt_pi, opt_v, batch, mean, std, args):
    """One PPO update on `batch` (concatenated `assemble` outputs, episodes contiguous). The
    policy loss is the clipped surrogate plus `args.lam` times the exact KL from the cloned
    policy at each decision, both divided by the advantages' spread (the surrogate uses
    normalized advantages), so `lam` stays in event wins per nat."""
    import torch
    T = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)  # noqa: E731
    num = T((batch["num"] - mean) / std)
    hist = T(batch["hist"]).flatten(1)
    vin = torch.cat([num, T(batch["extra"]), hist], 1)
    cls, bot, act = T(batch["cls"], torch.long), T(batch["bot"], torch.long), T(batch["act"], torch.long)
    mask = T(batch["mask"], torch.bool)
    logp_old = T(batch["logp"])
    logq = T(batch["logq"])
    with torch.no_grad():
        v_old = value(vin).squeeze(1).numpy()
    adv, ret = gae(batch["reward"], v_old, batch["done"], args.gae)
    scale = float(adv.std()) + 1e-8
    adv_t = T((adv - adv.mean()) / scale)
    kl_coef = args.lam / scale
    ret_t = T(ret)
    n = len(act)
    stats = defaultdict(list)
    rng = np.random.default_rng(int(time.time() * 1000) % (2 ** 32))
    for _epoch in range(args.ppo_epochs):
        perm = torch.as_tensor(rng.permutation(n))
        stop = False
        for i in range(0, n, args.batch):
            rows = perm[i:i + args.batch]
            logits = policy(num[rows], cls[rows], hist[rows], bot[rows])  # the net flattens the history itself
            logits = logits.masked_fill(~mask[rows], -1e9)
            logp_all = torch.log_softmax(logits, 1)
            logp = logp_all.gather(1, act[rows][:, None]).squeeze(1)
            ratio = torch.exp(logp - logp_old[rows])
            a = adv_t[rows]
            surrogate = -torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a).mean()
            p_all = torch.exp(logp_all)
            kl_clone = torch.where(mask[rows], p_all * (logp_all - logq[rows]), torch.zeros_like(p_all)).sum(1).mean()
            loss_pi = surrogate + kl_coef * kl_clone
            opt_pi.zero_grad()
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_pi.step()
            v = value(vin[rows]).squeeze(1)
            loss_v = ((v - ret_t[rows]) ** 2).mean()
            opt_v.zero_grad()
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0)
            opt_v.step()
            with torch.no_grad():
                approx = (logp_old[rows] - logp).mean().item()
                p = torch.exp(logp_all)
                ent = -(torch.where(mask[rows], p * logp_all, torch.zeros_like(p))).sum(1).mean().item()
            stats["approx_kl"].append(approx)
            stats["kl_loss"].append(kl_clone.item())
            stats["clip"].append(((ratio - 1).abs() > args.clip).float().mean().item())
            stats["loss_v"].append(loss_v.item())
            stats["entropy"].append(ent)
            if approx > args.target_kl:
                stop = True
                break
        if stop:
            break
    return dict({k: float(np.mean(v)) for k, v in stats.items()}, adv_scale=scale)


# ----------------------------------------------------------------------------- training

def _style_rates(c):
    return {k: (a / b if b else float("nan")) for k, (a, b) in c.items()}


def window_summary(results, strong):
    """Per fine-tuned bot over training events (all fine-tuned bots enter every event):
    first-round advance, chip share when a first-round table ends, finals, wins, and style."""
    from training.chipzen_clone import add_counts
    out = {}
    for k in strong:
        rows = [(r["entrants"][k], len(r["sizes"]) > 1) for r in results if k in r["entrants"]]
        multi = [x for x, m in rows if m]
        style = {s: [0.0, 0] for s in STYLE_KEYS}
        for r in results:
            if k in r["style"]:
                add_counts(style, r["style"][k])
        out[k] = {"events": len(rows),
                  "advance": float(np.mean([x["advanced"] for x in multi])) if multi else float("nan"),
                  "r1_share": float(np.mean([x["r1_share"] for x in multi if x["r1_share"] is not None]))
                  if multi else float("nan"),
                  "final": float(np.mean([x["final"] for x, _ in rows])) if rows else float("nan"),
                  "won": float(np.mean([x["won"] for x, _ in rows])) if rows else float("nan"),
                  "style": _style_rates(style)}
    return out


def cmd_train(args):
    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    copies = Path(args.copies)
    out = Path(args.out)
    (out / "learner").mkdir(parents=True, exist_ok=True)
    strong = json.loads(Path(args.strong).read_text())["keys"]
    field = json.loads((copies / "field.json").read_text())
    names = json.loads((copies / "names.json").read_text())
    model_path = str((copies / args.model).resolve())
    policy, mean, std, meta = policy_from_npz(model_path)
    value = value_net(len(mean), policy.hist.in_features)
    opt_pi = torch.optim.Adam(policy.parameters(), lr=args.lr)
    opt_v = torch.optim.Adam(value.parameters(), lr=args.lr_value)
    state_path = out / "state.pt"
    it, seed_next, events_total, history = 0, args.seed * 1_000_000, 0, []
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        policy.load_state_dict(st["policy"])
        value.load_state_dict(st["value"])
        opt_pi.load_state_dict(st["opt_pi"])
        opt_v.load_state_dict(st["opt_v"])
        it, seed_next, events_total = st["it"], st["seed_next"], st["events_total"]
        print(f"resumed at iteration {it} ({events_total} events)", flush=True)
    meta = dict(meta, strong=strong, lam=args.lam, base=args.model)
    end = time.time() + args.hours * 3600 if args.hours else math.inf
    if args.end_time:
        end = min(end, float(args.end_time))

    def export(version):
        path = out / "learner" / f"v{version:05d}.npz"
        save_policy(policy, mean, std, dict(meta, iteration=version), path)
        for old in sorted((out / "learner").glob("v*.npz"))[:-4]:
            old.unlink(missing_ok=True)
        return str(path)

    learner_path = export(it)
    attendance = field["attendance"]
    log = open(out / "log.jsonl", "a")
    window, pending, results = [], [], []
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(args.workers, maxtasksperchild=200)
    t_iter = time.time()
    try:
        while it < args.iters and time.time() < end:
            while len(pending) < 2 * args.workers:
                job = {"seed": seed_next, "model": model_path, "learner": learner_path, "version": it,
                       "strong": strong, "attendance": attendance, "structures": field["first_round_tables"],
                       "names": names}
                pending.append(pool.apply_async(rollout, (job,)))
                seed_next += 1
            ready = [p for p in pending if p.ready()]
            if not ready:
                time.sleep(0.2)
                continue
            pending = [p for p in pending if not p.ready()]
            for p in ready:
                try:
                    results.append(p.get())
                except Exception as exc:  # noqa: BLE001 - a failed event is logged and skipped
                    print(f"event failed: {exc!r}", flush=True)
            if len(results) < args.events_per_iter:
                continue
            batches = [tr for r in results for tr in r["trans"].values()]
            if not batches:
                results = []
                continue
            batch = concat(batches)
            stats = ppo_update(policy, value, opt_pi, opt_v, batch, mean, std, args)
            it += 1
            events_total += len(results)
            per_event_task = float(np.mean([tr["task"].sum() for tr in batches]))
            row = {"it": it, "events": len(results), "events_total": events_total, "decisions": int(len(batch["act"])),
                   "task_per_episode": round(per_event_task, 5), "kl_clone": round(float(batch["kl"].mean()), 5),
                   "stale": round(float(np.mean([it - 1 - r["version"] for r in results])), 2),
                   "event_s": round(float(np.mean([r["seconds"] for r in results])), 1),
                   "iter_s": round(time.time() - t_iter, 1), **{k: round(v, 5) for k, v in stats.items()}}
            t_iter = time.time()
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            window.extend({"entrants": {k: r["entrants"][k] for k in strong if k in r["entrants"]},
                           "sizes": r["sizes"], "style": r["style"]} for r in results)
            results = []
            learner_path = export(it)
            if it % args.ckpt_every == 0:
                save_policy(policy, mean, std, dict(meta, iteration=it), out / f"policy_{it:05d}.npz")
            if it % args.save_every == 0:
                summ = window_summary(window, strong)
                with (out / "window.jsonl").open("a") as f:
                    f.write(json.dumps({"it": it, "bots": summ}) + "\n")
                torch.save({"policy": policy.state_dict(), "value": value.state_dict(), "opt_pi": opt_pi.state_dict(),
                            "opt_v": opt_v.state_dict(), "it": it, "seed_next": seed_next,
                            "events_total": events_total}, state_path)
                for k, s in summ.items():
                    print(f"  {names.get(k, k)[:18]:<18} events {s['events']:>4} advance {s['advance']:.2f} "
                          f"share {s['r1_share']:.2f} final {s['final']:.2f} won {s['won']:.2f} "
                          f"vpip {s['style']['vpip']:.2f} pfr {s['style']['pfr']:.2f} "
                          f"aggr {s['style']['post_aggr']:.2f} sd {s['style']['sd_won']:.2f}", flush=True)
                window = []
    finally:
        pool.terminate()
        pool.join()
        save_policy(policy, mean, std, dict(meta, iteration=it), out / "final.npz")
        torch.save({"policy": policy.state_dict(), "value": value.state_dict(), "opt_pi": opt_pi.state_dict(),
                    "opt_v": opt_v.state_dict(), "it": it, "seed_next": seed_next, "events_total": events_total},
                   state_path)
        log.close()
        print(f"stopped at iteration {it}, {events_total} events -> {out / 'final.npz'}", flush=True)


# ----------------------------------------------------------------------------- summary

def cmd_summary(args):
    """Each arm's replica evaluations (`eval_*.json`, written by `sim/chipzen_event.py run
    --strong-model`) against the real records and the copies' records, for the fine-tuned bots,
    with their style in the last training window against the real style."""
    from sim.chipzen_event import bot_metrics, per_bot
    copies = Path(args.copies)
    field = json.loads((copies / "field.json").read_text())
    names = json.loads((copies / "names.json").read_text())
    real_style = json.loads((copies / "stats6.json").read_text())["real"]
    out = Path(args.out)
    strong = json.loads((out / "strong.json").read_text())["keys"]
    base = per_bot(json.loads(Path(args.replica).read_text())["events"]) if args.replica else {}
    lines = []
    for arm in sorted(p for p in out.iterdir() if p.is_dir() and list(p.glob("eval_*.json"))):
        last = [json.loads(x) for x in (arm / "window.jsonl").read_text().splitlines()] if (arm / "window.jsonl").exists() else []
        for path in sorted(arm.glob("eval_*.json")):
            ev = per_bot(json.loads(path.read_text())["events"])
            lines.append(f"\n{arm.name} {path.stem}: fine-tuned bots, real / copy / fine-tuned (replica, attendance as recorded)")
            lines.append(f"{'bot':<20}{'advance':>18}{'r1 share':>18}{'final':>18}{'won':>18}{'sd won':>18}")
            for k in strong:
                if k not in ev:
                    continue
                a, b = bot_metrics(field["results"][k]), bot_metrics(ev[k])
                c = bot_metrics(base[k]) if k in base else None
                cell = lambda m: f"{a[m]:.2f}/{(c[m] if c else float('nan')):.2f}/{b[m]:.2f}"  # noqa: E731
                lines.append(f"{names.get(k, k)[:18]:<20}" + "".join(f"{cell(m):>18}" for m in
                                                                    ("advance", "r1_share", "final", "won", "sd_won")))
        if last:
            lines.append(f"style in the last training window (iteration {last[-1]['it']}), real / fine-tuned:")
            for k in strong:
                s = last[-1]["bots"].get(k)
                rs = real_style.get(k)
                if not s or not rs:
                    continue
                lines.append(f"  {names.get(k, k)[:18]:<18} " + "  ".join(
                    f"{m} {_style_rates(rs)[m]:.2f}/{s['style'][m]:.2f}" for m in
                    ("vpip", "pfr", "open", "fold_to_raise", "post_aggr", "sd_won")))
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--copies", required=True)
    s.add_argument("--model", default="copy6_all.npz")
    s.add_argument("--replica", required=True, help="a copies-only replica run (sim/chipzen_event.py --no-hero)")
    s.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--copies", required=True)
    t.add_argument("--model", default="copy6_all.npz")
    t.add_argument("--strong", required=True, help="strong.json from select")
    t.add_argument("--out", required=True)
    t.add_argument("--lam", type=float, required=True, help="KL cost per nat at one decision, in event wins")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--events-per-iter", type=int, default=32)
    t.add_argument("--iters", type=int, default=10 ** 9)
    t.add_argument("--hours", type=float, default=0.0)
    t.add_argument("--end-time", type=float, default=0.0, help="stop at this Unix time")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-value", type=float, default=1e-3)
    t.add_argument("--ppo-epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--target-kl", type=float, default=0.03)
    t.add_argument("--gae", type=float, default=0.95)
    t.add_argument("--save-every", type=int, default=10, help="training-window summary and resume state")
    t.add_argument("--ckpt-every", type=int, default=50, help="a policy file for later evaluation")
    t.add_argument("--threads", type=int, default=2)
    t.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("summary")
    m.add_argument("--copies", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--replica", default=None, help="the copies-only replica run, for the copies' own records")
    args = ap.parse_args()
    {"select": cmd_select, "train": cmd_train, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
