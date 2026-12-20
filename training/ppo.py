# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Self-play PPO for the policy/value transformer.

Each iteration: rollout workers play with the current weights (NumPy inference,
the production code path) and return finished learner decisions; the learner runs
clipped-PPO epochs on the GPU/MPS device; every `--snapshot` iterations the
weights join the opponent pool. Logs go to <out>/log.jsonl; checkpoints and NumPy
exports to <out>/.

With `--allin-rule K,B` the learner trains with the all-in rule (`nlhe.actions.allin_allowed`):
its all-in as a bet or raise is offered only up to K pots after calling, or when the
effective stack is at most B big blinds. The setting goes into every exported weight file,
so the learner, its pool snapshots and the deployed bot all sample from that action set,
while anchors and other policies trained without it play the full set. A run resumed or
started from weights with the rule keeps it unless the flag says otherwise ("off").

Each `--pool-anchors` entry may name the range model that policy was trained with
(`policy.npz@range.npz`); without one it reads ranges with the run's `--range-model`, as the
learner's snapshots do. With `--adaptive-bots CAP,FLOOR` each population archetype's and
agent bot's configured weight is multiplied by max(FLOOR, 1 - clip(ema / CAP, 0, 1)), where
ema is the moving average of the learner's training bb/100 against that bot; with
`--balance-hands`, hand shares then follow these faded weights.

    python training/ppo.py --out training/runs/v1 --iters 200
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

from training.model_torch import (HandQueryPolicy, PolicyTransformer, export_policy,  # noqa: E402
                                  init_privileged_head, load_query_npz, load_widened, npz_state_dict,
                                  policy_bytes)
from nlhe.actions import N_ACTIONS, allin_rule_from_npz, parse_allin_rule  # noqa: E402
from training.selfplay import (PRIV_DIM, REWARD_SCALE, SEAT_HANDS, adaptive_field_weights,  # noqa: E402
                               rollout, update_bot_ema, update_field_ema)


TRANSFORMER_INPUTS = ("cards", "numeric", "actions", "action_valid")
QUERY_INPUTS = ("board", "pub", "actions", "action_valid", "hand_cards", "hand_feats")


def input_names(model):
    return QUERY_INPUTS if isinstance(model, HandQueryPolicy) else TRANSFORMER_INPUTS


def to_device(data, device, names):
    out = {}
    for k in names + ("mask", "act", "logp", "adv", "ret") + (("priv",) if "priv" in data else ()):
        v = data[k]
        if k in ("cards", "board", "hand_cards", "act"):
            v = v.astype(np.int64)
        elif v.dtype in (np.float16, np.float64):
            v = v.astype(np.float32)
        out[k] = torch.as_tensor(v, device=device)
    return out


VALUE_PARAMS = ("val.", "pval_")  # the value heads (with --value-warmup only these train)


def ppo_update(model, opt, data, args, entropy_coef, value_only=False):
    """Clipped-PPO epochs over `data`. With `value_only` only the value heads learn (the policy
    and the shared layers keep their weights), for a critic meeting a new reward.

    Each minibatch is sorted by action-history length and split into
    `args.micro_batches` parts. The model pads a batch to its longest history, so
    the parts carry less padding; their losses are weighted by their share of the
    minibatch and their gradients summed before one optimizer step, which gives
    the same update as the unsplit minibatch up to float rounding.
    """
    n = len(data["act"])
    adv = data["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    lengths = data["action_valid"].sum(1)
    parts = max(1, getattr(args, "micro_batches", 1))
    names = input_names(model)
    stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "steps": 0}
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=adv.device)
        epoch_kl = 0.0
        batches = 0
        for start in range(0, n, args.minibatch):
            idx = perm[start:start + args.minibatch]
            if parts > 1:
                idx = idx[torch.argsort(lengths[idx], stable=True)]
            m = len(idx)
            opt.zero_grad()
            step = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0}
            for i in torch.tensor_split(idx, min(parts, m)):
                w = len(i) / m
                if "priv" in data:
                    logits, value, pvalue = model(*(data[k][i] for k in names), priv=data["priv"][i])
                else:
                    logits, value = model(*(data[k][i] for k in names))
                logits = logits.masked_fill(~data["mask"][i], -1e9)
                logp_all = Fn.log_softmax(logits, dim=-1)
                logp = logp_all.gather(1, data["act"][i][:, None])[:, 0]
                ratio = torch.exp(logp - data["logp"][i])
                a = adv[i]
                pl = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vl = Fn.smooth_l1_loss(value, data["ret"][i])
                pvl = Fn.smooth_l1_loss(pvalue, data["ret"][i]) if "priv" in data else None
                p = logp_all.exp()
                ent = -(p * logp_all).masked_fill(~data["mask"][i], 0.0).sum(-1).mean()
                value_loss = vl if pvl is None else vl + pvl  # the privileged head is detached
                if value_only:
                    (args.vf * value_loss * w).backward()
                else:
                    ((pl + args.vf * value_loss - entropy_coef * ent) * w).backward()
                with torch.no_grad():
                    step["pl"] += w * pl.item()
                    step["vl"] += w * vl.item()
                    if pvl is not None:
                        step["pvl"] = step.get("pvl", 0.0) + w * pvl.item()
                    step["ent"] += w * ent.item()
                    step["kl"] += w * (data["logp"][i] - logp).mean().item()
                    step["clip"] += w * ((ratio - 1).abs() > args.clip).float().mean().item()
            if value_only:
                for name, prm in model.named_parameters():
                    if not name.startswith(VALUE_PARAMS):
                        prm.grad = None
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.grad is not None], args.grad_clip)
            opt.step()
            for key, v in step.items():
                stats[key] = stats.get(key, 0.0) + v
            stats["steps"] += 1
            epoch_kl += step["kl"]
            batches += 1
        if not value_only and epoch_kl / max(1, batches) > args.target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: v / k for key, v in stats.items()}


def summarize_stats(all_stats):
    merged = {}
    for stats in all_stats:
        for key, (n, total, sq, adjusted) in stats.items():
            m = merged.setdefault(key, [0, 0.0, 0.0, 0])
            m[0] += n
            m[1] += total
            m[2] += sq
            m[3] += adjusted
    out = {}
    for key, (n, total, sq, adjusted) in sorted(merged.items()):
        mean = total / max(1, n)
        se = (max(0.0, sq / max(1, n) - mean * mean) / max(1, n)) ** 0.5
        out[key] = {"hands": n, "bb_per_100": round(100 * mean, 1), "se": round(100 * se, 1)}
    return out


def action_mix(data):
    out = {}
    for street, name in enumerate(("pre", "flop", "turn", "river")):
        sel = data["street"] == street
        if sel.sum():
            counts = np.bincount(data["act"][sel], minlength=N_ACTIONS) / sel.sum()
            out[name] = [round(float(x), 3) for x in counts]
    return out


def players_mix(data):
    """Share of learner decisions by players dealt into the hand."""
    if "players" not in data or not len(data["players"]):
        return {}
    counts = np.bincount(data["players"].astype(np.int64), minlength=7)
    return {str(k): round(float(counts[k]) / len(data["players"]), 3) for k in range(2, 7) if counts[k]}


def add_rollout_args(ap):
    """Flags that shape the training tables (also read by training/distill.py)."""
    ap.add_argument("--tables", type=int, default=160)
    ap.add_argument("--p-self", type=float, default=0.55)
    ap.add_argument("--p-pool", type=float, default=0.20, help="the rest of the sessions are field bots")
    ap.add_argument("--p-heads-up", type=float, default=0.75)
    ap.add_argument("--deep-stacks", type=float, default=0.0,
                    help="share of sessions at a common depth around 100 bb, 40-250 (selfplay.session_stacks)")
    ap.add_argument("--phh-model", default=None,
                    help="PHH predictor export (.npz): adds the real-player bot to field sessions")
    ap.add_argument("--phh-share", type=float, default=0.0,
                    help="share of field-bot seats played by the PHH real-player bot")
    ap.add_argument("--population", action="store_true",
                    help="field seats are range-tracking players from field/population.py, not the style bots")
    ap.add_argument("--pop-weights", default=None,
                    help="archetype weights for population seats, e.g. nit=0.4,reg=0.2 (others keep defaults)")
    ap.add_argument("--mix-pool", type=float, default=0.0,
                    help="with --population: chance each other field seat is a past checkpoint")
    ap.add_argument("--p-six", type=float, default=None,
                    help="chance a multiway session has six seats (the rest 3-5); default 3-6 uniform")
    ap.add_argument("--tilt-extreme", type=float, default=0.0,
                    help="share of tilted opponents with extreme personalities (nit, station, maniac)")
    ap.add_argument("--tendency-dropout", type=float, default=0.0,
                    help="chance per learner seat and session of seeing no-history opponent tendencies")
    ap.add_argument("--tendency-noise", type=float, default=0.0,
                    help="chance per learner seat and session of fixed logit noise on opponents' rates")
    ap.add_argument("--tendency-noise-sd", type=float, default=0.6)
    ap.add_argument("--persist-sessions", action="store_true",
                    help="workers keep their tables across iterations, so sessions run to their full length")
    ap.add_argument("--freezeout", type=float, default=0.0,
                    help="share of sessions that are freezeouts on Chipzen's escalating blind schedule")
    ap.add_argument("--freezeout-level-hands", type=int, default=20, help="hands per blind level in freezeouts")
    ap.add_argument("--agent-bots", default=None,
                    help="bot modules in field/ that take some population seats, optionally weighted: "
                         "ehs_bot,exploit_bot,sim_bot=0.5")
    ap.add_argument("--agent-share", type=float, default=0.0,
                    help="with --population and --agent-bots: share of population seats taken by those bots")
    ap.add_argument("--range-model", default=None,
                    help="range-model .npz: heads-up decisions get range-read features")
    ap.add_argument("--tilt", action="store_true",
                    help="give past-checkpoint opponents a personality fixed per session")
    ap.add_argument("--style-share", type=float, default=0.0,
                    help="with --population: share of rule-bot seats that are the style/SDK bots")
    ap.add_argument("--reward-unit", choices=("bb", "base_bb"), default="bb",
                    help="training reward per current big blind (bb) or per the session's starting big blind "
                         "(base_bb: late freezeout hands, at high blinds, weigh as much as early ones)")
    ap.add_argument("--cross-hand", action="store_true",
                    help="freezeout returns run across hands to the end of the match instead of stopping "
                         "at each hand's end (use with --reward-unit base_bb)")
    ap.add_argument("--end-at-heads-up", action="store_true",
                    help="3-6 seat sessions end when two players are left (6-max training: the heads-up "
                         "policy plays from there)")
    ap.add_argument("--equity-samples", type=int, default=0,
                    help="Monte Carlo deals behind policy seats' equity features and range read (0: 64, "
                         "nlhe.features.EQUITY_SAMPLES; the live bot uses 8000)")
    ap.add_argument("--raise-prior", action="store_true",
                    help="policy seats' reads of deep preflop 4-bets get the live bot's tight prior "
                         "(nlhe.raise_prior)")
    ap.add_argument("--clone-model", default=None,
                    help="copy network (training/chipzen_clone.py) for clone:<bot key> agent bots "
                         "(sets $CLONE_MODEL for the workers)")
    ap.add_argument("--event6-pool", default=None,
                    help="table starts of the daily 6-max event (training/event6.py pool): every session is "
                         "one of its tables, rewarded by --objective, with 6-max copies in the field seats")
    ap.add_argument("--copies6", default=None, help="with --event6-pool: the 6-max copy network for field seats")
    ap.add_argument("--copies6-strong", default=None,
                    help="with --event6-pool: fine-tuned copies (training/copy_rl.py) for the keys in their meta")
    ap.add_argument("--objective", default=None,
                    help="with --event6-pool: the tournament objective (training/tourney.py fit's tourney.json)")
    ap.add_argument("--single-share", type=float, default=0.15,
                    help="with --event6-pool: share of single tables (first-round starts played to two)")
    ap.add_argument("--copy-mix-pool", type=float, default=0.0,
                    help="with --event6-pool: chance each copy seat of a field session is a pool policy instead")
    ap.add_argument("--hu-models", default=None,
                    help="with --event6-pool: a heads-up models folder (policy.npz, range.npz, config.json); final "
                         "and single tables then play to one, their heads-up hands played by this policy")


def draw_pool(rng, pool, anchors, anchor_picks, n=4):
    """The pool opponents for one iteration and the indices of the anchors among them.

    Without anchors, `n` distinct entries of `pool` (the draw used before anchors existed).
    With anchors, `anchor_picks` distinct anchors plus distinct snapshots for the rest, with
    anchors filling in while there are too few snapshots."""
    if not anchors:
        return ([pool[int(j)] for j in rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
                if pool else []), []
    k_snap = min(len(pool), n - min(anchor_picks, len(anchors)))
    k_anchor = min(len(anchors), n - k_snap)
    ai = [int(i) for i in rng.choice(len(anchors), size=k_anchor, replace=False)]
    si = [int(i) for i in rng.choice(len(pool), size=k_snap, replace=False)] if k_snap else []
    return [anchors[i] for i in ai] + [pool[i] for i in si], ai


def parse_weights(text, default=1.0):
    """{name: weight} from "a=0.5,b,c=2" (a bare name gets `default`); None for empty text."""
    if not text:
        return None
    return {kv.split("=")[0]: float(kv.split("=")[1]) if "=" in kv else default for kv in text.split(",")}


def parse_anchors(text):
    """[(policy path, range-model path or None)] from --pool-anchors "a.npz@ra.npz,b.npz"."""
    out = []
    for item in text.split(",") if text else []:
        path, _, range_path = item.partition("@")
        out.append((path, range_path or None))
    return out


def anchor_range_models(picked, n_chosen, anchor_ranges):
    """The rollout's `pool_range_models` for one iteration's pool draw (`draw_pool` puts the
    anchors `picked` first, then snapshots): each anchor's own range-model bytes or None, and
    None for snapshots, which read with the run's model. None when no entry has its own."""
    own = [anchor_ranges[i] for i in picked] + [None] * (n_chosen - len(picked))
    return own if any(r is not None for r in own) else None


def parse_adaptive(text):
    """(cap, floor) from --adaptive-bots "CAP,FLOOR"."""
    cap, floor = (float(x) for x in text.split(","))
    if cap <= 0 or not 0 <= floor <= 1:
        raise ValueError(f"--adaptive-bots needs CAP > 0 and 0 <= FLOOR <= 1, not {text!r}")
    return cap, floor


def faded_weights(weights, ema, cap, floor, prefix=""):
    """`weights` ({name: configured weight}) each multiplied by max(floor, 1 - clip(ema / cap,
    0, 1)) of the moving average `ema[prefix + name]` (bb/100); a bot with no result yet keeps
    its weight (`selfplay.adaptive_field_weights`)."""
    if not weights:
        return weights
    fade = adaptive_field_weights(ema, names=[prefix + k for k in weights], cap=cap, floor=floor)
    return {k: w * fade[prefix + k] for k, w in weights.items()}


def bot_weights(pop_weights, agent_bots, balance, bot_ema=None, cap=300.0, floor=0.25):
    """(population draw weights, agent-bot draw weights, hand-balance targets) for one iteration.

    With `bot_ema` (--adaptive-bots: the learner's moving-average bb/100 against each bot, keyed
    "pop_<archetype>" and by agent module), each configured weight is first faded by
    `faded_weights`. The faded weights are the targets that --balance-hands steers hand shares
    toward, and the draw weights are those targets times the balance factors."""
    if bot_ema is not None:
        pop_weights = faded_weights(pop_weights, bot_ema, cap, floor, "pop_")
        agent_bots = faded_weights(agent_bots, bot_ema, cap, floor)
    targets = [{f"pop_{k}": w for k, w in (pop_weights or {}).items()}, dict(agent_bots or {})]
    pop_now = {k: w * balance.get(f"pop_{k}", 1.0) for k, w in pop_weights.items()} if pop_weights else None
    agents_now = {k: w * balance.get(k, 1.0) for k, w in agent_bots.items()} if agent_bots else None
    return pop_now, agents_now, targets


def save_checkpoint(path, model, opt, it, pool, **state):
    """checkpoint.pt: weights, optimizer, iteration, pool and the run's adaptive state
    (field_ema, bot_ema, balance, seat_ema, entropy_coef), which --resume reads back."""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "pool": pool,
                "cfg": model.cfg, **state}, path)


def rollout_cfg(args, range_bytes=None, phh_bytes=None, field_weights=None, pop_weights=None, agent_bots=None):
    """The rollout config (`selfplay.DEFAULT_CFG` keys) for the flags of `add_rollout_args`."""
    return {"tables": args.tables, "p_self": args.p_self, "p_pool": args.p_pool,
            "p_heads_up": args.p_heads_up, "tilt": args.tilt, "range_model": range_bytes,
            "field_weights": field_weights, "privileged": getattr(args, "privileged_critic", False),
            "deep_share": args.deep_stacks, "phh_share": args.phh_share, "phh_model": phh_bytes,
            "population": args.population, "pop_weights": pop_weights, "mix_pool": args.mix_pool,
            "p_six": args.p_six, "tilt_extreme": args.tilt_extreme,
            "tendency_dropout": args.tendency_dropout, "tendency_noise": args.tendency_noise,
            "tendency_noise_sd": args.tendency_noise_sd, "persist": args.persist_sessions,
            "freezeout": args.freezeout, "freezeout_level_hands": args.freezeout_level_hands,
            "agent_bots": agent_bots, "agent_share": args.agent_share,
            "style_share": args.style_share, "end_at_heads_up": args.end_at_heads_up,
            "reward_unit": getattr(args, "reward_unit", "bb"), "cross_hand": getattr(args, "cross_hand", False),
            "equity_samples": getattr(args, "equity_samples", 0) or None,
            "raise_prior": getattr(args, "raise_prior", False), **event6_cfg(args)}


def event6_cfg(args):
    """The rollout config of --event6-pool (empty without it): event tables, copies, objective."""
    path = getattr(args, "event6_pool", None)
    if not path:
        return {}
    if getattr(args, "_event6", None) is None:
        if not (args.copies6 and args.objective):
            raise SystemExit("--event6-pool needs --copies6 and --objective")
        tables = json.loads(Path(path).read_text())["tables"]
        args._event6 = {"format": "event6", "event_pool": tables,
                        "copies6": str(Path(args.copies6).resolve()),
                        "copies6_strong": str(Path(args.copies6_strong).resolve()) if args.copies6_strong else None,
                        "objective": json.loads(Path(args.objective).read_text()),
                        "single_share": args.single_share, "copy_mix_pool": args.copy_mix_pool,
                        "cross_hand": True, "p_heads_up": 0.0}
        hu = Path(args.hu_models) if getattr(args, "hu_models", None) else None
        if hu is not None:
            conf = json.loads((hu / "config.json").read_text()) if (hu / "config.json").exists() else {}
            args._event6.update(hu_model=(hu / "policy.npz").read_bytes(),
                                hu_range_model=(hu / "range.npz").read_bytes() if (hu / "range.npz").exists() else None,
                                hu_equity_samples=conf.get("equity_samples"))
    return args._event6


def check_clone_bots(agent_bots, clone_model=None):
    """Point the rollout workers at `clone_model` ($CLONE_MODEL) and check that every clone:<key>
    agent bot has a vector in it, so a typo fails here rather than in a worker."""
    import os
    names = [k for k in agent_bots or {} if k.startswith("clone:")]
    if clone_model:
        os.environ["CLONE_MODEL"] = str(Path(clone_model).resolve())
    if names:
        from field.styles import clone_key, clone_model as load_clone_model
        model = load_clone_model()
        for name in names:
            clone_key(model, name)
    return names


def saved_allin_rule(path):
    """The all-in rule stored with a checkpoint (.pt) or exported policy (.npz), or None."""
    if str(path).endswith(".npz"):
        return allin_rule_from_npz(np.load(path, allow_pickle=False))
    rule = (torch.load(path, map_location="cpu").get("cfg") or {}).get("allin_rule")
    return parse_allin_rule(rule) if rule else None


def resolve_allin_rule(flag, inherited=None):
    """The learner's all-in rule: `--allin-rule` when given ("off" turns it off), else the rule
    of the weights the run resumes or starts from (None if they have none)."""
    return inherited if flag is None else parse_allin_rule(flag)


def update_balance(factors, ema, results, targets, gain=0.05, decay=0.9, lo=0.1, hi=10.0):
    """Sampling factors that steer each rule bot's share of hands toward its weight.

    Sessions against some bots last longer (nits rarely bust anyone), so drawing
    opponents by weight alone gives those bots more than their share of hands.
    `results` holds this iteration's "seats:<name>" hand counts; `ema` their moving
    average. For each group of names in `targets` ({name: weight}), each factor is
    multiplied by (target share / observed share) ** gain, so the correction
    accumulates until shares match. Sessions persist across iterations, so shares
    respond to a new factor only as tables turn over; the small default gain keeps the
    correction from overshooting during that lag."""
    for name, row in results.items():
        if name.startswith(SEAT_HANDS):
            key = name[len(SEAT_HANDS):]
            ema[key] = decay * ema.get(key, row["hands"]) + (1 - decay) * row["hands"]
    for group in targets:
        seen = sum(ema.get(k, 0.0) for k in group)
        total = sum(group.values())
        if seen <= 0 or total <= 0:
            continue
        for k, w in group.items():
            share = max(ema.get(k, 0.0) / seen, 1e-3)
            factors[k] = float(np.clip(factors.get(k, 1.0) * ((w / total) / share) ** gain, lo, hi))
    return factors, ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--samples", type=int, default=12000, help="learner decisions per worker per iteration")
    add_rollout_args(ap)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=None,
                    help="decay the learning rate linearly from --lr to this by the last iteration")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--entropy-start", type=float, default=0.02)
    ap.add_argument("--entropy-end", type=float, default=0.003)
    ap.add_argument("--entropy-target", type=float, default=None,
                    help="instead of the start-to-end schedule, adjust the entropy bonus each iteration "
                         "toward this policy entropy (starting from --entropy-start)")
    ap.add_argument("--entropy-gain", type=float, default=0.2)
    ap.add_argument("--entropy-min", type=float, default=0.001)
    ap.add_argument("--entropy-max", type=float, default=0.02)
    ap.add_argument("--balance-hands", action="store_true",
                    help="steer each population archetype's and agent bot's share of hands toward its weight")
    ap.add_argument("--balance-gain", type=float, default=0.05)
    ap.add_argument("--snapshot", type=int, default=5)
    ap.add_argument("--pool-size", type=int, default=12)
    ap.add_argument("--resume", default=None, help="continue a run from its checkpoint.pt")
    ap.add_argument("--init-from", default=None,
                    help="start from a checkpoint's (or an exported .npz policy's) weights, with a fresh "
                         "optimizer, pool and count; fewer state features or actions are widened")
    ap.add_argument("--n-actions", type=int, default=N_ACTIONS,
                    help="policy outputs (6: the action set before the 2x pot size)")
    ap.add_argument("--frozen-opponents", default=None,
                    help="comma-separated policy .npz files: a fixed opponent pool (no snapshots join)")
    ap.add_argument("--pool-init", default=None,
                    help="comma-separated policy .npz files that start the opponent pool")
    ap.add_argument("--pool-anchors", default=None,
                    help="comma-separated policy .npz files that stay available for the whole run; "
                         "snapshots never evict them (see --anchor-picks). policy.npz@range.npz plays one "
                         "with its own range model; without @ it uses --range-model")
    ap.add_argument("--anchor-picks", type=int, default=2,
                    help="with --pool-anchors: how many of the 4 pool opponents drawn each iteration are anchors")
    ap.add_argument("--field-adaptive", action="store_true",
                    help="draw field bots less often the more the policy beats them (none drops out)")
    ap.add_argument("--field-cap", type=float, default=1000.0,
                    help="bb/100 against a field bot at which its weight reaches the floor")
    ap.add_argument("--field-floor", type=float, default=0.25, help="smallest field-bot sampling weight")
    ap.add_argument("--field-decay", type=float, default=0.9,
                    help="decay of the per-bot moving average of training bb/100 (--field-adaptive)")
    ap.add_argument("--adaptive-bots", nargs="?", const="300,0.25", default=None, metavar="CAP,FLOOR",
                    help="multiply each population archetype's and agent bot's weight by "
                         "max(FLOOR, 1 - clip(ema / CAP, 0, 1)), ema being the learner's moving-average "
                         "bb/100 against it; --balance-hands then steers toward these weights. "
                         "Bare flag: 300,0.25")
    ap.add_argument("--adaptive-decay", type=float, default=0.97,
                    help="with --adaptive-bots: per-iteration decay of the hand-weighted averages")
    ap.add_argument("--adaptive-min-hands", type=float, default=2000.0,
                    help="with --adaptive-bots: a bot's weight fades only once its decayed hand count "
                         "reaches this many hands")
    ap.add_argument("--value-warmup", type=int, default=0,
                    help="the first N iterations of a run train only the value heads (a critic meeting a new "
                         "reward, e.g. --event6-pool's objective, before its advantages steer the policy)")
    ap.add_argument("--time-limit-s", type=float, default=None,
                    help="stop after the iteration that passes this many seconds; saves checkpoint.pt on exit")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--privileged-critic", action="store_true",
                    help="advantage baseline from a value head that also sees the opponents' actual cards")
    ap.add_argument("--micro-batches", type=int, default=4,
                    help="split each minibatch into this many length-sorted parts (same update, less padding)")
    ap.add_argument("--torch-threads", type=int, default=None,
                    help="CPU threads for the learner (rollout workers use NumPy only)")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--arch", choices=("transformer", "query"), default="transformer")
    ap.add_argument("--seat-tokens", action="store_true", help="one transformer token per opponent seat")
    ap.add_argument("--cand-head", action="store_true", help="score each action from its candidate features")
    ap.add_argument("--init-npz", default=None, help="start a hand-query policy from exported weights")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="per-iteration weight moving average; snapshots and exports use it")
    ap.add_argument("--allin-rule", default=None,
                    help="K,B: the learner's all-in bet or raise is offered only up to K pots after calling, "
                         "or at effective stacks of at most B big blinds (nlhe.actions.allin_allowed); "
                         "'on' is 2.5,20, 'off' none. Default: the rule of --resume/--init-from weights, else none")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    if args.arch == "query":
        if args.privileged_critic:
            raise SystemExit("--privileged-critic needs the transformer architecture")
        model = HandQueryPolicy(d=args.d, heads=args.heads, ff=args.ff)
        if args.init_npz:
            load_query_npz(model, args.init_npz)
    else:
        model = PolicyTransformer(d=args.d, heads=args.heads, layers=args.layers, ff=args.ff,
                                  priv_dim=PRIV_DIM if args.privileged_critic else 0, n_actions=args.n_actions,
                                  seat_tokens=args.seat_tokens, cand_head=args.cand_head)
    start_iter = 0
    pool = []
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        state = ck["model"]
        if not args.privileged_critic:
            state = {k: v for k, v in state.items() if not k.startswith("pval_")}
        model.load_state_dict(state, strict=not args.privileged_critic)
        if args.privileged_critic and "pval_base.weight" not in state:
            init_privileged_head(model)
        start_iter = ck["iter"] + 1
        pool = ck.get("pool", [])
    elif args.init_from:
        # load_widened also accepts checkpoints trained with fewer state features.
        state = (npz_state_dict(args.init_from) if args.init_from.endswith(".npz")
                 else torch.load(args.init_from, map_location="cpu")["model"])
        load_widened(model, state)
    if args.pool_init:
        pool = [Path(f).read_bytes() for f in args.pool_init.split(",")] + pool
    anchor_specs = parse_anchors(args.pool_anchors)
    anchors = [Path(f).read_bytes() for f, _ in anchor_specs]
    anchor_ranges = [Path(r).read_bytes() if r else None for _, r in anchor_specs]
    anchor_names = args.pool_anchors.split(",") if args.pool_anchors else []
    frozen = None
    if args.frozen_opponents:
        frozen = [Path(f).read_bytes() for f in args.frozen_opponents.split(",")]
        pool = frozen
    source = args.resume or args.init_from or (args.init_npz if args.arch == "query" else None)
    inherited = saved_allin_rule(source) if source else None
    allin_rule = resolve_allin_rule(args.allin_rule, inherited)
    if args.allin_rule is None and inherited:
        print(f"all-in rule {inherited[0]:g},{inherited[1]:g} kept from {source}", flush=True)
    if allin_rule:
        model.cfg["allin_rule"] = allin_rule  # exports carry it (model_torch.allin_rule_arrays)
    args.allin_rule = f"{allin_rule[0]:g},{allin_rule[1]:g}" if allin_rule else "off"
    model.to(device)
    import copy
    ema_model = copy.deepcopy(model).cpu()
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.resume and "opt" in ck:
        try:
            opt.load_state_dict(ck["opt"])
        except ValueError:  # the parameters changed (a privileged head added or dropped)
            print("optimizer state does not match the model's parameters; starting a fresh optimizer", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    rng = np.random.default_rng(args.seed)
    range_bytes = Path(args.range_model).read_bytes() if args.range_model else None
    phh_bytes = Path(args.phh_model).read_bytes() if args.phh_model else None
    pop_weights = parse_weights(args.pop_weights)
    agent_bots = parse_weights(args.agent_bots)
    clones = check_clone_bots(agent_bots, args.clone_model)
    if clones:
        print(f"{len(clones)} copied bots among the agent bots, network {os.environ.get('CLONE_MODEL', 'default')}",
              flush=True)
    if (args.balance_hands or args.adaptive_bots) and args.population:
        from field.population import DEFAULT_WEIGHTS
        pop_weights = dict(DEFAULT_WEIGHTS, **(pop_weights or {}))  # archetypes left out keep their default
    adaptive = parse_adaptive(args.adaptive_bots) if args.adaptive_bots else None
    if adaptive:
        args.adaptive_bots = f"{adaptive[0]:g},{adaptive[1]:g}"
    bot_names = ([f"pop_{k}" for k in pop_weights or {}] if args.population else []) + list(agent_bots or {})
    if adaptive and not bot_names:
        print("--adaptive-bots has no population archetypes or agent bots to weight", flush=True)
    balance = dict(ck.get("balance", {})) if args.resume else {}
    seat_ema = dict(ck.get("seat_ema", {})) if args.resume else {}
    entropy_state = ck.get("entropy_coef", args.entropy_start) if args.resume else args.entropy_start
    ctx = mp.get_context("spawn")
    run_start = time.time()
    last_it = saved_it = None
    field_ema = dict(ck.get("field_ema", {})) if args.resume else {}
    bot_ema = dict(ck.get("bot_ema", {})) if args.resume else {}
    bot_hands = dict(ck.get("bot_hands", {})) if args.resume else {}
    with ctx.Pool(args.workers) as workers:
        for it in range(start_iter, args.iters):
            t0 = time.time()
            weights = policy_bytes(model)
            field_weights = (adaptive_field_weights(field_ema, cap=args.field_cap, floor=args.field_floor)
                             if args.field_adaptive else None)
            chosen, picked = draw_pool(rng, pool, anchors, args.anchor_picks)
            pop_now, agents_now, balance_targets = bot_weights(
                pop_weights if args.population else None, agent_bots, balance,
                ({k: v for k, v in bot_ema.items() if bot_hands.get(k, 0.0) >= args.adaptive_min_hands}
                 if adaptive else None), *(adaptive or ()))
            cfg = rollout_cfg(args, range_bytes, phh_bytes, field_weights, pop_now, agents_now)
            cfg["pool_range_models"] = anchor_range_models(picked, len(chosen), anchor_ranges)
            jobs = [(weights, chosen, int(rng.integers(2**31)), args.samples, cfg)
                    for _ in range(args.workers)]
            results = workers.map(rollout, jobs)
            t1 = time.time()
            data = {k: np.concatenate([r[0][k] for r in results]) for k in results[0][0]}
            frac = min(1.0, it / max(1, args.iters - 1))
            if args.time_limit_s:  # schedules follow whichever limit is closer
                frac = max(frac, min(1.0, (time.time() - run_start) / args.time_limit_s))
            if args.entropy_target is not None:
                entropy_coef = entropy_state
            else:
                entropy_coef = args.entropy_start + frac * (args.entropy_end - args.entropy_start)
            lr = args.lr if args.lr_end is None else args.lr + frac * (args.lr_end - args.lr)
            for group in opt.param_groups:
                group["lr"] = lr
            model.train()
            value_only = it < args.value_warmup
            stats = ppo_update(model, opt, to_device(data, device, input_names(model)), args, entropy_coef,
                               value_only=value_only)
            if args.ema > 0:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_state[k].mul_(args.ema).add_(v.detach().cpu(), alpha=1 - args.ema)
                ema_model.load_state_dict(ema_state)
            t2 = time.time()
            record = {
                "iter": it, "samples": int(len(data["act"])),
                "rollout_s": round(t1 - t0, 1), "learn_s": round(t2 - t1, 1),
                "entropy_coef": round(entropy_coef, 4), "lr": lr, **({"value_only": True} if value_only else {}),
                **{k: round(v, 4) for k, v in stats.items()},
                "value_mean_bb": round(float(data["ret"].mean()) * REWARD_SCALE, 3),
                "adv_std": round(float(data["adv"].std()), 4),  # before normalization
                "results": summarize_stats([r[1] for r in results]),
                "mix": action_mix(data),
                "players": players_mix(data),
            }
            if anchors:
                record["anchor_picks"] = [anchor_names[i] for i in picked]
                record["snapshots_in_pool"] = len(pool)
            if args.entropy_target is not None:
                step = args.entropy_gain * (args.entropy_target - stats["ent"]) / args.entropy_target
                entropy_state = float(np.clip(entropy_coef * np.exp(step), args.entropy_min, args.entropy_max))
            if args.balance_hands:
                balance, seat_ema = update_balance(balance, seat_ema, record["results"], balance_targets,
                                                   gain=args.balance_gain)
                record["balance"] = {k: round(v, 3) for k, v in balance.items()}
            if adaptive:
                record["bot_weights"] = {k: round(w, 4) for group in balance_targets for k, w in group.items()}
                bot_ema, bot_hands = update_bot_ema(bot_ema, bot_hands, record["results"], args.adaptive_decay,
                                                    names=bot_names)
                record["bot_ema"] = {k: round(v, 1) for k, v in bot_ema.items()}
                record["bot_hands"] = {k: round(v) for k, v in bot_hands.items()}
            if args.field_adaptive:
                record["field_weights"] = {k: round(v, 3) for k, v in field_weights.items()}
                field_ema = update_field_ema(field_ema, record["results"], args.field_decay)
                record["field_ema"] = {k: round(v, 1) for k, v in field_ema.items()}
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            field = {k: v["bb_per_100"] for k, v in record["results"].items()
                     if k != "self" and not k.startswith(SEAT_HANDS)}
            print(f"it {it} n={record['samples']} roll {record['rollout_s']}s learn {record['learn_s']}s "
                  f"ent {stats['ent']:.3f} kl {stats['kl']:.4f} vl {stats['vl']:.3f} | {field}", flush=True)
            if (it + 1) % args.snapshot == 0:
                snap = policy_bytes(ema_model) if args.ema > 0 else weights
                if frozen is None:
                    pool.append(snap)
                    pool = pool[-args.pool_size:]
                export_policy(model, out / f"policy_{it + 1:04d}.npz")
                if args.ema > 0:
                    export_policy(ema_model, out / f"policy_ema_{it + 1:04d}.npz")
                save_checkpoint(out / "checkpoint.pt", model, opt, it, pool, field_ema=field_ema, bot_ema=bot_ema, bot_hands=bot_hands,
                                balance=balance, seat_ema=seat_ema, entropy_coef=entropy_state)
                saved_it = it
            export_policy(model, out / "policy_latest.npz")
            if args.ema > 0:
                export_policy(ema_model, out / "policy_ema_latest.npz")
            last_it = it
            if args.time_limit_s and time.time() - run_start >= args.time_limit_s:
                print(f"time limit of {args.time_limit_s:.0f}s reached after iteration {it}", flush=True)
                break
    if last_it is not None and saved_it != last_it:  # keep the final state resumable
        save_checkpoint(out / "checkpoint.pt", model, opt, last_it, pool, field_ema=field_ema, bot_ema=bot_ema, bot_hands=bot_hands,
                        balance=balance, seat_ema=seat_ema, entropy_coef=entropy_state)


if __name__ == "__main__":
    main()
