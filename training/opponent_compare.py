# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Side-by-side evaluation of opponent models (`train_opponent.py`) on the same rows.

Subcommands, run in this order (the evals can run in parallel):

    prepare    test-session rows of a simulated data file -> eval_sim.npz (smaller to load)
    pairs      paired-opponent data with long sessions (`opponent_pairs.PAIRS`)
    baselines  model-free numbers: the shipped range model (raw and calibrated) and running
               reply frequencies on every evaluation set -> baselines.npz
    eval       one model on every set -> <name>.json: reads and replies on simulated test
               sessions, simulated held-out opponents, real held-out bots and real later
               matches; gains from the opponent state by hands seen; known-bot prefill and
               stale profiles; the paired-opponent test (separability of the two players from
               the state, fold rates to small and large bets, predicted parameters)
    report     the per-model files and baselines -> report.txt, with a summary and the gate

The gate (written down before the results):
  1. reads on held-out opponents at least as good as the shipped model with its calibrator
     (simulated held-out and real held-out bots);
  2. replies on real held-out bots: log loss at most the running count of each bot's replies,
     overall and in every hands-seen bin with enough rows (`reply_gate`);
  3. the paired test: the state tells the two players apart with at least 65% accuracy on
     held-out sessions after 20+ hands, and the predicted fold rate to large bets differs
     between them in the observed direction by at least half of what an ideal estimate shows
     on the same rows (`ideal_pairs`: the population's Beta prior updated with the opponent's
     earlier large-bet replies). The observed gap is out of reach at 20-50 hands, where an
     opponent has faced only a few large bets; the report also shows the old criterion
     (half the observed gap).

    python training/opponent_compare.py eval --name M --weights run/M/stage_b.pt --pool mean --aux \\
        --sim run/eval_sim.npz --heldout run/data_heldout.npz --real run/real.npz --pairs run/pairs_data.npz \\
        --baselines run/compare/baselines.npz --out run/compare/M.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe.features import SEATS_START  # noqa: E402
from training.opponent_torch import OpponentNet  # noqa: E402
from training.train_opponent import (SHIPPED_HU_RANGE, Batcher, Groups, _t, evaluate, load, old_model_eval,  # noqa: E402
                                     prefill_eval, prefill_summary, real_splits, real_summary, response_baseline,
                                     response_baseline_bot, response_baseline_cross, save, summarize)

PAIR_GATE_ACC = 0.65
PAIR_GATE_GAP = 0.5
REPLY_GATE_MIN_ROWS = 300  # a hands-seen bin counts in the reply gate with at least this many reply rows
SMALL_BET, LARGE_BETS = (2,), (4, 5, 6)  # our 0.33-pot bet; our 1.25-pot, all-in and 2x-pot bets


def strength():
    from training.selfplay import tables
    return tables().preflop[C.COMBO_CLASS.astype(np.int64), 0]


def load_real(path):
    z = np.load(path, allow_pickle=False)
    rows = {k[2:]: z[k] for k in z.files if k.startswith("r_")}
    hands = {k[2:]: z[k] for k in z.files if k.startswith("h_")}
    return rows, hands, json.loads(str(z["info"]))


# ---------------------------------------------------------------- prepare and pairs

def cmd_prepare(args):
    rows, hands = load(args.data)
    G = Groups(rows, hands)
    test = G.split(args.seed)["test"]
    sessions = np.unique(G.session_of[test])
    rk = np.isin(rows["session"], sessions)
    hk = np.isin(hands["session"], sessions)
    save(args.out, {k: v[rk] for k, v in rows.items()}, {k: v[hk] for k, v in hands.items()})
    print(f"test sessions {len(sessions)}, rows {int(rk.sum())}, hand records {int(hk.sum())}")


def cmd_pairs(args):
    """Both paired opponents against the v6 heads-up learner, in long rebuy sessions."""
    from pathlib import Path as P
    from training import opponent_pairs as OP
    from training import selfplay as SP
    from training.train_opponent import DEFAULT_POLICY, DEFAULT_RANGE
    from training.train_range import build_cfg
    parts = []
    for i, name in enumerate(OP.PAIRS):
        OP.register(name, OP.PAIRS[name])
        cfg = build_cfg(argparse.Namespace(format="hu", population=True, mix_pool=0.0, pop_weights=None,
                                           agent_bots=name, agent_share=1.0, style_share=0.0, tilt_extreme=0.0,
                                           freezeout=0.3, deep_share=0.5, p_self=0.0, p_pool=0.0, tables=12,
                                           policy_range_model=str(DEFAULT_RANGE)))
        cfg.update(record_opponent=True, session_hands=(150, 450), rebuy=True)
        data, _ = SP.rollout((P(DEFAULT_POLICY).read_bytes(), [], args.seed + i, args.decisions, cfg))
        rows, hands = data["range"], data["opp_hands"]
        rows["session"] = rows["session"] * 2 + i
        hands["session"] = hands["session"] * 2 + i
        parts.append((rows, hands))
        print(f"{name}: {len(rows['session'])} rows, {len(hands['session'])} hand records", flush=True)
    keys_r = [k for k in parts[0][0] if all(k in p[0] for p in parts)]
    keys_h = [k for k in parts[0][1] if all(k in p[1] for p in parts)]
    save(args.out, {k: np.concatenate([p[0][k] for p in parts]) for k in keys_r},
         {k: np.concatenate([p[1][k] for p in parts]) for k in keys_h})


# ---------------------------------------------------------------- baselines

def cmd_baselines(args):
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    out = {}
    t0 = time.time()
    srows, shands = load(args.sim)
    GS = Groups(srows, shands)
    groups = np.arange(GS.n)
    out["sim_old"] = np.stack(old_model_eval(GS, groups, args.baseline), axis=1)
    out["sim_base"] = np.stack(response_baseline(GS, groups, groups), axis=1)  # running counts; global from the same set
    hrows, hhands = load(args.heldout)
    GH = Groups(hrows, hhands)
    hg = np.arange(GH.n)
    out["heldout_old"] = np.stack(old_model_eval(GH, hg, args.baseline), axis=1)
    out["heldout_base"] = np.stack(response_baseline_cross(GS, groups, GH, hg), axis=1)
    if args.copies and Path(args.copies).exists():
        crows, chands = load(args.copies)
        GC = Groups(crows, chands)
        cg = np.arange(GC.n)
        out["copies_old"] = np.stack(old_model_eval(GC, cg, args.baseline), axis=1)
        out["copies_base"] = np.stack(response_baseline(GC, cg, cg), axis=1)
        del crows, chands, GC
    rrows, rhands, info = load_real(args.real)
    RG = Groups(rrows, rhands)
    rs, hold = real_splits(RG, info, args.real_seed, args.real_holdout_bots)
    for key in ("heldout", "later"):
        out[f"real_{key}_old"] = np.stack(old_model_eval(RG, rs[key], args.baseline), axis=1)
        out[f"real_{key}_base"] = np.stack(response_baseline(RG, rs["train"], rs[key]), axis=1)
    out["real_later_bot"] = np.stack(response_baseline_bot(RG, rs["train"], rs["later"]), axis=1)
    np.savez(args.out, **out, info=np.array(json.dumps({"heldout_bots": [info["bots"][h] for h in hold],
                                                        "seconds": time.time() - t0})))
    print(f"baselines in {time.time() - t0:.0f} s")


def _tuple(a):
    return tuple(a[:, i] for i in range(a.shape[1])) if a is not None and len(a) else None


# ---------------------------------------------------------------- eval

@torch.no_grad()
def all_states(model, G, batcher):
    """Opponent state and hands seen for every row, in row order (full history, nothing hidden)."""
    n_rows = len(G.rows["session"])
    states = np.zeros((n_rows, model.state_dim), np.float32)
    seen = np.zeros(n_rows)
    for i in range(0, G.n, 48):
        gs = np.arange(i, min(i + 48, G.n))
        rec, keep, rows, start, end, hid = batcher.build(gs)
        if not len(rows):
            continue
        vec = batcher.encode(model, rec)
        for j in range(0, len(rows), 1024):
            sl = slice(j, j + 1024)
            b = batcher.row_tensors(rows[sl])
            st, n = batcher.state_from_vec(model, vec, keep, start[sl], end[sl], hid[sl], b)
            states[rows[sl]] = st.cpu().numpy()
            seen[rows[sl]] = n.cpu().numpy()
    return states, seen


def fold_prior(G):
    """Beta prior on an opponent's fold rate to our large bets, fitted by moments to the
    (session, observer, target) groups of a simulated set: mean = pooled fold rate, strength
    k = m(1 - m) / between-group variance - 1, with the variance of each group's rate net of
    its binomial noise; groups with at least 5 such replies. Returns (mean, k, groups)."""
    R = G.rows
    f, n = np.zeros(G.n), np.zeros(G.n)
    m = (R["response"] >= 0) & np.isin(R["our_action"], LARGE_BETS)
    np.add.at(f, G.row_group[m], (R["response"][m] == 0).astype(float))
    np.add.at(n, G.row_group[m], 1.0)
    ok = n >= 5
    if ok.sum() < 10:
        return 0.5, 10.0, int(ok.sum())
    mean = f[ok].sum() / n[ok].sum()
    p = f[ok] / n[ok]
    between = p.var() - np.mean(mean * (1 - mean) / n[ok])
    k = mean * (1 - mean) / between - 1 if between > 1e-6 else 500.0
    return float(mean), float(np.clip(k, 2.0, 500.0)), int(ok.sum())


def earlier_reply_counts(rows, G):
    """Per row: (folds, replies) to our small bet and to our large bets in the group's
    earlier hands (the hands the opponent state has seen), shape (rows, 4)."""
    out = np.zeros((len(rows["session"]), 4))
    has = rows["response"] >= 0
    small = has & np.isin(rows["our_action"], SMALL_BET)
    large = has & np.isin(rows["our_action"], LARGE_BETS)
    fold = rows["response"] == 0
    for g in range(G.n):
        rs = G.rows_of[g]
        if not len(rs):
            continue
        run = np.zeros(4)
        pending = np.zeros(4)
        hand = rows["hand_number"][rs[0]]
        for r in rs:
            if rows["hand_number"][r] != hand:
                run += pending
                pending[:] = 0
                hand = rows["hand_number"][r]
            out[r] = run
            pending += (small[r] * fold[r], small[r], large[r] * fold[r], large[r])
    return out


def ideal_pairs(rows, G, prior, test_rows, member, bins):
    """What reply counts alone can show about the paired opponents, as a reference for the
    model at each hand count (`opponent_compare` gate, phase 1d):
      gap      a Beta-binomial estimate of each opponent's fold rate to our large bets, the
               population prior (`fold_prior`) updated with the opponent's large-bet replies
               in earlier hands; its mean over each member's large-bet rows, reader minus blind;
      accuracy a Bayes classifier between the two members from the earlier small- and
               large-bet replies, given each member's true fold rates (pooled over all its
               sessions) and equal prior odds."""
    cnt = earlier_reply_counts(rows, G)
    mean, k, _ = prior
    post = (k * mean + cnt[:, 2]) / (k + cnt[:, 3])
    has = rows["response"] >= 0
    fold = rows["response"] == 0
    rate = {}
    for i in (0, 1):
        for j, acts in ((0, SMALL_BET), (1, LARGE_BETS)):
            m = has & (member == i) & np.isin(rows["our_action"], acts)
            rate[i, j] = float(np.clip(fold[m].mean() if m.any() else 0.5, 0.01, 0.99))
    llr = np.zeros(len(member))  # log odds of size_blind (member 1)
    for j in (0, 1):
        f, n = cnt[:, 2 * j], cnt[:, 2 * j + 1]
        llr += f * np.log(rate[1, j] / rate[0, j]) + (n - f) * np.log((1 - rate[1, j]) / (1 - rate[0, j]))
    acc = {}
    for nmin in bins:
        te = test_rows & (G.prior >= nmin)
        if te.sum() >= 50:
            acc[str(nmin)] = float(((llr[te] > 0) == (member[te] == 1)).mean())
    return post, acc, {f"{i},{j}": v for (i, j), v in rate.items()}


@torch.no_grad()
def paired_test(model, pairs_path, device, st, prior=None):
    from field.population import PARAM_HIGH, PARAM_LOW, PARAM_NAMES
    from training.opponent_pairs import logistic_accuracy
    rows, hands = load(pairs_path)
    G = Groups(rows, hands)
    b = Batcher(G, device, st)
    S, seen = all_states(model, G, b)
    y = (rows["session"] % 2).astype(float)  # 1 = size_blind
    tracked = np.concatenate([rows["numeric"][:, 46:52], rows["numeric"][:, SEATS_START + 8:SEATS_START + 16]], axis=1)
    sessions = np.unique(rows["session"])
    rng = np.random.default_rng(0)
    test_s = set(rng.choice(sessions, len(sessions) // 3, replace=False).tolist())
    is_test = np.array([s in test_s for s in rows["session"]])
    member = (rows["session"] % 2).astype(int)
    bins = (1, 5, 10, 20, 50, 100, 200)
    post, bayes_acc, member_rates = ideal_pairs(rows, G, prior or (0.5, 10.0, 0), is_test, member, bins)
    acc = {}
    for n in bins:
        sel = G.prior >= n
        tr = np.nonzero(sel & ~is_test)[0]
        te = np.nonzero(sel & is_test)[0]
        if len(te) < 50 or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        acc[str(n)] = {"rows": int(len(te)), "tracked": logistic_accuracy(tracked, y, tr, te),
                       "state": logistic_accuracy(S, y, tr, te), "bayes_replies": bayes_acc.get(str(n))}
    ev = evaluate(model, G, np.arange(G.n), b)
    pos = {int(r): i for i, r in enumerate(ev["rows"])}
    order = np.array([pos[r] for r in range(len(rows["session"]))])
    pf, pe = ev["pfold"][order], ev["pfold_empty"][order]
    has = (rows["response"] >= 0) & (G.prior >= 20)
    folds = {}
    for name, i in (("size_reader", 0), ("size_blind", 1)):
        for label, acts in (("small", list(SMALL_BET)), ("large", list(LARGE_BETS))):
            m = has & ((rows["session"] % 2) == i) & np.isin(rows["our_action"], acts)
            if m.sum() < 20:
                continue
            folds[f"{name} {label}"] = {"rows": int(m.sum()), "observed": float((rows["response"][m] == 0).mean()),
                                         "state": float(np.nanmean(pf[m])), "empty": float(np.nanmean(pe[m]))}
            if label == "large":
                folds[f"{name} {label}"]["ideal"] = float(post[m].mean())
    # the large-bet fold gap by hands seen: observed, the model's and the ideal estimate's
    gap_by_n = {}
    large = (rows["response"] >= 0) & np.isin(rows["our_action"], LARGE_BETS)
    for lo, hi in ((20, 50), (50, 100), (100, 200), (200, 10**6)):
        sel = large & (G.prior >= lo) & (G.prior < hi)
        a, b_ = sel & (member == 0), sel & (member == 1)
        if a.sum() < 20 or b_.sum() < 20:
            continue
        fold = rows["response"] == 0
        gap_by_n[f"{lo}-{hi - 1}" if hi < 10**6 else f"{lo}+"] = {
            "rows": int(sel.sum()), "observed": float(fold[a].mean() - fold[b_].mean()),
            "state": float(np.nanmean(pf[a]) - np.nanmean(pf[b_])), "ideal": float(post[a].mean() - post[b_].mean())}
    params = {}
    if getattr(model, "has_aux", False):
        late = G.prior >= 20
        pred = model.aux(_t(S[late], device)).cpu().numpy()
        for name, i in (("size_reader", 0), ("size_blind", 1)):
            m = (rows["session"][late] % 2) == i
            if not m.any():
                continue
            d = {}
            for k in ("read", "margin", "bluff", "value"):
                j = PARAM_NAMES.index(k)
                d[k] = float(PARAM_LOW[k] + pred[m, j].mean() * (PARAM_HIGH[k] - PARAM_LOW[k]))
            d["fold_by_size"] = pred[m, -5:].mean(0).round(3).tolist()
            params[name] = d
    gate = None
    a20 = [v["state"] for k, v in acc.items() if int(k) >= 20]
    if a20 and "size_reader large" in folds and "size_blind large" in folds:
        obs_gap = folds["size_reader large"]["observed"] - folds["size_blind large"]["observed"]
        pred_gap = folds["size_reader large"]["state"] - folds["size_blind large"]["state"]
        ideal_gap = folds["size_reader large"]["ideal"] - folds["size_blind large"]["ideal"]
        sign = np.sign(obs_gap) or 1.0
        need = PAIR_GATE_GAP * max(ideal_gap * sign, 0.0)
        acc_ok = bool(np.mean(a20) >= PAIR_GATE_ACC)
        gate = {"accuracy_20plus": float(np.mean(a20)), "observed_large_gap": obs_gap, "predicted_large_gap": pred_gap,
                "ideal_large_gap": float(ideal_gap), "required_gap": float(need),
                "pass": bool(acc_ok and pred_gap * sign >= need),
                "pass_vs_observed": bool(acc_ok and pred_gap * sign >= PAIR_GATE_GAP * abs(obs_gap))}
    return {"accuracy": acc, "folds": folds, "gap_by_seen": gap_by_n, "predicted_params": params, "gate": gate,
            "ideal": {"prior_mean": (prior or (0.5,))[0], "prior_strength": (prior or (0.5, 10.0))[1],
                      "prior_groups": (prior or (0, 0, 0))[2], "member_fold_rates": member_rates},
            "rows": int(len(rows["session"]))}


@torch.no_grad()
def aux_quality(model, G, batcher, ev_rows_states):
    """Mean squared error of the predicted parameters on population rows after 20+ hands,
    against predicting the training mean (a constant)."""
    if not getattr(model, "has_aux", False) or "opp_params" not in G.rows:
        return None
    S, seen = ev_rows_states
    m = G.rows["opp_has_params"] & (seen >= 20)
    if m.sum() < 50:
        return None
    pred = model.aux(_t(S[m], batcher.device)).cpu().numpy()[:, :G.rows["opp_params"].shape[1]]
    tgt = G.rows["opp_params"][m]
    from field.population import PARAM_NAMES
    per = ((pred - tgt) ** 2).mean(0)
    const = ((tgt - tgt.mean(0)) ** 2).mean(0)
    return {"rows": int(m.sum()), "mse": float(per.mean()), "constant_mse": float(const.mean()),
            "by_param": {k: [round(float(per[i]), 4), round(float(const[i]), 4)] for i, k in enumerate(PARAM_NAMES)}}


def cmd_eval(args):
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    st = strength()
    model = OpponentNet(pool=args.pool, aux=args.aux).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    base = np.load(args.baselines, allow_pickle=False) if args.baselines and Path(args.baselines).exists() else None

    def g(k):
        return _tuple(base[k]) if base is not None and k in base.files else None

    out = {"name": args.name, "pool": args.pool, "aux": bool(args.aux), "weights": str(args.weights)}
    t0 = time.time()
    srows, shands = load(args.sim)
    GS = Groups(srows, shands)
    bs = Batcher(GS, device, st)
    ev = evaluate(model, GS, np.arange(GS.n), bs)
    out["sim_test"] = summarize(GS, ev, g("sim_old"), g("sim_base"))
    prior = fold_prior(GS)
    if not args.light:
        out["sim_test"]["aux_quality"] = aux_quality(model, GS, bs, all_states(model, GS, bs))
    if args.copies and Path(args.copies).exists():
        crows, chands = load(args.copies)
        GC = Groups(crows, chands)
        bc = Batcher(GC, device, st)
        out["sim_copies"] = summarize(GC, evaluate(model, GC, np.arange(GC.n), bc), g("copies_old"), g("copies_base"))
        del crows, chands, GC, bc
    hrows, hhands = load(args.heldout)
    GH = Groups(hrows, hhands)
    bh = Batcher(GH, device, st)
    out["sim_heldout"] = summarize(GH, evaluate(model, GH, np.arange(GH.n), bh), g("heldout_old"), g("heldout_base"))
    print(f"[{args.name}] simulated sets done ({time.time() - t0:.0f} s)", flush=True)
    rrows, rhands, info = load_real(args.real)
    RG = Groups(rrows, rhands)
    rs, hold = real_splits(RG, info, args.real_seed, args.real_holdout_bots)
    rb = Batcher(RG, device, st)
    out["real_heldout_bots"] = [info["bots"][h] for h in hold]
    for key in ("heldout", "later"):
        evs = {args.name: evaluate(model, RG, rs[key], rb)}
        out[f"real_{key}"] = real_summary(RG, info, evs, g(f"real_{key}_old"), g(f"real_{key}_base"),
                                          g("real_later_bot") if key == "later" else None)
    print(f"[{args.name}] real sets done ({time.time() - t0:.0f} s)", flush=True)
    if not args.light:
        out["prefill"] = prefill_summary(RG, info, prefill_eval(model, RG, rs, info, rb))
        print(f"[{args.name}] prefill done ({time.time() - t0:.0f} s)", flush=True)
        if args.pairs and Path(args.pairs).exists():
            out["pairs"] = paired_test(model, args.pairs, device, st, prior)
            print(f"[{args.name}] paired test done ({time.time() - t0:.0f} s)", flush=True)
    out["seconds"] = time.time() - t0
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))


# ---------------------------------------------------------------- report

def _f(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x == x else "-"


def reply_gate(m):
    """The reply gate on real held-out bots: reply log loss at most the running count's
    overall and in every hands-seen bin with at least REPLY_GATE_MIN_ROWS rows. `crossover`
    is the first bin from which the model is at or below the running count in every later
    counted bin."""
    r = m["real_heldout"]
    name = m["name"]
    overall_m, overall_b = r["reply_log_loss"].get(name), r["reply_log_loss"].get("baseline_running")
    by = r.get("reply_vs_running_by_seen")
    if overall_m is None or overall_b is None or by is None:
        return None
    counted = [(k, v) for k, v in by.items() if v["rows"] >= REPLY_GATE_MIN_ROWS]
    worse = [k for k, v in counted if v[name] > v["baseline_running"]]
    crossover = None
    for i, (k, _) in enumerate(counted):
        if all(v[name] <= v["baseline_running"] for _, v in counted[i:]):
            crossover = k
            break
    ok = overall_m <= overall_b
    return {"pass": bool(ok and not worse), "overall": bool(ok), "worse_bins": worse, "crossover": crossover}


def cmd_report(args):
    models = [json.loads(Path(p).read_text()) for p in args.inputs if Path(p).exists()]
    names = [m["name"] for m in models]
    lines = []

    def sim_row(m, key):
        c = m[key]["combo"]["all"]
        r = m[key]["response"]
        return c, r

    # summary
    summary = ["== summary"]
    if models:
        ref = models[0]
        c0, _ = sim_row(ref, "sim_heldout")
        summary.append(f"shipped range model with its calibrator, simulated held-out reads {_f(c0.get('shipped_calibrated'))}; "
                       f"real held-out bots {_f(ref['real_heldout']['combo_log_loss_known'].get('on_those_rows', {}).get('shipped_calibrated'))}")
    for m in models:
        ch, rh = sim_row(m, "sim_heldout")
        rr = m["real_heldout"]["combo_log_loss_known"]
        real_c = rr.get("on_those_rows", {}).get(m["name"])
        ship_c = rr.get("on_those_rows", {}).get("shipped_calibrated")
        reads_ok = (ch["new"] <= ch.get("shipped_calibrated", 9e9)) and (real_c is not None and ship_c is not None
                                                                       and real_c <= ship_c)
        pg = (m.get("pairs") or {}).get("gate")
        if pg and "ideal_large_gap" in pg:
            pair_txt = (("pass" if pg["pass"] else "fail") + f" (accuracy {pg['accuracy_20plus']:.3f}, large-bet fold gap "
                        f"{pg['predicted_large_gap']:+.3f} predicted vs {pg['ideal_large_gap']:+.3f} ideal estimate, "
                        f"{pg['observed_large_gap']:+.3f} observed; against the observed gap "
                        f"{'pass' if pg['pass_vs_observed'] else 'fail'})")
        elif pg:
            pair_txt = ("pass" if pg["pass"] else "fail") + f" (accuracy {pg['accuracy_20plus']:.3f}, large-bet fold " \
                f"gap {pg['predicted_large_gap']:+.3f} predicted vs {pg['observed_large_gap']:+.3f} observed)"
        else:
            pair_txt = "not run"
        rep_real = m["real_heldout"]["reply_log_loss"]
        rg = reply_gate(m)
        rg_txt = (f"{'pass' if rg['pass'] else 'fail'} (overall {'ok' if rg['overall'] else 'worse'}, "
                  f"bins worse: {', '.join(rg['worse_bins']) or 'none'}, at or below the running count from "
                  f"{rg['crossover'] or 'no bin'})") if rg else "not run"
        summary.append(f"{m['name']}: reads sim held-out {_f(ch['new'])}, real held-out bots {_f(real_c)} -> "
                       f"{'pass' if reads_ok else 'fail'}; replies real held-out {_f(rep_real.get(m['name']))} vs running "
                       f"count {_f(rep_real.get('baseline_running'))} -> {rg_txt}; paired test {pair_txt}")
    lines += summary + [""]
    if args.notes and Path(args.notes).exists():
        lines += ["== run notes", Path(args.notes).read_text().rstrip(), ""]
    # reads
    lines.append("== reads: combo cross-entropy (nats; lower is better)")
    hdr = f"{'set':28s}" + "".join(f"{n:>12s}" for n in names) + f"{'uniform':>10s}{'shipped':>10s}{'+calib':>10s}"
    lines.append(hdr)
    sim_sets = [("sim_test", "simulated test"), ("sim_heldout", "simulated held-out")]
    if all("sim_copies" in m for m in models):
        sim_sets.append(("sim_copies", "simulated copies (test)"))
    for key, label in sim_sets:
        for sub in ("all", "river", "facing big bet"):
            vals = [m[key]["combo"][sub]["new"] for m in models]
            c = models[0][key]["combo"][sub]
            lines.append(f"{label + ' ' + sub:28s}" + "".join(f"{_f(v):>12s}" for v in vals)
                         + f"{_f(c['uniform']):>10s}{_f(c.get('shipped_raw')):>10s}{_f(c.get('shipped_calibrated')):>10s}")
    for key, label in (("real_heldout", "real held-out bots"), ("real_later", "real later matches")):
        rows_ = [m[key]["combo_log_loss_known"].get("on_those_rows", {}) for m in models]
        vals = [r.get(m["name"]) for r, m in zip(rows_, models)]
        r0 = rows_[0]
        lines.append(f"{label:28s}" + "".join(f"{_f(v):>12s}" for v in vals)
                     + f"{_f(r0.get('uniform')):>10s}{_f(r0.get('shipped_raw')):>10s}{_f(r0.get('shipped_calibrated')):>10s}")
    lines.append("")
    lines.append("== replies: log loss of the opponent's reply to our action, summed over hidden cards (nats)")
    lines.append(f"{'set':28s}" + "".join(f"{n:>12s}" for n in names) + f"{'running':>10s}{'bot hist':>10s}")
    for key, label in sim_sets:
        vals = [m[key]["response"]["marginal"] for m in models]
        b = models[0][key]["response"]
        lines.append(f"{label:28s}" + "".join(f"{_f(v):>12s}" for v in vals) + f"{_f(b.get('baseline_running')):>10s}{'-':>10s}")
    for key, label in (("real_heldout", "real held-out bots"), ("real_later", "real later matches")):
        vals = [m[key]["reply_log_loss"].get(m["name"]) for m in models]
        b = models[0][key]["reply_log_loss"]
        lines.append(f"{label:28s}" + "".join(f"{_f(v):>12s}" for v in vals)
                     + f"{_f(b.get('baseline_running')):>10s}{_f(b.get('baseline_bot_history')):>10s}")
    lines.append("")
    lines.append("== reply gate: real held-out bots, reply log loss by hands seen, model / running count (a bin counts "
                 f"with {REPLY_GATE_MIN_ROWS}+ rows)")
    for m in models:
        by = m["real_heldout"].get("reply_vs_running_by_seen")
        if not by:
            continue
        lines.append(f"-- {m['name']}: " + "; ".join(
            f"{k} {_f(v[m['name']])}/{_f(v['baseline_running'])} (n={v['rows']})" for k, v in by.items()))
    lines.append("")
    lines.append("== gain from the opponent state over an empty state, by hands seen (reply / combo, nats)")
    for key, label in (("real_heldout", "real held-out bots"), ("real_later", "real later matches")):
        lines.append(f"-- {label}")
        bins = list(models[0][key]["state_by_seen"].keys())
        for bn in bins:
            cells = []
            for m in models:
                v = m[key]["state_by_seen"].get(bn)
                cells.append(f"{m['name']} {_f(v['reply_gain'], 3) if v and v['reply_gain'] is not None else '-'}"
                             f"/{_f(v['combo_gain'], 3) if v and v['combo_gain'] is not None else '-'}")
            lines.append(f"   {bn:>8s}: " + "  ".join(cells))
    lines.append("-- simulated held-out (combo gain / reply gain, all opponents)")
    for bn in models[0]["sim_heldout"]["state_by_seen"].get("all", {}):
        cells = []
        for m in models:
            v = m["sim_heldout"]["state_by_seen"].get("all", {}).get(bn)
            cells.append(f"{m['name']} {_f(v['combo_gain'], 3) if v else '-'}/"
                         f"{_f(v['reply_gain'], 3) if v and v['reply_gain'] is not None else '-'}")
        lines.append(f"   {bn:>8s}: " + "  ".join(cells))
    lines.append("")
    lines.append("== known-bot prefill on known bots' later matches (combo / reply)")
    for m in models:
        p = m.get("prefill")
        if not p:
            continue
        lines.append(f"-- {m['name']}: " + "; ".join(f"{k} {_f(v['combo'])}/{_f(v['reply'])}" for k, v in p["overall"].items()))
        for bn, row in p["by_seen"].items():
            lines.append(f"   {bn:>6s}: " + "; ".join(f"{k} {_f(v['combo'])}/{_f(v['reply'])}" for k, v in row.items()))
        if "stale_profile" in p:
            s = p["stale_profile"]
            lines.append("   stale: " + "; ".join(f"{k} {_f(s[k]['combo'])}/{_f(s[k]['reply'])}"
                                                for k in ("empty", "own_200", "other_version_200"))
                         + " | first 5 hands: " + "; ".join(f"{k} {_f(v['combo'])}/{_f(v['reply'])}"
                                                           for k, v in s["first_5_hands"].items()))
    lines.append("")
    lines.append("== paired-opponent test (gate: accuracy >= "
                 f"{PAIR_GATE_ACC} after 20+ hands and a predicted large-bet fold gap >= {PAIR_GATE_GAP} x the ideal "
                 "estimate's on the same rows)")
    ideal = next((m["pairs"].get("ideal") for m in models if m.get("pairs") and m["pairs"].get("ideal")), None)
    if ideal:
        lines.append(f"   ideal estimate: Beta prior on the fold rate to our large bets fitted to the simulated test "
                     f"groups (mean {ideal['prior_mean']:.3f}, strength {ideal['prior_strength']:.1f} replies, "
                     f"{ideal['prior_groups']} groups), updated with the opponent's large-bet replies in earlier hands; "
                     "accuracy reference: a Bayes classifier on earlier small- and large-bet replies with each "
                     "member's true fold rates (reader small, large / blind small, large: "
                     + ", ".join(f"{v:.3f}" for v in ideal["member_fold_rates"].values()) + ")")
    for m in models:
        p = m.get("pairs")
        if not p:
            continue
        lines.append(f"-- {m['name']}: accuracy telling them apart (tracked statistics / state / Bayes on replies): "
                     + "; ".join(f"n>={k} {v['tracked']:.3f}/{v['state']:.3f}/{_f(v.get('bayes_replies'), 3)}"
                                 for k, v in p["accuracy"].items()))
        lines.append("   fold rate after 20+ hands (observed / state / empty / ideal): " + "; ".join(
            f"{k} {v['observed']:.3f}/{v['state']:.3f}/{v['empty']:.3f}/{_f(v.get('ideal'), 3)}"
            for k, v in p["folds"].items()))
        if p.get("gap_by_seen"):
            lines.append("   large-bet fold gap by hands seen (observed / state / ideal): " + "; ".join(
                f"{k} {v['observed']:+.3f}/{v['state']:+.3f}/{v['ideal']:+.3f} (n={v['rows']})"
                for k, v in p["gap_by_seen"].items()))
        for nm, d in (p.get("predicted_params") or {}).items():
            lines.append(f"   predicted parameters, {nm}: " + ", ".join(
                f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()))
        if p.get("gate"):
            gt = p["gate"]
            extra = (f" (needs a gap of {gt['required_gap']:+.3f}; against the observed gap "
                     f"{'pass' if gt['pass_vs_observed'] else 'fail'})") if "required_gap" in gt else ""
            lines.append(f"   gate: {'pass' if gt['pass'] else 'fail'}{extra}")
    lines.append("")
    lines.append("== auxiliary parameter prediction on simulated test population rows after 20+ hands (MSE, [0,1] scale)")
    for m in models:
        a = m["sim_test"].get("aux_quality")
        if a:
            lines.append(f"-- {m['name']}: mse {a['mse']:.4f} against {a['constant_mse']:.4f} for a constant; read "
                         f"{a['by_param']['read']}, margin {a['by_param']['margin']}, bluff {a['by_param']['bluff']}")
    lines.append("")
    lines.append("== real held-out bots, reply log loss by bot")
    bots = models[0]["real_heldout"]["by_bot"]
    for bot in sorted(bots, key=lambda k: -bots[k]["reply_rows"]):
        cells = [f"{m['name']} {_f(m['real_heldout']['by_bot'].get(bot, {}).get(m['name']))}" for m in models]
        lines.append(f"   {bot:22s} n={bots[bot]['reply_rows']:5d} running {_f(bots[bot].get('baseline_running'))}  "
                     + "  ".join(cells))
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=4200)
    p = sub.add_parser("pairs")
    p.add_argument("--out", required=True)
    p.add_argument("--decisions", type=int, default=20000)
    p.add_argument("--seed", type=int, default=5100)
    for name in ("baselines", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--sim", required=True)
        p.add_argument("--heldout", required=True)
        p.add_argument("--real", required=True)
        p.add_argument("--seed", type=int, default=4200)
        p.add_argument("--real-holdout-bots", type=int, default=8)
        p.add_argument("--real-seed", type=int, default=4200, help="seed of the real-data split (phase 1b used 4200)")
        p.add_argument("--torch-threads", type=int, default=None)
        p.add_argument("--copies", default=None, help="test sessions against copies of recorded bots (prepare)")
        p.add_argument("--out", required=True)
    sub.choices["baselines"].add_argument("--baseline", default=str(SHIPPED_HU_RANGE))
    e = sub.choices["eval"]
    e.add_argument("--name", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--pool", choices=("mean", "attn"), default="mean")
    e.add_argument("--aux", action="store_true")
    e.add_argument("--pairs", default=None)
    e.add_argument("--baselines", default=None)
    e.add_argument("--light", action="store_true", help="reads and replies only (no prefill or paired test)")
    e.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p = sub.add_parser("report")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--notes", default=None, help="a text file of run notes placed after the summary")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "pairs": cmd_pairs, "baselines": cmd_baselines, "eval": cmd_eval,
     "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
