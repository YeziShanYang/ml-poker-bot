"""Heads-up river re-solve diagnostic: range error against solving error, in self-play.

Two copies of a heads-up bot (policy, range model, reads at the given equity deals; solver,
all-in veto and push/fold off) play freezeouts on Chipzen's blind levels. Both strategies are
known, so at every river decision with two players in the hand the script can compute:

- Exact ranges: Bayes over each player's own pipeline at each of their earlier decisions
  (`nlhe.hand_probs`, both card orders, the distribution `Policy.choose` samples from).
- The ranges the earlier re-solve used: ours from `ranges.RangeEstimator` (the transformer
  without its read inputs), the opponent's from the range model's read at this decision.
- Root strategies for the hand actually held: the policy's, and `river_solver.solve_river`'s
  with several range sources and bet abstractions (`VARIANTS`).
- The value of each candidate first action for that hand, in big blinds: the opponent holds a
  combo from their exact range and plays their own policy (exactly, over every combo); we
  continue with the policy after the first action. A strategy's value at the spot is its
  mixture over those, so differences between strategies are paired by spot and free of card
  luck. This scores the first action only (later decisions are the policy's for everyone).

    python holdem/sim/river_diag.py --models DIR --matches 40 --workers 9 --out spots.jsonl
    python holdem/sim/river_diag.py --report spots.jsonl
"""

import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PRUNE = 0.03
POLICY_FRACTIONS = (0.33, 0.75, 1.25, 2.0)
OLD_FRACTIONS = (0.5, 1.0)
# name: (our range, their range, bet fractions)
VARIANTS = {
    "old": ("estimate", "read", OLD_FRACTIONS),
    "exact_old_sizes": ("exact", "exact", OLD_FRACTIONS),
    "exact": ("exact", "exact", POLICY_FRACTIONS),
    "ours_exact_read": ("exact", "read", POLICY_FRACTIONS),
    "ours_exact_read_old_sizes": ("exact", "read", OLD_FRACTIONS),
    "ours_estimate_exact": ("estimate", "exact", POLICY_FRACTIONS),
}
LIKE_FLOOR = 1e-3  # keeps Monte Carlo noise in recomputed features from ruling out the hand actually held
BRANCH_MIN = 0.003  # opponent branches below this share of the range-weighted probability are dropped


def make_bot(models, seed, equity_samples):
    from bot import TransformerBot
    return TransformerBot(models=models, seed=seed, solver=False, summary=False, query=False, raise_prior=True,
                          equity_samples=equity_samples, seeded_features=True, tournament=False,
                          tournament_table=False, pushfold_bb=0)


class Recorder:
    """Every decision's hole-independent context, snapshotted when the bot evaluates its policy."""

    def __init__(self, bot):
        self.bot = bot
        self.hand = 0
        self.rows = []
        real_eval = bot.policy.evaluate
        real_start = bot.on_round_start

        def evaluate(o, opponent=None, reader=None, seats=None):
            out = real_eval(o, opponent, reader, seats=seats)
            opp = [s for s in o.live if s != o.seat]
            if len(opp) == 1:
                t = opp[0]
                self.rows.append({
                    "hand": self.hand, "o": o, "opponent": None if opponent is None else np.array(opponent),
                    "seats": copy.deepcopy(seats), "target": t,
                    "memory": tuple(x.copy() for x in bot.memory.tokens(t)),
                    "calib": bot.calibrator.weights(t).copy(),
                    "fourbets": tuple(bot.tracker.fourbets(t)) if bot.raise_prior else None,
                    "probs": out[0], "read": None if not out[3] else out[3].get(t),
                    "tracker": copy.deepcopy(bot.tracker) if o.street == 3 else None,
                })
            return out

        def on_round_start(message):
            self.hand += 1
            return real_start(message)

        bot.policy.evaluate = evaluate
        bot.on_round_start = on_round_start


def concrete(o, action):
    """The (kind, amount) an abstract policy action sends, raises clamped as the server does."""
    from nlhe.actions import to_chipzen
    kind, amount = to_chipzen(o, action)
    return legal(o, kind, amount)


def legal(o, kind, amount):
    if kind == "raise" and "raise" in o.valid:
        return "raise", int(max(min(o.min_raise, o.max_raise), min(o.max_raise, int(amount))))
    if kind in ("check", "call"):
        return ("check", 0) if "check" in o.valid else ("call", 0)
    if kind == "fold" and "fold" in o.valid:
        return "fold", 0
    return ("check", 0) if "check" in o.valid else ("fold", 0)


def action_groups(o, n_actions):
    """{(kind, amount): [abstract actions that send it]} over the legal abstract actions."""
    from nlhe.actions import apply_allin_rule
    from nlhe.features import legal_mask
    mask = legal_mask(o)
    groups = {}
    for a in range(n_actions):
        if a < len(mask) and mask[a]:
            groups.setdefault(concrete(o, a), []).append(a)
    return groups


def sent(entry):
    kind, amount = entry["action"], int(entry["amount"])
    return (kind, amount) if kind == "raise" else (kind, 0)


def ctx_probs(bot, row, o, holes, rng, samples, both_orders=True):
    from nlhe.hand_probs import behavior, hand_probs
    p = hand_probs(bot.policy, o, holes, row["opponent"], row["seats"], bot.range_model, row["memory"],
                   row["calib"], row["fourbets"], rng, samples, both_orders=both_orders)
    return behavior(p, PRUNE)


def exact_range(bot, rows, history, board, rng, samples):
    """Bayes weights over the 1,326 combos for the player whose decisions are `rows`, given the
    actions they actually took (history entries) and the final board."""
    from nlhe import cards as C
    live = ~C.blocked_mask(list(board))
    holes = C.COMBOS[live].astype(np.int64)
    w = np.ones(len(holes))
    for row in rows:
        o = row["o"]
        taken = sent(history[len(o.history)])
        groups = action_groups(o, len(row["probs"]))
        acts = groups.get(taken)
        if not acts:
            continue
        p = ctx_probs(bot, row, o, holes, rng, samples)
        w *= np.maximum(p[:, acts].sum(axis=1), LIKE_FLOOR)
    out = np.zeros(C.N_COMBOS)
    out[live] = w
    return out


def estimated_own_range(bot, o, tracker, sb):
    from nlhe.ranges import RangeEstimator
    est = RangeEstimator(bot.policy)
    return est.ranges(o, tracker, sb, 0, [o.seat])[o.seat]


def normalized(w, blocked):
    w = np.where(blocked, 0.0, w)
    return w / w.sum() if w.sum() > 0 else w


def rebuild(rec, upto, sb):
    """The engine at history index `upto` of a recorded hand."""
    from nlhe.engine import Hand
    n = len(rec["start"])
    deck = [None] * (2 * n)
    for s, cs in rec["hole"].items():
        deck[2 * int(s)], deck[2 * int(s) + 1] = cs
    used = {c for c in deck if c is not None} | set(rec["full_board"])
    rest = [c for c in range(52) if c not in used]
    deck = [c if c is not None else rest.pop() for c in deck] + list(rec["full_board"]) + rest
    hand = Hand(rec["start"], rec["dealer"], sb, rec["bb"], 0, deck, rec["n"])
    for e in rec["history"][:upto]:
        if e["action"].startswith("post_"):
            continue
        hand.act(e["seat"], e["action"], e["amount"])
    return hand


def view_of(hand, seat, bb):
    from chipzen import GameState
    from nlhe.obs import observe
    gs = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
    return observe(gs, bb)


def payoff(hand, hero, opp, hero_hole, opp_holes, board):
    """Our result in chips (relative to the start of the hand) for each opponent combo at a finished hand."""
    from nlhe import evaluator as E
    c_h, c_o = hand.contrib[hero], hand.contrib[opp]
    if opp in hand.folded:
        return np.full(len(opp_holes), float(c_o))
    if hero in hand.folded:
        return np.full(len(opp_holes), -float(c_h))
    matched = float(min(c_h, c_o))
    mine = E.evaluate_one(list(hero_hole) + list(board))
    theirs = E.evaluate(np.concatenate([opp_holes, np.broadcast_to(np.array(board), (len(opp_holes), 5))], axis=1))
    return np.where(mine > theirs, matched, np.where(mine < theirs, -matched, 0.0))


class Walker:
    """Values of first actions at a river spot: the opponent plays their policy over their exact range,
    we continue with the policy."""

    def __init__(self, hero_bot, hero_row, opp_bot, opp_row, hero, opp, hero_hole, opp_holes, opp_w, board, bb,
                 rng, samples):
        self.hb, self.hr, self.ob, self.orow = hero_bot, hero_row, opp_bot, opp_row
        self.hero, self.opp, self.hero_hole = hero, opp, tuple(hero_hole)
        self.opp_holes, self.opp_w, self.board, self.bb = opp_holes, opp_w, board, bb
        self.rng, self.samples = rng, samples
        self.nodes = 0

    def child(self, hand, seat, action):
        h = copy.deepcopy(hand)
        h.act(seat, action[0], action[1])
        return h

    def value(self, hand, reach):
        """(len(opp_holes),) our chips per opponent combo from this state; `reach` is the opponent's
        probability of reaching it per combo (for pruning only)."""
        if hand.done:
            return payoff(hand, self.hero, self.opp, self.hero_hole, self.opp_holes, self.board)
        seat = hand.actor
        o = view_of(hand, seat, self.bb)
        self.nodes += 1
        n_actions = len(self.hr["probs"])
        groups = action_groups(o, n_actions)
        out = np.zeros(len(self.opp_holes))
        if seat == self.opp:
            p = ctx_probs(self.ob, self.orow, o, self.opp_holes, self.rng, self.samples)
            mass = (self.opp_w * reach).sum()
            for act, abstract in groups.items():
                pc = p[:, abstract].sum(axis=1)
                if (self.opp_w * reach * pc).sum() < BRANCH_MIN * mass:
                    continue
                out += pc * self.value(self.child(hand, seat, act), reach * pc)
            return out
        o.hole = self.hero_hole
        p = ctx_probs(self.hb, self.hr, o, np.array([self.hero_hole]), self.rng, self.samples, both_orders=False)[0]
        for act, abstract in groups.items():
            pc = p[abstract].sum()
            if pc > 0:
                out += pc * self.value(self.child(hand, seat, act), reach)
        return out

    def q(self, hand, action):
        v = self.value(self.child(hand, self.hero, action), np.ones(len(self.opp_holes)))
        return float((self.opp_w * v).sum() / self.opp_w.sum()) / self.bb


def solve(o, mine, theirs, fractions):
    from nlhe import evaluator as E
    from nlhe.river_solver import solve_river
    opp = [s for s in o.active if s != o.seat][0]
    increment = o.min_raise - o.current_bet if o.current_bet > 0 else o.bb
    level = o.bets[o.seat] == o.bets[opp]
    sol = solve_river(E.combo_values(list(o.board)), np.stack([mine, theirs]), actor=0, pot=o.pot,
                      bets=(o.bets[o.seat], o.bets[opp]), stacks=(o.stacks[o.seat], o.stacks[opp]),
                      raises_so_far=o.raises_street, bet_fractions=fractions, min_raise_increment=max(1, increment),
                      opponent_checked=level and opp in o.acted_street, iterations=300, time_limit_s=None)
    return sol


def root_strategy(sol, o, combo):
    probs = np.asarray(sol.strategy[:, combo], dtype=float)
    p = np.where(probs >= PRUNE, probs, 0.0)
    p = p / p.sum() if p.sum() > 0 else probs / probs.sum()
    out = {}
    for k, (kind, amount) in enumerate(sol.actions):
        if p[k] > 0:
            key = legal(o, kind, amount)
            out[key] = out.get(key, 0.0) + float(p[k])
    return out, float(sol.exploitability_frac)


def spot_result(seed, rec, idx, hero_rows, opp_rows, bots, hero, sb, samples):
    from nlhe import cards as C
    rng = np.random.default_rng(seed * 1000 + idx)
    opp = 1 - hero
    history = rec["history"]
    board = rec["full_board"]
    row = hero_rows[-1]
    o = row["o"]
    hero_hole = tuple(int(c) for c in o.hole)
    t0 = time.perf_counter()
    ranges = {
        "exact_ours": exact_range(bots[hero], hero_rows[:-1], history, board, rng, samples),
        "exact_theirs": exact_range(bots[opp], opp_rows, history, board, rng, samples),
        "estimate_ours": estimated_own_range(bots[hero], o, row["tracker"], sb),
        "read_theirs": np.asarray(row["read"]) if row["read"] is not None else None,
    }
    t_ranges = time.perf_counter() - t0
    if ranges["read_theirs"] is None:
        return None
    board_block = C.blocked_mask(list(board))
    hero_block = board_block | C.blocked_mask(list(hero_hole))
    opp_hole = tuple(int(c) for c in rec["hole"][opp] if True)
    true_ours = C.COMBO_INDEX[hero_hole[0], hero_hole[1]]
    true_theirs = C.COMBO_INDEX[opp_hole[0], opp_hole[1]]
    stats = {}
    ex_o, es_o = normalized(ranges["exact_ours"], board_block), normalized(ranges["estimate_ours"], board_block)
    ex_t, rd_t = normalized(ranges["exact_theirs"], hero_block), normalized(ranges["read_theirs"], hero_block)
    stats["tv_ours"] = float(np.abs(ex_o - es_o).sum() / 2)
    stats["tv_theirs"] = float(np.abs(ex_t - rd_t).sum() / 2)
    stats["ll_ours"] = {k: float(math.log(max(v[true_ours], 1e-12))) for k, v in (("exact", ex_o), ("estimate", es_o))}
    stats["ll_theirs"] = {k: float(math.log(max(v[true_theirs], 1e-12))) for k, v in (("exact", ex_t), ("read", rd_t))}
    # strategies
    groups = action_groups(o, len(row["probs"]))
    pol = {}
    from nlhe.hand_probs import behavior
    b = behavior(np.asarray(row["probs"]), PRUNE)
    for act, abstract in groups.items():
        pc = float(b[abstract].sum())
        if pc > 0:
            pol[act] = pol.get(act, 0.0) + pc
    strategies = {"policy": pol}
    exploit = {}
    source = {"exact": {"ours": ranges["exact_ours"], "theirs": ranges["exact_theirs"]},
              "estimate": {"ours": ranges["estimate_ours"]}, "read": {"theirs": ranges["read_theirs"]}}
    t1 = time.perf_counter()
    for name, (ours, theirs, fractions) in VARIANTS.items():
        mine = np.where(board_block, 0.0, source[ours]["ours"]).copy()
        if mine[true_ours] <= 0:
            mine[true_ours] = 1e-6 * max(mine.max(), 1e-12)
        sol = solve(o, mine, np.where(hero_block, 0.0, source[theirs]["theirs"]), fractions)
        strategies[name], exploit[name] = root_strategy(sol, o, true_ours)
    t_solve = time.perf_counter() - t1
    # values of every first action any strategy uses
    hand = rebuild(rec, len(o.history), sb)
    live = ~hero_block
    opp_holes = C.COMBOS[live].astype(np.int64)
    walker = Walker(bots[hero], row, bots[opp], opp_rows[-1], hero, opp, hero_hole, opp_holes,
                    ranges["exact_theirs"][live], board, rec["bb"], rng, samples)
    actions = sorted({a for s in strategies.values() for a in s})
    t2 = time.perf_counter()
    q = {a: walker.q(hand, a) for a in actions}
    t_walk = time.perf_counter() - t2
    ev = {name: sum(p * q[a] for a, p in s.items()) for name, s in strategies.items()}
    return {
        "seed": seed, "hand": rec["n"], "idx": idx, "hero": hero, "bb": rec["bb"],
        "pot_bb": o.pot / rec["bb"], "eff_bb": min(o.stacks[hero], o.stacks[opp]) / rec["bb"],
        "facing": o.to_call > 0, "q": {f"{k}:{v}": x for (k, v), x in q.items()},
        "strategies": {n: {f"{k}:{v}": x for (k, v), x in s.items()} for n, s in strategies.items()},
        "ev": ev, "exploitability": exploit, "ranges": stats, "nodes": walker.nodes,
        "seconds": {"ranges": t_ranges, "solve": t_solve, "walk": t_walk},
    }


def run_match(job):
    models, seed, play_samples, samples, max_spots = job
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, blinds_at, play_match
    bots = [make_bot(models, seed, play_samples), make_bot(models, seed + 1, play_samples)]
    recs = [Recorder(b) for b in bots]
    m = play_match(bots, seed=seed, starting_stack=1000, small_blind=5, big_blind=10, max_hands=1000,
                   record=True, escalate_every=CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
    out = []
    for rec in m["hand_records"]:
        if len(rec["hole"]) != 2:
            continue
        sb, _ = blinds_at(rec["n"], 5, 10, CHIPZEN_LEVEL_HANDS, levels=CHIPZEN_LEVELS)
        rec["hole"] = {int(s): v for s, v in rec["hole"].items()}
        rows = [[r for r in recs[s].rows if r["hand"] == rec["n"]] for s in (0, 1)]
        for hero in (0, 1):
            for k, row in enumerate(rows[hero]):
                o = row["o"]
                if o.street != 3 or len(o.active) != 2:
                    continue
                before = len(o.history)
                opp_rows = [r for r in rows[1 - hero] if len(r["o"].history) < before]
                if not opp_rows:
                    continue
                try:
                    res = spot_result(seed, rec, before, rows[hero][:k + 1], opp_rows, bots, hero, sb, samples)
                except Exception as exc:  # noqa: BLE001 - one bad spot should not end the run
                    res = {"seed": seed, "hand": rec["n"], "error": repr(exc)}
                if res is not None:
                    out.append(res)
                if max_spots and len(out) >= max_spots:
                    return out
    return out


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"{len(rows)} spots from {len({r['seed'] for r in rows})} matches; {len(errors)} errors")
    if errors:
        print("first error:", errors[0]["error"])
    if not rows:
        return
    names = list(rows[0]["ev"])

    def mean_se(x):
        x = np.asarray(x, dtype=float)
        return x.mean(), x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")

    print("\nValue of the first river action against the opponent's exact range and policy, minus the policy's"
          " own action (big blinds per spot, 95% interval):")
    for subset, label in ((rows, "all"), ([r for r in rows if not r["facing"]], "first to act or checked to"),
                          ([r for r in rows if r["facing"]], "facing a bet")):
        if len(subset) < 2:
            continue
        print(f"  {label} ({len(subset)} spots, mean pot {np.mean([r['pot_bb'] for r in subset]):.1f} bb)")
        for n in names:
            if n == "policy":
                continue
            m, se = mean_se([r["ev"][n] - r["ev"]["policy"] for r in subset])
            changed = np.mean([max(abs(r["strategies"][n].get(k, 0) - r["strategies"]["policy"].get(k, 0))
                                   for k in set(r["strategies"][n]) | set(r["strategies"]["policy"])) > 0.25
                               for r in subset])
            print(f"    {n:28s} {m:+7.3f} ± {1.96 * se:.3f}   (action differs by >25% in {changed:.0%} of spots)")
    print("\nRanges (true hand's log-probability; total variation between exact and the estimate):")
    for side, est in (("ours", "estimate"), ("theirs", "read")):
        ex = [r["ranges"][f"ll_{side}"]["exact"] for r in rows]
        es = [r["ranges"][f"ll_{side}"][est] for r in rows]
        tv = [r["ranges"][f"tv_{side}"] for r in rows]
        print(f"  {side}: exact {np.mean(ex):.2f}, {est} {np.mean(es):.2f} (difference {np.mean(np.subtract(ex, es)):+.2f}"
              f" ± {1.96 * mean_se(np.subtract(ex, es))[1]:.2f}); TV mean {np.mean(tv):.2f}, share above 0.5"
              f" {np.mean(np.array(tv) > 0.5):.0%}")
    sec = {k: np.mean([r["seconds"][k] for r in rows]) for k in rows[0]["seconds"]}
    print(f"\nseconds per spot: {sec}; walk nodes {np.mean([r['nodes'] for r in rows]):.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="flat model folder: policy.npz, range.npz, tables.npz (heads-up policy)")
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=5100)
    ap.add_argument("--equity-samples", type=int, default=2000, help="the bots' equity deals")
    ap.add_argument("--range-samples", type=int, default=500,
                    help="deals behind recomputed flop and turn equity features (river: exact)")
    ap.add_argument("--max-spots", type=int, default=0, help="per match (0: all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.report:
        report(args.report)
        return
    jobs = [(args.models, args.seed + 101 * i, args.equity_samples, args.range_samples, args.max_spots)
            for i in range(args.matches)]
    out = Path(args.out)
    with mp.get_context("spawn").Pool(args.workers) as pool, out.open("a") as f:
        for res in pool.imap_unordered(run_match, jobs):
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{time.strftime('%H:%M:%S')} match done: {len(res)} spots", flush=True)
    report(out)


if __name__ == "__main__":
    main()
