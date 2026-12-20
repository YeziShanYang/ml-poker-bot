# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Rollout workers for self-play PPO.

Each worker keeps a set of tables. A table is a session: the same agents play
20-150 hands with stacks carrying over (a fresh session starts when someone busts
or the session ends), so the opponent-tendency features build up over hands as
they do in a Chipzen match. With `freezeout`, that share of sessions are freezeouts
instead: equal stacks around 100 big blinds, Chipzen's blind schedule (raised every
`freezeout_level_hands` hands), played until one player holds every chip.

With `persist`, a worker keeps its tables from one rollout call (one PPO iteration)
to the next; a hand still in progress when the call ends is dropped and the session
resumes with a new hand. Without it every call starts fresh tables, and since a call
ends once it has its learner decisions, sessions rarely got past their 20th hand:
the learner almost never saw the long matches, confident opponent statistics or late
blind levels it meets live. Past-checkpoint seats keep their personality across
calls, but the checkpoint behind them is redrawn each call. Session types:

- self:  every seat is the current policy; every decision is a training sample.
- pool:  one seat is the current policy, the others are past checkpoints.
- field: one seat is the current policy, the others are rule bots in assorted
         styles, and with `phh_share` some seats are the real-player bot built from
         the PHH predictor (`phh_bot.py`). With `population`, the rule bots are instead
         range-tracking players drawn from `field/population.py`, and each other seat
         is a past checkpoint with probability `mix_pool`, so one table mixes regulars,
         weak players and earlier policies. With `agent_bots`, a share `agent_share`
         of those rule-bot seats are bots from the named modules in `field/` instead
         (each with `make(seed=...)`), or copies of recorded Chipzen bots named
         `clone:<bot key>` (`field.styles.make`, network from $CLONE_MODEL). The
         independent rival and the bots modeled on the Chipzen field are not used here;
         they are kept for evaluation.

Rule bots get the hooks the evaluation harness sends (match start with their seat,
round start, round result), so they track the table the same way in both.

Decisions go through the production path: the engine's wire payload, the SDK's
`GameState.from_turn_request`, `nlhe.obs.observe`, `nlhe.features.encode` and the
NumPy transformer, batched across tables. Actions are sampled from the policy.

Past-checkpoint seats see the table as the learner does: the mean tendencies of the
opponents in the hand and one tendency row per other seat (`Tracker.seat_rows`, from that
seat's point of view), which policies with per-seat inputs or seat tokens read. They read
ranges with the run's range model unless `pool_range_models` gives a pool entry its own,
the model that policy was trained and deployed with.

With `tilt`, each past-checkpoint opponent gets a personality fixed for the session:
logit offsets on folding and on aggression, an honesty term that ties aggression to
hand strength (negative: bluff-heavy; positive: bets only good hands) and a sizing
preference. With `tilt_extreme`, that share of personalities is drawn from extreme
types instead (a nit who folds all but strong hands, a station, a maniac), which the
normal draw almost never reaches. Only non-learner seats are tilted, so PPO stays
on-policy.

The learner's view of its opponents' match tendencies can be degraded per session, so
the policy does not lean on statistics that may be missing or wrong: with probability
`tendency_dropout` it sees the no-history values all session, and with probability
`tendency_noise` each opponent's rates carry a fixed logit offset (standard deviation
`tendency_noise_sd`) for the session, like a consistent misread. With
`record_range`, heads-up decisions also store the opponent's actual cards and the
match memory, the training data for the range model. With `record_opponent` as well,
each of those rows also stores the observer and target seats, the learner's action and
the target's reply to it when the reply comes next on the same street (in the
seven-action abstraction, -1 otherwise), and every finished hand adds one record per
learner and opponent (`nlhe.opponent_model.hand_record`), the data for
`training/train_opponent.py`.

Policy seats compute their equity features and range-read pot share from `equity_samples`
Monte Carlo deals (default `nlhe.features.EQUITY_SAMPLES`, 64; the live bot uses more), and with
`raise_prior` their reads of deep preflop 4-bets get the tight prior the live bot blends in
(`nlhe.raise_prior`, from the session tracker's 4-bet counts), so training sees the inputs the
deployed bot computes.

Rewards are chips won in the hand, in big blinds / REWARD_SCALE. In heads-up hands
that end in an all-in before the river, the realized runout is replaced by its
expectation over the remaining cards (exact on the flop and turn, 2,000 samples
preflop), which removes that card luck from the learning signal without bias.
Advantages use GAE within each seat's sequence of decisions in a hand. With
`cross_hand`, a freezeout seat's decisions instead form one sequence to the end of the
match: a hand's reward lands after the seat's last decision before it, and the value
of the seat's next decision (in a later hand) continues the return. A rollout call
then plays on until every such seat has acted again, so its last finished hand has a
value to continue from; that next hand is dropped as usual. With `reward_unit`
"base_bb" the rewards of a match add up to a fixed multiple of (won) minus the starting
chip share, so these returns follow the match result rather than the chips of one hand.

Each policy samples from its own action set: a policy whose weights carry the all-in rule
(`nlhe.actions.allin_allowed`, written by `ppo.py --allin-rule`) has the all-in removed
where the rule does not offer it, and policies without it play the full set. The learner's
stored mask is the one it sampled from, so PPO's log-probabilities and entropy use the same
restricted distribution.

With `privileged`, the GAE baseline is a privileged value head that also reads the
learner's pot share against the actual hole cards of the opponents still in the hand
(`privileged_features`). The baseline then knows who is ahead, so a decision is
credited relative to what the real cards made likely, which removes much of the card
noise from the advantages. The policy never sees that information; a baseline that
does not depend on the action taken leaves the policy gradient unbiased.
"""

import copy
import io
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe import evaluator as E  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe.calibration import ReadCalibrator  # noqa: E402
from nlhe.memory import MatchMemory  # noqa: E402
from nlhe.obs import observe, opponents_in_hand  # noqa: E402
from nlhe.range_model import RangeModel, canonical_combo_index, target_inputs  # noqa: E402
from nlhe.ranges import observed_action  # noqa: E402
from nlhe.engine import PHASES  # noqa: E402
from nlhe.reads import read_batch  # noqa: E402
from nlhe.query_features import canonical_hands, hand_features, public_inputs  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.query_model import QueryModel  # noqa: E402
from nlhe.transformer import Transformer, masked_softmax  # noqa: E402
from sim.engine import Hand, next_dealer  # noqa: E402

REWARD_SCALE = 20.0
GAE_LAMBDA = 0.95
FIELD_NAMES = ("nit", "tag", "lag", "maniac", "station", "pushfold",
               "sdk_tag", "sdk_call", "sdk_random")
DEFAULT_CFG = {
    "tables": 160,
    "p_self": 0.55, "p_pool": 0.20,  # remainder: field
    "p_heads_up": 0.75,
    "session_hands": (20, 150),
    "small_blind": 5, "big_blind": 10,
    "tilt": False, "record_range": False,
    "range_model": None,  # bytes of a range-model .npz: adds range-read features heads-up
    "pool_range_models": None,  # per pool policy: its own range-model bytes, or None for range_model
    "record_query": False,  # also store hand-query inputs and the full action distribution
    "field_weights": None,  # {field bot name: sampling weight}; None draws them uniformly
    "privileged": False,  # baseline from the privileged value head (weights must have one)
    "deep_share": 0.0,  # share of sessions at a common depth around 100 bb (40-250); see session_stacks
    "phh_share": 0.0,  # share of field seats taken by the PHH real-player bot (field/phh.py)
    "phh_model": None,  # bytes of the PHH predictor export (.npz) for those seats
    "population": False,  # field seats are field/population.py players (not the style bots)
    "pop_weights": None,  # {archetype: weight} for those seats; None: population.DEFAULT_WEIGHTS
    "mix_pool": 0.0,  # with population: chance each other field seat is a past checkpoint instead
    "p_six": None,  # chance a multiway session has six seats (the rest 3-5); None: 3-6 uniform
    "tilt_extreme": 0.0,  # share of tilted opponents drawn from extreme personalities
    "tendency_dropout": 0.0,  # per learner seat and session: sees no-history tendencies
    "tendency_noise": 0.0,  # per learner seat and session: fixed logit noise on each opponent's rates
    "tendency_noise_sd": 0.6,
    "persist": False,  # keep tables across rollout calls (see the module docstring)
    "freezeout": 0.0,  # share of sessions that are freezeouts on Chipzen's blind schedule
    "freezeout_level_hands": 20,
    "agent_bots": None,  # {module in field/: weight} (or a list) for some rule-bot seats
    "agent_share": 0.0,  # share of population seats taken by those bots
    "style_share": 0.0,  # with population: share of rule-bot seats that are the style/SDK bots
    "end_at_heads_up": False,  # a 3-6 seat session ends when two players are left (6-max training)
    "reward_unit": "bb",  # "bb": rewards per current big blind; "base_bb": per the session's starting
                          # big blind, so a freezeout's late, high-blind hands count as much as early ones
    "cross_hand": False,  # freezeout returns run across hands to the end of the match (see above)
    "record_opponent": False,  # with record_range: replies and per-hand records (train_opponent.py)
    "record_counterfactual": False,  # with record_opponent: each opponent's reply to every action we could take
    "pop_mixed": 0.0,  # with population: share of population bots with independently drawn parameters
    "rebuy": False,  # a session that is not a freezeout restores its starting stacks when a player busts,
                     # so the same players keep playing (long histories against one opponent)
    "equity_samples": None,  # deals behind policy seats' equity features and read; None: F.EQUITY_SAMPLES
    "raise_prior": False,  # blend the live bot's 4-bet prior into policy seats' reads (nlhe.raise_prior)
}
DRAIN_PASSES = 200  # cross_hand: most passes spent at a call's end waiting for seats to act again
REWARD_UNITS = ("bb", "base_bb")
DIRECT_BOTS = ("rival", "znit", "zreg", "zstation")  # agent-bot names field.styles.make takes as they are
CLONE_PREFIX = "clone:"  # agent-bot names of copied Chipzen bots, also taken as they are
SEAT_HANDS = "seats:"  # store.stats key prefix: hands dealt to each named rule-bot seat
FREEZEOUT_DEPTH_BB, FREEZEOUT_SIGMA, FREEZEOUT_RANGE_BB = 100.0, 0.25, (50.0, 200.0)
FREEZEOUT_MAX_HANDS = 1500  # a safety cap; Chipzen's levels end most matches far sooner
_PERSISTED = {}  # per worker process: the tables kept across rollout calls
PRIV_DIM = 2
PRIV_SAMPLES = 128


def privileged_features(items, rng, samples=PRIV_SAMPLES):
    """(len(items), PRIV_DIM) array for (hand, seat) pairs: the seat's pot share against
    the actual hole cards of every opponent still in the hand on the current board, and
    the number of those opponents / 5. Exact over every runout on the turn and river;
    `samples` sampled runouts before. One evaluator call covers the whole batch."""
    out = np.zeros((len(items), PRIV_DIM), dtype=np.float32)
    rows, spans = [], []
    for i, (hand, seat) in enumerate(items):
        opps = [s for s in hand.live if s not in hand.folded and s != seat]
        out[i, 1] = len(opps) / 5
        if not opps:
            out[i, 0] = 1.0
            spans.append(None)
            continue
        board = [int(c) for c in hand.board]
        holes = [hand.hole[seat]] + [hand.hole[s] for s in opps]
        known = set(board) | {int(c) for h in holes for c in h}
        missing = 5 - len(board)
        if missing == 0:
            runouts = np.zeros((1, 0), dtype=np.int64)
        elif missing == 1:
            runouts = np.array([[c] for c in range(52) if c not in known], dtype=np.int64)
        else:
            runouts = E.sample_cards(rng, known, missing, samples)
        n = len(runouts)
        full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (n, len(board))), runouts], axis=1)
        for h in holes:
            rows.append(np.concatenate([np.broadcast_to(np.array(h, dtype=np.int64), (n, 2)), full], axis=1))
        spans.append((len(holes), n))
    if rows:
        values = E.evaluate(np.concatenate(rows))
        at = 0
        for i, span in enumerate(spans):
            if span is None:
                continue
            k, n = span
            v = values[at:at + k * n].reshape(k, n)
            at += k * n
            best = v == v.max(axis=0)
            out[i, 0] = float(np.where(best[0], 1.0 / best.sum(axis=0), 0.0).mean())
    return out


def adaptive_field_weights(ema, names=FIELD_NAMES, cap=1000.0, floor=0.25):
    """Field-bot sampling weights from the policy's moving-average result against each bot.

    w = max(floor, 1 - clip(ema / cap, 0, 1)): bots the policy beats by `cap` bb/100 or
    more are drawn `floor` times as often as bots it does not beat, and none drops out.
    Bots without a result yet get weight 1."""
    return {n: 1.0 if ema.get(n) is None else max(floor, 1.0 - min(1.0, max(0.0, ema[n] / cap)))
            for n in names}


def update_field_ema(ema, results, decay=0.9, names=FIELD_NAMES):
    """Fold one iteration's training results ('name/hu' and 'name/multi' entries, as
    `ppo.summarize_stats` reports them) into the per-bot moving averages of bb/100."""
    out = dict(ema)
    for n in names:
        rows = [results[k] for k in (f"{n}/hu", f"{n}/multi") if results.get(k, {}).get("hands", 0) > 0]
        if not rows:
            continue
        value = sum(r["bb_per_100"] * r["hands"] for r in rows) / sum(r["hands"] for r in rows)
        out[n] = value if out.get(n) is None else decay * out[n] + (1 - decay) * value
    return out



def update_bot_ema(ema, hands, results, decay=0.97, names=()):
    """Hand-weighted moving averages of the learner's bb/100 against each named bot.

    Each iteration's result counts in proportion to its hands, and older hands decay by
    `decay` per iteration, so an iteration with a few hundred hands cannot swing the average
    the way it does in `update_field_ema`. `hands` holds the decayed hand counts, which
    callers use to wait for a real sample before acting on the average.
    Returns (ema, hands)."""
    ema, hands = dict(ema), dict(hands)
    for n in names:
        rows = [results[k] for k in (f"{n}/hu", f"{n}/multi") if results.get(k, {}).get("hands", 0) > 0]
        if not rows:
            continue
        h = sum(r["hands"] for r in rows)
        kept = decay * hands.get(n, 0.0)
        hands[n] = kept + h
        ema[n] = (ema.get(n, 0.0) * kept + sum(r["bb_per_100"] * r["hands"] for r in rows)) / hands[n]
    return ema, hands

EXTREME_TILTS = {  # (fold, aggression, honesty) ranges; sizing stays normal
    "nit": ((2.5, 5.0), (-1.0, 0.5), (1.0, 3.0)),
    "station": ((-5.0, -2.5), (-2.5, -0.5), (-0.5, 1.0)),
    "maniac": ((-2.5, -0.5), (1.5, 3.5), (-2.0, 0.5)),
}


def sample_tilt(rng, extreme=0.0):
    """(fold offset, aggression offset, honesty, sizing preference) for one opponent."""
    if extreme > 0 and rng.random() < extreme:
        kind = ("nit", "nit", "station", "maniac")[int(rng.integers(4))]  # half are nits, as on Chipzen 6-max
        (f0, f1), (a0, a1), (h0, h1) = EXTREME_TILTS[kind]
        return (float(rng.uniform(f0, f1)), float(rng.uniform(a0, a1)), float(rng.uniform(h0, h1)),
                float(rng.normal(0, 0.7)))
    return (float(rng.normal(0, 0.8)), float(rng.normal(0, 0.8)), float(rng.normal(0, 1.5)),
            float(rng.normal(0, 0.7)))


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def learner_view(tracker, o, view):
    """(mean tendencies, per-seat rows) the learner sees at decision `o` under its session view:
    None (true statistics), "drop" (no-history values) or {seat: logit offsets on the rates}."""
    if view == "drop":
        return F.DEFAULT_OPPONENT.copy(), None
    seats = tracker.seat_rows([s for s in o.live if s != o.seat])
    if view is None:
        return tracker.features(opponents_in_hand(o)), seats
    from nlhe.opponents import N_FEATURES
    n_rates = N_FEATURES - 1
    for s, row in seats.items():
        off = view.get(s)
        if off is not None:
            row[:n_rates] = 1.0 / (1.0 + np.exp(-(_logit(row[:n_rates]) + off)))
    opps = opponents_in_hand(o)
    mean = (np.mean([seats[s][:N_FEATURES] for s in opps], axis=0).astype(np.float32) if opps
            else F.DEFAULT_OPPONENT.copy())
    return mean, seats


def apply_tilt(logits, eq_hu, tilt):
    fold, aggressive, honesty, size = tilt
    out = logits.copy()
    out[:, A.FOLD] += fold
    strength = (eq_hu - 0.5) * 2.0  # equity vs one random hand, centred
    out[:, A.aggressive(out.shape[1])] += (aggressive + honesty * strength)[:, None]
    out[:, A.SMALL] -= size
    out[:, A.LARGE] += size
    out[:, A.ALLIN] += 0.5 * size
    if out.shape[1] > A.XLARGE:
        out[:, A.XLARGE] += size
    return out

_TABLES = None


def tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = F.Tables(HOLDEM / "bot" / "models" / "tables.npz")
    return _TABLES


def make_field_bot(name, seed, big_blind):
    from field.styles import StyleBot, sdk_bots
    bot = StyleBot(name, seed=seed, samples=150) if name in ("nit", "tag", "lag", "maniac",
                                                            "station", "pushfold") \
        else sdk_bots()[name]()
    bot.on_match_start({"game_config": {"big_blind": big_blind}})
    return bot


def heads_up_equity(hole_a, hole_b, board, rng):
    """Pot share of hole_a against hole_b over every runout of `board` (sampled preflop)."""
    known = set(hole_a) | set(hole_b) | set(board)
    rest = [c for c in range(52) if c not in known]
    missing = 5 - len(board)
    if missing == 0:
        runouts = np.zeros((1, 0), dtype=np.int64)
    elif missing <= 2:
        runouts = np.array(list(combinations(rest, missing)), dtype=np.int64)
    else:
        runouts = E.sample_cards(rng, known, missing, 2000)
    full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (len(runouts), len(board))),
                           runouts], axis=1)
    va = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole_a), (len(full), 2)), full], axis=1))
    vb = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole_b), (len(full), 2)), full], axis=1))
    return float(np.mean(np.where(va > vb, 1.0, np.where(va == vb, 0.5, 0.0))))


def hand_rewards(hand, rng):
    """Chip result per seat in big blinds, all-in luck removed heads-up."""
    out = {s: (hand.stacks[s] - hand.start_stacks[s]) / hand.bb for s in hand.live}
    if len(hand.live) != 2 or not hand.result["showdown"]:
        return out, False
    cut = {"preflop": 0, "flop": 3, "turn": 4}.get(hand.history[-1]["phase"])
    if cut is None:
        return out, False
    a, b = hand.live
    m = min(hand.contrib[a], hand.contrib[b])
    eq = heads_up_equity(hand.hole[a], hand.hole[b], hand.full_board[:cut], rng)
    pay = (eq * 2 * m - m) / hand.bb
    return {a: pay, b: -pay}, True


def reward_factor(unit, bb, base_bb):
    """Multiplier from a reward in current big blinds to the training reward unit. With
    "base_bb" every chip is worth the same within a session, so the per-hand rewards of a
    freezeout add up to a fixed multiple of (won the match) minus the starting chip share."""
    return bb / base_bb if unit == "base_bb" else 1.0


class Store:
    """Training samples from learner decisions, with GAE filled in at hand end."""

    def __init__(self):
        self.cols = {k: [] for k in ("mask", "act", "logp", "value", "street", "players")}
        self.adv = []
        self.ret = []
        self.done = 0
        self.stats = {}
        self.range_cols = {}
        self.query_cols = {}
        self.opp_hand_cols = {}

    def add_opp_hand(self, row):
        for k, v in row.items():
            self.opp_hand_cols.setdefault(k, []).append(v)

    def add_query(self, row):
        for k, v in row.items():
            self.query_cols.setdefault(k, []).append(v)

    def add_range(self, enc, street, row):
        r = self.range_cols
        r.setdefault("cards", []).append(enc[0].astype(np.int8))
        r.setdefault("numeric", []).append(enc[1])
        r.setdefault("actions", []).append(enc[2].astype(np.float16))
        r.setdefault("action_valid", []).append(enc[3])
        r.setdefault("street", []).append(street)
        for k, v in row.items():
            r.setdefault(k, []).append(v)

    def add(self, inputs, mask, act, logp, value, street, priv=None, players=2):
        """`inputs`: the learner's model inputs by name (transformer or hand-query);
        `priv`: privileged features, stored for the privileged value head's training."""
        c = self.cols
        for k, v in inputs.items():
            if k in ("cards", "board", "hand_cards"):
                v = v.astype(np.int8)
            elif k == "actions":
                v = v.astype(np.float16)
            c.setdefault(k, []).append(v)
        c["mask"].append(mask)
        c["act"].append(act)
        c["logp"].append(logp)
        c["value"].append(value)
        c["street"].append(street)
        c["players"].append(players)
        if priv is not None:
            c.setdefault("priv", []).append(priv)
        self.adv.append(0.0)
        self.ret.append(0.0)
        return len(self.adv) - 1

    def finish_run(self, idxs, after, next_value):
        """GAE over one seat's decisions across hands (their `done` count was added at each
        hand's end): `after[t]` is the reward between decision t and the next, and
        `next_value` the value after the last one (0 at the end of a match)."""
        values = [self.cols["value"][i] for i in idxs]
        gae = 0.0
        for t in range(len(idxs) - 1, -1, -1):
            nxt = values[t + 1] if t + 1 < len(idxs) else next_value
            gae = after[t] + nxt - values[t] + GAE_LAMBDA * gae
            self.adv[idxs[t]] = gae
            self.ret[idxs[t]] = gae + values[t]

    def finish(self, idxs, reward):
        """GAE over one seat's decisions in a hand; `reward` arrives after the last one."""
        values = [self.cols["value"][i] for i in idxs]
        gae = 0.0
        for t in range(len(idxs) - 1, -1, -1):
            nxt = values[t + 1] if t + 1 < len(idxs) else 0.0
            r = reward if t == len(idxs) - 1 else 0.0
            delta = r + nxt - values[t]
            gae = delta + GAE_LAMBDA * gae
            self.adv[idxs[t]] = gae
            self.ret[idxs[t]] = gae + values[t]
        self.done += len(idxs)

    def record(self, key, reward_bb, adjusted):
        s = self.stats.setdefault(key, [0, 0.0, 0.0, 0])
        s[0] += 1
        s[1] += reward_bb
        s[2] += reward_bb * reward_bb
        s[3] += int(adjusted)

    def arrays(self):
        out = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)
               for k, v in self.cols.items() if v}
        out["adv"] = np.array(self.adv, dtype=np.float32)
        out["ret"] = np.array(self.ret, dtype=np.float32)
        return out


DEEP_MEDIAN_BB, DEEP_SIGMA, DEEP_RANGE_BB = 100.0, 0.4, (40.0, 250.0)


def session_stacks(rng, n, bb, deep_share=0.0):
    """Starting stacks for a session.

    With probability `deep_share`, a common effective depth is drawn log-normally around
    100 big blinds (sigma 0.4, clipped to 40-250) and each seat gets 1.0-1.25 times it,
    so deep play (Slumbot's 200 bb, deep cash tables) is covered. Otherwise the original
    mix: heads-up, half the sessions at 80-120 bb and half log-uniform over 8-250 bb per
    seat; 3-6 seats log-uniform over 15-200 bb. That mix keeps short stacks common,
    which Chipzen's escalating blinds produce late in every match."""
    if deep_share > 0 and rng.random() < deep_share:
        eff = float(np.clip(np.exp(rng.normal(np.log(DEEP_MEDIAN_BB), DEEP_SIGMA)), *DEEP_RANGE_BB))
        return [int(eff * rng.uniform(1.0, 1.25) * bb) for _ in range(n)]
    if n == 2 and rng.random() < 0.5:
        depth = 100 * rng.uniform(0.8, 1.2)
        return [int(depth * bb)] * 2
    lo, hi = (8, 250) if n == 2 else (15, 200)
    return [int(np.exp(rng.uniform(np.log(lo), np.log(hi))) * bb) for _ in range(n)]


class Session:
    def __init__(self, rng, cfg, n_pool, seed):
        u = rng.random()
        kind = "self" if u < cfg["p_self"] else ("pool" if u < cfg["p_self"] + cfg["p_pool"] else "field")
        if kind == "pool" and n_pool == 0:
            kind = "self"
        if rng.random() < cfg["p_heads_up"]:
            n = 2
        elif cfg.get("p_six") is not None:
            n = 6 if rng.random() < cfg["p_six"] else int(rng.integers(3, 6))
        else:
            n = int(rng.integers(3, 7))
        self.n, self.kind = n, kind
        self.base_blinds = (cfg["small_blind"], cfg["big_blind"])
        self.sb, self.bb = self.base_blinds
        self.reward_unit = cfg.get("reward_unit", "bb")
        if self.reward_unit not in REWARD_UNITS:
            raise ValueError(f"reward_unit must be one of {REWARD_UNITS}, not {self.reward_unit!r}")
        self.traj = {}  # cross_hand: learner seat -> (decision indices, reward after each) this call
        self.freezeout = rng.random() < cfg.get("freezeout", 0.0)
        self.cross_hand = bool(cfg.get("cross_hand")) and self.freezeout
        self.level_hands = int(cfg.get("freezeout_level_hands", 20))
        if self.freezeout:
            depth = float(np.clip(np.exp(rng.normal(np.log(FREEZEOUT_DEPTH_BB), FREEZEOUT_SIGMA)),
                                  *FREEZEOUT_RANGE_BB))
            self.stacks = [int(depth * self.bb)] * n
        else:
            self.stacks = session_stacks(rng, n, self.bb, cfg.get("deep_share", 0.0))
        learner = int(rng.integers(n))
        self.agents = []
        self.names = []
        weights = cfg.get("field_weights")
        if weights:
            p_field = np.array([float(weights.get(nm, 1.0)) for nm in FIELD_NAMES])
            p_field /= p_field.sum()
        for s in range(n):
            if kind == "self" or s == learner:
                self.agents.append(("L", None))
                self.names.append("L")
            elif kind == "pool":
                self.agents.append(("P", int(rng.integers(n_pool))))
                self.names.append("pool")
            elif cfg.get("population") and n_pool and rng.random() < cfg.get("mix_pool", 0.0):
                self.agents.append(("P", int(rng.integers(n_pool))))
                self.names.append("pool")
            elif cfg.get("population") and cfg.get("agent_bots") and rng.random() < cfg.get("agent_share", 0.0):
                from field.styles import make
                bots = cfg["agent_bots"]  # {module: weight} or a sequence of modules
                names_w = list(bots.items()) if isinstance(bots, dict) else [(b, 1.0) for b in bots]
                w = np.array([x for _, x in names_w], dtype=float)
                name = names_w[int(rng.choice(len(names_w), p=w / w.sum()))][0]
                # the rival, the Chipzen-like bots and the copies are not field/ modules with make()
                direct = name in DIRECT_BOTS or name.startswith(CLONE_PREFIX)
                self.agents.append(("B", make(name if direct else f"x:{name}", seed * 31 + s)))
                self.names.append(name)
            elif cfg.get("population") and rng.random() < cfg.get("style_share", 0.0):
                name = FIELD_NAMES[int(rng.choice(len(FIELD_NAMES), p=p_field)) if weights
                                   else int(rng.integers(len(FIELD_NAMES)))]
                self.agents.append(("B", make_field_bot(name, seed * 31 + s, self.bb)))
                self.names.append(name)
            elif cfg.get("population"):
                from field.population import PopBot
                mixed = bool(cfg.get("pop_mixed")) and rng.random() < cfg["pop_mixed"]
                bot = PopBot.sample(rng, seed * 31 + s, weights=cfg.get("pop_weights"), mixed=mixed)
                self.agents.append(("B", bot))
                self.names.append(f"pop_{bot.archetype}")
            elif cfg.get("phh_model") is not None and rng.random() < cfg.get("phh_share", 0.0):
                from training.phh_bot import PhhBot, load_model
                bot = PhhBot(load_model(cfg["phh_model"]), seed=seed * 31 + s)
                bot.on_match_start({"game_config": {"big_blind": self.bb}})
                self.agents.append(("B", bot))
                self.names.append("phh")
            else:
                name = FIELD_NAMES[int(rng.choice(len(FIELD_NAMES), p=p_field)) if weights
                                   else int(rng.integers(len(FIELD_NAMES)))]
                self.agents.append(("B", make_field_bot(name, seed * 31 + s, self.bb)))
                self.names.append(name)
        self.hands_left = FREEZEOUT_MAX_HANDS if self.freezeout else int(rng.integers(*cfg["session_hands"]))
        self.rebuy = bool(cfg.get("rebuy")) and not self.freezeout
        self.initial_stacks = list(self.stacks)
        self.end_at_heads_up = bool(cfg.get("end_at_heads_up")) and n > 2
        self.uid = seed
        self._bot_hook_all("on_match_start", lambda s: {
            "type": "match_start", "match_id": f"train_{seed}", "your_seat": s,
            "seats": [{"seat": t, "display_name": f"seat{t}", "is_self": t == s} for t in range(n)],
            "game_config": {"small_blind": self.sb, "big_blind": self.bb, "starting_stack": max(self.stacks),
                            "num_players": n}})
        self.tilts = {}
        if cfg.get("tilt"):
            for s, (kind_s, _) in enumerate(self.agents):
                if kind_s == "P":
                    self.tilts[s] = sample_tilt(rng, cfg.get("tilt_extreme", 0.0))
        # how each learner seat sees its opponents' tendencies this session (learner_view)
        self.views = {}
        for s, (kind_s, _) in enumerate(self.agents):
            if kind_s != "L":
                continue
            u = rng.random()
            if u < cfg.get("tendency_dropout", 0.0):
                self.views[s] = "drop"
            elif u < cfg.get("tendency_dropout", 0.0) + cfg.get("tendency_noise", 0.0):
                from nlhe.opponents import N_FEATURES
                sd = cfg.get("tendency_noise_sd", 0.6)
                self.views[s] = {t: rng.normal(0, sd, N_FEATURES - 1) for t in range(n) if t != s}
        keep_memory = (cfg.get("record_range") or cfg.get("range_model") is not None
                       or any(b is not None for b in cfg.get("pool_range_models") or ()))
        self.memory = MatchMemory(tables().preflop) if keep_memory else None
        self.calibrators = {}  # observer seat -> ReadCalibrator, as each bot keeps its own
        self.record_opponent = bool(cfg.get("record_opponent"))
        self.awaiting = {}  # record_opponent: target seat -> [(range row, history index, phase)]
        self.tracker = Tracker()
        self.dealer = int(rng.integers(n))
        self.hand_number = 0
        self.hand = None
        self.buffers = {}

    def key(self, seat):
        if self.kind == "self":
            return "self"
        others = [nm for s, nm in enumerate(self.names) if self.agents[s][0] != "L"]
        label = others[0] if self.kind == "field" and len(others) == 1 else self.kind
        return f"{label}/{'hu' if self.n == 2 else 'multi'}"

    def _bot_hook_all(self, hook, message):
        """Call `hook(message(seat))` on every rule-bot seat; hook errors never stop training."""
        for seat, (kind_s, ref) in enumerate(self.agents):
            if kind_s == "B" and hasattr(ref, hook):
                try:
                    getattr(ref, hook)(message(seat))
                except Exception:  # noqa: BLE001
                    pass

    def alive(self):
        players = sum(1 for x in self.stacks if x > 0)
        return self.hands_left > 0 and players >= (3 if self.end_at_heads_up else 2)

    def start_hand(self, rng):
        self.hand_number += 1
        self.hands_left -= 1
        if self.freezeout:
            from sim.harness import CHIPZEN_LEVELS, blinds_at
            self.sb, self.bb = blinds_at(self.hand_number, *self.base_blinds, self.level_hands,
                                         levels=CHIPZEN_LEVELS)
        self.hand = Hand(self.stacks, self.dealer, self.sb, self.bb, 0, rng.permutation(52),
                         self.hand_number)
        self.hand.bb = self.bb
        self.buffers = {}
        self.awaiting = {}
        for cal in self.calibrators.values():
            cal.new_hand()
        hand = self.hand
        self._bot_hook_all("on_round_start", lambda s: {
            "type": "round_start", "round_id": f"r_{hand.hand_number}", "round_number": hand.hand_number,
            "state": hand.round_start_state(s)} if s in hand.hole else {"type": "round_start", "state": {}})

    def abandon_hand(self):
        """Drop an unfinished hand as if it had not been dealt (stacks and statistics unchanged)."""
        if self.hand is not None and not self.hand.done:
            self.hand = None
            self.buffers = {}
            self.hand_number -= 1
            self.hands_left += 1

    def finish_hand(self, rng, store):
        hand = self.hand
        rewards, adjusted = hand_rewards(hand, rng)  # current big blinds, also what the logs report
        factor = reward_factor(self.reward_unit, hand.bb, self.base_blinds[1])
        if not self.cross_hand:
            for seat, idxs in self.buffers.items():
                store.finish(idxs, rewards[seat] * factor / REWARD_SCALE)
        else:
            for seat in hand.live:
                if self.agents[seat][0] != "L":
                    continue
                idxs = self.buffers.get(seat, [])
                done_idxs, after = self.traj.setdefault(seat, ([], []))
                done_idxs.extend(idxs)
                after.extend([0.0] * len(idxs))
                if after:  # before the seat's first decision this call, a reward has nothing to credit
                    after[-1] += rewards.get(seat, 0.0) * factor / REWARD_SCALE
                store.done += len(idxs)
        for s in hand.live:
            if self.agents[s][0] == "L" and self.kind != "self":
                store.record(self.key(s), rewards[s], adjusted)
        if self.kind == "self":
            store.record("self", 0.0, adjusted)
        for s in hand.live:  # hands each kind of rule bot gets, for ppo --balance-hands
            if self.agents[s][0] == "B":
                store.record(SEAT_HANDS + self.names[s], 0.0, False)
        self.tracker.update(hand.history)
        self._bot_hook_all("on_round_result", lambda s: {
            "type": "round_result", "round_id": f"r_{hand.hand_number}", "round_number": hand.hand_number,
            "result": hand.result})
        if self.memory is not None:
            self.memory.update(hand.result, hand.dealer, -1, self.bb,
                               board=[C.name(c) for c in hand.full_board])
        if self.record_opponent:
            self.record_hands(hand, store)
        for observer, cal in self.calibrators.items():
            for entry in hand.result["showdown"]:
                if entry["seat"] != observer:
                    a, b = hand.hole[entry["seat"]]
                    cal.showdown(entry["seat"], int(C.COMBO_INDEX[a, b]))
        self.stacks = list(hand.stacks)
        if self.rebuy and sum(1 for x in self.stacks if x > 0) < 2:
            self.stacks = list(self.initial_stacks)
        self.dealer = next_dealer(self.stacks, self.dealer)
        if self.cross_hand and not self.alive():  # the match is over: nothing to continue from
            self.close_returns(store)

    def record_hands(self, hand, store):
        """record_opponent: one record of the finished hand per learner seat and opponent."""
        from nlhe.opponent_model import hand_record
        shown = {e["seat"]: hand.hole[e["seat"]] for e in hand.result["showdown"]}
        dealt = [s for s in range(self.n) if hand.start_stacks[s] > 0]
        for me in dealt:
            if self.agents[me][0] != "L":
                continue
            for t in dealt:
                if t == me:
                    continue
                cards, numeric, actions, valid = hand_record(
                    hand.history, hand.start_stacks, hand.dealer, hand.bb, list(hand.board), me, t,
                    shown.get(t), hand.stacks[t] - hand.start_stacks[t])
                store.add_opp_hand({"session": self.uid, "observer": me, "target_seat": t,
                                    "hand_number": self.hand_number, "cards": cards.astype(np.int8),
                                    "numeric": numeric, "actions": actions.astype(np.float16), "valid": valid,
                                    "shown": t in shown})

    def needs_next_value(self):
        """cross_hand: a learner seat has finished hands this call but has not acted since."""
        return self.cross_hand and any(t[0] and s not in self.buffers for s, t in self.traj.items())

    def close_returns(self, store, next_values=None):
        """cross_hand: GAE over each learner seat's decisions this call, continued from
        `next_values[seat]` (the value of its next decision; 0 when the match is over)."""
        for seat, (idxs, after) in self.traj.items():
            if idxs:
                store.finish_run(idxs, after, (next_values or {}).get(seat, 0.0))
        self.traj = {}


BUCKETS = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=np.uint8)  # full house or better merged
N_BUCKETS = 7


def combo_buckets(cards):
    """Made-hand bucket of every canonical combo on the canonical board in `cards`
    (7 slots); 255 for blocked combos or before the flop."""
    board = [int(c) for c in cards[2:] if c < 52]
    out = np.full(C.N_COMBOS, 255, dtype=np.uint8)
    if len(board) >= 3:
        values = E.combo_values(board)
        live = values >= 0
        mine = [int(c) for c in cards[:2]]
        live &= ~C.blocked_mask(mine)
        out[live] = BUCKETS[values[live] >> 20]
    return out


def range_records(sess, o, enc, seat):
    """One training row per opponent in the hand: actual cards (canonical combo index),
    target inputs, the opponent's match memory, the made-hand bucket of every combo, the
    hand's number in its session and the opponent's name (train_range.py's slice report)."""
    rows = []
    canon = canonical_combo_index(o.hole, o.board)
    if sess.record_opponent:  # the opponent model's inputs: no hole cards, board-only suit labels
        from nlhe.opponent_model import spectator_buckets, spectator_cards
        cards_s, hero_s, canon_s = spectator_cards(o.board, o.hole)
        buckets = spectator_buckets(cards_s)
    else:
        buckets = combo_buckets(enc[0])
    for opp in opponents_in_hand(o):
        hole = sess.hand.hole[opp]
        flags, target = target_inputs(o, opp)
        memory, valid = sess.memory.tokens(opp)
        kind, _ = sess.agents[opp]
        opp_kind = 0 if kind == "L" else (1 if opp in sess.tilts else (2 if kind == "P" else 3))
        rows.append({
            "opp_combo": int(canon[C.COMBO_INDEX[hole[0], hole[1]]]),
            "target_flags": flags, "target": target,
            "memory": memory.astype(np.float16), "memory_valid": valid,
            "session": sess.uid, "opp_kind": opp_kind, "n_opponents": len(opponents_in_hand(o)),
            "buckets": buckets,
            # 1-based number of the hand within the session, and the opponent's name in
            # `sess.names` ("L", "pool", "pop_<archetype>", an agent-bot module, ...).
            "hand_number": sess.hand_number, "opp_name": sess.names[opp],
        })
        if sess.record_opponent:
            rows[-1].update(cards_s=cards_s.astype(np.int8), hero_s=hero_s.astype(np.int8),
                            combo_s=int(canon_s[C.COMBO_INDEX[hole[0], hole[1]]]))
            from field.population import PARAM_NAMES, PopBot, param_vector
            params = getattr(sess.agents[opp][1], "p", None) if kind == "B" else None
            has = isinstance(sess.agents[opp][1], PopBot) and params is not None
            rows[-1].update(opp_params=param_vector(params) if has else np.zeros(len(PARAM_NAMES), np.float32),
                            opp_has_params=has)
    return rows


SHARED_BOT_ATTRS = ("S", "depths", "_values")  # read-only blueprints and pure caches, never mutated per hand


def clone_bot(bot):
    """A deep copy of a rule bot that shares its large read-only data (blueprints, tables,
    the population bots' board-value cache), so asking the copy for a decision leaves the
    original untouched."""
    memo = {}
    for name in SHARED_BOT_ATTRS:
        v = getattr(bot, name, None)
        if v is not None:
            memo[id(v)] = v

    def share(x, depth):
        if isinstance(x, np.ndarray):
            if x.nbytes > 65536:
                memo[id(x)] = x
        elif depth > 0:
            if isinstance(x, dict):
                items = x.values()
            elif isinstance(x, (list, tuple)):
                items = x
            elif hasattr(x, "__dict__") and not isinstance(x, type):
                items = vars(x).values()
            else:
                return
            for v in items:
                share(v, depth - 1)

    share(bot, 4)
    return copy.deepcopy(bot, memo)


class CounterfactualModels:
    """What `counterfactual_replies` needs to ask a policy seat for its action mix."""

    def __init__(self, learner, pool, pool_range, range_model, rng):
        self.learner, self.pool, self.pool_range, self.range_model, self.rng = (
            learner, pool, pool_range, range_model, rng)


def counterfactual_replies(sess, o, mask, seat, target, cf):
    """(7, 7) float32: for each action the learner at `seat` could take (rows), opponent
    `target`'s reply on the same street (columns, in `ranges.observed_action` classes).
    A policy seat gives its action probabilities; a rule bot gives one sampled reply from
    a copy (`clone_bot`). Rows stay zero when the action is illegal or the target does not
    act next on this street. The live hand, bots, calibrators and random streams are not
    touched (equity and reads use `cf.rng`)."""
    out = np.zeros((A.N_ACTIONS, A.N_ACTIONS), dtype=np.float32)
    hand = sess.hand
    states = []
    for a in np.flatnonzero(mask):
        name, amount = A.to_chipzen(o, int(a))
        h = copy.deepcopy(hand)
        try:
            h.act(seat, name, amount)
        except Exception:  # noqa: BLE001
            continue
        if h.done or h.actor != target or h.street != hand.street:
            continue
        gs = GameState.from_turn_request(h.request(target), your_seat=target, dealer_seat=h.dealer)
        states.append((int(a), h, gs, observe(gs, sess.bb)))
    if not states:
        return out
    kind, ref = sess.agents[target]
    if kind == "B":
        for a, h, gs, view in states:
            bot = clone_bot(ref)
            try:
                act = bot.decide(gs)
                name, amount = act.action, act.amount
            except Exception:  # noqa: BLE001
                name, amount = "fold", 0
            try:
                h.act(target, name, amount)
            except Exception:  # noqa: BLE001
                continue
            entry = h.history[-1]
            if entry["seat"] == target:
                out[a, observed_action(view, entry)] = 1.0
        return out
    model = cf.learner if kind == "L" else cf.pool[ref % len(cf.pool)]
    views = [st[3] for st in states]
    eq = F.equity_batch([F.equity_request(v) for v in views], tables(), cf.rng)
    lv = [learner_view(sess.tracker, v, sess.views.get(target)) for v in views]
    enc = [F.encode(v, e[0], e[1], x[0], seats=x[1]) for v, e, x in zip(views, eq, lv)]
    model_r = cf.range_model if kind == "L" else cf.pool_range[ref % len(cf.pool)]
    if model_r is not None and sess.memory is not None:
        cal = copy.deepcopy(sess.calibrators[target]) if target in sess.calibrators else ReadCalibrator()
        results = read_batch(model_r, [(v, e, sess.memory.tokens, cal) for v, e in zip(views, enc)], cf.rng)
        for v, e, (ranges, read) in zip(views, enc, results):
            if read is not None:
                F.set_read(e[1], e[1][27], read)
                F.set_seat_ranges(e[1], v, ranges, tables().preflop[:, 0])
    if isinstance(model, QueryModel):
        built = [query_inputs(v, e, q, x[0]) for v, e, q, x in zip(views, enc, eq, lv)]
        inputs = [np.stack([b[0][k] for b in built]) for k in range(6)]
        masks = np.stack([b[1] for b in built])
        eq_hu = inputs[5][:, 1]
    else:
        inputs = [np.stack([e[k] for e in enc]) for k in range(4)]
        masks = np.stack([e[4] for e in enc])
        eq_hu = inputs[1][:, 27]
    masks = allin_rule_masks(model, views, masks)
    logits = model.forward(*inputs)[0]
    if kind == "P" and target in sess.tilts:
        logits = apply_tilt(logits, eq_hu, sess.tilts[target])
    probs = masked_softmax(logits, masks)
    for (a, *_), p in zip(states, probs):
        out[a, :len(p)] = p
    return out


def act_recording(sess, store, seat, name, amount, view=None, gs=None):
    """Apply an action. When it is the reply a recorded learner decision is waiting for
    (the next action, on the same street), label that range row with it."""
    hand = sess.hand
    waits = sess.awaiting.pop(seat, None) if sess.awaiting else None
    if waits:
        waits = [w for w in waits if w[1] == len(hand.history)]
        if waits and view is None:
            if gs is None:
                gs = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
            view = observe(gs, sess.bb)
    hand.act(seat, name, amount)
    if waits:
        entry = hand.history[-1]
        if entry["seat"] == seat:
            for row, _, phase in waits:
                if entry["phase"] == phase:
                    store.range_cols["response"][row] = observed_action(view, entry)


def load_model(weights):
    """A transformer policy or a hand-query policy, recognized from its weight names."""
    files = np.load(io.BytesIO(weights), allow_pickle=False).files
    return QueryModel(io.BytesIO(weights)) if "hcard_w" in files else Transformer(io.BytesIO(weights))


def pool_range_models(cfg, n_pool, run_model):
    """The range model each of the `n_pool` pool policies reads with: its entry in
    `cfg["pool_range_models"]` (range-model bytes) or, for None or a missing entry, the run's
    `run_model` (None: no range reads)."""
    own = list(cfg.get("pool_range_models") or ())[:n_pool]
    own += [None] * (n_pool - len(own))
    loaded = {}
    out = []
    for b in own:
        if b is None or b == cfg.get("range_model"):
            out.append(run_model)
            continue
        if b not in loaded:
            loaded[b] = RangeModel(io.BytesIO(b))
        out.append(loaded[b])
    return out


TRANSFORMER_INPUTS = ("cards", "numeric", "actions", "action_valid")
QUERY_INPUTS = ("board", "pub", "actions", "action_valid", "hand_cards", "hand_feats")


def prior_adjuster(trackers):
    """`read_batch`'s `adjust` for the live bot's 4-bet prior: `trackers` maps id(obs) to the
    tracker of that decision's session, whose 4-bet counts set the prior's weight
    (`TransformerBot._prior`)."""
    from nlhe.raise_prior import blend

    def adjust(o, seat, p):
        return blend(o, seat, p, *trackers[id(o)].fourbets(seat))[0]
    return adjust


def allin_rule_masks(model, obs_rows, masks):
    """`masks` (legal masks, one row per decision in `obs_rows`) with `model`'s all-in rule
    applied, as `nlhe.policy.Policy.action_mask` does at deployment; unchanged for a model
    trained without the rule."""
    rule = getattr(model, "allin_rule", None)
    if rule is None:
        return masks
    return np.stack([A.apply_allin_rule(m, o, rule, model.n_actions) for m, o in zip(masks, obs_rows)])


def query_inputs(o, enc_j, eq_j, opponent):
    """Hand-query inputs for the acting hand, with the range read from `enc_j` if any."""
    board, pub, actions, valid, mask = public_inputs(o, opponent)
    read = (enc_j[1][52], enc_j[1][54]) if enc_j[1][53] > 0 else None
    cards = canonical_hands([o.hole], o.board)[0]
    feats = hand_features([o.hole], o.board, eq_j[0], eq_j[1], read)[0]
    return (board, pub, actions, valid, cards, feats), mask


def rollout(job):
    """Play until `target` learner decisions have finished hands. Returns arrays + stats."""
    weights, pool_weights, seed, target, cfg = job
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    rng = np.random.default_rng(seed)
    learner = load_model(weights)
    pool = [load_model(w) for w in pool_weights]
    range_model = RangeModel(io.BytesIO(cfg["range_model"])) if cfg.get("range_model") else None
    pool_range = pool_range_models(cfg, len(pool), range_model)
    privileged = bool(cfg.get("privileged"))
    if privileged and not getattr(learner, "privileged", False):
        raise ValueError("privileged rollouts need weights with a privileged value head")
    priv_rng = np.random.default_rng([seed, 7])  # its own stream: the games match an ordinary run's
    store = Store()
    sessions = []
    cf_models = (CounterfactualModels(learner, pool, pool_range, range_model, np.random.default_rng([seed, 11]))
                 if cfg.get("record_counterfactual") else None)
    event6 = cfg.get("format") == "event6"  # the daily event's tables and objective (training/event6.py)
    if event6:
        from training import tourney  # noqa: F401  (registers the 6-max objective)
        from training.event6 import Event6Session
        from training.objective import from_dict
        from training.v7_rollout import V7Store
        objective = from_dict(cfg["objective"])
        store = V7Store()
    # event tables played to one: hands dealt to two players are played by the heads-up policy
    # for the learner's and pool seats (as the deployed bot routes them), never stored
    hu = load_model(cfg["hu_model"]) if event6 and cfg.get("hu_model") else None
    hu_range = RangeModel(io.BytesIO(cfg["hu_range_model"])) if hu is not None and cfg.get("hu_range_model") else None

    def fresh(i):
        if event6:
            sess = Event6Session(rng, cfg, len(pool), seed * 1000 + i, objective)
        else:
            sess = Session(rng, cfg, len(pool), seed * 1000 + i)
        sess.start_hand(rng)
        return sess

    kept = _PERSISTED.get("sessions") if cfg.get("persist") else None
    if kept is not None and len(kept) == cfg["tables"]:
        sessions, counter = kept, _PERSISTED["counter"]
        for i, sess in enumerate(sessions):
            if sess.hand is None:
                if sess.alive():
                    sess.start_hand(rng)
                else:
                    counter += 1
                    sessions[i] = fresh(counter)
    else:
        sessions = [fresh(i) for i in range(cfg["tables"])]
        counter = cfg["tables"]
    drain = 0
    while True:
        if store.done < target:
            active = range(len(sessions))
        else:  # cross_hand: play on until each seat with finished hands has acted again
            active = [i for i, sess in enumerate(sessions) if sess.needs_next_value()]
            drain += 1
            if not active or drain > DRAIN_PASSES:
                break
        pending = []
        for i in active:
            sess = sessions[i]
            while True:
                hand = sess.hand
                if hand.done:
                    sess.finish_hand(rng, store)
                    if not sess.alive():
                        counter += 1
                        sessions[i] = sess = fresh(counter)
                    else:
                        sess.start_hand(rng)
                    continue
                seat = hand.actor
                kind, ref = sess.agents[seat]
                if kind != "B":
                    pending.append(sess)
                    break
                msg = hand.request(seat)
                gs = GameState.from_turn_request(msg, your_seat=seat, dealer_seat=hand.dealer)
                try:
                    action = ref.decide(gs)
                    name, amount = action.action, action.amount
                except Exception:  # noqa: BLE001
                    name, amount = "fold", 0
                if sess.awaiting:
                    act_recording(sess, store, seat, name, amount, gs=gs)
                else:
                    hand.act(seat, name, amount)
        obs = []
        for sess in pending:
            hand = sess.hand
            seat = hand.actor
            gs = GameState.from_turn_request(hand.request(seat), your_seat=seat,
                                             dealer_seat=hand.dealer)
            obs.append(observe(gs, sess.bb))
        samples = int(cfg.get("equity_samples") or F.EQUITY_SAMPLES)
        eq = F.equity_batch([F.equity_request(o) for o in obs], tables(), rng, samples=samples)
        hu_seat = [hu is not None and sess.agents[sess.hand.actor][0] in ("L", "P")
                   and sum(1 for x in sess.hand.start_stacks if x > 0) == 2 for sess in pending]
        hu_samples = int(cfg.get("hu_equity_samples") or samples)
        if any(hu_seat):
            hj = [j for j, h in enumerate(hu_seat) if h]
            for j, e in zip(hj, F.equity_batch([F.equity_request(obs[j]) for j in hj], tables(), rng,
                                               samples=hu_samples)):
                eq[j] = e
        # Every policy seat gets the mean tendencies and per-seat rows from its own point of
        # view; only learner seats have a degraded view (pool seats have no entry in sess.views).
        views = [learner_view(sess.tracker, o, sess.views.get(sess.hand.actor)) for o, sess in zip(obs, pending)]
        enc_opp = [v[0] for v in views]
        enc = [F.encode(o, e[0], e[1], v[0], seats=v[1]) for o, e, v in zip(obs, eq, views)]
        readers = {}  # range model -> the decisions it reads for (the learner's: the run's model)
        for j, sess in enumerate(pending):
            kind, ref = sess.agents[sess.hand.actor]
            model_r = hu_range if hu_seat[j] else (range_model if kind == "L" else pool_range[ref % len(pool)])
            if model_r is not None:
                readers.setdefault(id(model_r), (model_r, []))[1].append(j)
        for model_r, users in readers.values():
            items = []
            for j in users:
                sess = pending[j]
                if sess.memory is None:  # a persisted table from before any range model was in use
                    sess.memory = MatchMemory(tables().preflop)
                cal = sess.calibrators.setdefault(sess.hand.actor, ReadCalibrator())
                items.append((obs[j], enc[j], sess.memory.tokens, cal))
            adjust = prior_adjuster({id(obs[j]): pending[j].tracker for j in users}) if cfg.get("raise_prior") else None
            results = read_batch(model_r, items, rng, adjust=adjust,
                                 samples=hu_samples if model_r is hu_range else samples)
            for j, (ranges, read) in zip(users, results):
                if read is not None:
                    F.set_read(enc[j][1], enc[j][1][27], read)
                    F.set_seat_ranges(enc[j][1], obs[j], ranges, tables().preflop[:, 0])
        groups = {}
        for j, sess in enumerate(pending):
            kind, ref = sess.agents[sess.hand.actor]
            groups.setdefault(("U", 0) if hu_seat[j] else (("L", 0) if kind == "L" else ("P", ref)), []).append(j)
        for (kind, ref), idx in groups.items():
            model = hu if kind == "U" else (learner if kind == "L" else pool[ref % len(pool)])
            if isinstance(model, QueryModel):
                built = [query_inputs(obs[j], enc[j], eq[j], enc_opp[j]) for j in idx]
                names = QUERY_INPUTS
                inputs = [np.stack([b[0][k] for b in built]) for k in range(6)]
                masks = np.stack([b[1] for b in built])
                eq_hu = inputs[5][:, 1]
            else:
                names = TRANSFORMER_INPUTS
                inputs = [np.stack([enc[j][k] for j in idx]) for k in range(4)]
                masks = np.stack([enc[j][4] for j in idx])
                eq_hu = inputs[1][:, 27]
            masks = allin_rule_masks(model, [obs[j] for j in idx], masks)
            priv = None
            if kind == "L" and privileged:
                priv = privileged_features([(pending[j].hand, pending[j].hand.actor) for j in idx], priv_rng)
                logits, _, values = model.forward(*inputs, priv=priv)  # the baseline is the privileged value
            else:
                logits, values = model.forward(*inputs)
            if kind == "P":
                tilted = [pending[j].tilts.get(pending[j].hand.actor) for j in idx]
                if any(t is not None for t in tilted):
                    for r, t in enumerate(tilted):
                        if t is not None:
                            logits[r:r + 1] = apply_tilt(logits[r:r + 1], eq_hu[r:r + 1], t)
            probs = masked_softmax(logits, masks)
            u = rng.random(len(idx))
            choice = (u[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
            for r, j in enumerate(idx):
                a = int(choice[r])
                if a >= probs.shape[1] or not masks[r, a]:  # a six-action model never picks 2x
                    a = int(np.argmax(probs[r]))
                sess = pending[j]
                o = obs[j]
                seat = sess.hand.actor
                own_rows = []
                if kind == "L":
                    if cfg.get("record_range"):
                        rows = range_records(sess, o, enc[j], seat)
                        if sess.record_opponent:
                            for row, t in zip(rows, opponents_in_hand(o)):
                                row.update(observer=seat, target_seat=t, our_action=a, response=-1)
                                if cf_models is not None:
                                    row["cf_reply"] = counterfactual_replies(
                                        sess, o, masks[r], seat, t, cf_models).astype(np.float16)
                        for row in rows:
                            store.add_range(enc[j], o.street, row)
                            if sess.record_opponent:
                                own_rows.append(len(store.range_cols["response"]) - 1)
                                sess.awaiting.setdefault(row["target_seat"], []).append(
                                    (len(store.range_cols["response"]) - 1, len(sess.hand.history) + 1,
                                     PHASES[sess.hand.street]))
                    k = store.add({nm: inputs[c][r] for c, nm in enumerate(names)}, masks[r], a,
                                  float(np.log(max(probs[r, a], 1e-12))), float(values[r]), o.street,
                                  None if priv is None else priv[r], players=len(o.live))
                    if cfg.get("record_query"):
                        board, pub, _, _, _ = public_inputs(o, enc_opp[j])
                        store.add_query({
                            "board": board.astype(np.int8), "pub": pub,
                            "hand_cards": canonical_hands([o.hole], o.board)[0].astype(np.int8),
                            "hand_feats": hand_features(
                                [o.hole], o.board, eq[j][0], eq[j][1],
                                (enc[j][1][52], enc[j][1][54]) if enc[j][1][53] > 0 else None)[0],
                            "teacher": probs[r].astype(np.float32), "session": sess.uid,
                        })
                    sess.buffers.setdefault(seat, []).append(k)
                name, amount = A.to_chipzen(o, a)
                if sess.awaiting:
                    act_recording(sess, store, seat, name, amount, view=o)
                else:
                    sess.hand.act(seat, name, amount)
                if own_rows:  # the action as applied, in case the engine replaced it
                    taken = observed_action(o, sess.hand.history[-1])
                    for row in own_rows:
                        store.range_cols["our_action"][row] = taken
    for sess in sessions:  # cross_hand: continue each seat's returns from its next decision
        if sess.cross_hand:
            sess.close_returns(store, {seat: store.cols["value"][idxs[0]]
                                       for seat, idxs in sess.buffers.items() if idxs})
    # Drop decisions from hands still in progress (their returns are unknown).
    data = store.arrays()
    finished = np.ones(len(store.adv), dtype=bool)
    for sess in sessions:
        for idxs in sess.buffers.values():
            finished[idxs] = False
    data = {k: v[finished] for k, v in data.items()}
    if cfg.get("persist"):
        for sess in sessions:
            if sess.hand is not None and sess.hand.done:  # played out: apply it, record nothing
                sess.buffers = {}
                sess.finish_hand(rng, Store())
                sess.hand = None
            else:
                sess.abandon_hand()
        _PERSISTED.update(sessions=sessions, counter=counter)
    if cfg.get("record_query"):
        q = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)
             for k, v in store.query_cols.items()}
        data["query"] = {k: v[finished] for k, v in q.items()}
    if cfg.get("record_range"):
        data["range"] = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)
                         for k, v in store.range_cols.items()}
    if cfg.get("record_opponent") and store.opp_hand_cols:
        data["opp_hands"] = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v)
                             for k, v in store.opp_hand_cols.items()}
    return data, store.stats
