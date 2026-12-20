# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Rollout workers for v7: sessions, decisions, objective rewards.

Sessions are `selfplay.Session` tables run as freezeouts on Chipzen's blind schedule (every v7
session is a match, since the objective pays for winning it), with the same seat kinds: the
learner, pool policies (v6 anchors with their own range models, or earlier v7 snapshots),
copies of recorded Chipzen bots, the CFR family and population bots.

`format` "6max" (`cfg`): every session is a tournament table drawn by `training/tourney.py`
(`sample_episode`: a first-round table of four to six players that stops when the advance count
remains, a final table with carried stacks, or a winner-take-all single table, the last two
stopping at two players since the heads-up model plays on), on six seats with the absent players'
seats empty, Chipzen's tournament blind levels from the table's starting level, and the payoffs
and potential of `tourney.SixMaxTourney`. A session ends at the advance count, or once no learner
seat has chips (a busted learner's payoff is 0 whatever the rest of the table does). Multiway
all-ins keep their realized result; a two-player all-in is replaced by its expectation as
heads-up.

v7 seats decide through `nlhe.v7`: the public trunk reads each opponent in the hand with that
seat's own running opponent state (the per-hand encoder's vectors of every earlier hand of the
match, each hand weighted equally), equity against the predicted range is computed by
`nlhe.v7.Equity`, and the policy trunk samples an action. v6 seats decide through the v6 path
(tracked tendencies, range reads, Monte Carlo equity), as in `selfplay.rollout`.

Rewards come from `training/objective.py`: after each hand, scale x (Phi(state after) -
Phi(state before)), with Phi(final state) = the match payoff; a heads-up all-in before the
river is replaced by its expectation over the runout. A learner seat's decisions form one
sequence to the end of the match (returns across hands), and a rollout call plays on until
every such seat has acted again, as `selfplay` does with `cross_hand`.

With `teacher`, the learner is a v6 policy: its actions are sampled from its own mix (the
teacher), and each of its decisions is stored with v7's inputs, the teacher's action
probabilities and the returns of the objective (values 0, lambda 1), the data `v7_ppo.py
distill` trains the policy trunk on.
"""

import io
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import actions as A  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe import v7  # noqa: E402
from nlhe.calibration import ReadCalibrator  # noqa: E402
from nlhe.memory import MatchMemory  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponent_model import hand_record  # noqa: E402
from nlhe.range_model import RangeModel  # noqa: E402
from nlhe.reads import read_batch  # noqa: E402
from nlhe.transformer import Transformer, masked_softmax  # noqa: E402
from sim.engine import Hand, next_dealer  # noqa: E402
from training import objective as OBJ  # noqa: E402
from training import tourney  # noqa: E402,F401  (registers the 6-max objective with OBJ.from_dict)
from training.selfplay import (DEFAULT_CFG, SEAT_HANDS, Session, Store, allin_rule_masks, apply_tilt,  # noqa: E402
                               heads_up_equity, learner_view, pool_range_models, prior_adjuster,
                               privileged_features, tables)

V7_REWARD_SCALE = 10.0  # rewards are scale x changes in Phi (a payoff of 1 is 10 reward units)
V7_DEFAULTS = {"freezeout": 1.0, "cross_hand": True, "p_heads_up": 1.0, "objective": None, "pairs_path": None,
               "teacher": False, "v7_public": None, "gae_lambda": 0.95, "max_targets": 1,
               "reward_scale": V7_REWARD_SCALE, "format": "hu", "finals_pool": None}
SIX_SEATS = 6
DRAIN_PASSES = 200
_PERSISTED = {}
_TABLES = {}


def load_any(weights):
    """A V7Model or a v6 Transformer from weight bytes."""
    files = np.load(io.BytesIO(weights), allow_pickle=False).files
    return v7.V7Model(weights) if "v7_format" in files else Transformer(io.BytesIO(weights))


def is_v7(model):
    return isinstance(model, v7.V7Model)


def equity_tables(path):
    if path not in _TABLES:
        _TABLES[path] = v7.Equity(path)
    return _TABLES[path]


def tourney_state(stacks, bb):
    return OBJ.TourneyState(tuple(int(x) for x in stacks), int(bb))


class V7Session(Session):
    """A freezeout table with v7 bookkeeping: hand records per (observer, target), cached opponent
    states per v7 model, and objective rewards for learner seats. With `format` "6max" it is a
    tournament table (module notes)."""

    def __init__(self, rng, cfg, n_pool, seed, objective):
        self.six = cfg.get("format", "hu") in ("6max", "event6")
        if self.six:
            episode = self.draw_episode(rng, cfg)
            cfg = {**cfg, "p_heads_up": 0.0, "p_six": 1.0, "freezeout": 1.0, "end_at_heads_up": False}
        super().__init__(rng, cfg, n_pool, seed)
        self.objective = objective
        self.records = {}  # (observer, target) -> [hand records]
        self.cache = {}  # (model id, observer, target) -> (sum of vectors, count)
        self.reward_scale = float(cfg.get("reward_scale", V7_REWARD_SCALE))
        self.phi_samples = []  # (TourneyState, seat) at each hand start, for refitting Phi
        self.match_done = False
        self.tour = {"advance": 1, "final": True}
        if self.six:
            self._seat_episode(rng, episode, seed)

    def draw_episode(self, rng, cfg):
        """The table this session plays (`tourney.sample_episode`; subclasses draw others)."""
        return tourney.sample_episode(rng, cfg.get("finals_pool"))

    def _seat_episode(self, rng, episode, seed):
        """Put the episode's players in the six seats (learner seats first), the rest empty."""
        n_play = len(episode["stacks"])
        learners = [s for s in range(self.n) if self.agents[s][0] == "L"]
        others = [s for s in range(self.n) if self.agents[s][0] != "L"]
        rng.shuffle(others)
        playing = sorted((learners + others)[:n_play])
        stacks = [0] * self.n
        for s, x in zip(playing, rng.permutation(episode["stacks"])):
            stacks[s] = int(x)
        self.stacks = stacks
        self.initial_stacks = list(stacks)
        self.tour = dict(episode)
        self.start_level = int(episode["start_level"])
        live = [s for s in range(self.n) if stacks[s] > 0]
        self.dealer = live[int(rng.integers(len(live)))]
        sb, bb = tourney.blinds(self.start_level)
        self._bot_hook_all("on_match_start", lambda s: {
            "type": "match_start", "match_id": f"train_{seed}", "your_seat": s,
            "seats": [{"seat": t, "display_name": f"seat{t}", "is_self": t == s} for t in range(self.n)],
            "game_config": {"small_blind": sb, "big_blind": bb, "starting_stack": max(stacks),
                            "num_players": len(live)}})

    def level_blinds(self, hand_number):
        return tourney.blinds(tourney.level_at(self.start_level, hand_number))

    def start_hand(self, rng):
        if not self.six:
            return super().start_hand(rng)
        self.hand_number += 1
        self.hands_left -= 1
        self.sb, self.bb = self.level_blinds(self.hand_number)
        self.hand = Hand(self.stacks, self.dealer, self.sb, self.bb, 0, rng.permutation(52), self.hand_number)
        self.hand.bb = self.bb
        self.buffers = {}
        self.awaiting = {}
        for cal in self.calibrators.values():
            cal.new_hand()
        hand = self.hand
        self._bot_hook_all("on_round_start", lambda s: {
            "type": "round_start", "round_id": f"r_{hand.hand_number}", "round_number": hand.hand_number,
            "state": hand.round_start_state(s)} if s in hand.hole else {"type": "round_start", "state": {}})

    def alive(self):
        if not self.six:
            return super().alive()
        left = sum(1 for x in self.stacks if x > 0)
        learner_in = any(self.stacks[s] > 0 for s in range(self.n) if self.agents[s][0] == "L")
        return self.hands_left > 0 and left > int(self.tour["advance"]) and learner_in

    def tstate(self, stacks, bb):
        """The objective's state of this table at a hand boundary (`bb`: the next hand's)."""
        if not self.six:
            return tourney_state(stacks, bb)
        return tourney.state_of(self.tour, stacks, bb)

    def next_bb(self):
        if self.six:
            return self.level_blinds(self.hand_number + 1)[1]
        if self.freezeout:
            from sim.harness import CHIPZEN_LEVELS, blinds_at
            return blinds_at(self.hand_number + 1, *self.base_blinds, self.level_hands, levels=CHIPZEN_LEVELS)[1]
        return self.bb

    def opp_state(self, model, observer, target):
        """The opponent state `model` gives `target` from `observer`'s earlier hands this match."""
        key = (id(model), observer, target)
        if key not in self.cache:
            recs = self.records.get((observer, target), [])
            total = np.zeros(model.d_state, dtype=np.float64)
            if recs:
                vec = model.pub.encode_hands(*(np.stack([r[k] for r in recs]) for k in range(4)))
                total = vec.sum(0).astype(np.float64)
            self.cache[key] = (total, len(recs))
        total, n = self.cache[key]
        out = np.zeros(model.d_state + 1, dtype=np.float32)
        if n:
            out[:model.d_state] = total / n
        out[model.d_state] = np.log1p(n) / 5.0
        return out

    def add_records(self, hand, models_by_seat):
        """Hand records of the finished hand for every observer seat with a v7 model."""
        shown = {e["seat"]: hand.hole[e["seat"]] for e in hand.result["showdown"]}
        dealt = [s for s in range(self.n) if hand.start_stacks[s] > 0]
        for me, model in models_by_seat.items():
            if me not in dealt:
                continue
            for t in dealt:
                if t == me:
                    continue
                rec = hand_record(hand.history, hand.start_stacks, hand.dealer, hand.bb, list(hand.board), me, t,
                                  shown.get(t), hand.stacks[t] - hand.start_stacks[t])
                self.records.setdefault((me, t), []).append(rec)
                for (mid, o, tt), (total, n) in list(self.cache.items()):
                    if o == me and tt == t:
                        m = model if id(model) == mid else None
                        if m is None:
                            del self.cache[(mid, o, tt)]
                            continue
                        vec = m.pub.encode_hands(*(r[None] for r in rec))[0]
                        self.cache[(mid, o, tt)] = (total + vec, n + 1)

    def finish_v7_hand(self, rng, store, models_by_seat):
        hand = self.hand
        bb_next = self.next_bb()
        before = self.tstate(hand.start_stacks, hand.bb)
        after = self.tstate(hand.stacks, bb_next)
        outcomes = None
        if len(hand.live) == 2 and hand.result["showdown"]:
            cut = {"preflop": 0, "flop": 3, "turn": 4}.get(hand.history[-1]["phase"])
            if cut is not None:
                a, b = hand.live
                eq = heads_up_equity(hand.hole[a], hand.hole[b], hand.full_board[:cut], rng)
                outcomes = [(p, self.tstate(s, bb_next)) for p, s in
                            OBJ.allin_outcomes(hand.start_stacks, hand.contrib, (a, b), eq)]
        for seat in hand.live:
            if self.agents[seat][0] != "L":
                continue
            phi_after = (self.objective.expected_phi(outcomes, seat) if outcomes is not None
                         else self.objective.phi(after, seat))
            r = self.reward_scale * (phi_after - self.objective.phi(before, seat))
            self.phi_samples.append((before, seat))
            idxs = self.buffers.get(seat, [])
            done_idxs, aft = self.traj.setdefault(seat, ([], []))
            done_idxs.extend(idxs)
            aft.extend([0.0] * len(idxs))
            if aft:
                aft[-1] += r
            store.done += len(idxs)
        chips = {s: (hand.stacks[s] - hand.start_stacks[s]) / hand.bb for s in hand.live}
        for s in hand.live:
            if self.agents[s][0] == "L" and self.kind != "self":
                store.record(self.key(s), chips[s], outcomes is not None)
        if self.kind == "self":
            store.record("self", 0.0, outcomes is not None)
        for s in hand.live:
            if self.agents[s][0] == "B":
                store.record(SEAT_HANDS + self.names[s], 0.0, False)
        self.tracker.update(hand.history)
        self._bot_hook_all("on_round_result", lambda s: {
            "type": "round_result", "round_id": f"r_{hand.hand_number}", "round_number": hand.hand_number,
            "result": hand.result})
        if self.memory is not None:
            self.memory.update(hand.result, hand.dealer, -1, self.bb, board=[C.name(c) for c in hand.full_board])
        for observer, cal in self.calibrators.items():
            for entry in hand.result["showdown"]:
                if entry["seat"] != observer:
                    x, y = hand.hole[entry["seat"]]
                    cal.showdown(entry["seat"], int(C.COMBO_INDEX[x, y]))
        self.add_records(hand, models_by_seat)
        self.stacks = list(hand.stacks)
        self.dealer = next_dealer(self.stacks, self.dealer)
        if not self.alive():
            self.match_done = True
            final = self.tstate(self.stacks, bb_next)
            for seat in range(self.n):
                if self.agents[seat][0] == "L":
                    won = self.objective.payoff(final, seat) if final.done else None
                    key = f"match:{self.key(seat)}"
                    s = store.stats.setdefault(key, [0, 0.0, 0.0, 0])
                    s[0] += 1
                    s[1] += float(won or 0.0)
                    s[2] += float(won or 0.0)
                    store.phi_outcomes.extend((st, sd, float(won or 0.0)) for st, sd in self.phi_samples
                                              if sd == seat)
            for idxs, _ in self.traj.values():  # these returns run to the end of the match
                for i in idxs:
                    store.complete[i] = True
            self.close_returns(store)

    def close_returns(self, store, next_values=None):
        for seat, (idxs, aft) in self.traj.items():
            if idxs:
                store.finish_run_lambda(idxs, aft, (next_values or {}).get(seat, 0.0), self.gae_lambda)
        self.traj = {}


class V7Store(Store):
    def __init__(self):
        super().__init__()
        self.phi_outcomes = []
        self.complete = []  # whether a decision's return runs to the end of its match

    def add(self, *args, **kwargs):
        k = super().add(*args, **kwargs)
        self.complete.append(False)
        return k

    def arrays(self):
        out = super().arrays()
        if self.complete:
            out["complete"] = np.array(self.complete, dtype=bool)
        return out

    def finish_run_lambda(self, idxs, after, next_value, lam):
        values = [self.cols["value"][i] for i in idxs]
        gae = 0.0
        for t in range(len(idxs) - 1, -1, -1):
            nxt = values[t + 1] if t + 1 < len(idxs) else next_value
            gae = after[t] + nxt - values[t] + lam * gae
            self.adv[idxs[t]] = gae
            self.ret[idxs[t]] = gae + values[t]


STORE_DTYPES = {"cards": np.int8, "pub_cards": np.int8, "hero_s": np.int8, "tslot": np.int8,
                "actions": np.float16, "buckets": np.uint8, "combo_s": np.int16}


def v7_decide(model, items, equity, strength, rng, cfg, priv_rng=None, learner=False, tilts=None):
    """Decisions of one v7 model: `items` [(session, observation)]. Returns (probs, masks, stored
    inputs per decision, values, privileged features or None)."""
    S = int(cfg.get("max_targets", 1))
    decs = []
    for sess, o in items:
        seat = o.seat
        states = {t: sess.opp_state(model, seat, t) for t in range(sess.n) if t != seat}
        decs.append(v7.prepare(o, states, model.d_state))
    v7.public_pass(model, decs, strength)
    x = v7.finish(decs, equity, [sess.tour for sess, _ in items], max_targets=S)
    seat_in = v7.seat_inputs(x["seat_dyn"], x["tslot"], x["opp_state"], x["z"], x["seat_eq"])
    priv = None
    if learner and cfg.get("privileged") and model.privileged:
        priv = privileged_features([(sess.hand, o.seat) for sess, o in items], priv_rng)
        logits, _, values = model.policy(x["cards"], x["numeric"], x["actions"], x["action_valid"], x["extra"],
                                         seat_in, x["seat_valid"], priv=priv)
    else:
        logits, values = model.policy(x["cards"], x["numeric"], x["actions"], x["action_valid"], x["extra"],
                                      seat_in, x["seat_valid"])
    if tilts is not None and any(t is not None for t in tilts):
        for r, t in enumerate(tilts):
            if t is not None:
                logits[r:r + 1] = apply_tilt(logits[r:r + 1], x["numeric"][r:r + 1, 27], t)
    probs = masked_softmax(logits, x["mask"])
    return probs, x, values, priv


def stored_inputs(x, r, sess, o):
    """One decision's stored inputs (v7_net.INPUTS and the card-prediction inputs)."""
    out = {k: x[k][r] for k in ("cards", "numeric", "actions", "action_valid", "extra", "seat_dyn", "seat_valid",
                                "tslot", "tflags", "target", "opp_state", "seat_eq", "pub_cards", "hero_s",
                                "buckets")}
    combo = np.full(len(out["tslot"]), -1, dtype=np.int16)
    _, _, canon = v7.spectator_cards(o.board, o.hole)
    targets = [t for t in range(sess.n) if t != o.seat and t not in o.folded and sess.hand.start_stacks[t] > 0]
    order = F.seat_order(o)[:v7.N_SLOTS]
    for i, slot in enumerate(out["tslot"]):
        if slot < 0:
            continue
        t = order[int(slot)]
        if t in targets:
            a, b = sess.hand.hole[t]
            combo[i] = canon[C.COMBO_INDEX[a, b]]
    out["combo_s"] = combo
    return {k: (v.astype(STORE_DTYPES[k]) if k in STORE_DTYPES else v) for k, v in out.items()}


def v6_decide(model, model_r, items, cfg, rng, learner_seat_views=True, tilts=None):
    """Decisions of one v6 policy through the v6 path: [(session, observation)] -> (probs, masks)."""
    samples = int(cfg.get("equity_samples") or F.EQUITY_SAMPLES)
    obs = [o for _, o in items]
    eq = F.equity_batch([F.equity_request(o) for o in obs], tables(), rng, samples=samples)
    views = [learner_view(sess.tracker, o, sess.views.get(o.seat) if learner_seat_views else None)
             for sess, o in items]
    enc = [F.encode(o, e[0], e[1], v[0], seats=v[1]) for o, e, v in zip(obs, eq, views)]
    if model_r is not None:
        its = []
        for (sess, o), e in zip(items, enc):
            if sess.memory is None:
                sess.memory = MatchMemory(tables().preflop)
            cal = sess.calibrators.setdefault(o.seat, ReadCalibrator())
            its.append((o, e, sess.memory.tokens, cal))
        adjust = prior_adjuster({id(o): sess.tracker for sess, o in items}) if cfg.get("raise_prior") else None
        for j, (ranges, read) in enumerate(read_batch(model_r, its, rng, adjust=adjust, samples=samples)):
            if read is not None:
                F.set_read(enc[j][1], enc[j][1][27], read)
                F.set_seat_ranges(enc[j][1], obs[j], ranges, tables().preflop[:, 0])
    inputs = [np.stack([e[k] for e in enc]) for k in range(4)]
    masks = np.stack([e[4] for e in enc])
    masks = allin_rule_masks(model, obs, masks)
    logits = model.forward(*inputs)[0]
    if tilts is not None and any(t is not None for t in tilts):
        for r, t in enumerate(tilts):
            if t is not None:
                logits[r:r + 1] = apply_tilt(logits[r:r + 1], inputs[1][r:r + 1, 27], t)
    return masked_softmax(logits, masks), masks


def rollout(job):
    """Play until `target` learner decisions have finished hands. Returns (arrays, stats, phi
    outcomes)."""
    weights, pool_weights, seed, target, cfg = job
    cfg = {**DEFAULT_CFG, **V7_DEFAULTS, **(cfg or {})}
    rng = np.random.default_rng(seed)
    priv_rng = np.random.default_rng([seed, 7])
    learner = load_any(weights)
    teacher = bool(cfg.get("teacher"))
    if teacher and is_v7(learner):
        raise ValueError("teacher rollouts need a v6 learner")
    if not teacher and not is_v7(learner):
        raise ValueError("v7 rollouts need v7 learner weights")
    public = v7.V7Model(cfg["v7_public"]) if teacher else learner  # whose public trunk builds stored inputs
    pool = [load_any(w) for w in pool_weights]
    range_model = RangeModel(io.BytesIO(cfg["range_model"])) if cfg.get("range_model") else None
    pool_range = pool_range_models(cfg, len(pool), range_model)
    objective = OBJ.from_dict(cfg["objective"]) if cfg.get("objective") else OBJ.MatchWin()
    equity = equity_tables(cfg["pairs_path"])
    strength = v7.preflop_strength(tables())
    store = V7Store()
    lam = 1.0 if teacher else float(cfg.get("gae_lambda", 0.95))

    def fresh(i):
        sess = V7Session(rng, cfg, len(pool), seed * 1000 + i, objective)
        sess.gae_lambda = lam
        sess.start_hand(rng)
        return sess

    def models_by_seat(sess):
        out = {}
        for s, (kind, ref) in enumerate(sess.agents):
            if kind == "L":
                out[s] = public
            elif kind == "P" and is_v7(pool[ref % len(pool)]):
                out[s] = pool[ref % len(pool)]
        return out

    kept = _PERSISTED.get("sessions") if cfg.get("persist") else None
    if kept is not None and len(kept) == cfg["tables"]:
        sessions, counter = kept, _PERSISTED["counter"]
        for i, sess in enumerate(sessions):
            sess.cache = {}  # new weights: opponent states are recomputed from the hand records
            sess.objective = objective
            sess.gae_lambda = lam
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
        else:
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
                    sess.finish_v7_hand(rng, store, models_by_seat(sess))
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
                gs = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
                try:
                    action = ref.decide(gs)
                    name, amount = action.action, action.amount
                except Exception:  # noqa: BLE001
                    name, amount = "fold", 0
                hand.act(seat, name, amount)
        if not pending:
            continue
        obs = []
        for sess in pending:
            hand = sess.hand
            gs = GameState.from_turn_request(hand.request(hand.actor), your_seat=hand.actor, dealer_seat=hand.dealer)
            obs.append(observe(gs, sess.bb))
        groups = {}
        for j, sess in enumerate(pending):
            kind, ref = sess.agents[sess.hand.actor]
            groups.setdefault(("L", 0) if kind == "L" else ("P", ref % len(pool)), []).append(j)
        for (kind, ref), idx in groups.items():
            model = learner if kind == "L" else pool[ref]
            items = [(pending[j], obs[j]) for j in idx]
            tilts = ([pending[j].tilts.get(pending[j].hand.actor) for j in idx] if kind == "P" else None)
            stored = values = priv = teacher_probs = None
            if is_v7(model):
                probs, x, values, priv = v7_decide(model, items, equity, strength, rng, cfg, priv_rng,
                                                   learner=kind == "L", tilts=tilts)
                masks = x["mask"]
            else:
                model_r = range_model if kind == "L" else pool_range[ref]
                probs, masks = v6_decide(model, model_r, items, cfg, rng, learner_seat_views=kind == "L", tilts=tilts)
                if kind == "L":  # teacher: v7 inputs from the public trunk, values 0
                    teacher_probs = probs
                    _, x, _, _ = v7_decide(public, items, equity, strength, rng, cfg)
                    values = np.zeros(len(idx), np.float32)
                    if cfg.get("privileged"):
                        priv = privileged_features([(sess.hand, o.seat) for sess, o in items], priv_rng)
            u = rng.random(len(idx))
            choice = (u[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
            for r, j in enumerate(idx):
                a = int(choice[r])
                if a >= probs.shape[1] or not masks[r, a]:
                    a = int(np.argmax(probs[r]))
                sess, o = pending[j], obs[j]
                seat = sess.hand.actor
                if kind == "L":
                    stored = stored_inputs(x, r, sess, o)
                    if teacher_probs is not None:
                        stored["teacher"] = teacher_probs[r].astype(np.float32)
                    k = store.add(stored, masks[r], a, float(np.log(max(probs[r, a], 1e-12))), float(values[r]),
                                  o.street, None if priv is None else priv[r], players=len(o.live))
                    sess.buffers.setdefault(seat, []).append(k)
                name, amount = A.to_chipzen(o, a)
                sess.hand.act(seat, name, amount)
    for sess in sessions:
        sess.close_returns(store, {seat: store.cols["value"][idxs[0]] for seat, idxs in sess.buffers.items() if idxs})
    data = store.arrays()
    finished = np.ones(len(store.adv), dtype=bool)
    for sess in sessions:
        for idxs in sess.buffers.values():
            finished[idxs] = False
    data = {k: v[finished] for k, v in data.items()}
    if cfg.get("persist"):
        for sess in sessions:
            if sess.hand is not None and sess.hand.done:
                sess.buffers = {}
                sess.finish_v7_hand(rng, V7Store(), models_by_seat(sess))
                sess.hand = None
            else:
                sess.abandon_hand()
        _PERSISTED.update(sessions=sessions, counter=counter)
    outcomes = [(st.stacks, st.bb, seat, y) if not st.extra else
                (st.stacks, st.bb, seat, y, {"advance": st.advance, "final": st.final, **st.extra})
                for st, seat, y in store.phi_outcomes]
    return data, store.stats, outcomes
