"""Rollout workers for self-play PPO.

Each worker keeps a set of tables. A table is a session: the same agents play
20-150 hands with stacks carrying over (a fresh session starts when someone busts
or the session ends), so the opponent-tendency features build up over hands as
they do in a Chipzen match. Session types:

- self:  every seat is the current policy; every decision is a training sample.
- pool:  one seat is the current policy, the others are past checkpoints.
- field: one seat is the current policy, the others are rule bots in assorted
         styles. The independent rival is not used here; it is kept for evaluation.

Decisions go through the production path: the engine's wire payload, the SDK's
`GameState.from_turn_request`, `nlhe.obs.observe`, `nlhe.features.encode` and the
NumPy transformer, batched across tables. Actions are sampled from the policy.

With `tilt`, each past-checkpoint opponent gets a personality fixed for the session:
logit offsets on folding and on aggression, an honesty term that ties aggression to
hand strength (negative: bluff-heavy; positive: bets only good hands) and a sizing
preference. Only non-learner seats are tilted, so PPO stays on-policy. With
`record_range`, heads-up decisions also store the opponent's actual cards and the
match memory, the training data for the range model.

Rewards are chips won in the hand, in big blinds / REWARD_SCALE. In heads-up hands
that end in an all-in before the river, the realized runout is replaced by its
expectation over the remaining cards (exact on the flop and turn, 2,000 samples
preflop), which removes that card luck from the learning signal without bias.
Advantages use GAE within each seat's sequence of decisions in a hand.
"""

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
from nlhe.memory import MatchMemory  # noqa: E402
from nlhe.obs import observe, opponents_in_hand  # noqa: E402
from nlhe.range_model import RangeModel, canonical_combo_index  # noqa: E402
from nlhe.reads import read_batch  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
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
}


def sample_tilt(rng):
    """(fold offset, aggression offset, honesty, sizing preference) for one opponent."""
    return (float(rng.normal(0, 0.8)), float(rng.normal(0, 0.8)), float(rng.normal(0, 1.5)),
            float(rng.normal(0, 0.7)))


def apply_tilt(logits, numeric, tilt):
    fold, aggressive, honesty, size = tilt
    out = logits.copy()
    out[:, A.FOLD] += fold
    strength = (numeric[:, 27] - 0.5) * 2.0  # equity vs one random hand, centred
    out[:, A.SMALL:A.ALLIN + 1] += (aggressive + honesty * strength)[:, None]
    out[:, A.SMALL] -= size
    out[:, A.LARGE] += size
    out[:, A.ALLIN] += 0.5 * size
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


class Store:
    """Training samples from learner decisions, with GAE filled in at hand end."""

    def __init__(self):
        self.cols = {k: [] for k in ("cards", "numeric", "actions", "action_valid", "mask",
                                     "act", "logp", "value", "street")}
        self.adv = []
        self.ret = []
        self.done = 0
        self.stats = {}

    def add(self, enc, act, logp, value, street, extra=None):
        if extra is not None:
            for k, v in extra.items():
                self.cols.setdefault(k, []).append(v)
        cards, numeric, actions, action_valid, mask = enc
        c = self.cols
        c["cards"].append(cards.astype(np.int8))
        c["numeric"].append(numeric)
        c["actions"].append(actions.astype(np.float16))
        c["action_valid"].append(action_valid)
        c["mask"].append(mask)
        c["act"].append(act)
        c["logp"].append(logp)
        c["value"].append(value)
        c["street"].append(street)
        self.adv.append(0.0)
        self.ret.append(0.0)
        return len(self.adv) - 1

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


class Session:
    def __init__(self, rng, cfg, n_pool, seed):
        u = rng.random()
        kind = "self" if u < cfg["p_self"] else ("pool" if u < cfg["p_self"] + cfg["p_pool"] else "field")
        if kind == "pool" and n_pool == 0:
            kind = "self"
        n = 2 if rng.random() < cfg["p_heads_up"] else int(rng.integers(3, 7))
        self.n, self.kind = n, kind
        self.sb, self.bb = cfg["small_blind"], cfg["big_blind"]
        if n == 2 and rng.random() < 0.5:
            depth = 100 * rng.uniform(0.8, 1.2)
            self.stacks = [int(depth * self.bb)] * 2
        else:
            lo, hi = (8, 250) if n == 2 else (15, 200)
            self.stacks = [int(np.exp(rng.uniform(np.log(lo), np.log(hi))) * self.bb) for _ in range(n)]
        learner = int(rng.integers(n))
        self.agents = []
        self.names = []
        for s in range(n):
            if kind == "self" or s == learner:
                self.agents.append(("L", None))
                self.names.append("L")
            elif kind == "pool":
                self.agents.append(("P", int(rng.integers(n_pool))))
                self.names.append("pool")
            else:
                name = FIELD_NAMES[int(rng.integers(len(FIELD_NAMES)))]
                self.agents.append(("B", make_field_bot(name, seed * 31 + s, self.bb)))
                self.names.append(name)
        self.hands_left = int(rng.integers(*cfg["session_hands"]))
        self.uid = seed
        self.tilts = {}
        if cfg.get("tilt"):
            for s, (kind_s, _) in enumerate(self.agents):
                if kind_s == "P":
                    self.tilts[s] = sample_tilt(rng)
        keep_memory = cfg.get("record_range") or cfg.get("range_model") is not None
        self.memory = MatchMemory(tables().preflop) if keep_memory else None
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

    def alive(self):
        return self.hands_left > 0 and sum(1 for x in self.stacks if x > 0) >= 2

    def start_hand(self, rng):
        self.hand_number += 1
        self.hands_left -= 1
        self.hand = Hand(self.stacks, self.dealer, self.sb, self.bb, 0, rng.permutation(52),
                         self.hand_number)
        self.hand.bb = self.bb
        self.buffers = {}

    def finish_hand(self, rng, store):
        hand = self.hand
        rewards, adjusted = hand_rewards(hand, rng)
        for seat, idxs in self.buffers.items():
            store.finish(idxs, rewards[seat] / REWARD_SCALE)
        for s in hand.live:
            if self.agents[s][0] == "L" and self.kind != "self":
                store.record(self.key(s), rewards[s], adjusted)
        if self.kind == "self":
            store.record("self", 0.0, adjusted)
        self.tracker.update(hand.history)
        if self.memory is not None:
            self.memory.update(hand.result, hand.dealer, -1, self.bb,
                               board=[C.name(c) for c in hand.full_board])
        self.stacks = list(hand.stacks)
        self.dealer = next_dealer(self.stacks, self.dealer)


def range_record(sess, o, seat):
    """The opponent's actual cards (canonical combo index) and match memory, heads-up."""
    opponents = [x for x in sess.hand.live if x != seat]
    if len(opponents) != 1:
        return {"opp_combo": -1, "memory": np.zeros((24, 25), dtype=np.float16),
                "memory_valid": np.zeros(24, dtype=bool), "session": sess.uid, "opp_kind": -1}
    opp = opponents[0]
    hole = sess.hand.hole[opp]
    label = int(canonical_combo_index(o.hole, o.board)[C.COMBO_INDEX[hole[0], hole[1]]])
    memory, valid = sess.memory.tokens(opp)
    kind, _ = sess.agents[opp]
    opp_kind = 0 if kind == "L" else (1 if opp in sess.tilts else (2 if kind == "P" else 3))
    return {"opp_combo": label, "memory": memory.astype(np.float16), "memory_valid": valid,
            "session": sess.uid, "opp_kind": opp_kind}


def rollout(job):
    """Play until `target` learner decisions have finished hands. Returns arrays + stats."""
    weights, pool_weights, seed, target, cfg = job
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    rng = np.random.default_rng(seed)
    learner = Transformer(io.BytesIO(weights))
    pool = [Transformer(io.BytesIO(w)) for w in pool_weights]
    range_model = RangeModel(io.BytesIO(cfg["range_model"])) if cfg.get("range_model") else None
    store = Store()
    sessions = []

    def fresh(i):
        sess = Session(rng, cfg, len(pool), seed * 1000 + i)
        sess.start_hand(rng)
        return sess

    sessions = [fresh(i) for i in range(cfg["tables"])]
    counter = cfg["tables"]
    while store.done < target:
        pending = []
        for i, sess in enumerate(sessions):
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
                hand.act(seat, name, amount)
        obs = []
        for sess in pending:
            hand = sess.hand
            seat = hand.actor
            gs = GameState.from_turn_request(hand.request(seat), your_seat=seat,
                                             dealer_seat=hand.dealer)
            obs.append(observe(gs, sess.bb))
        eq = F.equity_batch([F.equity_request(o) for o in obs], tables(), rng)
        enc = [F.encode(o, e[0], e[1], sess.tracker.features(opponents_in_hand(o)))
               for o, e, sess in zip(obs, eq, pending)]
        if range_model is not None:
            heads_up = [j for j, o in enumerate(obs) if len(o.active) == 2]
            if heads_up:
                mems = []
                for j in heads_up:
                    opp = opponents_in_hand(obs[j])[0]
                    mems.append(pending[j].memory.tokens(opp))
                _, reads = read_batch(range_model, [obs[j] for j in heads_up],
                                      [enc[j] for j in heads_up], mems, rng)
                for j, read in zip(heads_up, reads):
                    F.set_read(enc[j][1], enc[j][1][27], read)
        groups = {}
        for j, sess in enumerate(pending):
            kind, ref = sess.agents[sess.hand.actor]
            groups.setdefault(("L", 0) if kind == "L" else ("P", ref), []).append(j)
        for (kind, ref), idx in groups.items():
            model = learner if kind == "L" else pool[ref]
            cols = [np.stack([enc[j][k] for j in idx]) for k in range(5)]
            logits, values = model.forward(cols[0], cols[1], cols[2], cols[3])
            if kind == "P":
                tilted = [pending[j].tilts.get(pending[j].hand.actor) for j in idx]
                if any(t is not None for t in tilted):
                    for r, t in enumerate(tilted):
                        if t is not None:
                            logits[r:r + 1] = apply_tilt(logits[r:r + 1], cols[1][r:r + 1], t)
            probs = masked_softmax(logits, cols[4])
            u = rng.random(len(idx))
            choice = (u[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
            for r, j in enumerate(idx):
                a = int(choice[r])
                if a >= A.N_ACTIONS or not cols[4][r, a]:
                    a = int(np.argmax(probs[r]))
                sess = pending[j]
                o = obs[j]
                seat = sess.hand.actor
                if kind == "L":
                    extra = None
                    if sess.memory is not None:
                        extra = range_record(sess, o, seat)
                    k = store.add(enc[j], a, float(np.log(max(probs[r, a], 1e-12))),
                                  float(values[r]), o.street, extra)
                    sess.buffers.setdefault(seat, []).append(k)
                name, amount = A.to_chipzen(o, a)
                sess.hand.act(seat, name, amount)
    # Drop decisions from hands still in progress (their returns are unknown).
    data = store.arrays()
    finished = np.ones(len(store.adv), dtype=bool)
    for sess in sessions:
        for idxs in sess.buffers.values():
            finished[idxs] = False
    data = {k: v[finished] for k, v in data.items()}
    return data, store.stats
