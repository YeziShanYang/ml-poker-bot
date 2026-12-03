"""Heads-up bots copied from recorded Chipzen bots (trained by `training/chipzen_clone.py`).

One network plays every copied bot. It reads the decision's features and a per-bot vector
and outputs a distribution over ten classes: fold, check/call, seven raise sizes and all-in.
A raise size is the fraction of the pot after calling that the raise adds on top of the
current bet (as `nlhe.actions` sizes raises), binned at RAISE_EDGES. The bot samples a
class, then a size inside the chosen bin from the copied bot's recorded sizes. A bot with no
vector of its own (too few recorded decisions, or not in the data) plays the population
vector, which training also teaches by randomly replacing bots' vectors with it.

The features are the quantities simple rule bots threshold on, so the network can copy them
from a few thousand decisions: the starting-hand class and its equity against a random hand;
after the flop the made-hand category, the share of hands the holding beats on the board,
Monte Carlo equity against a random hand, pair type and draws; the pot, the price, the bet
faced, stacks, blind level, position and the betting so far in the hand. Everything comes from
the SDK's `GameState` through `nlhe.obs.observe`, the same way when training rows are built
from replays as when the bot plays.
"""

import json
import math

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.features import board_texture, flush_draw
from nlhe.obs import observe

RAISE_EDGES = (0.4, 0.6, 0.85, 1.15, 1.75, 3.0)
FOLD, PASSIVE, FIRST_RAISE, ALLIN = 0, 1, 2, 9
N_CLASSES = 10
CLASS_NAMES = ("fold", "check/call", "raise <.4", "raise .4-.6", "raise .6-.85", "raise .85-1.15",
               "raise 1.15-1.75", "raise 1.75-3", "raise 3+", "all-in")
N_NUM = 52
EQ_COL = 6          # equity against a random hand (filled in batches when building rows)
HIST, HIST_F = 12, 11
EQUITY_SAMPLES = 256
BLINDS = ("post_small_blind", "post_big_blind", "post_ante")
KIND_COL = {"fold": 0, "check": 1, "call": 2, "raise": 3}
POPULATION = "?"


def bin_bounds(c):
    """(low, high) pot fractions of raise class `c`."""
    edges = (0.0,) + RAISE_EDGES + (math.inf,)
    return edges[c - FIRST_RAISE], edges[c - FIRST_RAISE + 1]


def raise_fraction(o, total):
    """Chips a raise to `total` adds over the current bet, as a fraction of the pot after calling."""
    return (total - o.current_bet) / max(1, o.pot + o.to_call)


def label(o, kind, total=0):
    """The class of an action: kind as on the wire, `total` the raise-to amount."""
    if kind == "fold":
        return FOLD
    if kind in ("check", "call"):
        return PASSIVE
    if total >= o.max_raise:
        return ALLIN
    return FIRST_RAISE + int(np.searchsorted(RAISE_EDGES, raise_fraction(o, total), side="right"))


def legal(o):
    """Classes the bot may choose at this decision."""
    m = np.zeros(N_CLASSES, dtype=bool)
    m[FOLD] = "fold" in o.valid and o.to_call > 0
    m[PASSIVE] = True
    if "raise" in o.valid:
        m[ALLIN] = True
        if o.min_raise < o.max_raise:
            f_lo, f_hi = raise_fraction(o, o.min_raise), raise_fraction(o, o.max_raise)
            for c in range(FIRST_RAISE, ALLIN):
                lo, hi = bin_bounds(c)
                m[c] = lo < f_hi and hi > f_lo
    return m


def facing_bucket(o):
    """0 no bet to call, 1 a bet up to 0.6 pot, 2 up to 1.15 pot, 3 larger, 4 calling puts us all in."""
    if o.to_call <= 0:
        return 0
    if o.to_call >= o.stacks[o.seat]:
        return 4
    f = o.to_call / max(1, o.pot - o.to_call)
    return 1 if f <= 0.6 else (2 if f <= 1.15 else 3)


def strength_percentile(hole, board):
    """(share of the live combos `hole` beats on `board` as the cards stand, ties half; hand value)."""
    values = E.combo_values(board)
    live = (values >= 0) & ~C.blocked_mask(list(hole))
    v = E.evaluate_one(list(hole) + list(board))
    return float((values[live] < v).mean() + 0.5 * (values[live] == v).mean()), v


def _has_straight(ranks):
    ranks = set(ranks)
    if 12 in ranks:
        ranks.add(-1)
    return any(all(r in ranks for r in range(low, low + 5)) for low in range(-1, 9))


def straight_outs(hole, board):
    """Ranks that would complete a straight using a hole card, on the flop or turn (0 when made)."""
    if not 3 <= len(board) <= 4:
        return 0
    ranks = {c >> 2 for c in list(hole) + list(board)}
    board_ranks = {c >> 2 for c in board}
    if _has_straight(ranks):
        return 0
    return sum(1 for r in range(13) if r not in ranks and _has_straight(ranks | {r})
               and not _has_straight(board_ranks | {r}))


def pair_kind(hole, board):
    """(overpair, top pair, second pair, weaker pair, pocket pair under the top board card)."""
    if not board:
        return 0, 0, 0, 0, 0
    top = sorted({c >> 2 for c in board}, reverse=True)
    h = [c >> 2 for c in hole]
    if h[0] == h[1]:
        return int(h[0] > top[0]), 0, 0, 0, int(h[0] < top[0] and h[0] not in top)
    first = top[0] in h
    second = not first and len(top) > 1 and top[1] in h
    weaker = not first and not second and any(r in h for r in top[2:])
    return 0, int(first), int(second), int(weaker), 0


def features(o, start_bb, hand_number, equity, pre_eq, strength=None):
    """(numeric features, starting-hand class, betting history) for the player to act in `o`.

    `equity`: against one random hand on this board (ignored preflop); `pre_eq`: preflop
    equity against a random hand by class (tables.npz); `strength`: `strength_percentile`
    of the holding when already known (computed here otherwise)."""
    v = np.zeros(N_NUM, dtype=np.float32)
    hole, board = list(o.hole), list(o.board)
    me = o.seat
    opp = next((s for s in o.live if s != me), 1 - me)
    cls = C.hand_class(*hole)
    v[o.street] = 1
    v[4] = o.seat == o.dealer
    pe = float(pre_eq[cls])
    v[5] = pe
    if board:
        pct, value = strength if strength is not None else strength_percentile(hole, board)
        v[EQ_COL] = equity
        v[7] = pct
        v[8 + E.category(value)] = 1  # 9 categories: 8..16
    else:
        v[EQ_COL] = v[7] = pe
    v[17:22] = pair_kind(hole, board)
    r = sorted((c >> 2 for c in hole), reverse=True)
    v[22], v[23] = r[0] / 12, r[1] / 12
    v[24] = (hole[0] & 3) == (hole[1] & 3)
    v[25] = r[0] == r[1]
    v[26] = flush_draw(hole, board)
    outs = straight_outs(hole, board)
    v[27], v[28] = outs >= 2, outs == 1
    v[29:33] = board_texture(board)
    bb = max(1, o.bb)
    stack_me = o.stacks[me]
    eff = min(stack_me, o.stacks[opp] + o.to_call)
    v[33] = math.log1p(o.pot / bb) / 5
    v[34] = math.log1p(o.to_call / bb) / 5
    v[35] = o.to_call / max(1, o.pot + o.to_call)
    v[36] = min(5.0, o.to_call / max(1, o.pot - o.to_call)) / 2
    v[37] = math.log1p(eff / bb) / 5
    v[38] = math.log1p(eff / max(1, o.pot)) / 3
    v[39] = math.log2(bb / max(1, start_bb or bb)) / 5
    v[40] = math.log1p(hand_number) / 5
    v[41] = o.raises_street / 4
    v[42] = o.raises_hand / 6
    pre_raiser = -1
    for p in o.history:
        if p[5] == 0 and p[2] == "raise":
            pre_raiser = p[0]
    v[43], v[44] = pre_raiser == me, pre_raiser == opp
    v[45] = o.street_aggressor == opp
    v[46] = me not in o.acted_street
    v[47] = o.to_call == 0
    v[48] = o.to_call >= stack_me
    if "raise" in o.valid:
        v[49] = 1
        v[50] = min(10.0, max(0.0, raise_fraction(o, o.min_raise))) / 5
        v[51] = math.log1p(max(0.0, raise_fraction(o, o.max_raise))) / 3
    hist = np.zeros((HIST, HIST_F), dtype=np.float32)
    rows, paid = [], {}
    for s, _code, kind, _amount, added, street, pot_before, _t in o.history:
        paid[s] = paid.get(s, 0) + added
        if kind in BLINDS:
            continue
        row = np.zeros(HIST_F, dtype=np.float32)
        row[0] = s == me
        row[1 + street] = 1
        row[5 + KIND_COL[kind]] = 1
        if kind == "raise":
            row[9] = math.log1p(added / max(1, pot_before))
            row[10] = 0 <= s < len(o.start_stacks) and paid[s] >= o.start_stacks[s]
        rows.append(row)
    rows = rows[-HIST:]
    if rows:
        hist[HIST - len(rows):] = rows
    return v, cls, hist


def _relu(x):
    return np.maximum(x, 0.0)


class CloneModel:
    """The trained network (numpy inference) and each copied bot's recorded raise sizes."""

    def __init__(self, path, tables):
        d = np.load(path, allow_pickle=False)
        self.p = {k: d[k].astype(np.float32) for k in d.files if k != "meta"}
        self.meta = json.loads(str(d["meta"]))
        self.bots = list(self.meta["bots"])  # bot keys with a vector of their own
        self.index = {b: i for i, b in enumerate(self.bots)}
        self.population = len(self.bots)
        self.sizes = self.meta.get("sizes", {})
        self.pre_eq = np.load(tables)["preflop_equity"][:, 0]

    def bot_index(self, key):
        return self.index.get(key, self.population)

    def logits(self, num, cls, hist, bot):
        p = self.p
        x = (np.asarray(num, np.float32) - p["num_mean"]) / p["num_std"]
        h = _relu(np.asarray(hist, np.float32).reshape(len(x), -1) @ p["hist_w"] + p["hist_b"])
        e = p["bot_emb"][np.asarray(bot)]
        z = np.concatenate([x, p["cls_emb"][np.asarray(cls)], h, e], axis=1)
        z = _relu(z @ p["w1"] + p["b1"])
        z = _relu(np.concatenate([z, e], axis=1) @ p["w2"] + p["b2"])
        return z @ p["w3"] + p["b3"]

    def sample_size(self, key, preflop, c, rng):
        """A raise fraction for class `c`: one of the bot's recorded sizes in that bin (the
        population's when it has none), else the bin's middle."""
        for k in (key, POPULATION):
            xs = self.sizes.get(f"{k}:{int(preflop)}:{c}")
            if xs:
                return float(xs[rng.integers(len(xs))])
        lo, hi = bin_bounds(c)
        return lo * 1.3 if math.isinf(hi) else (lo + hi) / 2


def masked_probs(logits, mask):
    z = np.where(mask, logits, -np.inf)
    z = np.exp(z - z.max())
    return z / z.sum()


class CloneBot(Bot):
    """Plays as the copied bot `key` (a bot id the model has a vector for; else the population)."""

    def __init__(self, model, key=None, seed=0):
        self.model = model
        self.key = key if key in model.index else POPULATION
        self.bot = model.bot_index(self.key)
        self.rng = np.random.default_rng(seed)
        self.start_bb = 0
        self.hand_number = 1

    def on_match_start(self, match_info):
        self.start_bb = int((match_info.get("game_config") or {}).get("big_blind", 0))

    def on_round_start(self, message):
        self.hand_number = int(message.get("round_number", self.hand_number))

    def decide(self, state):
        o = observe(state, 0)
        eq = E.equity_vs_random(o.hole, o.board, 1, EQUITY_SAMPLES, self.rng) if o.board else 0.0
        num, cls, hist = features(o, self.start_bb or o.bb, self.hand_number, eq, self.model.pre_eq)
        logits = self.model.logits(num[None], [cls], hist[None], [self.bot])[0]
        p = masked_probs(logits, legal(o))
        return self.action(o, int(self.rng.choice(N_CLASSES, p=p)))

    def action(self, o, c):
        if c == FOLD and "fold" in o.valid:
            return Action.fold()
        if c >= FIRST_RAISE and "raise" in o.valid:
            if c == ALLIN or o.min_raise >= o.max_raise:
                return Action.raise_to(int(o.max_raise))
            lo, hi = bin_bounds(c)
            f = self.model.sample_size(self.key, o.street == 0, c, self.rng)
            f_lo, f_hi = raise_fraction(o, o.min_raise), raise_fraction(o, o.max_raise)
            f = min(max(f, lo, f_lo), min(hi, f_hi))
            total = int(round(o.current_bet + f * (o.pot + o.to_call)))
            return Action.raise_to(max(int(o.min_raise), min(int(o.max_raise), total)))
        return Action.check() if "check" in o.valid else Action.call()


# ----------------------------------------------------------------------------- simulated sessions

SIM_MODEL_ENV = "CLONE_BOT_MODEL"            # path of the copy network `make` loads
SIM_POPULATION_ENV = "CLONE_BOT_POPULATION"  # share of seats that play the population vector
SIM_POPULATION_SHARE = 0.15
_SIM_MODELS = {}


class SimCloneBot(CloneBot):
    """A copy for simulated training sessions (`make`). Plays like CloneBot, except that the
    Monte Carlo equity input comes from a random stream fixed by the seed, hole cards and
    board, and is cached with the hand-strength input under that key. Deep copies share the
    network and the cache: `selfplay.counterfactual_replies` asks a deep copy of the bot how
    it would answer each action we could take, and those answers compute the equity once per
    decision instead of once per action. Since the equity never draws from the bot's own
    stream, asking copies leaves the live bot's choices unchanged."""

    def __init__(self, model, key=None, seed=0):
        super().__init__(model, key, seed)
        self._cache = {}
        self._eq_seed = int(seed) & 0x7FFFFFFF

    def __deepcopy__(self, memo):
        import copy
        new = object.__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            setattr(new, k, v if k in ("model", "_cache") else copy.deepcopy(v, memo))
        return new

    def _inputs(self, o):
        key = (tuple(o.hole), tuple(o.board))
        hit = self._cache.get(key)
        if hit is None:
            if len(self._cache) > 64:
                self._cache.clear()
            rng = np.random.default_rng([self._eq_seed, *map(int, o.hole), *map(int, o.board)])
            eq = E.equity_vs_random(o.hole, o.board, 1, EQUITY_SAMPLES, rng) if o.board else 0.0
            hit = self._cache[key] = (eq, strength_percentile(list(o.hole), list(o.board)) if o.board else None)
        return hit

    def decide(self, state):
        o = observe(state, 0)
        eq, sp = self._inputs(o)
        num, cls, hist = features(o, self.start_bb or o.bb, self.hand_number, eq, self.model.pre_eq, strength=sp)
        logits = self.model.logits(num[None], [cls], hist[None], [self.bot])[0]
        p = masked_probs(logits, legal(o))
        return self.action(o, int(self.rng.choice(N_CLASSES, p=p)))


def sim_model(path=None):
    """The copy network at `path` (default $CLONE_BOT_MODEL), loaded once per process."""
    import os
    from pathlib import Path
    path = str(path or os.environ.get(SIM_MODEL_ENV, ""))
    if not path:
        raise RuntimeError(f"set {SIM_MODEL_ENV} to a copy network (chipzen_clone.py train)")
    if path not in _SIM_MODELS:
        _SIM_MODELS[path] = CloneModel(path, Path(__file__).resolve().parents[1] / "bot" / "models" / "tables.npz")
    return _SIM_MODELS[path]


def make(seed=0):
    """A simulated-session copy (`field.styles.make("x:clone_bot")`): a uniformly drawn bot
    with its own vector in $CLONE_BOT_MODEL, or the population vector on a
    $CLONE_BOT_POPULATION share of seats (default 0.15)."""
    import os
    model = sim_model()
    rng = np.random.default_rng([seed, 9301])
    share = float(os.environ.get(SIM_POPULATION_ENV, SIM_POPULATION_SHARE))
    if not model.bots or rng.random() < share:
        key = POPULATION
    else:
        key = model.bots[int(rng.integers(len(model.bots)))]
    return SimCloneBot(model, key, seed)
