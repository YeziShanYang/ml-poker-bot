# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The copy network of recorded heads-up bots: features, action classes and NumPy inference.

`field/clone_bot.py` plays a copy as a bot; the live bot uses the same network as a model of a
known opponent (`nlhe.opp_range`). One network covers every copied bot: it reads the decision's
features and a per-bot vector and outputs a distribution over ten classes (fold, check/call,
seven raise sizes, all-in). Trained by `training/chipzen_clone.py`.
"""

import json
import math

import numpy as np

from . import cards as C
from . import evaluator as E
from .features import board_texture, flush_draw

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
