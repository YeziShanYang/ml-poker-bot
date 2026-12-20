# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""A population of range-tracking rule-based players, for training and as opponents.

The style bots in `styles.py` call by their equity against random hands, so a tight
style bot pays off a shove of many times the pot with any decent hand. Trained against
them, the policy learned that tight tendency statistics mean "limp, then move in for
value", which fails against real tight players, who fold to large bets. The players
here reason about ranges, so they respond to bet sizes, positions and lines the way
competent players do, and the weak ones are weak in the ways real players are.

All archetypes share one engine and differ in parameters (`Params`, drawn per bot by
`sample_params` with continuous jitter):

- Ranges. The bot keeps a weight over the 1,326 combos for every player in the hand,
  itself included. Preflop, each action narrows the actor's range to the hands a
  player with that profile takes it with: positional opening ranges that widen with
  fewer players left to act, continuing ranges that widen against wide openers and
  shrink as the raise grows, 3-bets and 4-bets from the top plus a band of bluffs just
  below the calling range. Opponents' profiles are scaled by their observed VPIP, PFR
  and re-raise rates over the match. After the flop, a bet keeps the top of the
  bettor's range (a smaller share for a larger bet, as far as the bot reads sizes:
  `read`), its flush draws and a few bluffs; a check caps the range; a call removes
  the bottom.
- Decisions. Facing a bet, the bot calls when its equity against the bettor's range
  (made-hand share now plus draw equity) beats the price by its `margin`, and raises
  for value above `raise_value`. Checked to, it bets for value when its equity against
  the opponent's range clears `value`, and adds bluffs from the bottom of its own range
  (draws first) in proportion to the value hands in it: the balanced ratio for the bet
  size, times `bluff`, times how often the opponent has folded to bets (`adapt`). Bet
  sizes follow a preferred pot fraction, larger on the river by `polar`.
- Short stacks. Heads-up with `pushfold`, the solved jam/fold equilibrium
  (`nlhe.pushfold`); otherwise a push range that widens as the stack shrinks.

The bots evaluated as the Chipzen field (`chipzen_field.py`) are a separate family
and stay out of training, so they remain an independent test.
"""

import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.actions import ALLIN, FOLD
from nlhe.obs import observe
from nlhe.opponents import (AGGRESSIVE, FACED_BET, FOLDED_TO_BET, HANDS, PASSIVE, PFR, RERAISE_CHANCES,
                            RERAISES, VPIP, Tracker)

MODELS = Path(__file__).resolve().parents[1] / "bot" / "models"
TAU = 0.025       # softness of range edges, in preflop percentile units
TAU_POST = 0.06   # softness after the flop, in within-range percentile units
OPEN_REF = {0: 0.0, 1: 0.42, 2: 0.45, 3: 0.27, 4: 0.19, 5: 0.15}  # a regular's opening share by players behind
OPEN_REF_HU = 0.80
REF = {"vpip": (0.26, 0.65), "pfr": (0.19, 0.55), "reraise": (0.09, 0.15)}  # (multiway, heads-up)
REF_FOLD, REF_AGG = 0.45, 0.35
SHRINK_HANDS, SHRINK_CHANCES = 12.0, 10.0


@dataclass(frozen=True)
class Params:
    open_scale: float      # opening ranges relative to a regular's
    limp: float            # share of opened hands limped rather than raised
    open_bb: float         # open raise in big blinds (plus one per limper)
    defend_scale: float    # continuing ranges against raises relative to a regular's
    threebet_scale: float  # re-raising ranges relative to a regular's
    allin_call: float      # share of hands that call a preflop all-in of about 12 big blinds
    pushfold: bool         # heads-up short stacks from the jam/fold equilibrium
    push_bb: float         # unopened push/fold depth otherwise
    push: float            # share of hands pushed at push_bb
    read: float            # 0-1: how much a bet's size narrows the bettor's range
    margin: float          # equity above the pot odds needed to call
    value: float           # equity against the opponent's range needed to bet for value
    raise_value: float     # equity against the bettor's range needed to raise
    bluff: float           # bluffs relative to the balanced share for the bet size
    cbet: float            # extra flop bluffing as the preflop aggressor
    trap: float            # share of value hands that check or call instead
    size: float            # preferred bet, as a share of the pot
    polar: float           # extra river bet size, as a share of `size`
    adapt: float           # 0-1: weight on the opponents' observed tendencies


ARCHETYPES = ("reg", "lag", "nit", "overbettor", "station", "maniac", "limper")
# Sampling weights for a training seat.
DEFAULT_WEIGHTS = {"reg": 0.22, "lag": 0.14, "nit": 0.20, "overbettor": 0.09, "station": 0.13,
                   "maniac": 0.09, "limper": 0.13}

# (low, high) per parameter and archetype; booleans are probabilities.
RANGES = {
    "reg": dict(open_scale=(0.85, 1.15), limp=(0.0, 0.05), open_bb=(2.0, 3.0), defend_scale=(0.85, 1.15),
                threebet_scale=(0.8, 1.2), allin_call=(0.12, 0.20), pushfold=0.8, push_bb=(10, 15),
                push=(0.30, 0.45), read=(0.6, 0.85), margin=(-0.01, 0.03), value=(0.58, 0.66),
                raise_value=(0.78, 0.86), bluff=(0.7, 1.1), cbet=(0.3, 0.8), trap=(0.1, 0.25),
                size=(0.33, 0.8), polar=(0.2, 0.7), adapt=(0.4, 0.9)),
    "lag": dict(open_scale=(1.2, 1.6), limp=(0.0, 0.05), open_bb=(2.0, 3.0), defend_scale=(1.15, 1.5),
                threebet_scale=(1.3, 2.0), allin_call=(0.16, 0.28), pushfold=0.7, push_bb=(12, 18),
                push=(0.40, 0.60), read=(0.5, 0.75), margin=(-0.03, 0.01), value=(0.55, 0.62),
                raise_value=(0.74, 0.82), bluff=(1.1, 1.6), cbet=(0.6, 1.0), trap=(0.05, 0.2),
                size=(0.5, 1.0), polar=(0.3, 1.0), adapt=(0.4, 0.9)),
    "nit": dict(open_scale=(0.08, 0.4), limp=(0.1, 0.6), open_bb=(2.5, 4.0), defend_scale=(0.2, 0.5),
                threebet_scale=(0.2, 0.5), allin_call=(0.03, 0.08), pushfold=0.0, push_bb=(5, 10),
                push=(0.10, 0.20), read=(0.85, 1.0), margin=(0.03, 0.08), value=(0.68, 0.78),
                raise_value=(0.85, 0.92), bluff=(0.05, 0.3), cbet=(0.0, 0.3), trap=(0.1, 0.3),
                size=(0.4, 0.75), polar=(0.0, 0.3), adapt=(0.0, 0.3)),
    "overbettor": dict(open_scale=(0.9, 1.4), limp=(0.0, 0.0), open_bb=(2.5, 4.0), defend_scale=(0.4, 0.8),
                       threebet_scale=(0.5, 1.0), allin_call=(0.08, 0.15), pushfold=0.0, push_bb=(10, 15),
                       push=(0.30, 0.50), read=(0.6, 0.9), margin=(0.0, 0.04), value=(0.60, 0.70),
                       raise_value=(0.80, 0.90), bluff=(0.8, 1.3), cbet=(0.5, 0.9), trap=(0.05, 0.15),
                       size=(1.1, 2.0), polar=(0.0, 0.5), adapt=(0.1, 0.5)),
    "station": dict(open_scale=(1.6, 3.0), limp=(0.75, 1.0), open_bb=(2.0, 3.0), defend_scale=(1.8, 3.0),
                    threebet_scale=(0.0, 0.15), allin_call=(0.25, 0.55), pushfold=0.0, push_bb=(3, 8),
                    push=(0.20, 0.40), read=(0.0, 0.3), margin=(-0.15, -0.05), value=(0.65, 0.75),
                    raise_value=(0.90, 0.97), bluff=(0.0, 0.1), cbet=(0.0, 0.2), trap=(0.3, 0.6),
                    size=(0.33, 0.7), polar=(0.0, 0.2), adapt=(0.0, 0.0)),
    "maniac": dict(open_scale=(2.0, 3.2), limp=(0.0, 0.2), open_bb=(2.5, 5.0), defend_scale=(1.8, 2.8),
                   threebet_scale=(2.5, 4.0), allin_call=(0.25, 0.45), pushfold=0.0, push_bb=(12, 25),
                   push=(0.50, 0.80), read=(0.2, 0.5), margin=(-0.08, 0.0), value=(0.50, 0.58),
                   raise_value=(0.68, 0.78), bluff=(2.0, 3.5), cbet=(0.8, 1.0), trap=(0.0, 0.1),
                   size=(0.7, 1.6), polar=(0.3, 1.0), adapt=(0.0, 0.3)),
    "limper": dict(open_scale=(1.2, 2.0), limp=(0.8, 1.0), open_bb=(2.0, 3.0), defend_scale=(1.2, 2.0),
                   threebet_scale=(0.0, 0.2), allin_call=(0.10, 0.25), pushfold=0.0, push_bb=(4, 8),
                   push=(0.20, 0.35), read=(0.3, 0.6), margin=(-0.05, 0.02), value=(0.68, 0.78),
                   raise_value=(0.88, 0.95), bluff=(0.1, 0.4), cbet=(0.0, 0.3), trap=(0.3, 0.5),
                   size=(0.33, 0.6), polar=(0.0, 0.2), adapt=(0.0, 0.2)),
}
LOG_UNIFORM = {"open_scale", "defend_scale", "size"}


def sample_params(rng, archetype):
    """Parameters for one bot of `archetype`, uniform (log-uniform for scales) within its ranges."""
    out = {}
    for name, spec in RANGES[archetype].items():
        if isinstance(spec, float):
            out[name] = bool(rng.random() < spec)
        elif name in LOG_UNIFORM and spec[0] > 0:
            out[name] = float(np.exp(rng.uniform(np.log(spec[0]), np.log(spec[1]))))
        else:
            out[name] = float(rng.uniform(*spec))
    return Params(**out)


def sample_mixed_params(rng, weights=None):
    """Parameters drawn one at a time, each from the range of an archetype picked
    independently for that parameter (by the sampling weights). The bot is not any one
    archetype: it can open like a nit, call like a station and size like an overbettor."""
    out = {}
    for name in RANGES["reg"]:
        spec = RANGES[sample_archetype(rng, weights)][name]
        if isinstance(spec, float):
            out[name] = bool(rng.random() < spec)
        elif name in LOG_UNIFORM and spec[0] > 0:
            out[name] = float(np.exp(rng.uniform(np.log(spec[0]), np.log(spec[1]))))
        else:
            out[name] = float(rng.uniform(*spec))
    return Params(**out)


PARAM_NAMES = tuple(RANGES["reg"])


def _param_bounds():
    lo, hi = {}, {}
    for name in PARAM_NAMES:
        specs = [RANGES[a][name] for a in ARCHETYPES]
        if isinstance(specs[0], float):
            lo[name], hi[name] = 0.0, 1.0
        else:
            lo[name] = min(s[0] for s in specs)
            hi[name] = max(s[1] for s in specs)
    return lo, hi


PARAM_LOW, PARAM_HIGH = _param_bounds()


def param_vector(p):
    """`Params` as a vector in [0, 1]: each parameter scaled by its range over all
    archetypes, booleans as 0 or 1 (order: PARAM_NAMES)."""
    out = np.zeros(len(PARAM_NAMES), dtype=np.float32)
    for i, name in enumerate(PARAM_NAMES):
        v = float(getattr(p, name))
        lo, hi = PARAM_LOW[name], PARAM_HIGH[name]
        out[i] = (v - lo) / (hi - lo) if hi > lo else 0.0
    return np.clip(out, 0.0, 1.0)


def sample_archetype(rng, weights=None):
    w = dict(DEFAULT_WEIGHTS, **(weights or {}))
    names = [a for a in ARCHETYPES if w.get(a, 0) > 0]
    p = np.array([w[a] for a in names], dtype=float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


# ---------------------------------------------------------------------- combo tables
_PRE = None


def preflop_pct():
    """(1326,) percentile of each combo's starting hand among all combos, ranked by the
    mean of its equity against one and against three random hands (playability)."""
    global _PRE
    if _PRE is None:
        eq = np.load(MODELS / "tables.npz", allow_pickle=False)["preflop_equity"]
        score = (eq[:, 0] + eq[:, 2]) / 2
        combo = score[C.COMBO_CLASS]
        order = np.sort(combo)
        below = np.searchsorted(order, combo, side="left")
        ties = np.searchsorted(order, combo, side="right") - below
        _PRE = (below + 0.5 * ties) / len(order)
    return _PRE


COMBO_SUITS = (C.COMBOS & 3).astype(np.int64)


def flush_draws(board):
    """(1326,) bool: combos holding a flush draw (four to a flush, not yet a flush) on `board`."""
    if len(board) >= 5 or len(board) < 3:
        return np.zeros(C.N_COMBOS, dtype=bool)
    counts = np.bincount([c & 3 for c in board], minlength=4)
    s1, s2 = COMBO_SUITS[:, 0], COMBO_SUITS[:, 1]
    same = s1 == s2
    return (same & (counts[s1] == 2)) | (~same & ((counts[s1] == 3) | (counts[s2] == 3)))


def straight_outs(hole, board):
    """Ranks that complete a straight using at least one hole card."""
    def ranks(cards):
        r = {c >> 2 for c in cards}
        return r | ({-1} if 12 in r else set())

    def straight(r):
        return any(all(x in r for x in range(lo, lo + 5)) for lo in range(-1, 9))

    mine, table = ranks(list(hole) + list(board)), ranks(board)
    if straight(mine):
        return 0
    outs = 0
    for add in range(13):
        extra = {add} | ({-1} if add == 12 else set())
        if add not in mine and straight(mine | extra) and not straight(table | extra):
            outs += 1
    return outs


def soft_top(pct, share, tau=TAU):
    """Weight ~1 for percentiles in the top `share`, ~0 below, with a soft edge."""
    if share <= 0:
        return np.zeros_like(pct)
    z = np.clip((pct - (1.0 - share)) / tau, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def band(pct, lo_share, hi_share, tau=TAU):
    """Weight ~1 for percentiles between the top `hi_share` and the top `lo_share` (lo < hi)."""
    return np.clip(soft_top(pct, hi_share, tau) - soft_top(pct, lo_share, tau), 0.0, 1.0)


def within_range_pct(weights, values):
    """Each combo's percentile by made-hand value inside the range `weights`."""
    order = np.argsort(values, kind="stable")
    w = weights[order]
    total = w.sum()
    out = np.zeros_like(weights)
    if total <= 0:
        return out
    cum = np.cumsum(w)
    out[order] = (cum - 0.5 * w) / total
    return out


def share_beaten(weights, values, mine):
    """Share of the range `weights` that a hand of value `mine` beats now (ties half)."""
    total = weights.sum()
    if total <= 0:
        return 0.5
    return float((weights[values < mine].sum() + 0.5 * weights[values == mine].sum()) / total)


def shares_beaten(weights, values, query):
    """`share_beaten` for many hand values at once (card removal between them ignored)."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    cum = np.concatenate([[0.0], np.cumsum(w)])
    total = cum[-1]
    if total <= 0:
        return np.full(len(query), 0.5)
    lo = np.searchsorted(v, query, side="left")
    hi = np.searchsorted(v, query, side="right")
    return (cum[lo] + 0.5 * (cum[hi] - cum[lo])) / total


# ---------------------------------------------------------------------- profiles
@dataclass
class Profile:
    """The preflop tendencies used to model one player's ranges."""
    open_scale: float
    defend_scale: float
    threebet_scale: float
    limp: float
    read: float
    allin_call: float


def open_share(prof, behind, hu):
    base = OPEN_REF_HU if hu else OPEN_REF.get(min(behind, 5), 0.15)
    return float(min(0.97, base * prof.open_scale))


def continue_share(prof, opener, raise_bb, closing, callers):
    """Share of hands that continue (call or 3-bet) against one raise to `raise_bb` from a
    player opening the top `opener` of hands."""
    size = (2.5 / max(2.0, raise_bb)) ** (0.2 + 0.8 * prof.read)
    return float(min(0.95, 0.78 * np.sqrt(max(opener, 0.01)) * (1.0 if closing else 0.65) * size
                     * 0.85 ** callers * prof.defend_scale))


def reraise_split(prof, cont):
    """(value share at the top, bluff band width below the calling range) for re-raises."""
    total = min(cont, 0.30 * cont * prof.threebet_scale)
    return 0.55 * total, 0.45 * total


class PopBot(Bot):
    def __init__(self, params, seed=0, archetype=""):
        self.p = params
        self.archetype = archetype
        self.rng = random.Random(seed)
        self.big_blind = 0
        self.tracker = Tracker()
        self.me = Profile(params.open_scale, params.defend_scale, params.threebet_scale, params.limp,
                          params.read, params.allin_call)
        self._hand = None   # cache key of the hand the ranges below belong to
        self._values = {}   # board tuple -> combo values
        self._pushfold = None

    @classmethod
    def sample(cls, rng, seed, archetype=None, weights=None, mixed=False):
        """One bot of `archetype` (drawn by `weights` when None), or with `mixed` one whose
        parameters come from independently drawn archetypes (`sample_mixed_params`)."""
        if mixed:
            return cls(sample_mixed_params(rng, weights), seed=seed, archetype="mixed")
        archetype = archetype or sample_archetype(rng, weights)
        return cls(sample_params(rng, archetype), seed=seed, archetype=archetype)

    # ------------------------------------------------------------------ match hooks
    def on_match_start(self, match_info):
        self.big_blind = int((match_info.get("game_config") or {}).get("big_blind", 0) or 0)
        self.tracker = Tracker()

    def on_round_result(self, message):
        self.observe_hand((message.get("result") or {}).get("action_history") or [])

    def observe_hand(self, history):
        """Fold a finished hand's action history into the opponent statistics."""
        try:
            self.tracker.update(history)
        except Exception:  # noqa: BLE001 - statistics must never break play
            pass

    # ------------------------------------------------------------------ opponent profiles
    def _rate(self, seat, num, den, ref, k):
        row = self.tracker.counts.get(seat)
        if row is None:
            return ref
        d = row[den] if not isinstance(den, tuple) else sum(row[x] for x in den)
        return float((row[num] + ref * k) / (d + k))

    def profile(self, seat, hu):
        """A model of `seat`'s preflop tendencies, a regular's scaled by what we have seen."""
        i = 1 if hu else 0
        vpip = self._rate(seat, VPIP, HANDS, REF["vpip"][i], SHRINK_HANDS) / REF["vpip"][i]
        pfr = self._rate(seat, PFR, HANDS, REF["pfr"][i], SHRINK_HANDS)
        rr = self._rate(seat, RERAISES, RERAISE_CHANCES, REF["reraise"][i], SHRINK_CHANCES) / REF["reraise"][i]
        played = vpip * REF["vpip"][i]
        limp = float(np.clip(1.0 - pfr / max(played, 1e-3), 0.0, 1.0))
        scale = float(np.clip(vpip, 0.1, 3.5))
        return Profile(scale, scale, float(np.clip(rr, 0.1, 4.0)), limp, self.p.read, 0.15 * scale)

    def fold_rate(self, seats):
        rates = [self._rate(s, FOLDED_TO_BET, FACED_BET, REF_FOLD, SHRINK_CHANCES) for s in seats]
        return float(np.mean(rates)) if rates else REF_FOLD

    def aggression(self, seat):
        return self._rate(seat, AGGRESSIVE, (AGGRESSIVE, PASSIVE), REF_AGG, SHRINK_CHANCES)

    # ------------------------------------------------------------------ ranges
    def values(self, board):
        key = tuple(board)
        v = self._values.get(key)
        if v is None:
            v = E.combo_values(list(board)).astype(np.float64)
            self._values[key] = v
        return v

    def ranges(self, o):
        """{seat: weights over combos} for every player dealt in, from this hand's actions."""
        key = (o.dealer, tuple(o.hole), tuple(o.start_stacks))
        if self._hand is None or self._hand[0] != key:
            pre = preflop_pct()
            base = np.ones(C.N_COMBOS)
            self._hand = [key, 0, {s: base.copy() for s in o.live}, {"raises": 0, "opener": 0.0,
                                                                     "opener_seat": -1, "shares": {},
                                                                     "acted": set(), "street": 0,
                                                                     "bets": {}, "current": o.bb, "added": {},
                                                                     "callers": 0, "pre": pre}]
            self._values = {}
        _, done, w, st = self._hand
        hu = len(o.live) == 2
        for entry in o.history[done:]:
            self._update(o, w, st, entry, hu)
        self._hand[1] = len(o.history)
        dead = C.blocked_mask(list(o.board)) if o.board else np.zeros(C.N_COMBOS, dtype=bool)
        mine = C.blocked_mask(list(o.hole))
        out = {}
        for s, weights in w.items():
            x = np.where(dead, 0.0, weights)
            if s != o.seat:
                x = np.where(mine, 0.0, x)
            out[s] = x
        return out

    def _profile_of(self, o, seat, hu):
        return self.me if seat == o.seat else self.profile(seat, hu)

    def _update(self, o, w, st, entry, hu):
        seat, _, kind, amount, added, street, pot_before, _ = entry
        stack_before = o.start_stacks[seat] - st["added"].get(seat, 0) if seat < len(o.start_stacks) else 0
        st["added"][seat] = st["added"].get(seat, 0) + added
        if kind in ("post_small_blind", "post_big_blind"):
            st["bets"][seat] = st["bets"].get(seat, 0) + added
            return
        if kind == "post_ante" or seat not in w:
            return
        if street != st["street"]:
            st.update(street=street, acted=set(), bets={}, current=0, raises_street=0)
        pre = st["pre"]
        if street == 0:
            prof = self._profile_of(o, seat, hu)
            behind = sum(1 for s in o.live if s != seat and s not in st["acted"])
            to_call = st["current"] - st["bets"].get(seat, 0)
            all_in_call = kind == "call" and added >= stack_before
            if kind == "fold":
                pass
            elif all_in_call or (kind == "call" and to_call >= 0.6 * stack_before):
                w[seat] *= soft_top(pre, min(0.95, prof.allin_call * (12.0 * o.bb / max(1, added)) ** (0.6 * prof.read)))
            elif st["raises"] == 0:
                share = open_share(prof, behind, hu) if kind != "check" else 1.0
                if kind == "raise":
                    w[seat] *= soft_top(pre, share)
                    st.update(opener=share, opener_seat=seat)
                elif kind == "call":
                    trap = 0.25 if prof.limp < 0.5 else 1.0
                    w[seat] *= soft_top(pre, min(0.97, share * 1.15)) * (1 - (1 - trap) * soft_top(pre, share * 0.4))
                elif kind == "check":
                    w[seat] *= 1.0 - 0.6 * soft_top(pre, 0.12 * prof.open_scale)
            else:
                raise_bb = st["current"] / o.bb
                if st["raises"] == 1:
                    closing = o.position.get(seat) == (2 if len(o.live) > 2 else 1)
                    cont = continue_share(prof, st["opener"], raise_bb, closing, st["callers"])
                    value, bluff = reraise_split(prof, cont)
                else:
                    mine = st["shares"].get(seat, st["opener"])
                    cont = min(0.95, mine * 0.5 * prof.defend_scale ** 0.5) if st["raises"] == 2 else min(0.95, mine * 0.4)
                    value, bluff = 0.3 * cont * prof.threebet_scale, 0.1 * cont * prof.threebet_scale
                if kind == "call":
                    w[seat] *= band(pre, value, cont) + 0.25 * soft_top(pre, value)
                    st["shares"][seat] = cont
                    st["callers"] += 1
                elif kind == "raise":
                    w[seat] *= soft_top(pre, value) + 0.7 * band(pre, cont, cont + bluff) + 0.02
                    st["shares"][seat] = value + bluff
            if kind == "raise":
                st["raises"] += 1
                st["current"] = max(st["current"], amount)
                st["callers"] = 0
                st["bets"][seat] = amount
            elif kind == "call":
                st["bets"][seat] = st["bets"].get(seat, 0) + added
            st["acted"].add(seat)
            return
        # after the flop: narrow by made-hand rank inside the actor's own range
        board = list(o.board[:{1: 3, 2: 4, 3: 5}[street]])
        values = self.values(board)
        live = ~C.blocked_mask(board)
        weights = np.where(live, w[seat], 0.0)
        rank = within_range_pct(weights, values)
        fd = flush_draws(board)
        read = self.p.read  # we read others' sizes, and expect ours to be read, the same way
        if kind == "raise":
            r = added / max(1, pot_before)
            # value: the top q of the range, smaller for a larger bet as far as sizes are read
            # (read 0 leaves the range whole); bluffs: the bottom of the range in the share a
            # balanced bettor of that size would have, more for opponents who bet a lot
            q = (0.5 / (1.0 + r)) ** read
            if st.get("raises_street", 0) >= 1:
                q *= 0.6 ** read
            agg = float(np.clip(self.aggression(seat) / REF_AGG, 0.3, 3.0)) ** self.p.adapt if seat != o.seat else 1.0
            # bluffs per value hand: the balanced r / (1 + r), discounted for large sizes, which
            # players bluff with far less often than balance would have them
            alpha = r / (1.0 + r) * (1.3 if street < 3 else 1.0) / (1.0 + 0.3 * r)
            beta = float(np.clip(alpha * q / 0.35 * agg, 0.01, 1.0))
            keep = (soft_top(rank, q, TAU_POST) + beta * (1.0 - soft_top(rank, 0.65, TAU_POST))
                    + 0.6 * fd * (street < 3) + 0.1 * q + 0.005)
            w[seat] = weights * np.clip(keep, 0.0, 1.0)
            st["raises_street"] = st.get("raises_street", 0) + 1
        elif kind == "call":
            r = added / max(1, pot_before - added)
            cont = (1.0 / (1.0 + r)) ** read
            keep = soft_top(rank, cont, TAU_POST) + 0.8 * fd * (street < 3)
            w[seat] = weights * np.clip(keep, 0.0, 1.0) * (1.0 - 0.3 * soft_top(rank, 0.05, TAU_POST))
        elif kind == "check":
            w[seat] = weights * (1.0 - 0.6 * soft_top(rank, 0.25, TAU_POST))
        st["acted"].add(seat)

    # ------------------------------------------------------------------ decide
    def decide(self, state):
        bb = max(1, self.big_blind)
        for h in state.action_history or []:
            if h.get("action") == "post_big_blind":
                bb = max(bb, int(h.get("amount", 0)))
        o = observe(state, bb)
        if o.street == 0:
            name, amount = self._preflop(o)
        else:
            name, amount = self._postflop(o)
        return self._legal(o, name, amount)

    @staticmethod
    def _legal(o, name, amount=0):
        if name == "raise" and "raise" in o.valid:
            lo, hi = min(o.min_raise, o.max_raise), o.max_raise
            total = int(max(lo, min(hi, amount)))
            if total >= 0.6 * (o.stacks[o.seat] + o.bets[o.seat]):  # most of the stack: all in
                total = hi
            return Action.raise_to(total)
        if name in ("call", "raise") and "call" in o.valid:
            return Action.call()
        if "check" in o.valid:
            return Action.check()
        return Action.fold()

    def _jamfold(self, o):
        if self._pushfold is None:
            from nlhe.pushfold import PushFold
            self._pushfold = PushFold(MODELS / "pushfold.npz", 15.0)
        a = self._pushfold.decide(o, self.rng)
        if a is None:
            return None
        return ("raise", o.max_raise) if a == ALLIN else (("fold", 0) if a == FOLD else ("call", 0))

    def _preflop(self, o):
        p, rng = self.p, self.rng
        me, bb = o.seat, o.bb
        hu = len(o.live) == 2
        if p.pushfold and hu:
            table = self._jamfold(o)
            if table is not None:
                return table
        self.ranges(o)  # keeps the preflop context (opener, shares) current
        st = self._hand[3]
        pct = float(preflop_pct()[C.COMBO_INDEX[o.hole[0], o.hole[1]]])
        opps = [s for s in o.active if s != me]
        eff_bb = min(o.stacks[me] + o.bets[me], max([o.stacks[s] + o.bets[s] for s in opps] or [0])) / bb
        if o.to_call >= o.stacks[me] or o.max_raise <= o.current_bet or "raise" not in o.valid:
            if o.to_call == 0:
                return "check", 0
            share = min(0.95, p.allin_call * (12.0 * bb / max(1, o.to_call)) ** (0.6 * p.read))
            if o.to_call / (o.pot + o.to_call) < 0.25:  # a small price: continue much wider
                share = min(0.95, share * 2.5)
            return ("call", 0) if pct >= 1 - share else ("fold", 0)
        behind = sum(1 for s in o.live if s != me and s not in o.acted_street and o.stacks[s] > 0)
        limpers = sum(1 for (s, _, kind, _, _, street, _, _) in o.history if kind == "call" and street == 0)
        if st["raises"] == 0:
            if eff_bb <= p.push_bb and o.to_call > 0:
                share = min(0.9, p.push * (p.push_bb / max(1.0, eff_bb)) ** 0.5 * (1.4 if behind <= 2 else 1.0))
                return ("raise", o.max_raise) if pct >= 1 - share else ("fold", 0)
            share = open_share(self.me, behind, hu)
            if o.to_call == 0:  # the big blind after limps
                iso = 0.12 * p.open_scale * (1.6 if hu else 1.0) * (1 - p.limp)
                return ("raise", (p.open_bb + 1 + limpers) * bb) if pct >= 1 - iso else ("check", 0)
            if limpers:
                share = min(0.97, share * 1.15)
            if pct < 1 - share:
                return "fold", 0
            if rng.random() < p.limp:
                return "call", 0
            return "raise", (p.open_bb + limpers) * bb
        raise_bb = o.current_bet / bb
        if st["raises"] == 1:
            closing = o.position.get(me) == (2 if len(o.live) > 2 else 1)
            cont = continue_share(self.me, st["opener"], raise_bb, closing, st["callers"])
            value, bluff = reraise_split(self.me, cont)
            in_position = o.position.get(me) == 0
            size = o.current_bet * (3.0 if in_position else 3.8) + st["callers"] * o.current_bet
        else:
            mine = st["shares"].get(me, st["opener"])
            if st["raises"] == 2:
                x = o.current_bet / max(1, st["bets"].get(me, bb))
                cont = min(0.95, mine * 0.5 * p.defend_scale ** 0.5 * (3.0 / max(2.0, x)) ** (0.3 + 0.7 * p.read))
                value, bluff = 0.3 * cont * p.threebet_scale, 0.1 * cont * p.threebet_scale
                size = o.current_bet * 2.3
            else:
                cont = min(0.95, mine * 0.4)
                value, bluff = 0.5 * cont * p.threebet_scale, 0.0
                size = o.max_raise
        if pct >= 1 - value:
            return "raise", (o.max_raise if eff_bb <= 40 and st["raises"] >= 2 else size)
        if pct >= 1 - cont:
            return "call", 0
        if bluff > 0 and pct >= 1 - cont - bluff and rng.random() < 0.7:
            return "raise", size
        return "fold", 0

    def _postflop(self, o):
        p, rng = self.p, self.rng
        me = o.seat
        opps = [s for s in o.active if s != me]
        rng_w = self.ranges(o)
        board = list(o.board)
        values = self.values(board)
        mine = E.evaluate_one(list(o.hole) + board)
        river = o.street == 3
        # equity: made-hand share against each opponent's range, plus draws
        made = 1.0
        for s in opps:
            made *= share_beaten(rng_w[s], values, mine)
        outs = straight_outs(o.hole, board) if not river else 0
        fd = bool(flush_draws(board)[C.COMBO_INDEX[o.hole[0], o.hole[1]]]) if not river else False
        strong_draw = fd or outs >= 2
        hit, overs_hit = 0.0, 0.0
        if not river:
            two = o.street == 1
            hit = ((0.50 if two else 0.30) if fd and outs >= 2 else (0.35 if two else 0.19) if fd
                   else (0.31 if two else 0.17) if outs >= 2 else (0.16 if two else 0.09) if outs == 1 else 0.0)
            if E.category(mine) == 0:  # no pair yet: overcards to the board can pair up
                top = max(c >> 2 for c in board)
                overs = sum(1 for c in o.hole if c >> 2 > top)
                overs_hit = {0: 0.0, 1: 0.12, 2: 0.24}[overs] * (1.0 if two else 0.5)
        vuln = {1: 0.12, 2: 0.06, 3: 0.0}[o.street] * (1 - made)
        eq = made * (1 - vuln) + (1 - made) * (hit * 0.85 + overs_hit * 0.5)
        fold = self.fold_rate(opps)
        exploit = float(np.clip((fold / REF_FOLD) ** (1.5 * p.adapt), 0.3, 2.5))
        value_need = p.value - 0.08 * p.adapt * (REF_FOLD - fold) / REF_FOLD + 0.03 * (len(opps) - 1)
        pot = max(1, o.pot)
        size = p.size * rng.uniform(0.85, 1.2) * ((1 + p.polar) if river else 1.0)

        if o.to_call == 0:
            if eq >= value_need and rng.random() >= p.trap:
                return "raise", size * pot
            # bluffs from the bottom of our own range, in proportion to its value hands
            own = rng_w[me]
            if own.sum() > 0 and eq < 0.45:
                opp_all = sum(rng_w[s] / max(rng_w[s].sum(), 1e-12) for s in opps)
                eqs = shares_beaten(opp_all, values, values)
                live = own > 0
                v_weight = own[live & (eqs >= value_need)].sum()
                cand = live & (eqs < 0.4)
                fds = flush_draws(board)
                c_weight = own[cand].sum() + own[cand & fds].sum()
                s = size
                ratio = s / (1 + 2 * s) if river else (s / (1 + s)) * (1.5 if o.street == 1 else 1.2)
                target = v_weight * ratio * p.bluff * exploit / max(1, len(opps))
                if o.aggressor == me and o.street == 1:
                    target *= 1 + p.cbet
                if c_weight > 0:
                    prob = min(1.0, target / c_weight) * (2.0 if strong_draw else 1.0)
                    if rng.random() < prob:
                        return "raise", size * pot
            return "check", 0

        r = o.to_call / max(1, pot - o.to_call)
        pot_odds = o.to_call / (pot + o.to_call)
        can_raise = "raise" in o.valid and o.max_raise > o.current_bet and o.to_call < o.stacks[me]
        raise_to = o.current_bet + (pot + o.to_call)
        if can_raise and eq >= p.raise_value and rng.random() >= p.trap:
            return "raise", raise_to
        if can_raise and strong_draw and rng.random() < 0.25 * p.bluff * exploit:
            return "raise", raise_to
        implied = 0.04 if strong_draw and o.stacks[me] > 3 * pot else 0.0
        if eq >= pot_odds + p.margin - implied:
            return "call", 0
        return "fold", 0


def make(archetype, seed=0):
    """One bot of `archetype` with parameters drawn from `seed`."""
    rng = np.random.default_rng(seed)
    return PopBot(sample_params(rng, archetype), seed=seed, archetype=archetype)


def with_params(bot, **changes):
    """A copy of `bot` with some parameters replaced (for tests and probes)."""
    return PopBot(replace(bot.p, **changes), seed=0, archetype=bot.archetype)
