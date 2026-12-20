# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""RivalBot: a rule-based no-limit hold'em bot for Chipzen.

Strategy outline
----------------
Preflop, every hand is one of 169 classes. A class-vs-class equity matrix
(precomputed by Monte Carlo and embedded at the bottom of this file) gives the
equity of any class against any weighted range, so preflop decisions compare
equity against pot odds:

* Opponent ranges are "top x%" of a fixed hand ordering, with x set by the
  action (open, limp, call, 3-bet, 4-bet, shove), the position and stack
  depth, and scaled by the opponent's observed VPIP / PFR.
* Short stacks play push/fold. Heads-up uses a Nash push/fold equilibrium
  computed by fictitious play on the matrix; at larger tables and against
  raises, an all-in EV model estimates how often each opponent calls and with
  what, and compares the result with calling and folding.
* Deeper stacks use positional opening ranges and value / bluff 3-bet and
  4-bet regions, with calls judged by equity, position and implied odds.

Postflop, each live opponent carries a weight per hole-card combo (1,326 of
them), seeded from its preflop range and narrowed by every postflop action:
bets and raises keep the strong part of the range plus draws and a bluff
floor (larger sizes narrow more), calls drop the weakest part and cap the
top, and checks trim the strongest hands. Combo strength blends the current
hand-value percentile with its expected river percentile, so draws count.
Equity against these ranges comes from Monte Carlo on the flop and turn and
an exact count on the river. Bet, call and raise choices then follow from
equity, pot odds plus implied odds, board texture, stack-to-pot ratio,
position and the number of opponents, with mixed (randomised) bluffing and
slowplaying.

The strategy is wrapped so any internal error falls back to check, else
fold, and is counted in ``self.errors``.
"""

from __future__ import annotations

import base64
import os
import random
import sys
import time
import zlib

import numpy as np

import chipzen
from chipzen import Action, GameState

_HERE = os.path.dirname(os.path.abspath(__file__))
_NLHE_DIR = os.path.normpath(os.path.join(_HERE, "..", "..", "bot"))
if _NLHE_DIR not in sys.path:
    sys.path.insert(0, _NLHE_DIR)

from nlhe import cards, evaluator  # noqa: E402

# ---------------------------------------------------------------------------
# Static tables
# ---------------------------------------------------------------------------

_N = cards.N_COMBOS
_COMBOS = cards.COMBOS.astype(np.int64)
_COMBO_CLASS = cards.COMBO_CLASS.astype(np.int64)
_CARD_IN_COMBO = cards.CARD_IN_COMBO
_CLASS_COUNT = np.bincount(_COMBO_CLASS, minlength=169).astype(np.float64)
_STREETS = ("preflop", "flop", "turn", "river")


def _class_props():
    hi = np.zeros(169, dtype=np.int64)
    lo = np.zeros(169, dtype=np.int64)
    suited = np.zeros(169, dtype=bool)
    pair = np.zeros(169, dtype=bool)
    for c in range(169):
        name = cards.class_name(c)
        hi[c] = cards.RANKS.index(name[0])
        lo[c] = cards.RANKS.index(name[1])
        pair[c] = hi[c] == lo[c]
        suited[c] = name.endswith("s")
    return hi, lo, suited, pair


_CLASS_HI, _CLASS_LO, _CLASS_SUITED, _CLASS_PAIR = _class_props()


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _load_equity_matrix():
    raw = np.frombuffer(zlib.decompress(base64.b64decode(_EQ_BLOB)), dtype=np.uint8)
    raw = raw.astype(np.float64) / 255.0
    eq = np.zeros((169, 169))
    iu = np.triu_indices(169)
    eq[(iu[1], iu[0])] = 1.0 - raw
    eq[iu] = raw
    return eq


def _build_ranking(eq):
    """Order the 169 classes from strongest to weakest.

    Blends equity against a random hand with equity against a top-30% range,
    plus a small bonus for suitedness and connectedness (playability).
    """
    eq_rand = eq @ _CLASS_COUNT / _CLASS_COUNT.sum()
    order = np.argsort(-eq_rand)
    cum = np.cumsum(_CLASS_COUNT[order]) / _N
    top30 = np.zeros(169)
    top30[order[cum <= 0.30]] = 1.0
    w = top30 * _CLASS_COUNT
    eq_top = eq @ w / w.sum()
    gap = _CLASS_HI - _CLASS_LO
    bonus = 0.012 * _CLASS_SUITED + 0.006 * (_CLASS_SUITED & (gap >= 1) & (gap <= 2)) \
        + 0.004 * ((gap == 1) & ~_CLASS_PAIR)
    score = 0.5 * eq_rand + 0.5 * eq_top + bonus
    order = np.argsort(-score)
    cum = np.cumsum(_CLASS_COUNT[order]) / _N
    pct = np.zeros(169)
    pct[order] = cum - 0.5 * _CLASS_COUNT[order] / _N  # midpoint: 0 = best
    return pct, eq_rand


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _class_range(width, soft=0.025, cap_top=0.0, cap_weight=1.0):
    """Class weights for the top `width` fraction of hands (soft edges).

    `cap_top`/`cap_weight` down-weight the very top of the range (hands that
    would usually have raised instead of taking this action).
    """
    width = float(min(max(width, 0.004), 1.0))
    if width >= 0.999:
        w = np.ones(169)
    else:
        w = _sigmoid((width - _RANK_PCT) / soft)
    if cap_top > 0.0 and cap_weight < 1.0:
        w = w * (1.0 - (1.0 - cap_weight) * _sigmoid((cap_top - _RANK_PCT) / 0.012))
    return w


def _combo_weights(class_w):
    return class_w[_COMBO_CLASS].astype(np.float64)


def _class_weights_from_combos(combo_w):
    return np.bincount(_COMBO_CLASS, weights=combo_w, minlength=169)


def _pct_rank(values, valid):
    """Percentile (0..1, ties count half) of each value among the valid ones."""
    sv = np.sort(values[valid])
    n = len(sv)
    if n == 0:
        return np.full(len(values), 0.5)
    lo = np.searchsorted(sv, values, "left")
    hi = np.searchsorted(sv, values, "right")
    return (lo + hi) / (2.0 * n)


def _safe_pair(excluded):
    """Two cards outside `excluded`, used as a harmless stand-in hole pair."""
    ex = {int(x) for x in excluded}
    out = [x for x in range(52) if x not in ex][:2]
    return np.asarray(out, dtype=np.int64)


def _combo_values(board):
    """Like evaluator.combo_values, but never evaluates hands with duplicate cards.

    (A duplicated high card of a flush suit would index past the evaluator's
    flush table.) Combos blocked by the board get -1.
    """
    b = np.asarray(board, dtype=np.int64)
    blocked = cards.blocked_mask([int(x) for x in board])
    hole = _COMBOS.copy()
    hole[blocked] = _safe_pair(board)
    v = evaluator.evaluate(np.concatenate([hole, np.broadcast_to(b, (_N, len(board)))], axis=1))
    v[blocked] = -1
    return v


def _nash_push_fold(stack_bb, ante_bb, iters=160):
    """Heads-up push/fold equilibrium by fictitious play on the class matrix.

    Returns (push probability per class for the small blind, call probability
    per class for the big blind). Card removal between classes is ignored.
    """
    S = max(stack_bb, 1.0)
    a = ante_bb
    cnt = _CLASS_COUNT
    push = (_RANK_PCT < 0.5).astype(np.float64)
    call = (_RANK_PCT < 0.3).astype(np.float64)
    pot_called = 2.0 * S + 2.0 * a
    for t in range(1, iters + 1):
        pw = push * cnt
        if pw.sum() <= 0:
            pw = cnt.copy()
        eq_bb = _EQ @ pw / pw.sum()
        ev_call = eq_bb * pot_called - (S + a)
        br_call = (ev_call > -(1.0 + a)).astype(np.float64)
        cw = call * cnt
        p_call = cw.sum() / cnt.sum()
        eq_sb = (_EQ @ cw / cw.sum()) if cw.sum() > 0 else np.full(169, 0.5)
        ev_push = (1.0 - p_call) * (1.0 + a) + p_call * (eq_sb * pot_called - (S + a))
        br_push = (ev_push > -(0.5 + a)).astype(np.float64)
        lr = 1.0 / (t + 1.0)
        push = (1.0 - lr) * push + lr * br_push
        call = (1.0 - lr) * call + lr * br_call
    return push, call


def _texture(board):
    """Board wetness in [0, 1]: flush and straight potential, minus pairing."""
    if not board:
        return 0.0
    ranks = [c >> 2 for c in board]
    suits = [c & 3 for c in board]
    max_suit = max(suits.count(s) for s in range(4))
    wet = 0.0
    if max_suit >= 3:
        wet += 0.45
    elif max_suit == 2 and len(board) < 5:
        wet += 0.25
    rs = set(ranks)
    if 12 in rs:
        rs = rs | {-1}
    best = 0
    for low in range(-1, 9):
        best = max(best, sum(1 for r in range(low, low + 5) if r in rs))
    if best >= 3:
        wet += 0.35
    elif best == 2 and len(board) < 5:
        wet += 0.15
    if len(set(ranks)) < len(ranks):
        wet -= 0.1
    return float(min(max(wet, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Hand replay (parsed from action_history)
# ---------------------------------------------------------------------------


class _Ctx:
    """Everything derived from one GameState."""


def _replay(history, n_seats):
    """Contributions and the ordered list of player actions, per street."""
    contrib = {s: [0] * n_seats for s in _STREETS}
    invested = [0] * n_seats
    folded = set()
    events = []  # (street, seat, action, amount, added, pot_before, bet_before, my_contrib_before)
    pot = 0
    for e in history:
        if not isinstance(e, dict):
            continue
        seat = int(e.get("seat", -1))
        if not 0 <= seat < n_seats:
            continue
        act = str(e.get("action", ""))
        amt = int(e.get("amount", 0) or 0)
        street = str(e.get("phase", "preflop"))
        if street not in contrib:
            street = "preflop"
        sc = contrib[street]
        bet_before = max(sc)
        before = sc[seat]
        added = 0
        if act in ("post_small_blind", "post_big_blind"):
            added = amt
            sc[seat] += amt
        elif act == "post_ante":
            added = amt
        elif act == "call":
            added = amt
            sc[seat] += amt
        elif act in ("raise", "all_in"):
            if act == "all_in" and amt <= bet_before - before:
                added = amt
                sc[seat] += amt
            else:
                added = max(amt - before, 0)
                sc[seat] = max(amt, before)
        elif act == "fold":
            folded.add(seat)
        if act in ("call", "raise", "all_in", "check", "fold"):
            events.append((street, seat, act, amt, added, pot, bet_before, before))
        invested[seat] += added
        pot += added
    return contrib, invested, folded, events


def _live_seats(me, dealer, opp_stacks, history):
    others = [s for s in range(len(opp_stacks) + 1) if s != me]
    acted = {int(e.get("seat", -1)) for e in history if isinstance(e, dict)}
    live = {me}
    if 0 <= dealer <= len(opp_stacks):
        live.add(dealer)
    live.update(s for s, st in zip(others, opp_stacks) if st > 0 or s in acted)
    return sorted(live)


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------


class RivalBot(chipzen.Bot):
    """Heuristic NLHE player; see the module docstring for the strategy."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(self.rng.getrandbits(63))
        self.errors = 0
        self.last_error = ""
        self.last_ms = 0.0
        self.max_ms = 0.0
        self._bb = 0
        self._sb = 0
        self._ante = 0
        self._my_seat = None
        self._num_players = 0
        self._hand_key = None
        self._board_cache = {}
        self._nash_cache = {}
        self._stats = {}

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    def on_match_start(self, match_info):
        try:
            cfg = match_info.get("game_config", {}) or {}
            self._bb = int(cfg.get("big_blind", 0) or 0)
            self._sb = int(cfg.get("small_blind", 0) or 0)
            self._ante = int(cfg.get("ante", 0) or 0)
            self._num_players = int(cfg.get("num_players", 0) or 0)
            if "your_seat" in match_info:
                self._my_seat = int(match_info["your_seat"])
            for s in match_info.get("seats", []) or []:
                if s.get("is_self"):
                    self._my_seat = int(s.get("seat", 0))
            self._stats = {}
        except Exception as exc:  # pragma: no cover - defensive
            self.errors += 1
            self.last_error = repr(exc)

    def on_reconnected(self, message):
        self.on_match_start(message)

    def on_round_start(self, message):
        self._board_cache = {}
        self._hand_key = None

    def on_round_result(self, message):
        try:
            result = message.get("result", {}) or {}
            self._update_stats(result.get("action_history", []) or [])
        except Exception as exc:
            self.errors += 1
            self.last_error = repr(exc)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def decide(self, state: GameState) -> Action:
        t0 = time.perf_counter()
        try:
            action = self._legalize(self._decide(state), state)
        except Exception as exc:
            self.errors += 1
            self.last_error = repr(exc)
            if os.environ.get("RIVAL_DEBUG"):
                raise
            action = self._fallback(state)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.max_ms = max(self.max_ms, self.last_ms)
        return action

    @staticmethod
    def _fallback(state):
        va = list(getattr(state, "valid_actions", []) or [])
        if "check" in va:
            return Action.check()
        if "fold" in va:
            return Action.fold()
        if "call" in va:
            return Action.call()
        return Action.fold()

    def _legalize(self, action, state):
        va = set(state.valid_actions)
        kind = action.action
        if kind == "raise":
            if "raise" in va:
                hi = int(state.max_raise)
                lo = min(int(state.min_raise), hi)
                amt = int(min(max(int(action.amount), lo), hi))
                if hi > 0:
                    return Action.raise_to(amt)
            kind = "call"
        if kind == "fold" and "check" in va:
            return Action.check()
        if kind == "call" and "call" not in va:
            kind = "check"
        if kind == "check" and "check" not in va:
            kind = "fold"
        if kind in va:
            return Action(action=kind)
        return self._fallback(state)

    # ------------------------------------------------------------------
    # Context
    # ------------------------------------------------------------------

    def _context(self, st):
        c = _Ctx()
        hist = [e for e in (st.action_history or []) if isinstance(e, dict)]
        c.history = hist
        n_seats = len(st.opponent_stacks) + 1
        c.n_seats = n_seats
        me = int(st.your_seat)
        if not 0 <= me < n_seats:
            me = self._my_seat if self._my_seat is not None and 0 <= self._my_seat < n_seats else 0
        c.me = me
        self._my_seat = me
        others = [s for s in range(n_seats) if s != me]
        stacks = [0] * n_seats
        for s, v in zip(others, st.opponent_stacks):
            stacks[s] = int(v)
        stacks[me] = int(st.your_stack)
        c.stacks = stacks

        # Blinds
        bb = self._bb
        posted_bb = [int(e.get("amount", 0)) for e in hist if e.get("action") == "post_big_blind"]
        posted_sb = [int(e.get("amount", 0)) for e in hist if e.get("action") == "post_small_blind"]
        posted_ante = [int(e.get("amount", 0)) for e in hist if e.get("action") == "post_ante"]
        if bb <= 0:
            cand = []
            if posted_bb:
                cand.append(max(posted_bb))
            if posted_sb:
                cand.append(2 * max(posted_sb))
            bb = max(cand) if cand else max(int(st.min_raise) // 2, 1)
        c.bb = max(int(bb), 1)
        c.ante = self._ante if self._ante > 0 else (max(posted_ante) if posted_ante else 0)

        contrib, invested, folded, events = _replay(hist, n_seats)
        c.contrib, c.invested, c.folded, c.events = contrib, invested, folded, events
        c.street = st.phase if st.phase in _STREETS else "preflop"
        c.sc = contrib[c.street]

        dealer = int(st.dealer_seat)
        live = _live_seats(me, dealer, st.opponent_stacks, hist)
        if dealer not in live:
            sb_seat = next((int(e.get("seat")) for e in hist if e.get("action") == "post_small_blind"), None)
            if sb_seat in live:
                dealer = sb_seat if len(live) == 2 else live[live.index(sb_seat) - 1]
            else:
                dealer = me
        c.live = live
        c.n_live = len(live)
        c.dealer = dealer
        n = c.n_live

        def sab(seat):
            if seat not in live:
                return 0
            return (live.index(seat) - live.index(dealer)) % n

        c.sab = sab
        if n == 2:
            c.pre_key = lambda s: 0 if sab(s) == 0 else 1
        else:
            c.pre_key = lambda s: (sab(s) - 3) % n
        c.post_key = lambda s: (sab(s) - 1) % n

        c.opps = [s for s in live if s != me and s not in folded]
        c.allin = {s for s in live if stacks[s] == 0 and s not in folded}
        c.acting_opps = [s for s in c.opps if s not in c.allin]
        c.my_stack = int(st.your_stack)
        c.my_street = c.sc[me]
        c.cur_bet = max([c.sc[s] for s in live if s not in folded] + [c.my_street])
        c.to_call = int(st.to_call)
        cost = min(c.to_call, c.my_stack)
        if c.opps and not c.acting_opps:
            cover = max(c.sc[s] for s in c.opps) - c.my_street
            cost = min(cost, max(cover, 0))
        c.cost = max(cost, 0)
        unmatched = max(0, c.cur_bet - (c.my_street + c.my_stack))
        c.pot = max(int(st.pot) - unmatched, 1)
        my_total = c.my_stack + c.my_street
        opp_totals = [stacks[s] + c.sc[s] for s in c.opps] or [my_total]
        c.eff_total = min(my_total, max(opp_totals))
        act_rem = [stacks[s] for s in c.acting_opps]
        c.eff_rem = min(c.my_stack, max(act_rem)) if act_rem else 0
        c.can_raise = "raise" in st.valid_actions
        c.in_pos = all(c.post_key(me) > c.post_key(s) for s in c.acting_opps) if c.acting_opps else True
        # Preflop aggressor and per-street aggressor
        pf = [e for e in events if e[0] == "preflop"]
        c.pf_raises = sum(1 for e in pf if e[2] in ("raise", "all_in") and e[4] > 0 and e[3] > e[6])
        c.pf_aggressor = None
        for e in pf:
            if e[2] in ("raise", "all_in") and e[3] > e[6]:
                c.pf_aggressor = e[1]
        return c

    # ------------------------------------------------------------------
    # Opponent statistics
    # ------------------------------------------------------------------

    def _seat_stats(self, seat):
        s = self._stats.get(seat)
        if s is None:
            s = {"hands": 0, "vpip": 0, "pfr": 0, "agg": 0, "passive": 0, "faced": 0, "fold_vs_bet": 0}
            self._stats[seat] = s
        return s

    def _update_stats(self, history):
        hist = [e for e in history if isinstance(e, dict)]
        if not hist:
            return
        n_seats = max(int(e.get("seat", 0)) for e in hist) + 1
        contrib, _, _, events = _replay(hist, n_seats)
        seats = {int(e.get("seat", -1)) for e in hist}
        me = self._my_seat
        for seat in seats:
            if seat == me or seat < 0:
                continue
            s = self._seat_stats(seat)
            s["hands"] += 1
            pre = [e for e in events if e[1] == seat and e[0] == "preflop"]
            if any(e[2] in ("call", "raise", "all_in") for e in pre):
                s["vpip"] += 1
            if any(e[2] in ("raise", "all_in") for e in pre):
                s["pfr"] += 1
            for e in events:
                if e[1] != seat or e[0] == "preflop":
                    continue
                facing = e[6] > e[7]
                if facing:
                    s["faced"] += 1
                    if e[2] == "fold":
                        s["fold_vs_bet"] += 1
                if e[2] in ("raise", "all_in"):
                    s["agg"] += 1
                elif e[2] in ("call", "check"):
                    s["passive"] += 1

    def _factors(self, seat, hu):
        """(raise-width factor, call-width factor, aggression, fold-vs-bet) for a seat."""
        s = self._stats.get(seat)
        prior_pfr = 0.45 if hu else 0.20
        prior_vpip = 0.70 if hu else 0.28
        if not s:
            return 1.0, 1.0, 0.30, 0.45
        k = 25.0
        h = s["hands"]
        pfr = (s["pfr"] + prior_pfr * k) / (h + k)
        vpip = (s["vpip"] + prior_vpip * k) / (h + k)
        f_r = min(max(pfr / prior_pfr, 0.5), 1.8)
        f_c = min(max(vpip / prior_vpip, 0.6), 1.5)
        agg = (s["agg"] + 0.30 * 15) / (s["agg"] + s["passive"] + 15)
        fvb = (s["fold_vs_bet"] + 0.45 * 15) / (s["faced"] + 15)
        return f_r, f_c, agg, fvb

    # ------------------------------------------------------------------
    # Preflop ranges
    # ------------------------------------------------------------------

    def _open_width(self, behind, hu, eff_bb):
        if hu:
            return 0.80 if eff_bb > 40 else (0.72 if eff_bb > 25 else 0.62)
        table = {1: 0.42, 2: 0.45, 3: 0.28, 4: 0.21}
        return table.get(behind, 0.17)

    def _nash(self, stack_bb, ante_bb):
        key = (round(stack_bb * 2) / 2.0, round(ante_bb, 2))
        hit = self._nash_cache.get(key)
        if hit is None:
            hit = _nash_push_fold(key[0], key[1])
            self._nash_cache[key] = hit
        return hit

    def _nash_width(self, stack_bb, ante_bb, which):
        push, call = self._nash(min(max(stack_bb, 1.0), 25.0), ante_bb)
        arr = push if which == "push" else call
        return float((arr * _CLASS_COUNT).sum() / _N)

    def _preflop_class_ranges(self, c):
        """Class-weight range for every non-folded opponent from its preflop actions."""
        hu = c.n_live == 2
        ranges = {s: np.ones(169) for s in c.opps}
        raises = 0
        pre = [e for e in c.events if e[0] == "preflop"]
        ante_bb = c.ante / c.bb
        for (_, seat, act, amt, added, pot_before, bet_before, before) in pre:
            is_raise = act in ("raise", "all_in") and amt > bet_before
            if seat not in ranges:
                if is_raise:
                    raises += 1
                continue
            f_r, f_c, _, _ = self._factors(seat, hu)
            total = c.stacks[seat] + c.invested[seat]
            depth_bb = min(total, c.my_stack + c.invested[c.me]) / c.bb
            all_in = c.stacks[seat] == 0 and c.contrib["preflop"][seat] >= amt and is_raise
            if is_raise:
                if raises == 0:
                    behind = sum(1 for s in c.live if c.pre_key(s) > c.pre_key(seat))
                    width = self._open_width(behind, hu, depth_bb) * f_r
                    if all_in or amt >= 0.6 * total:
                        if hu:
                            width = max(self._nash_width(depth_bb, ante_bb, "push") * f_r, 0.05)
                        else:
                            width = min(max(2.2 / max(depth_bb, 1.0), 0.06), 0.6) * f_r
                    w = _class_range(width)
                elif raises == 1:
                    width = (0.16 if hu else 0.08) * f_r
                    if all_in or amt >= 0.6 * total:
                        width = max(width, min(2.5 / max(depth_bb, 1.0), 0.6))
                    w = _class_range(width, soft=0.02)
                elif raises == 2:
                    width = (0.07 if hu else 0.04) * f_r
                    if all_in or amt >= 0.6 * total:
                        width = max(width, min(1.6 / max(depth_bb, 1.0), 0.4))
                    w = _class_range(width, soft=0.015)
                else:
                    w = _class_range(max(0.03 * f_r, min(1.0 / max(depth_bb, 1.0), 0.3)), soft=0.01)
                ranges[seat] = ranges[seat] * w
                raises += 1
            elif act == "call":
                if raises == 0:
                    if hu:
                        w = _class_range(0.85 * f_c, cap_top=0.15, cap_weight=0.4)
                    else:
                        w = _class_range(0.40 * f_c, cap_top=0.05, cap_weight=0.4)
                elif bet_before >= 0.6 * (c.stacks[seat] + c.invested[seat]):
                    # Calling an all-in (or near it)
                    if hu and raises == 1:
                        width = self._nash_width(depth_bb, ante_bb, "call")
                    else:
                        width = min(max(1.8 / max(depth_bb, 1.0), 0.025), 0.4)
                    w = _class_range(width * f_c, soft=0.015)
                elif raises == 1:
                    is_bb = c.sab(seat) == (1 if hu else 2)
                    if hu:
                        width = 0.62
                    elif is_bb:
                        width = 0.38
                    else:
                        width = 0.16
                    w = _class_range(width * f_c, cap_top=0.06, cap_weight=0.35)
                elif raises == 2:
                    w = _class_range((0.30 if hu else 0.20) * f_c, cap_top=0.03, cap_weight=0.4)
                else:
                    w = _class_range(0.07 * f_c, cap_top=0.02, cap_weight=0.5)
                ranges[seat] = ranges[seat] * w
            elif act == "check" and raises == 0:
                ranges[seat] = ranges[seat] * _class_range(1.0, cap_top=0.15, cap_weight=0.35)
        return ranges

    # ------------------------------------------------------------------
    # Preflop equity
    # ------------------------------------------------------------------

    def _eq_vs_class_range(self, my_class, class_w, blocked):
        cw = _class_weights_from_combos(_combo_weights(class_w) * ~blocked)
        tot = cw.sum()
        if tot <= 1e-9:
            return 0.5
        return float(_EQ[my_class] @ cw / tot)

    def _allin_ev(self, my_class, blocked, dead_pot, my_add, callers, perceived_width):
        """EV (chips, relative to folding now) of moving all in.

        `callers` is a list of (class range, chips that seat must add to call,
        extra equity it demands). Each calls with the part of its range whose
        equity against our perceived shoving range beats its price.
        """
        perceived = _class_range(perceived_width) * _CLASS_COUNT
        eq_vs_perc = _EQ @ perceived / perceived.sum()
        p_none = 1.0
        ev = 0.0
        for class_w, their_add, extra in callers:
            their_add = max(their_add, 0)
            final_pot = dead_pot + my_add + their_add
            req = their_add / final_pot if final_pot > 0 else 1.0
            calls = class_w * _sigmoid((eq_vs_perc - req - extra) / 0.015)
            cw = _class_weights_from_combos(_combo_weights(class_w) * ~blocked)
            ccw = _class_weights_from_combos(_combo_weights(calls) * ~blocked)
            p_call = float(ccw.sum() / cw.sum()) if cw.sum() > 0 else 0.0
            eq_call = float(_EQ[my_class] @ ccw / ccw.sum()) if ccw.sum() > 1e-9 else 0.5
            ev += p_none * p_call * (eq_call * final_pot - my_add)
            p_none *= 1.0 - p_call
        ev += p_none * dead_pot
        return ev

    # ------------------------------------------------------------------
    # Preflop decision
    # ------------------------------------------------------------------

    def _raise_to(self, c, total):
        """A raise to `total`, turned into an all-in when it commits most of the stack."""
        max_total = c.my_stack + c.my_street
        total = int(round(total))
        if total >= 0.4 * max_total and c.street == "preflop" or total >= 0.7 * max_total:
            total = max_total
        return Action.raise_to(total)

    def _preflop(self, st, c, hole):
        rng = self.rng
        bb = c.bb
        my_class = cards.hand_class(hole[0], hole[1])
        pct = float(_RANK_PCT[my_class])
        hu = c.n_live == 2
        eff_bb = c.eff_total / bb
        ante_bb = c.ante / bb
        blocked = cards.blocked_mask(hole)
        ranges = self._preflop_class_ranges(c)
        max_total = c.my_stack + c.my_street
        pre_events = [e for e in c.events if e[0] == "preflop"]
        my_key = c.pre_key(c.me)
        behind = [s for s in c.acting_opps if c.pre_key(s) > my_key
                  and not any(e[1] == s for e in pre_events)]
        contested = [s for s in c.opps if any(e[1] == s for e in pre_events)]
        if not contested:
            contested = list(c.opps)

        # ---- Unopened pot -------------------------------------------------
        if c.pf_raises == 0:
            limpers = [s for s in contested if any(e[1] == s and e[2] == "call" for e in pre_events)]
            if c.to_call == 0:
                # Big blind with the option after limps.
                eqs = [self._eq_vs_class_range(my_class, ranges[s], blocked) for s in contested]
                eq = float(np.prod(eqs)) if eqs else 0.5
                eq_n = eq ** (1.0 / max(len(eqs), 1))
                if not c.can_raise:
                    return Action.check()
                if eff_bb <= 12:
                    callers = [(ranges[s], min(c.stacks[s] + c.sc[s], max_total) - c.sc[s], 0.0)
                               for s in contested]
                    ev = self._allin_ev(my_class, blocked, c.pot, c.my_stack, callers,
                                        min(2.0 / max(eff_bb, 1.0), 0.5))
                    if ev > 0.3 * bb and eq_n > 0.5:
                        return Action.raise_to(max_total)
                    return Action.check()
                size = bb * (3 + max(len(limpers), 1))
                if eq_n >= 0.58 or (hu and _CLASS_SUITED[my_class] and 0.3 < pct < 0.65
                                    and rng.random() < 0.12):
                    return self._raise_to(c, size)
                return Action.check()

            if hu and not limpers:
                # Heads-up small blind, first in.
                if eff_bb <= 12.5:
                    push, _ = self._nash(eff_bb, ante_bb)
                    if rng.random() < push[my_class]:
                        return Action.raise_to(max_total)
                    return Action.fold()
                width = self._open_width(1, True, eff_bb)
                size = 2.5 if eff_bb > 40 else (2.2 if eff_bb > 25 else 2.0)
                if rng.random() < _sigmoid((width - pct) / 0.015):
                    return self._raise_to(c, size * bb)
                return Action.fold()

            n_behind = len(behind)
            width = self._open_width(n_behind, False, eff_bb)
            if not limpers and eff_bb <= 12:
                callers = []
                for i, s in enumerate(behind):
                    add = min(c.stacks[s] + c.sc[s], max_total) - c.sc[s]
                    callers.append((ranges[s], add, 0.03 * (len(behind) - 1 - i)))
                perceived = min(width * (1.2 if eff_bb < 8 else 1.0), 0.8)
                ev = self._allin_ev(my_class, blocked, c.pot, c.my_stack, callers, perceived)
                if ev > 0:
                    return Action.raise_to(max_total)
                return Action.fold()
            if limpers:
                iso_w = width * 0.6
                if pct < iso_w or (pct < iso_w + 0.08 and rng.random() < 0.3):
                    return self._raise_to(c, bb * (3 + len(limpers)))
                speculative = _CLASS_PAIR[my_class] or (
                    _CLASS_SUITED[my_class] and (_CLASS_HI[my_class] == 12
                                                 or _CLASS_HI[my_class] - _CLASS_LO[my_class] <= 2))
                if c.cost <= bb and pct < 0.5 and (speculative or pct < 0.3) and eff_bb > 25:
                    return Action.call()
                return Action.fold()
            open_size = (3.0 if c.sab(c.me) == 1 else 2.5) * bb
            if rng.random() < _sigmoid((width - pct) / 0.015):
                return self._raise_to(c, open_size)
            return Action.fold()

        # ---- Facing one or more raises -------------------------------------
        raiser = c.pf_aggressor if c.pf_aggressor in c.opps else (contested[0] if contested else None)
        eqs = {s: self._eq_vs_class_range(my_class, ranges[s], blocked) for s in contested}
        eq = float(np.prod(list(eqs.values()))) if eqs else 0.5
        k = max(len(eqs), 1)
        eq_n = eq ** (1.0 / k)
        req = c.cost / (c.pot + c.cost) if c.cost > 0 else 0.0
        margin = 0.025 * len(behind)
        level = c.pf_raises
        allin_call = c.cost >= c.my_stack or not c.acting_opps or not c.can_raise
        if allin_call or (raiser is not None and c.stacks[raiser] == 0 and len(c.acting_opps) == 0):
            return Action.call() if eq >= req + margin else Action.fold()

        ip = c.in_pos
        # Equity realisation: position, then playability (strong, suited,
        # paired and connected hands realise more), fewer with more opponents.
        gap = _CLASS_HI[my_class] - _CLASS_LO[my_class]
        real = (0.95 if ip else 0.80) + 0.10 * (0.5 - pct) + 0.04 * _CLASS_SUITED[my_class] \
            + 0.02 * _CLASS_PAIR[my_class] + 0.02 * (0 < gap <= 2) - 0.03 * (k - 1)
        real = min(max(real, 0.6), 1.05)
        speculative = _CLASS_PAIR[my_class] or (
            _CLASS_SUITED[my_class] and _CLASS_HI[my_class] - _CLASS_LO[my_class] <= 2)
        implied = 0.0
        if speculative and eff_bb >= 50 and level <= 2:
            implied = 0.04 if _CLASS_PAIR[my_class] else 0.025
        ev_call = (min(eq * real + implied, 1.0)) * (c.pot + c.cost) - c.cost - margin * c.pot
        ev_fold = 0.0

        # Re-raise sizing
        cur = c.cur_bet
        callers_in = max(len(contested) - 1, 0)
        if level == 1:
            mult = 3.0 if ip else 3.8
            next_total = cur * mult + callers_in * cur
        elif level == 2:
            next_total = cur * (2.2 if ip else 2.5)
        else:
            next_total = max_total
        shove_mode = next_total >= 0.4 * max_total or eff_bb <= (25 if level == 1 else 45)

        if shove_mode and c.can_raise:
            callers = []
            for s in contested:
                add = min(c.stacks[s] + c.sc[s], max_total) - c.sc[s]
                callers.append((ranges[s], add, 0.0))
            for s in behind:
                add = min(c.stacks[s] + c.sc[s], max_total) - c.sc[s]
                callers.append((np.ones(169), add, 0.04))
            perceived = min(max(2.2 / max(eff_bb, 1.0), 0.05), 0.4) if level == 1 else \
                min(max(1.4 / max(eff_bb, 1.0), 0.03), 0.25)
            ev_shove = self._allin_ev(my_class, blocked, c.pot, c.my_stack, callers, perceived)
            best = max(ev_shove, ev_call, ev_fold)
            if best == ev_shove and ev_shove > 0:
                return Action.raise_to(max_total)
            if best == ev_call and ev_call > 0:
                return Action.call()
            return Action.fold()

        # Deep-stacked re-raise logic.
        value_thr = {1: 0.57 if hu else 0.60, 2: 0.58}.get(level, 0.55)
        if eq_n >= value_thr and c.can_raise:
            if level == 1 and eq_n >= 0.72 and rng.random() < (0.15 if hu else 0.1):
                return Action.call()
            return self._raise_to(c, next_total)
        bluff_ok = c.can_raise and level <= 2 and eff_bb >= 30 and k == 1
        if bluff_ok:
            suited_ace = _CLASS_SUITED[my_class] and _CLASS_HI[my_class] == 12 and _CLASS_LO[my_class] <= 3
            cand = (_CLASS_SUITED[my_class] and 0.38 <= eq_n < value_thr) or suited_ace
            p = (0.30 if hu else (0.15 if ip else 0.08)) if level == 1 else (0.12 if hu else 0.05)
            if cand and rng.random() < p:
                return self._raise_to(c, next_total)
        if ev_call > 0:
            return Action.call()
        return Action.fold()

    # ------------------------------------------------------------------
    # Board strength cache
    # ------------------------------------------------------------------

    def _board_info(self, board):
        key = tuple(board)
        hit = self._board_cache.get(key)
        if hit is not None:
            return hit
        b = np.asarray(board, dtype=np.int64)
        v = _combo_values(board)
        valid = v >= 0
        s_now = _pct_rank(v, valid)
        missing = 5 - len(board)
        if missing > 0:
            R = 48 if missing == 2 else 40
            deck = np.array([x for x in range(52) if x not in key], dtype=np.int64)
            keys = self.np_rng.random((R, len(deck)))
            runs = deck[np.argpartition(keys, missing - 1, axis=1)[:, :missing]]
            full = np.concatenate([np.broadcast_to(b, (R, len(board))), runs], axis=1)
            holes = np.repeat(_COMBOS[None, :, :], R, axis=0)
            oks = np.empty((R, _N), dtype=bool)
            for r in range(R):
                ok = valid.copy()
                for card in runs[r]:
                    ok &= ~_CARD_IN_COMBO[card]
                oks[r] = ok
                holes[r][~ok] = _safe_pair(full[r])
            hands = np.concatenate([holes, np.broadcast_to(full[:, None, :], (R, _N, 5))], axis=2)
            vals = evaluator.evaluate(hands)
            acc = np.zeros(_N)
            cnt = np.zeros(_N)
            for r in range(R):
                ok = oks[r]
                pr = _pct_rank(vals[r], ok)
                acc += pr * ok
                cnt += ok
            s_fut = np.where(cnt > 0, acc / np.maximum(cnt, 1), s_now)
            blend = 0.55 if missing == 2 else 0.7
            strength = blend * s_now + (1.0 - blend) * s_fut
        else:
            s_fut = s_now
            strength = s_now
        info = {"v": v, "valid": valid, "s_now": s_now, "s_fut": s_fut,
                "strength": strength, "order": np.argsort(strength, kind="stable")}
        self._board_cache[key] = info
        return info

    # ------------------------------------------------------------------
    # Postflop ranges
    # ------------------------------------------------------------------

    def _postflop_ranges(self, c, hole, board):
        hu = c.n_live == 2
        class_ranges = self._preflop_class_ranges(c)
        dead = cards.blocked_mask(list(hole) + list(board))
        prior = {s: _combo_weights(class_ranges[s]) * ~dead for s in c.opps}
        cur = {s: w.copy() for s, w in prior.items()}
        n_board = {"flop": 3, "turn": 4, "river": 5}
        for street in ("flop", "turn", "river"):
            evs = [e for e in c.events if e[0] == street]
            if not evs or len(board) < n_board[street]:
                continue
            info = self._board_info(board[:n_board[street]])
            draw = np.clip((info["s_fut"] - info["s_now"] - 0.06) * 4.0, 0.0, 0.75) \
                if street != "river" else np.zeros(_N)
            for i, (_, seat, act, amt, added, pot_before, bet_before, before) in enumerate(evs):
                if seat not in cur:
                    continue
                w = cur[seat]
                tot = w.sum()
                if tot <= 1e-9:
                    continue
                order = info["order"]
                ws = w[order]
                cs = np.cumsum(ws)
                pct = np.empty(_N)
                pct[order] = (cs - 0.5 * ws) / cs[-1]
                _, _, agg, _ = self._factors(seat, hu)
                agg_adj = min(max(agg / 0.30, 0.5), 1.8)
                facing = bet_before > before
                if act in ("raise", "all_in"):
                    size = (amt - bet_before) / max(pot_before + (bet_before - before), 1)
                    if facing:
                        X = min(max(0.25 - 0.05 * size, 0.12), 0.25)
                        soft = 0.05
                    else:
                        X = min(max(0.45 - 0.15 * size, 0.22), 0.5)
                        soft = 0.07
                    # Polarised bluff mass: a bet of `size` pots is balanced with
                    # size / (1 + 2 size) bluffs; earlier streets lean on draws.
                    alpha = min(size, 3.0) / (1.0 + 2.0 * min(size, 3.0))
                    if street != "river":
                        alpha *= 0.6
                    if facing:
                        alpha *= 0.7
                    bluff_w = min(alpha / (1.0 - alpha) * X / 0.4 * agg_adj, 0.9)
                    keep = _sigmoid((pct - (1 - X)) / soft) \
                        + bluff_w * _sigmoid((0.4 - pct) / 0.08) + 0.04
                    keep = np.minimum(np.maximum(keep, draw * (0.8 if facing else 1.0)), 1.0)
                elif act == "call":
                    size = (bet_before - before) / max(pot_before, 1)
                    cut = min(max(0.22 + 0.18 * size, 0.18), 0.55)
                    keep = _sigmoid((pct - cut) / 0.08) * (1 - 0.4 * _sigmoid((pct - 0.92) / 0.03))
                    keep = np.maximum(keep, draw * 0.9)
                elif act == "check":
                    closes = all(c.post_key(seat) > c.post_key(o) for o in c.live
                                 if o != seat and o not in c.folded and o not in c.allin)
                    capf = 0.5 if closes else 0.3
                    keep = 1 - capf * _sigmoid((pct - 0.85) / 0.05)
                else:
                    continue
                nw = w * keep
                if nw.sum() > 1e-6:
                    cur[seat] = nw
        out = {}
        for s in c.opps:
            p = prior[s]
            w = cur[s]
            if p.sum() <= 1e-9:
                p = (~dead).astype(np.float64)
            if w.sum() <= 1e-9:
                w = p
            out[s] = 0.82 * w / w.sum() + 0.18 * p / p.sum()
        return out

    # ------------------------------------------------------------------
    # Postflop equity
    # ------------------------------------------------------------------

    def _equity(self, hole, board, ranges, samples):
        """Pot share against the weighted ranges (exact on the river heads-up)."""
        hole = [int(x) for x in hole]
        board = [int(x) for x in board]
        if not ranges:
            return 1.0
        if len(board) == 5:
            info = self._board_info(board)
            v = info["v"]
            mine = evaluator.evaluate_one(hole + board)
            eqs = []
            for w in ranges:
                tot = w.sum()
                if tot <= 1e-12:
                    eqs.append(0.5)
                    continue
                eqs.append(float((w[v < mine].sum() + 0.5 * w[v == mine].sum()) / tot))
            return float(np.prod(eqs))
        rng = self.np_rng
        n = samples
        missing = 5 - len(board)
        opp_cards = []
        ok = np.ones(n, dtype=bool)
        for w in ranges:
            p = w / w.sum()
            idx = rng.choice(_N, size=n, p=p)
            opp_cards.append(_COMBOS[idx])
        for i in range(len(opp_cards)):
            for j in range(i + 1, len(opp_cards)):
                a, b = opp_cards[i], opp_cards[j]
                ok &= ~(a[:, :, None] == b[:, None, :]).any(axis=(1, 2))
        keys = rng.random((n, 52))
        keys[:, hole + board] = 2.0
        rows = np.arange(n)[:, None]
        for oc in opp_cards:
            keys[rows, oc] = 2.0
        run = np.argpartition(keys, missing - 1, axis=1)[:, :missing]
        full = np.concatenate([np.broadcast_to(np.asarray(board, dtype=np.int64), (n, len(board))), run],
                              axis=1)
        mine = evaluator.evaluate(np.concatenate([np.broadcast_to(np.asarray(hole), (n, 2)), full], axis=1))
        best = np.full(n, -1, dtype=np.int64)
        nbest = np.zeros(n, dtype=np.int64)
        for oc in opp_cards:
            theirs = evaluator.evaluate(np.concatenate([oc, full], axis=1))
            better = theirs > best
            nbest = np.where(better, 1, np.where(theirs == best, nbest + 1, nbest))
            best = np.maximum(best, theirs)
        share = np.where(mine > best, 1.0, np.where(mine == best, 1.0 / (nbest + 1), 0.0))
        if ok.sum() < 20:
            return float(share.mean())
        return float(share[ok].mean())

    def _river_eq_vs_top(self, hole, board, w, frac):
        """Exact river equity against the strongest `frac` of a range."""
        info = self._board_info(board)
        v = info["v"]
        order = info["order"]
        ws = w[order]
        cs = np.cumsum(ws)
        if cs[-1] <= 1e-12:
            return 0.5
        pct = np.empty(_N)
        pct[order] = cs / cs[-1]
        top = w * (pct >= 1.0 - frac)
        if top.sum() <= 1e-12:
            top = w
        mine = evaluator.evaluate_one(list(hole) + list(board))
        return float((top[v < mine].sum() + 0.5 * top[v == mine].sum()) / top.sum())

    # ------------------------------------------------------------------
    # Postflop decision
    # ------------------------------------------------------------------

    def _bet_size(self, c, frac):
        pot = c.pot
        amount = max(int(round(frac * pot)), c.bb)
        total = c.my_street + amount
        max_total = c.my_stack + c.my_street
        # Leave no awkward stub behind: shove if the bet takes most of the stack
        # or what remains is small next to the pot after a call.
        remaining = max_total - total
        if total >= 0.7 * max_total or remaining < 0.3 * (pot + 2 * amount):
            total = max_total
        return Action.raise_to(total)

    def _postflop(self, st, c, hole, board):
        rng = self.rng
        street = c.street
        ranges_d = self._postflop_ranges(c, hole, board)
        ranges = [ranges_d[s] for s in c.opps]
        k = max(len(ranges), 1)
        samples = 1200 if k == 1 else (700 if k == 2 else 500)
        eq = self._equity(hole, board, ranges, samples)
        eq_n = eq ** (1.0 / k)
        info = self._board_info(board)
        my_idx = int(cards.COMBO_INDEX[hole[0], hole[1]])
        s_now_me = float(info["s_now"][my_idx])
        draw = float(info["s_fut"][my_idx] - s_now_me) if street != "river" else 0.0
        strong_draw = draw >= 0.14 and street != "river"
        wet = _texture(board)
        pot = c.pot
        streets_left = {"flop": 3, "turn": 2, "river": 1}.get(street, 1)
        spr = c.eff_rem / max(pot, 1)
        hu = c.n_live == 2
        fold_rates = [self._factors(s, hu)[3] for s in c.acting_opps] or [0.45]
        fold_adj = min(max(float(np.mean(fold_rates)) / 0.45, 0.6), 1.5)
        multi_pen = 0.45 ** (len(c.acting_opps) - 1) if c.acting_opps else 0.0
        was_aggressor = self._last_aggressor(c) == c.me

        # ---- No bet to face ----------------------------------------------
        if c.cost == 0 and c.to_call == 0:
            if not c.can_raise or not c.acting_opps:
                return Action.check()
            if street == "river":
                eq_val = self._river_eq_vs_top(hole, board, ranges[0], 0.55) if k == 1 else eq_n
                value_lo, value_hi = 0.58, 0.80
            else:
                eq_val = eq_n
                value_lo = 0.60 if street == "flop" else 0.62
                value_hi = 0.78
            # Sizing by street, texture and SPR (same size for value and bluffs).
            if street == "flop":
                frac = 0.33 if wet < 0.3 else (0.5 if wet < 0.6 else 0.7)
                if not hu or k > 1:
                    frac = max(frac, 0.5)
            elif street == "turn":
                frac = 0.6 if wet < 0.5 else 0.75
            else:
                frac = 0.7
            nutted = s_now_me >= (0.985 if street == "flop" else 0.97) and eq_val >= 0.85
            if street == "river" and eq_val < 0.25 and rng.random() < 0.3:
                frac = 1.25  # some bluffs share the overbet size used by the nuts
            if eq_val >= value_hi:
                if nutted:
                    geo = ((1.0 + 2.0 * c.eff_rem / max(pot, 1)) ** (1.0 / streets_left) - 1.0) / 2.0
                    frac = max(frac, min(geo, 1.25 if street == "river" else 1.0))
                    if street == "river" and eq_val >= 0.93 and rng.random() < 0.35:
                        frac = 1.25
                elif street != "flop":
                    frac = max(frac, 0.66)
                slow = (street == "flop" and wet < 0.3 and draw < 0.05 and hu and rng.random() < 0.2)
                if slow or (not c.in_pos and street != "river" and rng.random() < 0.12):
                    return Action.check()
                return self._bet_size(c, frac)
            if spr < 1.2 and eq_n >= 0.5:
                return self._bet_size(c, 1.0)
            if eq_val >= value_lo:
                p = 0.85 if c.in_pos else 0.7
                if rng.random() < p:
                    return self._bet_size(c, frac)
                return Action.check()
            if strong_draw:
                p = (0.6 if was_aggressor else 0.4) * (1.0 if k == 1 else 0.6)
                if rng.random() < p:
                    return self._bet_size(c, frac)
                return Action.check()
            # Weak or medium hands.
            showdown = eq_n >= 0.42
            opp_checked_back = self._opp_checked_last_street(c)
            if street == "flop":
                base = (0.62 if wet < 0.3 else (0.45 if wet < 0.6 else 0.30)) if was_aggressor else 0.18
            elif street == "turn":
                base = 0.38 if was_aggressor else 0.22
            else:
                base = 0.28 if was_aggressor else 0.15
            if opp_checked_back and not was_aggressor:
                base += 0.15
            if c.in_pos:
                base += 0.05
            if showdown:
                base *= 0.45 if street != "river" else 0.15
                if street == "river" and c.in_pos and eq_val >= 0.52 and rng.random() < 0.3:
                    return self._bet_size(c, 0.4)
            base *= fold_adj * multi_pen
            if rng.random() < min(base, 0.85):
                return self._bet_size(c, frac)
            return Action.check()

        # ---- Facing a bet ---------------------------------------------------
        cost = c.cost
        req = cost / (pot + cost)
        allin_now = cost >= c.my_stack or not c.can_raise or not c.acting_opps
        if street == "river" or allin_now:
            real = 1.0
        else:
            real = (1.0 if c.in_pos else 0.92) if street == "flop" else (1.0 if c.in_pos else 0.95)
        implied = 0.0
        if strong_draw and not allin_now and c.eff_rem > cost:
            rem_after = c.eff_rem - cost
            implied = min(rem_after, pot) * (0.22 if c.in_pos else 0.14) * min(draw / 0.25, 1.0)
        req_eff = cost / (pot + cost + implied)
        if s_now_me < 0.75 and not c.in_pos and wet > 0.5 and street != "river":
            req_eff += 0.02
        req_eff += 0.02 * (len(c.acting_opps) - 1 if c.acting_opps else 0)

        if allin_now:
            return Action.call() if eq >= req else Action.fold()

        if street == "river":
            eq_raise = self._river_eq_vs_top(hole, board, ranges[0], 0.45) if k == 1 else eq_n
            raise_thr = 0.62
        else:
            eq_raise = eq_n
            raise_thr = 0.78 if street == "flop" else 0.80
        cur = c.cur_bet
        rsize = 0.55 if street != "river" else 0.75
        raise_total = cur + rsize * (pot + cost)
        if spr < 1.5 and eq_n >= 0.55:
            return Action.raise_to(c.my_stack + c.my_street)
        if eq_raise >= raise_thr:
            trap = street != "river" and wet < 0.3 and c.in_pos and rng.random() < 0.25
            if not trap:
                return self._raise_to(c, raise_total)
            return Action.call()
        if strong_draw and eq >= 0.30 and k == 1:
            p = (0.30 if street == "flop" else 0.15) * fold_adj
            if rng.random() < p:
                return self._raise_to(c, raise_total)
        if street == "river" and k == 1 and eq < 0.12 and rng.random() < 0.04 * fold_adj:
            return self._raise_to(c, raise_total)
        if eq * real >= req_eff:
            return Action.call()
        return Action.fold()

    def _last_aggressor(self, c):
        """Seat that made the last bet or raise before the current street."""
        idx = _STREETS.index(c.street)
        last = None
        for e in c.events:
            if _STREETS.index(e[0]) >= idx:
                break
            if e[2] in ("raise", "all_in") and e[3] > e[6]:
                last = e[1]
        return last

    def _opp_checked_last_street(self, c):
        idx = _STREETS.index(c.street)
        if idx <= 1:
            return False
        prev = [e for e in c.events if e[0] == _STREETS[idx - 1]]
        return bool(prev) and all(e[2] == "check" for e in prev)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _decide(self, st):
        va = list(st.valid_actions or [])
        if not va:
            return Action.fold()
        hole = [cards.parse(str(x)) for x in st.hole_cards]
        board = [cards.parse(str(x)) for x in st.board]
        if len(hole) != 2:
            return self._fallback(st)
        key = (st.hand_number, st.round_id, tuple(hole))
        if key != self._hand_key:
            self._hand_key = key
            self._board_cache = {}
        c = self._context(st)
        if c.street == "preflop" or not board:
            return self._preflop(st, c, hole)
        return self._postflop(st, c, hole, board)


# ---------------------------------------------------------------------------
# Embedded data: 169x169 preflop class-vs-class equity, upper triangle,
# uint8 (equity * 255), zlib-compressed and base64-encoded. Generated offline
# by Monte Carlo (4,000 deals per class pair) with nlhe.evaluator.
# ---------------------------------------------------------------------------

_EQ_BLOB = (
    "eNotemd3G9eW5Q+a6ecw82G6bVmBCTmjci5UIefICJASQUlWYg4iKQaEQiLAnClRksNzUqJylnt6pvu1/br/wRz0Gix7"
    "8Qoo3nvqnLP32Rus9P/8/Iu/fPHZF3/575/99/+2sDBwc6BnPtPds3Shr7draSCd7kwtDlzo7UolFs5nLvSluhOL5/vT"
    "fV3dXZ0LA+f7z/ele7q6lwZ6Mxf6+3q7u3pvZTKZ/r50f7o33a+ULuUuDFYuDKYrQ3BlKXtxoCddunh5oL+rT7l0+cpA"
    "b0939eLlwQvn+3qS5UtDF4cuZAfOD5SHLl4cyg4OZgYuFC5dHLo0NHRxIJsdSn/xxeeff/aXv3zx+Zf/8Kw0V5zvr8yn"
    "u8oLA31dSi7T25PM5wfTfZ2dpaVMf7q7syefG+gf7OvtTCqFgcELff093Z35fP+FzMBAJp3JFHIXBvqzA/39cFP/vKms"
    "L15aVYayq6VLF9ONavZStm+1djV7YaCvXL50MTvQ191YuXL524H+THejculy9vL5gd50o3L58reXsheGBi6swvLSpf+K"
    "+mLm888++8tnn33++RefP3l+UipPlJS5vkp5NtNbqC5k+nrKJUhXX6dSyGXTkNdcKZcd7O/v7VKU3OD58+nezr5yKX/x"
    "fPb8QF+6t1S+NTQI60z6fObj7+/XVxc3NgqXt9cLlwbXIJKBgdXV+qWLFwbq9fJV+O2+9Ubt8lD2Un9fY602/O3lb/vg"
    "ikblypVvr2QvXMiurlcu37h8ETI6dDX9D5///9eTZ0+fP37YWKnMrlSL8+lSWZkfyFTKpYVspqeiKPn+NFQnX1wcgDL1"
    "FivF/ODF/oGermJeWR68PDSQ7ktXSsri0OAFuI/zF96/e/cvH15tr6/d2tyqK5c2tteU7NDmxhqEObCxsVG7NNTfs7HW"
    "qF++dHHw/Bq88e2NKxD55ura2rUrV78dvHhpbX2tNHzt6pWhb69fTUPJv/zsyy+/fPL4yYOHv716cfJoo7ai3Kw3SuWF"
    "/opSqcxnBsqVankJSlMu15RbA5mepFIqVwqQt76+WrlSLgxdPD/YO1BW8sXC5W+hiBcG3rx//fLN67/97w9vdnc31xa3"
    "GpubhaGNzZ2Gcvl8Y3V1o37lQv/q6vpq4+rFof71jfVa/RqEBldsrzWuXr56cfDSBsS7dmP4xrdXvr2W/uzzL7784n98"
    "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"
    "qc61pK2qtpZzaVX7uZZMq6ot3daaPpP+fx/43Gk="
)

_EQ = _load_equity_matrix()
_RANK_PCT, _ = _build_ranking(_EQ)
