# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Heads-up training opponents with fixed playing styles, built on cfr_bot.

Each bot plays `cfr_bot`'s MCCFR blueprint and river re-solve, and a style layer
reweights the strategy at every heads-up decision before an action is sampled. The
layer sees the probability of each abstract action, what that action would do in real
chips (fold, check/call, a raise of x times the pot after calling, or all in), the
strength of the hand and the spot (street, the size of the bet faced, effective stack
and stack-to-pot ratio). It moves probability between actions, so a style changes
which hands take which line while the blueprint still decides most of the mixing.

Hand strength is the hand's percentile among all hole-card combos on the board: on
the river now, on the flop and turn averaged over the next card (the blueprint's own
bucketing feature, with its spread as a draw indicator), preflop the starting hand's
rank by equity against a random hand.

Styles (`STYLES`, one module per style for `ppo.py --agent-bots`):

- grinder (`field/cfr_grinder.py`): small-ball. Bets and raises that the blueprint
  makes at a pot or more, and all-ins while the stack-to-pot ratio is above 1.6, go to
  the smallest size instead (a half-pot bet replaces two-thirds pot). It opens to two
  big blinds, limps and defends the big blind with most hands, floats small bets, and
  against bets of 0.9 pot or more (and deep preflop re-raises) folds marginal hands.
- punisher (`field/cfr_punisher.py`): against a bet of 0.9 pot or more, an all-in or a
  deep preflop raise costing 30% of its stack, it calls only when its equity against
  the bettor's range beats the price by a margin (3% against an all-in or on the river,
  10% on the flop and 7% on the turn, for the betting still to come), and re-raises all
  in only with 82% or more. After the flop the range is the bettor's blueprint range
  before the bet, cut to its strongest share for the bet's size plus a bluff band half
  the population bots' reading of that size (players bluff big less often than balance
  would have them); preflop it is the
  blueprint's range for the line, weighted toward its strong part. Both widen when this
  opponent's big bets have shown down weak hands
  (`ShownBigBets`). With strong hands on the flop and turn it often checks or calls
  instead of betting or raising. Otherwise it plays the blueprint.
- value (`field/cfr_value.py`): bets and raises of 0.9 pot or more (0.7 when raising)
  are almost only strong hands; strong hands move to the big sizes, medium hands bet
  small, weak hands do not bet big. Preflop, large opens and re-raises come from the
  top of the range. Its sizing carries information about its hand.
- bluff (`field/cfr_bluff.py`): polarized. Strong hands bet big as in `value`, and
  weak hands and draws also bet big often, well above a balanced bluffing share;
  medium hands check and call. Preflop it opens and 3-bets bigger, with extra re-raise
  bluffs.

Search on the river runs a fixed number of iterations (`SEARCH_ITERS`) instead of a
time budget, so a bot's decisions depend only on its seed and what it has seen. With
three or more players the bots play cfr_bot's equity fallback without a style.
"""

import numpy as np
from chipzen import Action

from nlhe import cards as C
from nlhe.obs import effective_behind
from nlhe.reads import equity_vs_ranges

try:
    from . import cfr_bot as CB
    from . import cfr_train as T
except ImportError:  # imported as a top-level module
    import cfr_bot as CB
    import cfr_train as T

SEARCH_ITERS = 20
FOLD, CALL, RAISE, ALLIN = range(4)
KIND = {"F": FOLD, "C": CALL, "R": RAISE, "A": ALLIN}
BIG = 0.9          # a bet of at least this share of the pot after calling is big
BIG_RAISE = 0.7    # the same for a raise over a bet
DEEP_SPR = 1.6     # stack-to-pot ratio above which an all-in counts as moving in deep
_EQUITY = None


def preflop_equity():
    """(169, 169) all-in equity of one starting-hand class against another."""
    global _EQUITY
    if _EQUITY is None:
        _EQUITY = np.load(CB.Path(CB.__file__).resolve().parents[1] / "bot" / "models" / "pushfold.npz")["equity"]
    return _EQUITY


class Acts:
    """The actions at one decision in real terms.

    kind: FOLD, CALL, RAISE or ALLIN (a raise that reaches the stack counts as ALLIN);
    x: chips added beyond the call as a share of the pot after calling (0 for fold and
    call)."""

    def __init__(self, kind, x):
        self.kind = np.asarray(kind, dtype=np.int64)
        self.x = np.asarray(x, dtype=np.float64)
        self.n = len(self.kind)

    def first(self, kind):
        ids = np.nonzero(self.kind == kind)[0]
        return int(ids[0]) if len(ids) else None

    def raises(self):
        return [int(i) for i in np.nonzero(self.kind >= RAISE)[0]]

    def sized(self):
        """Non-all-in raises, smallest first."""
        ids = [int(i) for i in np.nonzero(self.kind == RAISE)[0]]
        return sorted(ids, key=lambda i: self.x[i])

    def smallest(self):
        s = self.sized()
        return s[0] if s else None

    def biggest(self):
        s = self.sized()
        return s[-1] if s else None

    def passive(self):
        """Check/call, else fold."""
        c = self.first(CALL)
        return c if c is not None else self.first(FOLD)


def move(p, src, dst, share):
    """Move `share` of the probability on each index in `src` to `dst` (in place)."""
    if dst is None or share <= 0:
        return
    for i in src if isinstance(src, (list, tuple)) else [src]:
        if i is None or i == dst:
            continue
        amt = p[i] * min(1.0, share)
        p[i] -= amt
        p[dst] += amt


def ramp(v, lo, hi, floor=0.0):
    """0 below `lo`, 1 above `hi`, linear between, never below `floor`."""
    return float(np.clip((v - lo) / max(hi - lo, 1e-9), floor, 1.0))


class Spot:
    """Facts about the decision that the styles read."""

    __slots__ = ("street", "facing", "r", "pot_odds", "eff_bb", "spr", "opp_allin", "raises_hand",
                 "unopened", "s", "spread", "pre", "e_big")


# ---------------------------------------------------------------------- styles
class Style:
    name = "blueprint"

    def adjust(self, p, a, c):
        return p


class Grinder(Style):
    """Small bets, many pots, no deep all-ins, folds marginal hands to big bets."""
    name = "grinder"
    mid_size = 0.5    # real size of the blueprint's two-thirds-pot first bet

    def adjust(self, p, a, c):
        small = a.smallest()
        deep = c.spr > DEEP_SPR and c.eff_bb > 20
        big = BIG_RAISE if c.facing else BIG
        if c.street == 0:
            return self._preflop(p, a, c, small, deep)
        for i in a.raises():
            if a.kind[i] == ALLIN and deep and c.s < 0.985:
                move(p, i, small if small is not None else a.passive(), 0.92)
            elif a.kind[i] == RAISE and a.x[i] >= big and deep and i != small:
                move(p, i, small, 0.85)
        if not c.facing and small is not None and 0.5 <= c.s < 0.85:
            move(p, a.passive(), small, 0.15)
        if c.facing:
            fold = a.first(FOLD)
            if c.r >= BIG or c.opp_allin:
                lo, hi = (0.55, 0.85) if c.street == 3 else (0.55, 0.80)
                keep = ramp(c.s, lo, hi, 0.3)
                move(p, [a.first(CALL)] + a.sized(), fold, 1.0 - keep)
            elif c.r <= 0.6 and c.s >= (0.45 if c.street == 3 else 0.35):
                move(p, fold, a.first(CALL), 0.35)
        return p

    def _preflop(self, p, a, c, small, deep):
        fold, call = a.first(FOLD), a.first(CALL)
        if c.unopened:  # the button's first action
            if c.pre >= 0.12:
                move(p, fold, call, 0.8)
            for i in a.sized():
                if i != small:
                    move(p, i, small, 0.9 if a.x[i] >= 1.2 else 0.6)
        elif c.raises_hand == 1 and c.r < BIG:  # the big blind against an ordinary open
            if c.pre >= 0.15:
                move(p, fold, call, 0.7)
            for i in a.sized():
                if i != small and a.x[i] >= 1.5:
                    move(p, i, small, 0.85)
        elif c.r >= BIG and c.eff_bb > 35:
            keep = ramp(c.pre, 0.75, 0.93, 0.5)
            move(p, [call] + a.sized(), fold, 1.0 - keep)
        if c.eff_bb > 30 and c.pre < 0.985:
            i = a.first(ALLIN)
            if i is not None:
                move(p, i, a.biggest() if a.biggest() is not None else call, 0.9)
        return p

    def real_size(self, a, i, c):
        if c.street > 0 and not c.facing and a.kind[i] == RAISE and 0.55 <= a.x[i] < 0.8:
            return self.mid_size
        return None


class Punisher(Style):
    """Calls big bets and all-ins only with equity against the bettor's range; slow-plays."""
    name = "punisher"
    # equity above the price needed to call: against an all-in (or on the river, where no
    # betting follows) and otherwise per street, for the betting still to come
    margin_final = 0.03
    margin_street = (0.05, 0.10, 0.07, 0.03)   # preflop, flop, turn, river
    raise_edge = 0.82
    trap = 0.45

    def need(self, c):
        m = self.margin_final if c.opp_allin else self.margin_street[c.street]
        return c.pot_odds + m

    def adjust(self, p, a, c):
        if c.e_big is not None:
            out = np.zeros_like(p)
            need = self.need(c)
            raise_to = a.first(ALLIN) if a.first(ALLIN) is not None else a.biggest()
            if c.e_big >= need:
                call = a.first(CALL)
                if raise_to is not None and not c.opp_allin and c.e_big >= max(self.raise_edge, need + 0.3):
                    out[raise_to] += 0.5
                    out[call] += 0.5
                else:
                    out[call] = 1.0
            else:
                out[a.first(FOLD)] = 1.0
            return out
        passive = a.passive()
        if c.street in (1, 2) and c.s >= 0.88:
            move(p, a.raises(), passive, self.trap)
        elif c.street == 0 and c.pre >= 0.99 and c.eff_bb > 25:
            move(p, a.raises(), passive, 0.3)
        return p


class ValueBettor(Style):
    """Big bets and raises are strong hands; medium hands bet small; weak hands never bet big."""
    name = "value"
    strong_post = (0.80, 0.80, 0.85)   # flop, turn, river
    strong_pre = 0.90
    bluff = 0.0                        # share of a weak hand's check that becomes a big bet

    def _big_ids(self, a, c):
        big = BIG_RAISE if c.facing else BIG
        return [i for i in a.raises() if a.x[i] >= big]

    def _big_target(self, a, c):
        """The size a strong (or bluffing) hand bets big with."""
        b = a.biggest()
        allin = a.first(ALLIN)
        if allin is not None and (c.spr <= 2.5 or b is None or a.x[b] < (BIG_RAISE if c.facing else BIG)):
            return allin
        return b

    def adjust(self, p, a, c):
        if c.street == 0:
            return self._preflop(p, a, c)
        strong = c.s >= self.strong_post[c.street - 1]
        bigs = self._big_ids(a, c)
        target = self._big_target(a, c)
        small = a.smallest()
        passive = a.passive()
        if strong:
            if target is not None:
                move(p, [i for i in a.raises() if i not in bigs], target, 0.6)
                if not c.facing:
                    move(p, passive, target, 0.25)
        elif self._medium(c):
            dst = small if (small is not None and small not in bigs) else passive
            move(p, bigs, dst, 0.9)
            self._medium_extra(p, a, c, passive)
        else:
            move(p, bigs, a.first(FOLD) if c.facing else passive, 0.9)
            self._weak_extra(p, a, c, target, passive)
        return p

    def _medium(self, c):
        return c.s >= 0.5

    def _medium_extra(self, p, a, c, passive):
        pass

    def _weak_extra(self, p, a, c, target, passive):
        pass

    def _preflop(self, p, a, c):
        sized = a.sized()
        big_pre = [i for i in sized if a.x[i] >= 1.2]
        allin = a.first(ALLIN)
        if c.pre >= self.strong_pre:
            if sized:
                move(p, [i for i in sized if i != sized[-1]], sized[-1], 0.6)
        else:
            small = sized[0] if sized else None
            move(p, big_pre, small if small not in big_pre else a.passive(), 0.8)
            if allin is not None and c.eff_bb > 25 and c.pre < 0.97:
                fold = a.first(FOLD)
                move(p, allin, a.passive() if c.pre >= 0.6 or fold is None else fold, 0.9)
        return p


class BluffBettor(ValueBettor):
    """Polarized big bets: strong hands and many weak hands and draws; medium hands check."""
    name = "bluff"
    bluff_rate = (0.30, 0.35, 0.40)    # flop, turn, river: share of a weak hand's check that bets big

    def _medium(self, c):
        weak_cut = 0.40 if c.street == 3 else 0.50
        draw = c.street < 3 and c.spread >= 0.2 and c.s < 0.65
        return c.s >= weak_cut and not draw

    def _medium_extra(self, p, a, c, passive):
        move(p, a.raises(), passive, 0.5)   # polarize: medium hands mostly check and call

    def _weak_extra(self, p, a, c, target, passive):
        if target is None:
            return
        if not c.facing:
            move(p, passive, target, self.bluff_rate[c.street - 1])
        elif c.r <= 0.6 and c.street < 3 and c.spread >= 0.2:
            move(p, a.first(FOLD), target, 0.15)

    def _preflop(self, p, a, c):
        sized = a.sized()
        fold = a.first(FOLD)
        if sized and (c.pre >= self.strong_pre or 0.2 <= c.pre < 0.6):
            # strong hands and a band of bluffs use the large sizes
            move(p, [i for i in sized if i != sized[-1]], sized[-1], 0.6)
            if c.unopened and c.pre < 0.6:
                move(p, fold, sized[-1], 0.5)
            elif c.raises_hand == 1 and 0.25 <= c.pre < 0.6:
                move(p, fold, sized[-1], 0.35)
        allin = a.first(ALLIN)
        if allin is not None and c.eff_bb > 25 and c.pre < 0.97:
            move(p, allin, a.passive() if c.pre >= 0.6 else fold if fold is not None else a.passive(), 0.9)
        return p


STYLES = {"plain": Style, "grinder": Grinder, "punisher": Punisher, "value": ValueBettor, "bluff": BluffBettor}


# ---------------------------------------------------------------------- opponent sizes
def big_bettors(history, start):
    """Seats that made a big bet or raise after the flop in one finished hand: chips beyond
    the call at least `BIG` of the pot after calling, or all in."""
    n = len(start)
    paid, bets, street, current = [0] * n, [0] * n, None, 0
    out = set()
    for e in history:
        seat, kind = int(e.get("seat", -1)), e.get("action")
        amount = int(e.get("amount") or 0)
        if e.get("phase") != street:
            street, bets, current = e.get("phase"), [0] * n, 0
        if not 0 <= seat < n:
            continue
        if kind in ("post_small_blind", "post_big_blind", "post_ante"):
            if kind != "post_ante":
                bets[seat] += amount
                current = max(current, bets[seat])
            paid[seat] += amount
            continue
        behind = start[seat] - paid[seat]
        to_call = max(0, current - bets[seat])
        pot = sum(paid)
        added = 0
        if kind == "call":
            added = amount
            bets[seat] += amount
        elif kind == "raise":
            added = max(0, amount - bets[seat])
            bets[seat] = amount
            current = max(current, amount)
            x = (added - to_call) / max(1, pot + to_call)
            if street != "preflop" and (x >= BIG or added >= behind):
                out.add(seat)
        paid[seat] += added
    return out


class ShownBigBets:
    """Per opponent, the strength of the hands they showed down after betting big: each
    hand's percentile among all combos on the final board (`cfr_bot.my_pct`)."""

    def __init__(self):
        self.shown = {}

    def update(self, result, start, board):
        if not start or len(board) != 5:
            return
        seats = big_bettors(result.get("action_history") or [], start)
        for entry in result.get("showdown") or []:
            seat = entry.get("seat")
            cards = entry.get("hole_cards") or []
            if seat in seats and len(cards) == 2:
                a, b = (C.parse(x) for x in cards)
                self.shown.setdefault(seat, []).append(float(CB.my_pct(list(board), int(C.COMBO_INDEX[a, b]))))

    def lightness(self, seat, expect=0.80, k=4.0):
        """How far below `expect` the seat's shown big-bet hands are, shrunk toward 0."""
        x = self.shown.get(seat) or []
        if not x:
            return 0.0
        return max(0.0, expect - float(np.mean(x))) * len(x) / (len(x) + k)


# ---------------------------------------------------------------------- the bot
class StyledCfrBot(CB.CfrBot):
    # The punisher's read of a preflop big bet: the bettor's range is weighted toward its strong
    # part by HONESTY (0 leaves the blueprint's range, 1 doubles the top against the bottom),
    # less LIGHT_GAIN times how far their shown big-bet hands fall short of strong.
    HONESTY, LIGHT_GAIN = 0.6, 3.0
    # After the flop, the bluff band relative to population.py's reading of a bet of that size.
    BLUFF_PRIOR = 0.5

    def __init__(self, style="grinder", seed=0, search_iters=SEARCH_ITERS, **kw):
        kw.setdefault("search", True)
        super().__init__(seed=seed, **kw)
        self.style = STYLES[style]() if isinstance(style, str) else style
        self.search_iters = int(search_iters)
        self.shown = ShownBigBets()
        self._start = None
        self._board = []
        self._feat = {}
        self.eq_rng = np.random.default_rng(seed + 101)
        self.stats.update({"styled": 0, "changed": 0, "punish_checks": 0, "punish_calls": 0})

    # ------------------------------------------------------------------ hooks
    def on_match_start(self, match_info):
        super().on_match_start(match_info)
        self.shown = ShownBigBets()

    def on_round_start(self, message):
        st = (message or {}).get("state") or {}
        self._start = list(st.get("stacks") or []) or None

    def on_round_result(self, message):
        super().on_round_result(message)
        result = (message or {}).get("result") or {}
        try:
            self.shown.update(result, self._start, self._board)
        except Exception:  # noqa: BLE001 - statistics never break play
            pass
        self._board = []
        self._feat = {}

    # ------------------------------------------------------------------ strength
    def _features(self, o):
        """(strength, spread) of our hand: see the module docstring."""
        key = (tuple(o.hole), tuple(o.board))
        if key not in self._feat:
            ci = int(C.COMBO_INDEX[o.hole[0], o.hole[1]])
            if o.street == 0:
                self._feat[key] = (float(CB.PRE_PCT[int(C.COMBO_CLASS[ci])]), 0.0, None)
            elif o.street == 3:
                self._feat[key] = (float(CB.my_pct(o.board, ci)), 0.0, None)
            else:
                m, q = CB.my_features(o.board, ci)
                self._feat[key] = (float(m), float(np.sqrt(max(q - m * m, 0.0))), (m, q))
        return self._feat[key]

    def _bucket(self, o):
        """cfr_bot's bucket, from the cached features."""
        key = (tuple(o.hole), tuple(o.board))
        if key in self._cache:
            return self._cache[key]
        if o.street in (1, 2):
            m, q = self._features(o)[2]
            r = int(self.S["buckets"].assign(o.street, np.array([m]), np.array([q]))[0])
            self._cache[key] = r
            return r
        return super()._bucket(o)

    # ------------------------------------------------------------------ spot
    def _spot(self, state, o, roles):
        c = Spot()
        bb = max(1, o.bb)
        to_call = min(state.to_call, state.your_stack)
        pot = max(1, state.pot)
        opp = [s for s in o.active if s != o.seat][0]
        c.street = o.street
        c.facing = to_call > 0
        c.r = to_call / max(1, pot - to_call)
        c.pot_odds = to_call / (pot + to_call) if to_call else 0.0
        eff = effective_behind(o)
        c.eff_bb = (eff + o.bets[o.seat]) / bb
        c.spr = eff / pot
        c.opp_allin = o.stacks[opp] == 0
        c.raises_hand = o.raises_hand
        c.unopened = o.street == 0 and o.raises_hand == 0 and o.seat == o.dealer
        c.s, c.spread, _ = self._features(o)
        self._board = list(o.board)
        c.pre = float(CB.PRE_PCT[int(C.COMBO_CLASS[C.COMBO_INDEX[o.hole[0], o.hole[1]]])])
        c.e_big = None
        if isinstance(self.style, Punisher) and c.facing and self._big_bet_faced(o, c, to_call):
            self.stats["punish_checks"] += 1
            c.e_big = self._equity_vs_bettor(state, o, roles, opp)
        return c

    @staticmethod
    def _big_bet_faced(o, c, to_call):
        """A bet the punisher answers by equity: postflop 0.9 pot or more or all in (at 12 big
        blinds or deeper); preflop an all-in or a raise costing 30% of our stack, at 25 or deeper."""
        if o.street > 0:
            return (c.r >= BIG or c.opp_allin) and c.eff_bb >= 12
        return c.eff_bb >= 25 and (c.opp_allin or to_call >= 0.3 * (o.stacks[o.seat] + o.bets[o.seat]))

    def _acts_blueprint(self, state, o, labels, fracs):
        mine = o.bets[o.seat]
        to_call = state.to_call
        base = state.pot + to_call
        lo, hi = min(state.min_raise, state.max_raise), state.max_raise
        kinds, xs = [], []
        for lab, f in zip(labels, fracs):
            k = KIND[lab]
            x = 0.0
            if k == RAISE:
                amt = mine + to_call + f * base
                if amt >= T.SNAP * hi:
                    k = ALLIN
                else:
                    amt = max(lo, min(hi, amt))
                    x = (amt - mine - to_call) / max(1, base)
            if k == ALLIN:
                x = (hi - mine - to_call) / max(1, base)
            kinds.append(k)
            xs.append(x)
        return Acts(kinds, xs)

    def _styled(self, p, a, c):
        q = np.asarray(p, dtype=np.float64).copy()
        q = self.style.adjust(q, a, c)
        q = np.maximum(q, 0.0)
        if q.sum() <= 0:
            return np.asarray(p, dtype=np.float64)
        q /= q.sum()
        self.stats["styled"] += 1
        if c.e_big is not None:
            self.stats["punish_calls"] += float(q[a.first(FOLD)] if a.first(FOLD) is not None else 0.0) < 0.5
        if np.abs(q - p).sum() > 1e-6:
            self.stats["changed"] += 1
        return q

    def _real(self, state, o, a, i, c, label, frac, amount=None):
        """Chipzen action for abstract action i (the blueprint's or the search's)."""
        size = getattr(self.style, "real_size", None)
        x = size(a, i, c) if size is not None else None
        if x is not None and "raise" in state.valid_actions:
            mine = o.bets[o.seat]
            amt = mine + state.to_call + x * (state.pot + state.to_call)
            amt = int(round(max(min(state.min_raise, state.max_raise), min(state.max_raise, amt))))
            return Action.raise_to(amt)
        if amount is None:
            return self._to_real(state, o, label, frac)
        valid = state.valid_actions
        if label == "F":
            return Action.check() if "check" in valid else Action.fold()
        if label == "C" or "raise" not in valid:
            if "check" in valid:
                return Action.check()
            return Action.call() if "call" in valid else Action.fold()
        amount = state.max_raise if label == "A" else amount
        amount = int(round(max(min(state.min_raise, state.max_raise), min(state.max_raise, amount))))
        return Action.raise_to(amount)

    # ------------------------------------------------------------------ blueprint
    def _blueprint(self, state, o):
        roles = self._roles(o)
        if roles is None or o.seat not in roles:
            return None
        tree = self.S["tree"]
        if self.search and o.street == 3 and o.n_seats == 2:
            res = self._search(state, o, roles)
            if res is not None:
                self.stats["search"] += 1
                return res
        node, ok = self._walk(state, o, roles)
        if not ok or node is None or tree.kind[node] != roles[o.seat]:
            self.stats["off"] += 1
            return None
        row = tree.base[node] + self._bucket(o)
        if not self.S["seen"][row]:
            return None
        na = tree.nact[node]
        p = self.S["table"][row, :na].astype(np.float64)
        p[p < self.floor] = 0.0
        if p.sum() <= 0:
            return None
        p /= p.sum()
        labels, fracs = tree.labels[node], tree.fracs[node]
        a = self._acts_blueprint(state, o, labels, fracs)
        c = self._spot(state, o, roles)
        p = self._styled(p, a, c)
        i = int(self.np_rng.choice(na, p=p))
        self._own[len(state.action_history)] = i
        self.stats["bp"] += 1
        return self._real(state, o, a, i, c, labels[i], fracs[i])

    # ------------------------------------------------------------------ river search
    def _search(self, state, o, roles):
        me = roles[o.seat]
        opp_seat = [s for s in roles if s != o.seat][0]
        w = self._ranges(state, o, roles)
        w_me, w_opp = w[me], w[1 - me]
        board = list(o.board)
        ok_me = ~C.blocked_mask(board)
        ok_opp = ok_me & ~C.blocked_mask(list(o.hole))
        w_me = np.where(ok_me, w_me, 0.0)
        w_opp = np.where(ok_opp, w_opp, 0.0)
        if w_opp.sum() <= 1e-9 or w_me.sum() <= 1e-9:
            return None
        ci = int(C.COMBO_INDEX[o.hole[0], o.hole[1]])
        if w_me[ci] <= 0:
            return None
        street_hist = [h for h in o.history if h[5] == o.street]
        cur_prev, cur, last_inc = 0, 0, 0
        for (s, code, kind, amount, added, hs, pb, to) in street_hist:
            if kind == "raise":
                cur_prev, cur = cur, amount
                last_inc = cur - cur_prev
        nacts = sum(1 for h in street_hist if h[2] in ("fold", "check", "call", "raise"))
        pot_before, contrib = self._street_geometry(o, 3)
        sunk = [contrib[o.seat], contrib[opp_seat]]
        cap = min(o.stacks[o.seat] + o.bets[o.seat], o.stacks[opp_seat] + o.bets[opp_seat])
        bets = [o.bets[o.seat], o.bets[opp_seat]]
        min_raise = min(state.min_raise, state.max_raise)
        tree = CB.RiverTree(sunk, cap, bets, 0, o.raises_street, last_inc or o.bb, nacts, o.bb, min_raise)
        root, _ = CB.solve_river(tree, board, w_me, w_opp, ms=1e12, min_iters=self.search_iters,
                                 max_iters=self.search_iters)
        p = root[ci].copy()
        bp_node, bp_ok = self._walk(state, o, roles)
        if self.mix > 0 and bp_ok and bp_node is not None:
            btree = self.S["tree"]
            row = btree.base[bp_node] + self._bucket(o)
            if self.S["seen"][row]:
                q = np.zeros(len(p))
                labs_b, fr_b = btree.labels[bp_node], btree.fracs[bp_node]
                labs_s, fr_s = tree.labels[tree.root], tree.fr[tree.root]
                for j, lab in enumerate(labs_b):
                    pj = float(self.S["table"][row, j])
                    same = [i for i, lb in enumerate(labs_s) if lb == lab] if lab in ("F", "C", "A") else \
                        [i for i, lb in enumerate(labs_s) if lb in ("R", "A")]
                    if not same:
                        same = list(range(len(labs_s)))
                    q[min(same, key=lambda i: abs(fr_s[i] - fr_b[j]))] += pj
                if q.sum() > 0:
                    p = (1 - self.mix) * p + self.mix * q / q.sum()
        p[p < self.floor] = 0.0
        if p.sum() <= 0:
            return None
        p /= p.sum()
        labels = tree.labels[tree.root]
        amts = tree.amt[tree.root]
        base = state.pot + state.to_call
        mine = o.bets[o.seat]
        kinds = [ALLIN if (lb == "A" or (lb == "R" and amts[j] >= state.max_raise)) else KIND[lb]
                 for j, lb in enumerate(labels)]
        xs = [(min(amts[j], state.max_raise) - mine - state.to_call) / max(1, base) if kinds[j] >= RAISE else 0.0
              for j in range(len(labels))]
        a = Acts(kinds, xs)
        c = self._spot(state, o, roles)
        p = self._styled(p, a, c)
        i = int(self.np_rng.choice(len(p), p=p))
        label, amt, frac = labels[i], amts[i], tree.fr[tree.root][i]
        if bp_ok and bp_node is not None:
            labs, fr = self.S["tree"].labels[bp_node], self.S["tree"].fracs[bp_node]
            cand = [j for j, lb in enumerate(labs) if lb == label] if label in ("F", "C", "A") else \
                [j for j, lb in enumerate(labs) if lb in ("R", "A")]
            if cand:
                self._own[len(state.action_history)] = min(cand, key=lambda j: abs(fr[j] - frac))
        return self._real(state, o, a, i, c, label, frac, amount=amt)

    # ------------------------------------------------------------------ the punisher's read
    def _opponent_reach(self, state, o, roles, drop_last=False):
        """The blueprint's reach of the opponent's combos along this hand's actions, optionally
        without their most recent action (the bet being faced)."""
        tree, table, seen = self.S["tree"], self.S["table"], self.S["seen"]
        steps = []
        for st in range(o.street + 1):
            self._walk(state, o, roles, street=st, record=steps)
        opp_role = 1 - roles[o.seat]
        theirs = [k for k, (st, node, a) in enumerate(steps) if tree.kind[node] == opp_role]
        if drop_last and theirs:
            steps = steps[:theirs[-1]] + steps[theirs[-1] + 1:]
        w = np.ones(T.N_COMBOS)
        for (st, node, a) in steps:
            if tree.kind[node] != opp_role:
                continue
            rows = tree.base[node] + self._combo_buckets(st, o)
            na = tree.nact[node]
            pa = table[rows, a].astype(np.float64)
            pa = np.where(seen[rows], pa, 1.0 / na)
            w = w * (0.97 * pa + 0.03 / na)
        return w

    def _combo_strength(self, o):
        """Each combo's strength on this street, as `_features` measures ours."""
        if o.street == 0:
            return CB.PRE_PCT[C.COMBO_CLASS]
        if o.street == 3:
            return np.maximum(T.pct_all(list(o.board)), 0.0)
        return self.S["buckets"].c[o.street][self._combo_buckets(o.street, o), 0]

    def _bettor_range(self, state, o, roles, opp):
        """The range the opponent bets big with here.

        After the flop: their blueprint range before the bet, narrowed by the bet's size r
        (pot fractions) to its strongest share q = (0.5 / (1 + r)) ** 0.75 (0.12-0.5) plus a
        bluff band from its bottom 65%: half of what `field/population.py` reads into a bet
        of that size (`BLUFF_PRIOR`). Preflop: the blueprint's range
        for their line, weighted toward its strong part. Both widen when this opponent's big
        bets have shown down weak hands (`ShownBigBets`)."""
        light = self.shown.lightness(opp)
        try:
            w = self._opponent_reach(state, o, roles, drop_last=o.street > 0)
        except Exception:  # noqa: BLE001 - off the tree: no line to read
            w = np.ones(T.N_COMBOS)
        dead = C.blocked_mask(list(o.board) + list(o.hole))
        w = np.where(dead, 0.0, w)
        if w.sum() <= 0:
            w = np.where(dead, 0.0, 1.0)
        rank = _within_range_pct(w, self._combo_strength(o))
        if o.street == 0:
            honesty = float(np.clip(self.HONESTY - self.LIGHT_GAIN * light, 0.0, 1.0))
            return w * ((1.0 - honesty) + 2.0 * honesty * rank)
        to_call = min(state.to_call, state.your_stack)
        r = to_call / max(1, state.pot - to_call)
        q = float(np.clip((0.5 / (1.0 + r)) ** 0.75, 0.12, 0.5) * (1.0 + 2.0 * light))
        alpha = r / (1.0 + r) * (1.3 if o.street < 3 else 1.0) / (1.0 + 0.3 * r)
        beta = float(np.clip(self.BLUFF_PRIOR * alpha * q / 0.35 * (1.0 + 4.0 * light), 0.01, 1.0))
        keep = _soft_top(rank, q) + beta * (1.0 - _soft_top(rank, 0.65)) + 0.005
        return w * np.clip(keep, 0.0, 1.0)

    def _equity_vs_bettor(self, state, o, roles, opp):
        """Our equity against `_bettor_range` (preflop from the class equity table)."""
        rng_w = self._bettor_range(state, o, roles, opp)
        if o.street == 0:
            eq = preflop_equity()
            cls = np.bincount(C.COMBO_CLASS, weights=rng_w, minlength=169)
            mine = int(C.COMBO_CLASS[C.COMBO_INDEX[o.hole[0], o.hole[1]]])
            return float((eq[mine] * cls).sum() / max(cls.sum(), 1e-12))
        return equity_vs_ranges(o.hole, o.board, [rng_w], self.eq_rng, samples=400)


def _soft_top(pct, share, tau=0.06):
    """Weight about 1 for percentiles in the top `share`, about 0 below, with a soft edge."""
    z = np.clip((pct - (1.0 - share)) / tau, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def _within_range_pct(weights, values):
    """Each combo's percentile by `values` inside the range `weights` (ties split)."""
    order = np.argsort(values, kind="stable")
    w = weights[order]
    total = w.sum()
    out = np.zeros_like(weights, dtype=np.float64)
    if total <= 0:
        return out
    cum = np.cumsum(w)
    out[order] = (cum - 0.5 * w) / total
    return out


def make(style="grinder", seed=0, **kw):
    """A fresh styled bot (`STYLES`)."""
    return StyledCfrBot(style=style, seed=seed, **kw)
