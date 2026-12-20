# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponents modeled on the Chipzen 6-max field, for evaluation only.

Chipzen 6-max replays show three kinds of bots (`sim/chipzen6.py --field-stats`
measures them from replay files):

- `znit` plays a few percent of hands, mostly by limping, folds to nearly every
  preflop raise, and after the flop checks often and folds to most bets unless strong.
- `zreg` raises or folds preflop (VPIP and PFR both near 45%), gives up to
  re-raises, and bets 1.5 times the pot after the flop.
- `zstation` limps and calls with almost anything.

The style bots in `styles.py` compare their equity against random hands with the pot
odds, so they call very large bets with any decent hand. These bots instead weigh a
bet by the hands that make it. Facing a bet, they estimate their equity against a
range of the bettor's likely holdings that tightens as the bet grows relative to the
pot, and a shove many times the pot is called only by hands that beat a strong
range. `zstation` narrows that range much less, as the loose callers in the replays
did.

Hand strength is a percentile among the combos the board and our own cards leave
possible. Preflop it ranks hands by equity against three random hands (the shipped
preflop table), which puts big cards above small pairs as tight players do. After the
flop it ranks the current made hand. Randomness comes from a seeded generator.
"""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.reads import equity_vs_ranges

TABLES = Path(__file__).resolve().parents[1] / "bot" / "models" / "tables.npz"


@dataclass(frozen=True)
class Style:
    open_top: float        # share of hands played when no one has raised (limp or raise)
    raise_share: float     # of those, the share opened with a raise rather than a limp
    vs_raise_top: float    # share of hands that continue against a preflop raise
    reraise_top: float     # share of hands that re-raise a preflop raise
    push_top: float        # share of hands shoved unopened at `push_bb` or fewer big blinds
    push_bb: float
    margin: float          # equity needed above the pot odds to call
    raise_eq: float        # equity against the bettor's range needed to raise a bet
    value_pct: float       # made-hand percentile needed to bet when checked to
    bet_freq: float        # how often a hand that qualifies bets
    bluff: float           # how often a weak hand (percentile < 0.35) bets when checked to
    bet_frac: float        # bet size as a share of the pot
    # The bettor's range is the combos above a strength percentile t(r), r = bet / pot:
    # t(r) = t0 + (t_max - t0) * r / (r + r_half).
    t0: float
    t_max: float
    r_half: float


STYLES = {
    "znit": Style(open_top=0.04, raise_share=0.25, vs_raise_top=0.035, reraise_top=0.012,
                  push_top=0.12, push_bb=10, margin=0.06, raise_eq=0.80, value_pct=0.88,
                  bet_freq=0.6, bluff=0.02, bet_frac=0.5, t0=0.50, t_max=0.92, r_half=0.75),
    "zreg": Style(open_top=0.58, raise_share=1.0, vs_raise_top=0.06, reraise_top=0.025,
                  push_top=0.40, push_bb=12, margin=0.0, raise_eq=0.75, value_pct=0.70,
                  bet_freq=0.8, bluff=0.20, bet_frac=1.5, t0=0.45, t_max=0.90, r_half=1.0),
    "zstation": Style(open_top=0.90, raise_share=0.0, vs_raise_top=0.80, reraise_top=0.0,
                      push_top=0.30, push_bb=6, margin=-0.15, raise_eq=0.95, value_pct=0.80,
                      bet_freq=0.4, bluff=0.0, bet_frac=0.55, t0=0.10, t_max=0.40, r_half=6.0),
}
NAMES = tuple(STYLES)
EPSILON = 0.03   # weight every combo keeps in a bettor's range (bluffs)
TAU = 0.06       # softness of the range threshold, in percentile units

_PRE_PCT = None


def preflop_percentile():
    """(169,) percentile of each starting-hand class among the 1,326 combos, by equity vs three random hands."""
    global _PRE_PCT
    if _PRE_PCT is None:
        eq = np.load(TABLES, allow_pickle=False)["preflop_equity"][:, 2]
        combo_eq = eq[C.COMBO_CLASS]
        order = np.sort(combo_eq)
        below = np.searchsorted(order, eq, side="left")
        ties = np.searchsorted(order, eq, side="right") - below
        _PRE_PCT = (below + 0.5 * ties) / len(order)
    return _PRE_PCT


def threshold(style, r):
    return style.t0 + (style.t_max - style.t0) * r / (r + style.r_half)


def bettor_range(strength, valid, t):
    """Weights over combos: EPSILON plus a soft step at percentile t, zero where blocked."""
    z = np.clip((strength - t) / TAU, -30, 30)
    w = EPSILON + (1 - EPSILON) / (1 + np.exp(-z))
    return w * valid


def combo_strength(hole, board):
    """(percentile of every combo, valid combos, our percentile) on this board or preflop."""
    blocked = np.zeros(C.N_COMBOS, dtype=bool)
    for c in list(hole) + list(board):
        blocked |= C.CARD_IN_COMBO[c]
    valid = ~blocked
    if not board:
        pct = preflop_percentile()[C.COMBO_CLASS]
        return pct, valid, float(preflop_percentile()[C.hand_class(*hole)])
    values = E.combo_values(board)
    v = values[valid]
    order = np.sort(v)
    below = np.searchsorted(order, values, side="left")
    ties = np.searchsorted(order, values, side="right") - below
    pct = (below + 0.5 * ties) / max(1, len(order))
    mine = E.evaluate_one(list(hole) + list(board))
    b = np.searchsorted(order, mine, side="left")
    t = np.searchsorted(order, mine, side="right") - b
    return pct, valid, float((b + 0.5 * t) / max(1, len(order)))


class ChipzenBot(Bot):
    def __init__(self, style="znit", seed=0, samples=400):
        self.name = style
        self.style = STYLES[style]
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.samples = samples
        self.big_blind = 0

    def on_match_start(self, match_info):
        self.big_blind = int((match_info.get("game_config") or {}).get("big_blind", 0))

    def _bb(self, state):
        bb = 0
        for h in state.action_history:
            if h.get("action") == "post_big_blind":
                bb = max(bb, int(h.get("amount", 0)))
        return max(bb, self.big_blind, 1)

    def decide(self, state):
        s = self.style
        valid_actions = state.valid_actions
        bb = self._bb(state)
        hole = [C.parse(c) for c in state.hole_cards]
        board = [C.parse(c) for c in state.board]
        to_call = min(int(state.to_call), int(state.your_stack))
        pot = int(state.pot)
        r = to_call / max(1, pot - to_call)
        pot_odds = to_call / (pot + to_call) if to_call else 0.0
        can_raise = "raise" in valid_actions
        street = state.phase
        history = state.action_history or []
        raised = any(h.get("action") == "raise" and h.get("phase", "preflop") == street for h in history)
        others = sum(1 for x in getattr(state, "opponent_stacks", []) if x > 0)
        folded = {h.get("seat") for h in history if h.get("action") == "fold"}
        in_hand = max(1, len({h.get("seat") for h in history} - folded - {state.your_seat}))
        in_hand = min(in_hand, max(1, others))

        def raise_to(total):
            lo, hi = int(state.min_raise), int(state.max_raise)
            total = int(max(min(lo, hi), min(hi, total)))
            if total >= 0.5 * (int(state.your_stack) + self._street_bet(state)):
                total = hi
            return Action.raise_to(total)

        def check_or_fold():
            return Action.check() if "check" in valid_actions else Action.fold()

        def call_or_check():
            if to_call == 0 and "check" in valid_actions:
                return Action.check()
            return Action.call() if "call" in valid_actions else check_or_fold()

        strength, valid, me = combo_strength(hole, board)

        def equity_vs_bettor():
            weights = bettor_range(strength, valid, threshold(s, r))
            return equity_vs_ranges(hole, board, [weights], self.np_rng, self.samples)

        if street == "preflop":
            stack_bb = (int(state.your_stack) + self._street_bet(state)) / bb
            if not raised:
                if stack_bb <= s.push_bb and me >= 1 - s.push_top and can_raise:
                    return Action.raise_to(int(state.max_raise))
                if me >= 1 - s.open_top:
                    if can_raise and self.rng.random() < s.raise_share:
                        limpers = sum(1 for h in history if h.get("action") == "call")
                        return raise_to(3 * bb + limpers * bb)
                    return call_or_check()
                return check_or_fold()
            if me < 1 - s.vs_raise_top:
                return check_or_fold()
            eq = equity_vs_bettor()
            if can_raise and me >= 1 - s.reraise_top and eq >= s.raise_eq - 0.15:
                last = max((int(h.get("amount", 0)) for h in history
                            if h.get("action") == "raise" and h.get("phase", "preflop") == street), default=bb)
                return raise_to(3 * last)
            if eq >= pot_odds + s.margin:
                return call_or_check()
            return check_or_fold()

        # after the flop
        if to_call == 0:
            if can_raise and me >= s.value_pct and self.rng.random() < s.bet_freq:
                return raise_to(s.bet_frac * pot)
            if can_raise and me < 0.35 and self.rng.random() < s.bluff:
                return raise_to(s.bet_frac * pot)
            return check_or_fold()
        eq = equity_vs_bettor()
        need = pot_odds + s.margin + 0.04 * (in_hand - 1)
        if can_raise and eq >= s.raise_eq and to_call < int(state.your_stack):
            return raise_to(int(state.min_raise) + pot)
        if eq >= need:
            return call_or_check()
        return check_or_fold()

    @staticmethod
    def _street_bet(state):
        """Chips we already put in on this street."""
        me, street, out = state.your_seat, state.phase, 0
        for h in state.action_history or []:
            if h.get("phase", "preflop") != street or h.get("seat") != me:
                continue
            kind, amount = h.get("action"), int(h.get("amount", 0))
            if kind == "raise":
                out = amount
            elif kind in ("call", "post_small_blind", "post_big_blind", "post_ante"):
                out += amount
        return out


def make(name, seed=0):
    return ChipzenBot(name, seed=seed)
