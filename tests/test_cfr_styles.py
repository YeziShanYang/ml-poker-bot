# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Styled cfr_bot opponents (field/cfr_styles.py): legal play in edge cases, determinism,
each style's rules on fixed inputs, and the play statistics the styles produce."""

import random
from pathlib import Path

import numpy as np
import pytest
from chipzen import Action, Bot

from field import cfr_styles as S
from field.styles import make
from sim import harness
from sim.style_stats import Spy, rates, summarize_rows

BLUEPRINT = Path(__file__).resolve().parents[1] / "field" / "cfr_data" / "blueprint.npz"
pytestmark = pytest.mark.skipif(not BLUEPRINT.exists(),
                                reason="blueprint not present; field/cfr_train.py builds it")
STYLE_NAMES = ("grinder", "punisher", "value", "bluff")


class Checked(Bot):
    """Wraps a bot, recording illegal actions."""

    def __init__(self, inner):
        self.inner = inner
        self.illegal = []
        self.actions = []

    def __getattribute__(self, name):
        if name.startswith("on_"):
            return getattr(object.__getattribute__(self, "inner"), name)
        return object.__getattribute__(self, name)

    def decide(self, state):
        action = self.inner.decide(state)
        self.actions.append((state.hand_number, action.action, action.amount))
        if action.action not in state.valid_actions:
            self.illegal.append((action.action, state.valid_actions))
        elif action.action == "raise" and not state.min_raise <= action.amount <= state.max_raise \
                and action.amount != state.max_raise:
            self.illegal.append((action.action, action.amount, state.min_raise, state.max_raise))
        return action


class Chaos(Bot):
    """Random sizes: min-raises, pot-sized bets, large overbets and shoves."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide(self, state):
        v = state.valid_actions
        r = self.rng.random()
        if "raise" in v and r < 0.45:
            pick = self.rng.choice(["min", "half", "pot", "3pot", "max"])
            amt = {"min": state.min_raise, "half": state.pot * 0.5 + state.to_call,
                   "pot": state.pot + state.to_call * 2, "3pot": 3 * state.pot + state.to_call,
                   "max": state.max_raise}[pick]
            return Action.raise_to(int(max(state.min_raise, min(state.max_raise, amt))))
        if "check" in v:
            return Action.check()
        if "call" in v and r < 0.8:
            return Action.call()
        return Action.fold()


def _match(style, opponents, seed, hands, stack=1000, sb=5, bb=10):
    me = Checked(S.make(style, seed=seed))
    bots = [me] + [make(n, seed + 1 + i) if isinstance(n, str) else n for i, n in enumerate(opponents)]
    out = harness.play_match(bots, seed=seed, starting_stack=stack, small_blind=sb, big_blind=bb, max_hands=hands)
    return me, out


@pytest.mark.parametrize("style", STYLE_NAMES)
def test_legal_in_edge_cases(style):
    cases = [([Chaos(1)], 60, 1000, 5, 10),      # random sizes, overbets and shoves
             (["maniac"], 25, 300, 10, 20),      # 15 big blinds
             (["lag"], 15, 4000, 5, 10),         # 400 big blinds, deeper than the blueprint
             (["tag", Chaos(2)], 20, 1000, 5, 10)]  # three-handed: the equity fallback
    for i, (opps, hands, stack, sb, bb) in enumerate(cases):
        me, out = _match(style, opps, seed=10 + i, hands=hands, stack=stack, sb=sb, bb=bb)
        assert not me.illegal, (style, i, me.illegal[:3])
        assert out["errors"][0] == 0 and me.inner.errors == 0, (style, i)
        assert me.actions


def test_deterministic_given_seed():
    runs = [_match("value", [Chaos(5)], seed=4, hands=40)[0].actions for _ in range(2)]
    assert runs[0] == runs[1]
    other = _match("value", [Chaos(5)], seed=5, hands=40)[0].actions
    assert other != runs[0]


def test_agent_bot_modules():
    from training.selfplay import DEFAULT_CFG, Session
    for style in STYLE_NAMES:
        bot = make(f"x:cfr_{style}", 3)
        assert isinstance(bot, S.StyledCfrBot) and bot.style.name == style
    cfg = dict(DEFAULT_CFG, p_self=0.0, p_pool=0.0, p_heads_up=1.0, population=True, agent_share=1.0,
               agent_bots={f"cfr_{s}": 1.0 for s in STYLE_NAMES})
    rng = np.random.default_rng(0)
    names = {nm for i in range(30) for nm in Session(rng, cfg, 0, i).names if nm != "L"}
    assert names == {f"cfr_{s}" for s in STYLE_NAMES}


# ---------------------------------------------------------------------- rules on fixed inputs
def _spot(**kw):
    c = S.Spot()
    base = dict(street=1, facing=False, r=0.0, pot_odds=0.0, eff_bb=90.0, spr=8.0, opp_allin=False,
                raises_hand=1, unopened=False, s=0.6, spread=0.1, pre=0.5, e_big=None)
    for k, v in dict(base, **kw).items():
        setattr(c, k, v)
    return c


# a first bet after the flop: check, a third, two thirds, 1.25 pot, all in for 4 pots
FIRST = S.Acts([S.CALL, S.RAISE, S.RAISE, S.RAISE, S.ALLIN], [0, 0.33, 0.66, 1.25, 4.0])
FIRST_P = np.array([0.4, 0.15, 0.15, 0.2, 0.1])
# facing a pot-sized bet: fold, call, raise 0.75, all in
FACING = S.Acts([S.FOLD, S.CALL, S.RAISE, S.ALLIN], [0, 0, 0.75, 2.0])
FACING_P = np.array([0.3, 0.5, 0.1, 0.1])


def _adjust(style, p, a, **kw):
    q = S.STYLES[style]().adjust(np.array(p, dtype=float), a, _spot(**kw))
    return q / q.sum()


def test_grinder_bets_small_and_does_not_move_in_deep():
    q = _adjust("grinder", FIRST_P, FIRST, s=0.9)
    assert q[3] < 0.05 and q[4] < 0.02 and q[1] > FIRST_P[1] + 0.2
    short = _adjust("grinder", FIRST_P, FIRST, s=0.9, spr=1.0)
    assert short[4] == pytest.approx(FIRST_P[4])            # committed: the all-in stays
    g = S.Grinder()
    assert g.real_size(FIRST, 2, _spot()) == g.mid_size      # two thirds pot is bet as half pot


def test_grinder_folds_marginal_hands_to_big_bets_and_floats_small_ones():
    marginal = _adjust("grinder", FACING_P, FACING, facing=True, r=1.0, s=0.6)
    strong = _adjust("grinder", FACING_P, FACING, facing=True, r=1.0, s=0.9)
    assert marginal[0] > FACING_P[0] + 0.2 and strong[0] == pytest.approx(FACING_P[0])
    small = _adjust("grinder", FACING_P, FACING, facing=True, r=0.33, s=0.5)
    assert small[0] < FACING_P[0]


def test_punisher_answers_big_bets_by_equity():
    def answer(e, opp_allin=False):
        return _adjust("punisher", FACING_P, FACING, facing=True, r=1.0, pot_odds=0.33, e_big=e,
                       opp_allin=opp_allin)
    assert answer(0.30)[0] == 1.0                            # short of the price plus margin: fold
    assert answer(0.40)[0] == 1.0                            # the flop margin covers the betting to come
    assert answer(0.40, opp_allin=True)[1] == 1.0            # against an all-in the price is final
    assert answer(0.50)[1] == 1.0                            # enough to call, not to raise
    raise_ = answer(0.90)
    assert raise_[3] >= 0.5 and raise_[0] == 0.0
    assert answer(0.90, opp_allin=True)[1] == 1.0            # nothing to raise against an all-in


def test_punisher_slow_plays_strong_hands_before_the_river():
    flop = _adjust("punisher", FIRST_P, FIRST, s=0.95)
    river = _adjust("punisher", FIRST_P, FIRST, s=0.95, street=3)
    assert flop[0] > FIRST_P[0] + 0.2
    assert np.allclose(river, FIRST_P)


def test_value_bettor_bets_big_only_with_strong_hands():
    weak = _adjust("value", FIRST_P, FIRST, s=0.3)
    medium = _adjust("value", FIRST_P, FIRST, s=0.65)
    strong = _adjust("value", FIRST_P, FIRST, s=0.9)
    big = lambda q: q[3] + q[4]  # noqa: E731
    assert big(weak) < 0.05 and big(medium) < 0.05 and big(strong) > big(FIRST_P) + 0.2


def test_bluff_bettor_is_polarized():
    weak = _adjust("bluff", FIRST_P, FIRST, s=0.3, street=3, spr=3.0)
    medium = _adjust("bluff", FIRST_P, FIRST, s=0.65, street=3, spr=3.0)
    value_weak = _adjust("value", FIRST_P, FIRST, s=0.3, street=3, spr=3.0)
    big = lambda q: q[3] + q[4]  # noqa: E731
    assert big(weak) > big(value_weak) + 0.1
    assert medium[0] > FIRST_P[0] + 0.1 and big(medium) < 0.05


def test_shown_big_bets_measure_how_light_an_opponent_bets():
    history = [{"seat": 0, "action": "post_small_blind", "amount": 5, "phase": "preflop"},
               {"seat": 1, "action": "post_big_blind", "amount": 10, "phase": "preflop"},
               {"seat": 0, "action": "call", "amount": 5, "phase": "preflop"},
               {"seat": 1, "action": "check", "amount": 0, "phase": "preflop"},
               {"seat": 1, "action": "raise", "amount": 20, "phase": "flop"},      # a pot-sized bet
               {"seat": 0, "action": "call", "amount": 20, "phase": "flop"},
               {"seat": 1, "action": "raise", "amount": 10, "phase": "turn"},      # a sixth of the pot
               {"seat": 0, "action": "call", "amount": 10, "phase": "turn"},
               {"seat": 1, "action": "check", "amount": 0, "phase": "river"},
               {"seat": 0, "action": "check", "amount": 0, "phase": "river"}]
    assert S.big_bettors(history, [1000, 1000]) == {1}
    from nlhe import cards as C
    board = [C.parse(x) for x in "Kd 8c 3h 2s 9d".split()]
    shown = S.ShownBigBets()
    for _ in range(6):   # seat 1 keeps showing seven high after betting big
        shown.update({"action_history": history, "showdown": [{"seat": 0, "hole_cards": ["Ah", "Kh"]},
                                                              {"seat": 1, "hole_cards": ["7c", "4d"]}]},
                     [1000, 1000], board)
    assert 0 not in shown.shown and shown.lightness(1) > 0.3
    assert shown.lightness(0) == 0.0


# ---------------------------------------------------------------------- play statistics
def _stats(style, hands=100, seed=3):
    spy = Spy(S.make(style, seed=seed))
    out = harness.play_cash([spy, make("lag", seed + 1)], seed=seed, hands=hands)
    assert out["errors"] == [0, 0]
    return rates(summarize_rows(spy.rows, hands, np.random.default_rng(0)))


def test_play_statistics_follow_the_styles():
    plain, grinder, value, bluff = (_stats(s) for s in ("plain", "grinder", "value", "bluff"))
    assert grinder["mean_size"] < plain["mean_size"] - 0.1
    assert grinder["small_share"] > plain["small_share"]
    assert value["big_eq"] > bluff["big_eq"] + 0.05
    assert bluff["big_bets_100"] > value["big_bets_100"]
