# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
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

import numpy as np
from chipzen import Action, Bot

from nlhe import evaluator as E
from nlhe.obs import observe
# The network and its features live in the bot package (nlhe.copy_model), which the live bot also uses.
from nlhe.copy_model import (  # noqa: F401
    ALLIN, BLINDS, CLASS_NAMES, EQ_COL, EQUITY_SAMPLES, FIRST_RAISE, FOLD, HIST, HIST_F, KIND_COL, N_CLASSES, N_NUM,
    PASSIVE, POPULATION, RAISE_EDGES, CloneModel, _has_straight, _relu, bin_bounds, facing_bucket, features, label,
    legal, masked_probs, pair_kind, raise_fraction, straight_outs, strength_percentile)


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
