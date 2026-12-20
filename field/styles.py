# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent bots for local evaluation.

The field mixes the Chipzen SDK's own example bots (which new entrants copy) with
equity-threshold bots in common styles. Every style bot estimates its pot share
against as many uniformly random hands as there are opponents still in the hand,
then applies its thresholds; randomness comes from a seeded `random.Random`.

`make("clone:<bot key>")` builds a copy of a recorded Chipzen bot (`field/clone_bot.py`) from
the copy network named by $CLONE_MODEL (default `training/runs/chipzen_clone/clone.npz`);
`clone:pop` plays the population vector. A key the network has no vector for is an error,
not a silent fall back to the population.
"""

import os
import random
from pathlib import Path

import numpy as np
from chipzen import Action, Bot
from chipzen.examples.call_bot import CallBot
from chipzen.examples.random_bot import RandomBot
from chipzen.examples.tight_aggressive import TightAggressiveBot

from nlhe import cards as C
from nlhe import evaluator as E


class CheckFoldBot(Bot):
    """The SDK reference bot."""

    def decide(self, state):
        if "check" in state.valid_actions:
            return Action.check()
        return Action.fold()


# name: (preflop open equity, preflop continue margin, value equity, bluff rate,
#        call margin over pot odds, push-fold depth in big blinds)
STYLES = {
    "nit":     (0.62, 0.10, 0.75, 0.02, 0.08, 0),
    "tag":     (0.55, 0.05, 0.66, 0.12, 0.02, 10),
    "lag":     (0.47, 0.02, 0.60, 0.25, 0.00, 12),
    "maniac":  (0.38, -0.05, 0.50, 0.45, -0.05, 0),
    "station": (0.42, -0.10, 0.80, 0.02, -0.15, 0),
    "pushfold": (0.52, 0.04, 0.66, 0.10, 0.02, 25),
}


class StyleBot(Bot):
    def __init__(self, style="tag", seed=0, samples=300):
        self.style = style
        (self.open_eq, self.cont_margin, self.value_eq, self.bluff, self.call_margin,
         self.push_depth) = STYLES[style]
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.samples = samples
        self.big_blind = 0

    def on_match_start(self, match_info):
        self.big_blind = int((match_info.get("game_config") or {}).get("big_blind", 0))

    def _bb(self, state):
        if self.big_blind:
            return self.big_blind
        for h in state.action_history:
            if h.get("action") == "post_big_blind":
                return max(1, int(h.get("amount", 1)))
        return 1

    def decide(self, state):
        valid = state.valid_actions
        bb = self._bb(state)
        folded = {h["seat"] for h in state.action_history if h["action"] == "fold"}
        acted = {h["seat"] for h in state.action_history}
        others = [s for s in range(len(state.opponent_stacks) + 1) if s != state.your_seat]
        in_hand = {s for s, st in zip(others, state.opponent_stacks) if st > 0 or s in acted}
        in_hand -= folded
        opponents = max(1, len(in_hand))
        hole = [C.parse(c) for c in state.hole_cards]
        board = [C.parse(c) for c in state.board]
        eq = E.equity_vs_random(hole, board, opponents, self.samples, self.np_rng)
        to_call = min(state.to_call, state.your_stack)
        pot_odds = to_call / (state.pot + to_call) if to_call else 0.0
        stack_bb = (state.your_stack + to_call) / bb
        can_raise = "raise" in valid

        def raise_to(total):
            total = int(max(min(state.min_raise, state.max_raise), min(state.max_raise, total)))
            return Action.raise_to(total)

        def passive():
            if "check" in valid:
                return Action.check()
            if eq > pot_odds + self.call_margin and "call" in valid:
                return Action.call()
            return Action.fold()

        if state.phase == "preflop":
            if self.push_depth and stack_bb <= self.push_depth:
                threshold = self.open_eq - 0.02 * (self.push_depth - stack_bb) / self.push_depth * 5
                if eq >= threshold and can_raise:
                    return raise_to(state.max_raise)
                if eq >= threshold and "call" in valid:
                    return Action.call()
                return passive() if "check" in valid else Action.fold()
            raised = any(h["action"] == "raise" for h in state.action_history)
            if not raised:
                if eq >= self.open_eq and can_raise:
                    return raise_to(state.to_call + state.pot + bb)  # about 2.5-3 bb
                if "check" in valid:
                    return Action.check()
                if eq >= self.open_eq - 0.06 and self.style in ("station", "maniac", "lag"):
                    return Action.call()
                return Action.fold()
            if eq >= self.value_eq and can_raise:
                return raise_to(state.max_raise if stack_bb < 30 else 3 * (state.pot + to_call))
            if eq >= pot_odds + 0.18 + self.cont_margin and "call" in valid:
                return Action.call()
            return passive()

        # postflop
        if eq >= self.value_eq and can_raise:
            size = 0.75 * (state.pot + to_call) + to_call
            if to_call:
                size = state.min_raise + state.pot
            return raise_to(size)
        if to_call == 0 and can_raise and self.rng.random() < self.bluff:
            return raise_to(0.5 * state.pot)
        return passive()


def sdk_bots():
    return {"sdk_tag": TightAggressiveBot, "sdk_call": CallBot, "sdk_random": RandomBot,
            "check_fold": CheckFoldBot}


HOLDEM = Path(__file__).resolve().parents[1]
DEFAULT_CLONE_MODEL = HOLDEM / "training" / "runs" / "chipzen_clone" / "clone.npz"
CLONE_PREFIX = "clone:"
CLONE_POPULATION = "pop"  # clone:pop plays the population vector
_CLONE_MODELS = {}


def clone_model(path=None):
    """The copy network at `path` (default $CLONE_MODEL, else DEFAULT_CLONE_MODEL), loaded once
    per process."""
    path = str(path or os.environ.get("CLONE_MODEL") or DEFAULT_CLONE_MODEL)
    if path not in _CLONE_MODELS:
        from field.clone_bot import CloneModel
        _CLONE_MODELS[path] = CloneModel(path, HOLDEM / "bot" / "models" / "tables.npz")
    return _CLONE_MODELS[path]


def clone_key(model, name):
    """The copy network's bot key for a `clone:<key>` name; raises for a key it has no vector for."""
    from field.clone_bot import POPULATION
    key = name[len(CLONE_PREFIX):]
    if key == CLONE_POPULATION:
        return POPULATION
    if key not in model.index:
        raise ValueError(f"the copy network has no bot {key!r}")
    return key


def make(name, seed=0):
    """A fresh field bot by name."""
    if name.startswith(CLONE_PREFIX):  # a copy of a recorded Chipzen bot (field/clone_bot.py)
        from field.clone_bot import CloneBot
        model = clone_model()
        return CloneBot(model, clone_key(model, name), seed=seed)
    if name in STYLES:
        return StyleBot(name, seed=seed)
    if name == "rival":
        from field.rival.bot import RivalBot
        return RivalBot(seed=seed)
    if name == "phh":  # the real-player bot from the PHH predictor ($PHH_MODEL or the default export)
        from training.phh_bot import PhhBot
        return PhhBot(seed=seed)
    if name.startswith("x:"):  # any bot module in field/ with make(seed=...), e.g. x:ehs_bot
        import importlib
        return importlib.import_module(f"field.{name[2:]}").make(seed=seed)
    if name.startswith("pop_"):  # training population (field/population.py), e.g. pop_reg
        from field.population import make as make_pop
        return make_pop(name[4:], seed=seed)
    if name in ("znit", "zreg", "zstation"):  # Chipzen 6-max field models (field/chipzen_field.py)
        from field.chipzen_field import ChipzenBot
        return ChipzenBot(name, seed=seed)
    return sdk_bots()[name]()


FIELD = ("sdk_tag", "sdk_call", "sdk_random", "nit", "tag", "lag", "maniac", "station", "pushfold")
