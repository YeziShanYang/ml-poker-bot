# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Training opponents built the way the PPO rollouts build them, for evaluation.

`training/selfplay.py` plays each kind of opponent in its own way, so an evaluation that
builds them with the evaluation defaults measures a slightly different opponent:

- Pool policies (past checkpoints and anchors) are not `TransformerBot`s. Each decision
  uses training's 64 equity deals drawn from one generator; the opponent's mean match
  tendencies and one tendency row per other seat, as the rollout gives every policy seat;
  range reads from the range model the rollout gives that pool policy (the run's, or an
  anchor's own), with a read calibrator and match memory and no 4-bet prior; and an
  action sampled from the full softmax, with no pruning of rare
  actions, restricted by the all-in rule its weights were trained with, if any. No river
  solver and no all-in veto. With `tilted:`, a personality is drawn once
  per match as `selfplay.sample_tilt` draws it for a session.
- Style bots use 150 equity samples (`selfplay.make_field_bot`); `field.styles.make`, which
  evaluation uses, gives them 300.
- Rule bots receive only the hooks the rollout sends: match start, round start and round
  result (`selfplay.Session._bot_hook_all`), not phase changes or turn results.
  `exploit_bot` reads the board from phase changes, so in training it never learns from
  showdowns.

Opponent names (each may carry a `label=` prefix, which then names it in reports):

    policy:<path.npz>   a pool policy
    tilted:<path.npz>   a pool policy with a training tilt drawn per match
    pop:<archetype>     a population player (`field/population.py`)
    agent:<module>      a bot module in field/ with make(seed=...), e.g. agent:cfr_bot
    train:<name>        a style or SDK bot as `selfplay.make_field_bot` builds it
"""

import sys
from pathlib import Path

import numpy as np
from chipzen import Bot

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

KINDS = ("policy", "tilted", "pop", "agent", "train")
BASE_BIG_BLIND = 10  # the harness's starting big blind (match_risk plays 5/10)
TILT_EXTREME = 0.25  # share of extreme personalities among tilts (ppo.py --tilt-extreme in v6 and hu_fresh)
_MODELS = {}  # per process: loaded weights by path, shared by every bot built from them


def parse(text):
    """(label, kind, argument) for an opponent name, or None when it is not a training kind."""
    label, _, body = text.partition("=") if "=" in text else ("", "", text)
    kind, sep, arg = body.partition(":")
    if not sep or kind not in KINDS or not arg:
        return None
    return label or body, kind, arg


def _cached(key, build):
    if key not in _MODELS:
        _MODELS[key] = build()
    return _MODELS[key]


class TrainingHooks(Bot):
    """A rule bot that receives only the hooks the rollout sends it (match start, round start,
    round result); phase changes, turn results and match end are dropped."""

    def __init__(self, bot):
        self.bot = bot

    def decide(self, state):
        return self.bot.decide(state)

    def on_match_start(self, match_info):
        if hasattr(self.bot, "on_match_start"):
            self.bot.on_match_start(match_info)

    def on_round_start(self, message):
        if hasattr(self.bot, "on_round_start"):
            self.bot.on_round_start(message)

    def on_round_result(self, message):
        if hasattr(self.bot, "on_round_result"):
            self.bot.on_round_result(message)

    def on_turn_result(self, message):
        pass

    def on_phase_change(self, message):
        pass

    def on_match_end(self, results):
        pass


class PoolPolicyBot(Bot):
    """A policy file played as a pool seat in `selfplay.rollout` (see the module docstring).

    `range_model`: path of the range model the seat reads with in training (the run's, or an
    anchor's own), or None for no range reads. `tilt`:
    (fold, aggression, honesty, sizing) logit offsets as `selfplay.sample_tilt` returns
    them, or None."""

    def __init__(self, weights, seed=0, range_model=None, tilt=None):
        from nlhe.query_model import QueryModel
        from nlhe.range_model import RangeModel
        from training.selfplay import load_model
        weights = str(weights)
        self.model = _cached(("policy", weights), lambda: load_model(Path(weights).read_bytes()))
        self.query = isinstance(self.model, QueryModel)
        self.range_model = (_cached(("range", str(range_model)), lambda: RangeModel(range_model))
                            if range_model else None)
        self.tilt = tilt
        self.rng = np.random.default_rng(seed)
        self.seat = None
        self.big_blind = 0
        self._new_match()

    def _new_match(self):
        from nlhe.calibration import ReadCalibrator
        from nlhe.memory import MatchMemory
        from nlhe.opponents import Tracker
        from training.selfplay import tables
        self.tracker = Tracker()
        self.memory = MatchMemory(tables().preflop)
        self.calibrator = ReadCalibrator()
        self.dealer = None
        self.board = []

    def on_match_start(self, match_info):
        self._new_match()
        self.big_blind = int((match_info.get("game_config") or {}).get("big_blind", 0) or 0)
        if "your_seat" in match_info:
            self.seat = int(match_info["your_seat"])

    def on_round_start(self, message):
        state = message.get("state") or {}
        self.dealer = state.get("dealer_seat")
        self.board = []
        self.calibrator.new_hand()

    def on_phase_change(self, message):
        self.board = list((message.get("state") or {}).get("board") or [])

    def on_round_result(self, message):
        from nlhe import cards as C
        result = message.get("result") or {}
        history = result.get("action_history") or []
        for h in history:  # blinds never fall; a short-stacked seat may post less than the blind
            if h.get("action") == "post_big_blind":
                self.big_blind = max(self.big_blind, int(h.get("amount", 0)))
        self.tracker.update(history)
        # the rollout keeps one memory per table, with no seat of its own (me = -1)
        self.memory.update(result, self.dealer, -1, self.big_blind or 1, board=self.board)
        for entry in result.get("showdown") or []:
            cards = entry.get("hole_cards") or []
            if entry.get("seat") != self.seat and len(cards) == 2:
                a, b = C.parse(cards[0]), C.parse(cards[1])
                self.calibrator.showdown(entry["seat"], int(C.COMBO_INDEX[a, b]))

    def _bb(self, state):
        for h in state.action_history or []:
            if h.get("action") == "post_big_blind":
                self.big_blind = max(self.big_blind, int(h.get("amount", 0)))
        return self.big_blind or 1

    def probs(self, state):
        """(observation, action probabilities, legal mask) for one decision, as the rollout
        computes them for a pool seat."""
        from nlhe import features as F
        from nlhe.obs import observe, opponents_in_hand
        from nlhe.reads import read_batch
        from nlhe.transformer import masked_softmax
        from training.selfplay import apply_tilt, query_inputs, tables
        o = observe(state, self._bb(state))
        eq = F.equity_batch([F.equity_request(o)], tables(), self.rng)[0]
        opponent = self.tracker.features(opponents_in_hand(o))
        enc = F.encode(o, eq[0], eq[1], opponent,
                       seats=self.tracker.seat_rows([s for s in o.live if s != o.seat]))
        if self.range_model is not None:
            ranges, read = read_batch(self.range_model, [(o, enc, self.memory.tokens, self.calibrator)],
                                      self.rng)[0]
            if read is not None:
                F.set_read(enc[1], enc[1][27], read)
                F.set_seat_ranges(enc[1], o, ranges, tables().preflop[:, 0])
        if self.query:
            built, mask = query_inputs(o, enc, eq, opponent)
            inputs = [np.asarray(x)[None] for x in built]  # the rollout stacks these over a batch
            eq_hu = inputs[5][:, 1]
        else:
            inputs = [enc[k][None] for k in range(4)]
            mask = enc[4]
            eq_hu = inputs[1][:, 27]
        from training import selfplay
        restrict = getattr(selfplay, "allin_rule_masks", None)  # weights trained with an all-in rule
        if restrict is not None:
            mask = restrict(self.model, [o], mask[None])[0]
        logits, _ = self.model.forward(*inputs)
        if self.tilt is not None:
            logits = apply_tilt(logits, eq_hu, self.tilt)
        return o, masked_softmax(logits, mask[None])[0], mask

    def decide(self, state):
        from bot import legal_action
        from nlhe import actions as A
        o, p, mask = self.probs(state)
        u = self.rng.random()
        a = int((u > np.cumsum(p)).sum())
        if a >= len(p) or not mask[a]:  # a six-action model never picks the 2x raise
            a = int(np.argmax(p))
        return legal_action(state, *A.to_chipzen(o, a))


def tilt_for(seed, extreme=TILT_EXTREME):
    """The tilt a match's pool seat plays with, drawn from its own generator so the policy's
    sampling stream is the same with and without it."""
    from training.selfplay import sample_tilt
    return sample_tilt(np.random.default_rng([seed, 1]), extreme)


def build(spec, seed):
    """A fresh opponent from a match_risk spec {"kind": "train", "spec": <name>, ...}."""
    _, kind, arg = parse(spec["spec"])
    if kind in ("policy", "tilted"):
        tilt = tilt_for(seed, spec.get("tilt_extreme", TILT_EXTREME)) if kind == "tilted" else None
        return PoolPolicyBot(arg, seed=seed, range_model=spec.get("range_model"), tilt=tilt)
    if kind == "pop":
        from field.population import make as make_pop
        return TrainingHooks(make_pop(arg, seed=seed))
    if kind == "agent":
        from field.styles import make
        return TrainingHooks(make(f"x:{arg}", seed))
    from training.selfplay import make_field_bot
    return TrainingHooks(make_field_bot(arg, seed, BASE_BIG_BLIND))


def factory(spec, seed):
    return lambda: build(spec, seed)
