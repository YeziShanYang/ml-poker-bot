# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Chipzen bot playing v7 models (`nlhe.v7`): heads-up and 6-max, each its own network.

Decision flow (`V7Bot.decide`):

1. `nlhe.obs.observe` rebuilds the state from the SDK's `GameState`.
2. For the opponent in the hand, the public trunk reads the betting with the running opponent
   state (the per-hand encoder's vectors of every earlier hand of this match against that
   seat, each hand weighted equally) and predicts their range over all 1,326 combos.
3. Our equity against that range (`nlhe.v7.Equity`, as in training) and the tournament
   situation join the policy trunk's inputs; an action is sampled from its mix.
4. A legality layer turns the choice into an action in `valid_actions`; any exception falls
   back to check, else fold, and is counted.

After each hand (`on_round_result`), the hand is encoded from our side for each opponent
(`nlhe.opponent_model.hand_record`: the actions, and their cards only if shown) and added to
that opponent's running state. Nothing else is tracked, and no rule overrides the policy.

Routing by the players dealt into the hand: two go to the heads-up model (`models/v7.npz`),
three or more to the 6-max model (`models/v7_6max.npz`). A format without a v7 model goes to
`fallback` (a v6 `TransformerBot` given `multiway_models`, e.g. `models/multiway/`, which receives
every hook and routes heads-up hands to its own heads-up policy when its folder has one), or
checks/folds when there is none. Each v7 model keeps its own opponent states, since each has its
own per-hand encoder.

The 6-max model reads the table's tournament situation: how many players finish the table and
whether it pays only its winner. The platform does not say, so `sixmax_tour` (from
`models/sixmax_tour.json` when present) maps what the bot sees at the table's first hand to it:
equal starting stacks ("equal_stacks", default a first-round table that sends 3 on) or carried,
unequal stacks ("carried_stacks", default a final table, played by this model until two remain).

The platform injects CHIPZEN_WS_URL and CHIPZEN_TOKEN (or CHIPZEN_TICKET).
"""

import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
from chipzen import Bot
from chipzen.client import run_bot

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nlhe import cards as C  # noqa: E402
from nlhe import v7  # noqa: E402
from nlhe.actions import to_chipzen  # noqa: E402
from nlhe.features import Tables  # noqa: E402
from nlhe.obs import big_blind_from_history, observe  # noqa: E402
from nlhe.opponent_model import hand_record  # noqa: E402
from nlhe.transformer import masked_softmax  # noqa: E402


def safe_default(state):
    from chipzen import Action
    if "check" in state.valid_actions:
        return Action.check()
    if "fold" in state.valid_actions:
        return Action.fold()
    if "call" in state.valid_actions:
        return Action.call()
    return Action.fold()


def legal_action(state, name, amount):
    from chipzen import Action
    valid = state.valid_actions
    if name == "raise" and "raise" in valid:
        low = min(state.min_raise, state.max_raise)
        return Action.raise_to(int(max(low, min(state.max_raise, int(amount)))))
    if name == "check" and "check" in valid:
        return Action.check()
    if name == "call" and "call" in valid:
        return Action.call()
    if name == "fold" and "fold" in valid:
        return Action.fold()
    return safe_default(state)


SIXMAX_TOUR = {"equal_stacks": {"advance": 3, "final": False},
               "carried_stacks": {"advance": 2, "final": True}}


class V7Bot(Bot):
    def __init__(self, models=None, seed=None, verbose=False, summary=True, tour=None, multiway_models=None,
                 sixmax_tour=None):
        models = Path(models) if models else HERE / "models"
        self.model = v7.V7Model(str(models / "v7.npz")) if (models / "v7.npz").exists() else None
        self.model6 = v7.V7Model(str(models / "v7_6max.npz")) if (models / "v7_6max.npz").exists() else None
        if self.model is None and self.model6 is None:
            raise FileNotFoundError(f"no v7 model (v7.npz or v7_6max.npz) in {models}")
        self.equity = v7.Equity(str(models / "preflop_pairs.npz"))
        tables = models / "tables.npz" if (models / "tables.npz").exists() else HERE / "models" / "tables.npz"
        self.strength = v7.preflop_strength(Tables(tables))
        self.rng = np.random.default_rng(seed)
        self.verbose, self.summary = verbose, summary
        self.tour = dict(tour or {"advance": 1, "final": True})
        if sixmax_tour is None and (models / "sixmax_tour.json").exists():
            import json
            sixmax_tour = json.loads((models / "sixmax_tour.json").read_text())
        self.sixmax_tour = {**SIXMAX_TOUR, **(sixmax_tour or {})}
        self.tour6 = dict(self.sixmax_tour["equal_stacks"])
        self.multiway = None
        if multiway_models:
            from bot import TransformerBot
            self.multiway = TransformerBot(models=multiway_models, seed=seed, summary=False)
        self.stats = {"decisions": 0, "errors": 0, "multiway": 0, "fallback": 0, "total_ms": 0.0, "max_ms": 0.0}
        self.my_seat = None
        self.big_blind = self.small_blind = 0
        self.hand_number = 0
        self._reset_match()

    def _models(self):
        return [m for m in (self.model, self.model6) if m is not None]

    def _reset_match(self):
        self.sums = {id(m): {} for m in self._models()}  # model -> opponent seat -> (sum of vectors, hands)
        self.start_stacks = []
        self.board = []
        self.dealer = None
        self.first_hand = True

    def _hook_multiway(self, name, message):
        if self.multiway is not None:
            try:
                getattr(self.multiway, name)(message)
            except Exception:  # noqa: BLE001
                self.stats["errors"] += 1

    # ------------------------------------------------------------ match hooks
    def on_match_start(self, match_info):
        self._hook_multiway("on_match_start", match_info)
        config = match_info.get("game_config") or {}
        self.small_blind = int(config.get("small_blind", 0) or 0)
        self.big_blind = int(config.get("big_blind", 0) or 0)
        self._reset_match()
        seats = [s for s in (match_info.get("seats") or []) if isinstance(s, dict)]
        start = int(config.get("starting_stack", 0) or 0)
        self.start_stacks = [start] * len(seats) if start and seats else []
        if "your_seat" in match_info:
            self.my_seat = int(match_info["your_seat"])
        else:
            mine = [s.get("seat") for s in seats if s.get("is_self")]
            if mine:
                self.my_seat = int(mine[0])

    def on_reconnected(self, message):
        self.on_match_start(message)
        self.start_stacks = []

    def on_round_start(self, message):
        self._hook_multiway("on_round_start", message)
        state = message.get("state") or {}
        self.dealer = state.get("dealer_seat")
        self.hand_number = int(state.get("hand_number", self.hand_number + 1) or 0)
        self.board = []
        stacks = [int(x) for x in (state.get("stacks") or [])]
        if stacks:
            self.start_stacks = stacks
            if self.first_hand:  # the table's tournament situation, from its first hand's stacks
                live = [x for x in stacks if x > 0]
                key = "equal_stacks" if live and max(live) == min(live) else "carried_stacks"
                self.tour6 = dict(self.sixmax_tour[key])
                self.first_hand = False
        super().on_round_start(message)

    def on_phase_change(self, message):
        self._hook_multiway("on_phase_change", message)
        self.board = list((message.get("state") or {}).get("board") or [])

    def on_turn_result(self, message):
        self._hook_multiway("on_turn_result", message)

    def on_round_result(self, message):
        self._hook_multiway("on_round_result", message)
        try:
            result = message.get("result") or {}
            history = result.get("action_history") or []
            self.observe_blinds(history)
            me = self.my_seat
            start = list(self.start_stacks)
            final = [int(x) for x in (result.get("stacks") or [])]
            if me is not None and start and len(final) == len(start):
                board = [C.parse(c) for c in (result.get("board") or self.board)]
                shown = {}
                for e in result.get("showdown") or []:
                    cards = e.get("hole_cards") or []
                    if len(cards) == 2:
                        shown[int(e["seat"])] = (C.parse(cards[0]), C.parse(cards[1]))
                bb = self.big_blind or big_blind_from_history(history, 1)
                for t in range(len(start)):
                    if t == me or start[t] <= 0 or start[me] <= 0:
                        continue
                    rec = hand_record(history, start, self.dealer or 0, bb, board, me, t, shown.get(t),
                                      final[t] - start[t])
                    for m in self._models():
                        vec = m.pub.encode_hands(*(r[None] for r in rec))[0].astype(np.float64)
                        sums = self.sums.setdefault(id(m), {})
                        total, n = sums.get(t, (np.zeros_like(vec), 0))
                        sums[t] = (total + vec, n + 1)
            if final:
                self.start_stacks = final
        except Exception as exc:  # noqa: BLE001
            self.stats["errors"] += 1
            if self.verbose:
                print(f"round result error: {exc!r}", file=sys.stderr)

    def on_match_end(self, results):
        self._hook_multiway("on_match_end", results)
        if self.summary:
            s = self.stats
            n = max(1, s["decisions"])
            print(f"match summary: {s['decisions']} decisions, {s['errors']} errors, multiway {s['multiway']}, "
                  f"fallback {s['fallback']}, mean {s['total_ms'] / n:.1f} ms, max {s['max_ms']:.1f} ms",
                  file=sys.stderr)

    def observe_blinds(self, history):
        for h in history:
            kind = h.get("action")
            if kind == "post_big_blind":
                self.big_blind = max(self.big_blind, int(h.get("amount", 0)))
            elif kind == "post_small_blind":
                self.small_blind = max(self.small_blind, int(h.get("amount", 0)))
            elif kind != "post_ante":
                break

    def opponent_state(self, seat, model=None):
        model = model or self.model
        d = model.d_state
        out = np.zeros(d + 1, dtype=np.float32)
        total, n = self.sums.get(id(model), {}).get(seat, (None, 0))
        if n:
            out[:d] = total / n
        out[d] = np.log1p(n) / 5.0
        return out

    # --------------------------------------------------------------- decide
    def decide(self, state):
        start = time.perf_counter()
        self.stats["decisions"] += 1
        try:
            action = self._decide(state)
        except Exception as exc:  # noqa: BLE001
            self.stats["errors"] += 1
            if self.verbose:
                print(f"decide error: {exc!r}", file=sys.stderr)
            action = safe_default(state)
        ms = (time.perf_counter() - start) * 1000
        self.stats["total_ms"] += ms
        self.stats["max_ms"] = max(self.stats["max_ms"], ms)
        return action

    def _decide(self, state):
        self.observe_blinds(state.action_history or [])
        bb = self.big_blind or big_blind_from_history(state.action_history or [], 1)
        o = observe(state, bb)
        multi = len(o.live) > 2
        if multi:
            self.stats["multiway"] += 1
        model = self.model6 if multi else self.model
        if model is None:
            self.stats["fallback"] += 1
            return self.multiway.decide(state) if self.multiway is not None else safe_default(state)
        states = {t: self.opponent_state(t, model) for t in o.live if t != o.seat}
        dec = v7.prepare(o, states, model.d_state)
        v7.public_pass(model, [dec], self.strength)
        x = v7.finish([dec], self.equity, [self.tour6 if multi else self.tour], max_targets=5 if multi else 1)
        seat_in = v7.seat_inputs(x["seat_dyn"], x["tslot"], x["opp_state"], x["z"], x["seat_eq"])
        logits, value = model.policy(x["cards"], x["numeric"], x["actions"], x["action_valid"], x["extra"],
                                     seat_in, x["seat_valid"])
        probs = masked_softmax(logits, x["mask"])[0]
        a = int(self.rng.choice(len(probs), p=probs / probs.sum()))
        self.last = {"probs": probs, "value": float(value[0]), "range": dec.targets[0]["p"] if dec.targets else None,
                     "equity": float(x["extra"][0, 0])}
        return legal_action(state, *to_chipzen(o, a))


def main():
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    multi = HERE / "models" / "multiway"
    asyncio.run(run_bot(url, V7Bot(multiway_models=multi if multi.exists() else None),
                        token=os.environ.get("CHIPZEN_TOKEN"), ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
