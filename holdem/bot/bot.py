# cython: language_level=3str
"""Chipzen no-limit hold'em bot: a transformer policy.

Decision flow (`TransformerBot.decide`):

1. `nlhe.obs.observe` rebuilds the state from the SDK's `GameState`.
2. The transformer scores the six abstract actions from the hand's token sequence,
   the current numeric facts and the opponents' match tendencies; an action is
   sampled from its mixed strategy (actions under 3% dropped).
3. A legality layer turns the choice into an action in `valid_actions`; any
   exception anywhere falls back to check, else fold, and is counted.

The platform injects CHIPZEN_WS_URL and CHIPZEN_TOKEN (or CHIPZEN_TICKET).
"""

import asyncio
import os
import sys
import time
from pathlib import Path

from chipzen import Action, Bot
from chipzen.client import run_bot

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nlhe.actions import to_chipzen  # noqa: E402
from nlhe.obs import big_blind_from_history, observe, opponents_in_hand  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.policy import Policy  # noqa: E402


def safe_default(state):
    if "check" in state.valid_actions:
        return Action.check()
    if "fold" in state.valid_actions:
        return Action.fold()
    if "call" in state.valid_actions:
        return Action.call()
    return Action.fold()


def legal_action(state, name, amount):
    """The final guard: only actions in `valid_actions`, raises clamped into range."""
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


class TransformerBot(Bot):
    def __init__(self, models=None, seed=None, verbose=False, policy=None):
        models = Path(models) if models else HERE / "models"
        weights = Path(policy) if policy else models / "policy.npz"
        self.policy = Policy(weights, models / "tables.npz", seed=seed)
        self.verbose = verbose
        self.tracker = Tracker()
        self.small_blind = 0
        self.big_blind = 0
        self.ante = 0
        self.stats = {"decisions": 0, "errors": 0, "max_ms": 0.0, "total_ms": 0.0}

    # ------------------------------------------------------------ match hooks
    def on_match_start(self, match_info):
        config = match_info.get("game_config") or {}
        self.small_blind = int(config.get("small_blind", 0) or 0)
        self.big_blind = int(config.get("big_blind", 0) or 0)
        self.ante = int(config.get("ante", 0) or 0)
        self.tracker = Tracker()

    def on_reconnected(self, message):
        self.on_match_start(message)

    def on_round_result(self, message):
        try:
            result = message.get("result") or {}
            self.tracker.update(result.get("action_history") or [])
        except Exception:  # noqa: BLE001
            self.stats["errors"] += 1

    def on_match_end(self, results):
        s = self.stats
        n = max(1, s["decisions"])
        print(f"match summary: {s['decisions']} decisions, {s['errors']} errors, "
              f"mean {s['total_ms'] / n:.1f} ms, max {s['max_ms']:.1f} ms", file=sys.stderr)

    # --------------------------------------------------------------- decide
    def decide(self, state):
        start = time.perf_counter()
        self.stats["decisions"] += 1
        try:
            action = self._decide(state)
        except Exception as exc:  # noqa: BLE001 - never lose a decision to a bug
            self.stats["errors"] += 1
            if self.verbose:
                print(f"decide error: {exc!r}", file=sys.stderr)
            action = safe_default(state)
        ms = (time.perf_counter() - start) * 1000
        self.stats["total_ms"] += ms
        self.stats["max_ms"] = max(self.stats["max_ms"], ms)
        return action

    def _blinds(self, state):
        bb = self.big_blind or big_blind_from_history(state.action_history or [], 1)
        sb = self.small_blind
        if not sb:
            for h in state.action_history or []:
                if h.get("action") == "post_small_blind":
                    sb = int(h.get("amount", 0))
            sb = sb or max(1, bb // 2)
        return sb, bb

    def _decide(self, state):
        _, bb = self._blinds(state)
        o = observe(state, bb)
        opponent = self.tracker.features(opponents_in_hand(o))
        probs, value, _ = self.policy.evaluate(o, opponent)
        choice = self.policy.choose(probs)
        name, amount = to_chipzen(o, choice)
        return legal_action(state, name, amount)


def main():
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run_bot(url, TransformerBot(), token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
