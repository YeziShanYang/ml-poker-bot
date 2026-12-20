"""The rules engine lives in the bot package (`nlhe.engine`) so the bot can replay
betting for range estimates; the simulator imports it from there."""

from nlhe.engine import PHASES, Hand, best_five, next_dealer  # noqa: F401
