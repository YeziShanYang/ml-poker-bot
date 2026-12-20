# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The rules engine lives in the bot package (`nlhe.engine`) so the bot can replay
betting for range estimates; the simulator imports it from there."""

from nlhe.engine import PHASES, Hand, best_five, next_dealer  # noqa: F401
