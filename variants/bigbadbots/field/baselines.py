# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Reference bots for arena sanity checks. Each buys the first affordable body,
bids nothing and fits nothing, so only its fight logic differs."""

from __future__ import annotations

import random

from chipzen import Action, BigBadBotsBot

ATTACKS = ("punch_high", "uppercut", "kick_high", "kick_low", "throw")
FIGHT = ("idle", "move_in", "move_out", "block") + ATTACKS + ("special",)


class Idler(BigBadBotsBot):
    """Never does anything. Any bot should beat it every time."""

    def act(self, state):
        return Action.act("idle")


class RandomBot(BigBadBotsBot):
    """A uniformly random fight action every tick."""

    def __init__(self):
        super().__init__()
        self.rng = random.Random(7)

    def act(self, state):
        return Action.act(self.rng.choice(FIGHT))


class Masher(BigBadBotsBot):
    """Walks in and punches whenever the punch reaches."""

    def act(self, state):
        if state.me.phase is not None:
            return Action.act("idle")
        if state.distance <= state.me.strike_range:
            return Action.act("punch_high")
        return Action.act("move_in")


class Blocker(BigBadBotsBot):
    """Walks in and blocks forever. Beaten by throws and patience."""

    def act(self, state):
        if state.distance > state.me.strike_range:
            return Action.act("move_in")
        return Action.act("block")
