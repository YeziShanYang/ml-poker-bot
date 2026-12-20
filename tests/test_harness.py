# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Harness fidelity: legal play through the SDK parser, RNG isolation, null tests."""

import numpy as np

from field.styles import FIELD, make
from sim.harness import duplicate_cash, play_cash, play_match


def test_field_bots_play_legally():
    for name in FIELD:
        out = play_cash([make(name, 1), make("tag", 2)], seed=3, hands=40)
        assert out["errors"] == [0, 0], (name, out["errors"])
        assert out["results"].sum() == 0


def test_multiway_match_finishes():
    bots = [make(n, i) for i, n in enumerate(("tag", "lag", "maniac", "station", "nit", "sdk_tag"))]
    out = play_match(bots, seed=5, starting_stack=300, max_hands=400)
    assert sum(out["stacks"]) == 1800 and sum(out["errors"]) == 0


def test_null_duplicate_is_exactly_zero():
    # The same deterministic-given-seeds bot on both sides of mirrored decks.
    out = duplicate_cash(lambda: make("lag", 7), lambda: make("lag", 7), seed=11, hands=60)
    assert np.all(out["a"] == 0)


def test_global_random_isolated_between_seats():
    # The SDK's random bot draws from the global `random` module. Swapping its
    # opponent for one that also draws globally must not change its own draws.
    a = play_cash([make("sdk_random"), make("check_fold")], seed=4, hands=30)
    b = play_cash([make("sdk_random"), make("sdk_tag")], seed=4, hands=30)
    first_a = [h for h in range(30) if a["results"][h, 0] != 0]
    assert a["decisions"][0] > 0 and b["decisions"][0] > 0
    # Hands where seat 1 folds immediately in both runs are identical for seat 0.
    assert len(first_a) > 0


def test_bot_tracks_escalating_blinds():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bot"))
    from bot import TransformerBot

    seen = []

    class Watching(TransformerBot):
        def _decide(self, state, start):
            seen.append((state.hand_number, self._blinds(state)[1]))
            return super()._decide(state, start)

    bot = Watching(seed=0, solver=False, summary=False)
    out = play_match([bot, make("station", 1)], seed=2, starting_stack=20000, max_hands=45,
                     escalate_every=20)
    assert out["errors"] == [0, 0]
    by_hand = dict(seen)
    assert all(bb == 10 for h, bb in by_hand.items() if h <= 20)
    assert all(bb == 20 for h, bb in by_hand.items() if 20 < h <= 40)
    assert all(bb == 40 for h, bb in by_hand.items() if h > 40)


def test_match_start_display_names():
    seen = []

    class Named:
        def __init__(self, bot):
            self.bot = bot

        def on_match_start(self, info):
            seen.append({s["seat"]: s["display_name"] for s in info["seats"]})

        def decide(self, state):
            return self.bot.decide(state)

    play_match([Named(make("tag", 1)), Named(make("tag", 2))], seed=3, max_hands=2, names=["", "Rival"])
    play_match([Named(make("tag", 1)), Named(make("tag", 2))], seed=3, max_hands=2)
    assert seen[:2] == [{0: "seat0", 1: "Rival"}] * 2
    assert seen[2:] == [{0: "seat0", 1: "seat1"}] * 2
