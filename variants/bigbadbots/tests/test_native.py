# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The C++ training engine plays the same rounds as ``b3.engine``."""

import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sim.engine import Build, Engine
from sim.rules import BODIES, RULE_SET

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("idle", "move_in", "move_out", "block", "punch_high", "kick_low", "kick_high", "uppercut", "throw", "special")
ACTIONS = ("punch_high", "kick_low", "kick_high", "uppercut", "throw", "lance", "venom", "dash_strike", "quake",
           "blink", "counter", "bulwark", "stone_skin", "overdrive", "frenzy", "hitstun", "dazed")
ATTRS = ("health", "power", "speed", "reach", "guard", "stamina")


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_engine_matches_python(tmp_path):
    exe = tmp_path / "check"
    subprocess.run(["g++", "-O2", "-std=c++17", "-o", str(exe), str(ROOT / "train" / "check.cpp")], check=True)
    rng = random.Random(5)
    text, expected = [], []
    for _ in range(120):
        builds = []
        for _ in range(2):
            body = rng.choice(sorted(BODIES))
            attrs = {k: min(100, max(0, v + rng.randrange(-5, 25))) for k, v in BODIES[body][1].items()}
            effects = {"regen_mult": rng.choice([0, 0.35]), "block_chip": rng.choice([0, 0.1]), "recovery": rng.choice([0, -1])}
            builds.append(Build(body, BODIES[body][3], attrs, effects))
            text.append(" ".join(map(str, [ACTIONS.index(BODIES[body][3]), *(attrs[k] for k in ATTRS),
                                           effects["regen_mult"], effects["block_chip"], effects["recovery"]])))
        e = Engine(RULE_SET, builds)
        shift = rng.uniform(-1, 1)
        e.start_round((4 + shift, 8 + shift))
        # Mostly walking in and striking, so that rounds hold many exchanges.
        weights = [rng.choice([1, 3]), rng.choice([2, 8]), 1, rng.choice([1, 6]), 3, 3, 2, 2, 2, 0.3]
        inputs = [rng.choices(range(10), weights, k=2) for _ in range(600)]
        text.append(f"{4 + shift!r} {8 + shift!r} 600 " + " ".join(f"{a} {b}" for a, b in inputs))
        for a, b in inputs:
            if not e.done:
                e.step([INPUTS[a], INPUTS[b]])
            f, g = e.fighters
            expected.append([f.x, g.x, f.hp, g.hp, f.stamina, g.stamina, len(f.queue), len(g.queue),
                             ACTIONS.index(f.action) if f.action else -1, ACTIONS.index(g.action) if g.action else -1,
                             (-1 if e.winner is None else e.winner) if e.done else -2])
    out = subprocess.run([str(exe)], input="\n".join(text), capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(expected)
    for row, (line, want) in enumerate(zip(out, expected)):
        got = [float(v) for v in line.split()]
        assert got == pytest.approx(want, abs=1e-6), f"round {row // 600} tick {row % 600}"


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_policy_reads_the_view_as_in_training(tmp_path):
    """Over arena rounds, the inputs the bot's library computes from the
    server's view are the ones training computes from the engine."""
    import ctypes

    from b3 import policy
    from chipzen.bigbadbots import parse_bigbadbots_turn_request
    from sim import view

    exe = tmp_path / "features"
    subprocess.run(["g++", "-O2", "-std=c++17", "-o", str(exe), str(ROOT / "train" / "features.cpp")], check=True)
    rng = random.Random(9)
    compared = 0
    for body, other in (("viper", "scrapper"), ("golem", "wisp"), ("brawler", "mantis"), ("warden", "kite"), ("bastion", "anvil")):
        builds = [Build(b, BODIES[b][3], dict(BODIES[b][1]), {"regen_mult": 0.35, "recovery": -1}) for b in (body, other)]
        text = [" ".join(map(str, [ACTIONS.index(b.special), *(b.attrs[k] for k in ATTRS), 0.35, 0, -1])) for b in builds]
        brain = policy.load()
        assert brain is not None
        n = brain.lib.b3_inputs()
        e = Engine(RULE_SET, builds)
        inputs, got = [], []
        for rnd in range(2):
            e.start_round((4.0, 8.0))
            for seq in range(600):
                if not e.done:
                    s = parse_bigbadbots_turn_request(view.fight_request(e, 0, seq + 1, 3000))
                    free = brain.view(s, (builds[0].effects, builds[1].effects)) is not None
                    x = (ctypes.c_float * n)()
                    brain.lib.b3_features(brain.handle, x)
                    got.append((free, list(x)))
                    a, b = rng.choices(range(10), [2, 8, 1, 3, 3, 3, 2, 2, 1, 0.5], k=2)
                    if free:
                        brain.sent(INPUTS[a])
                    e.step([INPUTS[a], INPUTS[b]])
                else:
                    a = b = 0
                inputs.append(f"{a} {b}")
        out = subprocess.run([str(exe)], input="\n".join([*text, *inputs]), capture_output=True, text=True, check=True).stdout.splitlines()
        assert len(out) == len(got)
        for row, (line, (free, x)) in enumerate(zip(out, got)):
            want = [float(v) for v in line.split()]
            assert bool(want[0]) == free
            # The view rounds x to 0.001, so a flag at an exact reach may differ.
            wrong = [i for i, (p, q) in enumerate(zip(want[1:], x)) if abs(p - q) > 0.02]
            compared += 1
            assert not wrong, f"{body} view {row}: {[(i, want[i + 1], x[i]) for i in wrong]}"
    assert compared > 1000


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_look_ahead_rebuilds_the_fight_from_the_views(tmp_path):
    """The simulator state, the opponent's view and its last input, as the
    look-ahead works them out, are the real ones."""
    exe = tmp_path / "look_check"
    subprocess.run(["g++", "-O2", "-std=c++17", "-pthread", "-o", str(exe), str(ROOT / "train" / "look_check.cpp")], check=True)
    line = subprocess.run([str(exe), str(ROOT / "bot" / "b3" / "fight.bin"), "300"], capture_output=True, text=True, check=True).stdout
    ticks, state, future, view_, choices, misread = map(int, re.findall(r"\d+", line))
    assert ticks > 20_000 and choices > 15_000
    # What is left is the recovery of a move begun just before an overdrive ran out.
    assert state < ticks / 5000 and future < ticks / 500 and view_ == 0 and misread < choices / 1000, line
