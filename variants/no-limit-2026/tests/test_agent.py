# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Whole-bot properties: model files, memory handling and the decision budget."""

import itertools
import json
import time
from types import SimpleNamespace

from poker_agent_sdk import Action, Event, LegalAction, Seat

from pokerbot import learned, memory, selection
from pokerbot.postflop.features import FEATURE_NAMES, probabilities

from conftest import State


def test_model_files_have_the_expected_shapes():
    assert len(learned.PERCENTILE) == 22_100  # every three-card hand
    assert sorted(learned.PERCENTILE) == list(itertools.combinations(range(52), 3))
    assert learned.BUCKETS == len(learned.BUCKET_EQUITY) == 25
    assert len(learned.RESPONSE) == len(FEATURE_NAMES)
    assert all(len(row) == 3 and row[0] == 0 for row in learned.RESPONSE)  # fold is the reference class
    assert len(learned.JAM_CALL) == 5
    assert len(learned.OPEN_FOLD["weights"]) == len(learned.OPEN_FOLD["feature_names"])


def test_models_beat_a_constant_rate_on_held_out_tables():
    folder = learned.MODELS
    jam = json.loads((folder / "jam_call_model.json").read_text())
    assert jam["heldout"]["log_loss"] < jam["heldout_constant"]["log_loss"]
    for name in ("open_fold_model.json", "response_model.json"):
        model = json.loads((folder / name).read_text())
        assert model["log_loss"] < model["constant_log_loss"]


def test_response_probabilities_are_a_distribution():
    x = (1.,) + (0.5,) * (len(FEATURE_NAMES) - 1)
    p = probabilities(x, learned.RESPONSE)
    assert abs(sum(p) - 1) < 1e-12
    assert probabilities(x, learned.RESPONSE, can_fold=False)[0] == 0


def test_memory_survives_truncation_and_garbage():
    state = SimpleNamespace(events=(Event("hand"), Event("raise", 3, 60), Event("call", 4, 60)))
    stats = memory.update(state, b"")
    blob = memory.encode(stats, 65536)
    assert memory.update(SimpleNamespace(events=()), blob) == stats
    for bad in (blob[: len(blob) // 2], b"\xff\x00", b"[1, 2]"):
        assert memory.update(SimpleNamespace(events=()), bad) == {"s": {}, "c": [0, [], [], []]}
    vpip, pfr, _ = memory.tendencies(stats, 3)
    assert 0.30 < vpip < 1 and 0.15 < pfr < 1  # one raise moves the shrunk estimate up a little


def test_selection_keeps_the_set_and_exposes_the_least_telling_card():
    state = SimpleNamespace(cards=("7h", "7c", "2d"), board=("7s", "Kd", "3c"))
    action = selection.choose(state)
    assert action.cards[0] == 2  # discard the deuce, keep the set
    assert action.cards[1] in (0, 1)


def preflop_state(cards, memory_bytes=b""):
    seats = tuple(Seat(i, 2000 - (10 if i == 1 else 20 if i == 2 else 0), 10 if i == 1 else 20 if i == 2 else 0,
                       "active") for i in range(8))
    return State(
        phase="betting", cards=cards, board=(), seats=seats, seat=5, button=0, to_call=20, pot=30,
        history=(Event("blind", 1, 10), Event("blind", 2, 20), Event("fold", 3), Event("fold", 4)),
        events=(Event("hand"),), blinds=SimpleNamespace(big_blind=20), players_remaining=8, variant={},
        config=SimpleNamespace(memory_bytes=65536, payouts=(50, 30, 20), table_id="t"),
        legal={"fold": LegalAction("fold"), "call": LegalAction("call"), "raise": LegalAction("raise", 40, 2000)},
        legal_actions=(LegalAction("fold"), LegalAction("call"), LegalAction("raise", 40, 2000)),
    )


def test_agent_returns_legal_actions_quickly():
    import agent

    bot = agent.Agent()
    timings = []
    for cards in itertools.islice(itertools.combinations(("As", "Kd", "Qh", "7c", "7d", "2s", "9h"), 3), 30):
        state = preflop_state(cards)
        started = time.perf_counter()
        action, out = bot.act(state, b"")
        timings.append(time.perf_counter() - started)
        assert state.can(action.kind) is not None
        if action.kind == "raise":
            assert 40 <= action.amount <= 2000
        assert isinstance(out, bytes) and len(out) < 16000
    assert sorted(timings)[len(timings) // 2] < 0.001  # median well inside the 1 ms limit


def test_agent_falls_back_safely_on_a_broken_state():
    import agent

    state = preflop_state(("As", "Ad", "Kc"))
    state.seats = ()  # no seat for us at the table: fall back to check-or-fold
    action, _ = agent.Agent().act(state, b"")
    assert action == Action.fold()
