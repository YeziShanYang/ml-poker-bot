# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Training opponents in sim/match_risk.py (sim/training_opponents.py) and the opponent style counts."""

from pathlib import Path

import numpy as np
import pytest

from nlhe import cards as C
from sim.harness import play_match
from sim.match_risk import opponent_spec, opponent_style, report, strength_percentile, style_rates
from sim.training_opponents import PoolPolicyBot, TrainingHooks, build, parse, tilt_for

HOLDEM = Path(__file__).resolve().parents[1]
POLICY = HOLDEM / "bot" / "models" / "policy.npz"
RANGE = HOLDEM / "bot" / "models" / "range.npz"


def h(seat, action, amount, phase="preflop"):
    return {"seat": seat, "action": action, "amount": amount, "phase": phase}


def cards(text):
    return [C.parse(text[i:i + 2]) for i in range(0, len(text), 2)]


def test_parse_names():
    assert parse("policy:a/b.npz") == ("policy:a/b.npz", "policy", "a/b.npz")
    assert parse("v2=tilted:a/b.npz") == ("v2", "tilted", "a/b.npz")
    assert parse("pop:reg") == ("pop:reg", "pop", "reg")
    assert parse("agent:cfr_bot") == ("agent:cfr_bot", "agent", "cfr_bot")
    assert parse("train:tag") == ("train:tag", "train", "tag")
    for name in ("rival", "tag", "pop_reg", "x:ehs_bot", "phh", "policy:"):
        assert parse(name) is None


def test_field_names_keep_their_spec():
    for name in ("rival", "sdk_tag", "pushfold", "x:ehs_bot", "pop_reg"):
        assert opponent_spec(name) == {"kind": "field", "name": name}
    assert opponent_spec("tag", stats=True) == {"kind": "field", "name": "tag", "stats": True}


def test_training_specs(tmp_path):
    spec = opponent_spec(f"v3=policy:{POLICY}", pool_range_model=RANGE)
    assert spec == {"kind": "train", "name": "v3", "spec": f"policy:{POLICY}", "range_model": str(RANGE)}
    tilted = opponent_spec(f"tilted:{POLICY}", pool_range_model=None, tilt_extreme=0.5)
    assert tilted["range_model"] is None and tilted["tilt_extreme"] == 0.5 and tilted["name"] == f"tilted:{POLICY}"
    assert opponent_spec("pop:nit") == {"kind": "train", "name": "pop:nit", "spec": "pop:nit"}
    with pytest.raises(SystemExit):
        opponent_spec(f"policy:{tmp_path / 'missing.npz'}", pool_range_model=RANGE)
    with pytest.raises(SystemExit):
        opponent_spec(f"policy:{POLICY}", pool_range_model=tmp_path / "missing.npz")


def test_training_hooks_drop_what_the_rollout_never_sends():
    class Recorder:
        def __init__(self):
            self.calls = []

        def decide(self, state):
            return "decided"

        def __getattr__(self, name):
            if name.startswith("on_"):
                return lambda *a: self.calls.append(name)
            raise AttributeError(name)

    inner = Recorder()
    bot = TrainingHooks(inner)
    for hook in ("on_match_start", "on_round_start", "on_turn_result", "on_phase_change", "on_round_result",
                 "on_match_end"):
        getattr(bot, hook)({})
    assert inner.calls == ["on_match_start", "on_round_start", "on_round_result"]
    assert bot.decide(None) == "decided"


def test_built_kinds():
    assert build({"spec": "pop:reg"}, 3).bot.archetype == "reg"
    style = build({"spec": "train:tag"}, 3).bot
    assert style.samples == 150 and style.big_blind == 10  # selfplay.make_field_bot, not styles.make (300)
    assert build({"spec": "train:sdk_call"}, 3).bot.__class__.__name__ == "CallBot"
    pool = build({"spec": f"policy:{POLICY}", "range_model": None}, 3)
    assert isinstance(pool, PoolPolicyBot) and pool.tilt is None
    tilted = build({"spec": f"tilted:{POLICY}", "range_model": None, "tilt_extreme": 0.25}, 3)
    assert tilted.tilt == tilt_for(3, 0.25) and len(tilted.tilt) == 4


def test_pool_policy_plays_legal_repeatable_matches():
    def match(spec):
        bots = [build(spec, 21), build({"spec": "pop:reg"}, 22)]
        return play_match(bots, seed=9, starting_stack=1000, max_hands=40, first_dealer=0)

    spec = {"spec": f"policy:{POLICY}", "range_model": str(RANGE)}
    a, b = match(spec), match(spec)
    assert a["errors"] == [0, 0] and a["decisions"][0] > 0
    assert a["stacks"] == b["stacks"] and a["hands"] == b["hands"]  # one seeded stream per bot


def test_pool_policy_encodes_per_seat_rows(monkeypatch):
    """Like a pool seat in the rollout, the bot passes the tracker's row for each other seat."""
    from nlhe import features as F

    seen = []
    original = F.encode

    def encode(*args, **kwargs):
        seen.append(kwargs.get("seats"))
        return original(*args, **kwargs)

    monkeypatch.setattr(F, "encode", encode)
    bots = [build({"spec": f"policy:{POLICY}", "range_model": None}, 21), build({"spec": "pop:reg"}, 22)]
    play_match(bots, seed=9, starting_stack=1000, max_hands=15, first_dealer=0)
    assert seen and all(rows is not None and set(rows) == {1} for rows in seen)
    assert not np.allclose(seen[-1][1], F.DEFAULT_SEAT_STATS)


def test_pool_policy_reads_ranges_and_tilts():
    """A postflop decision gets the range read only with a range model; a tilt moves the mix."""
    from chipzen import GameState
    from sim.engine import Hand

    hand = Hand([1000, 1000], 0, 5, 10, 0, np.random.default_rng(4).permutation(52), 1)
    hand.act(0, "call", 0)
    hand.act(1, "check", 0)  # flop, seat 1 to act
    seat = hand.actor

    def probs(range_model, tilt=None):
        bot = PoolPolicyBot(POLICY, seed=5, range_model=range_model, tilt=tilt)
        bot.on_match_start({"your_seat": seat, "game_config": {"big_blind": 10}})
        state = GameState.from_turn_request(hand.request(seat), your_seat=seat, dealer_seat=hand.dealer)
        return bot.probs(state)[1]

    plain, read = probs(None), probs(str(RANGE))
    assert np.isclose(plain.sum(), 1) and np.isclose(read.sum(), 1)
    assert not np.allclose(plain, read)
    assert not np.allclose(read, probs(str(RANGE), tilt=(2.0, -1.0, 0.0, 0.0)))


def test_strength_percentile():
    board = cards("AhKhQhJh2c")
    assert strength_percentile(cards("Th3d"), board) == 1.0  # royal flush
    low = strength_percentile(cards("3d4c"), cards("AhKdQs8c7h"))
    assert 0 <= low < 0.1


def test_opponent_style_counts():
    holes = {0: cards("AsAd"), 1: cards("7c2d")}
    board = cards("AcKd3h9s5c")
    records = [
        # seat 0 raises, seat 1 calls; flop: seat 1 checks, seat 0 bets the pot (a big bet), seat 1 folds
        {"start": [1000, 1000], "hole": holes, "full_board": board,
         "history": [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "raise", 30),
                     h(1, "call", 20), h(1, "check", 0, "flop"), h(0, "raise", 60, "flop"), h(1, "fold", 0, "flop")]},
        # seat 0 limps, then shoves the flop, called: an all-in big bet that reaches a showdown
        {"start": [500, 1500], "hole": holes, "full_board": board,
         "history": [h(1, "post_small_blind", 5), h(0, "post_big_blind", 10), h(1, "call", 5), h(0, "check", 0),
                     h(0, "raise", 490, "flop"), h(1, "call", 490, "flop")]},
        # seat 0 folds its small blind
        {"start": [1000, 1000], "hole": holes, "full_board": board,
         "history": [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "fold", 0)]},
    ]
    s = opponent_style({"hand_records": records}, 0)
    assert (s["hands"], s["vpip"], s["pfr"]) == (3, 1, 1)
    assert (s["post_actions"], s["post_aggr"], s["post_bets"], s["post_allin"]) == (2, 2, 2, 1)
    assert s["shoves"] == 1 and s["allin_calls"] == 0
    assert s["post_bet_pot"] == pytest.approx(1.0)  # 60 into 60; the all-in is left out of sizes
    assert s["big_bets"] == 2 and s["big_sd"] == 1
    assert s["big_eq"] > 1.9 and s["big_pct"] > 1.9  # top set against 7-2 on A-K-3, twice
    r = style_rates([s, s])
    assert r["vpip"] == pytest.approx(1 / 3) and r["shoves_100"] == pytest.approx(100 / 3)
    assert r["bet_pot"] == pytest.approx(1.0) and r["post_allin_share"] == pytest.approx(0.5)
    assert r["big_sd"] == 2 and r["big_sd_eq"] > 0.95
    s1 = opponent_style({"hand_records": records}, 1)
    assert (s1["vpip"], s1["pfr"], s1["post_bets"], s1["allin_calls"]) == (2, 0, 0, 1)


def test_harness_records_the_board():
    bots = [build({"spec": "pop:reg"}, 1), build({"spec": "pop:lag"}, 2)]
    m = play_match(bots, seed=3, starting_stack=1000, max_hands=5, first_dealer=0, record=True)
    for r in m["hand_records"]:
        assert len(r["full_board"]) == 5
        assert not set(r["full_board"]) & {c for cs in r["hole"].values() for c in cs}


def test_report_without_style_records_is_unchanged(capsys):
    game = {"won": 1.0, "luck": 0.0, "hands": 10, "events": [], "bust": None,
            "sizing": {"raises": 0, "allins": 0, "overbet_allins": 0, "overbet_raises": 0}}
    lost = dict(game, won=0.0, bust={"kind": "no all-in before the river", "role": "other"})
    report([("tag", [game, lost]), ("tag", [lost, game])])
    assert "opponent style" not in capsys.readouterr().out
    styled = dict(game, opp_style=dict(opponent_style({"hand_records": []}, 0), hands=10))
    report([("tag", [styled, styled])] * 2)
    assert "opponent style" in capsys.readouterr().out
