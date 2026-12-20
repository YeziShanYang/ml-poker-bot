# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Training population (field/population.py): legal play, sane frequencies, size-aware calls,
and the rollout options that use it (learner views of opponent tendencies, extreme tilts)."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from field.population import ARCHETYPES, PopBot, sample_params, with_params  # noqa: E402
from nlhe import features as F  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from nlhe.obs import observe  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from sim.chipzen6 import engine_events, hand_counts, rates  # noqa: E402
from sim.harness import play_match  # noqa: E402


def _table(archetypes, seed, hands=60):
    rng = np.random.default_rng(seed)
    bots = [PopBot(sample_params(rng, a), seed=seed * 10 + i, archetype=a) for i, a in enumerate(archetypes)]
    for b in bots:
        b.on_match_start({"game_config": {"big_blind": 10}})
    return play_match(bots, seed=seed, starting_stack=1000, max_hands=hands, record=True)


def test_every_archetype_plays_legally_heads_up_and_six_max():
    for i, a in enumerate(ARCHETYPES):
        for lineup in ([a, ARCHETYPES[(i + 1) % len(ARCHETYPES)]], [a] + list(ARCHETYPES[:5])):
            m = _table(lineup, seed=i)
            assert not any(m["errors"]), (lineup, m["errors"])
            assert m["hands"] > 0


def test_nits_play_few_hands_and_stations_many():
    counts = defaultdict(lambda: defaultdict(int))
    for seed in range(6):
        lineup = ["nit", "nit", "station", "station", "reg", "lag"]
        m = _table(lineup, seed=100 + seed, hands=80)
        for r in m["hand_records"]:
            start = {s: x for s, x in enumerate(r["start"]) if x > 0}
            hand_counts(engine_events(r["history"]), start, counts, lineup)
    assert rates(counts["nit"])["vpip"] < 20
    assert rates(counts["station"])["vpip"] > 45
    assert rates(counts["station"])["fold_bet"] < rates(counts["nit"])["fold_bet"]


def _river_facing(bet):
    """Heads-up river decision for the button (seat 0, JJ under a queen) facing `bet` from the big blind."""
    deck = list(range(52))
    # seat s holds deck[2s], deck[2s + 1]; the board follows: 3c 7d 9h Qs 4c
    from nlhe import cards as C
    want = ["Jh", "Js", "2c", "2d", "3c", "7d", "9h", "Qs", "4c"]
    order = [C.parse(c) for c in want]
    deck = order + [c for c in deck if c not in order]
    hand = Hand([1000, 1000], 0, 5, 10, 0, deck, 1)
    assert hand.act(0, "call", 0)
    assert hand.act(1, "check", 0)
    for _ in range(2):  # check the flop and the turn
        assert hand.act(hand.actor, "check", 0)
        assert hand.act(hand.actor, "check", 0)
    assert hand.actor == 1 and hand.act(1, "raise", bet)
    assert hand.actor == 0
    msg = hand.request(0, request_id="t")
    return GameState.from_turn_request(msg, your_seat=hand.actor, dealer_seat=hand.dealer)


def test_calls_shrink_as_the_bet_grows():
    bot = with_params(PopBot(sample_params(np.random.default_rng(0), "reg"), seed=0, archetype="reg"),
                      trap=0.0, bluff=0.0)
    calls = {}
    for bet in (10, 900):
        n = 0
        for k in range(30):
            bot.rng.seed(k)
            bot._hand = None
            n += bot.decide(_river_facing(bet)).action in ("call", "raise")
        calls[bet] = n
    assert calls[900] < calls[10]


def test_learner_views_of_tendencies():
    from training.selfplay import learner_view, sample_tilt
    hand = Hand([1000] * 3, 0, 5, 10, 0, list(range(52)), 1)
    msg = hand.request(hand.actor, request_id="t")
    o = observe(GameState.from_turn_request(msg, your_seat=hand.actor, dealer_seat=hand.dealer), 10)
    tracker = Tracker()
    for _ in range(20):
        tracker.update([{"seat": 1, "action": "post_small_blind", "amount": 5, "phase": "preflop"},
                        {"seat": 2, "action": "post_big_blind", "amount": 10, "phase": "preflop"},
                        {"seat": 0, "action": "raise", "amount": 30, "phase": "preflop"},
                        {"seat": 1, "action": "fold", "amount": 0, "phase": "preflop"},
                        {"seat": 2, "action": "fold", "amount": 0, "phase": "preflop"}])
    mean, seats = learner_view(tracker, o, None)
    assert np.allclose(mean, tracker.features([s for s in o.active if s != o.seat]))
    mean, seats = learner_view(tracker, o, "drop")
    assert seats is None and np.allclose(mean, F.DEFAULT_OPPONENT)
    noisy, seats_n = learner_view(tracker, o, {s: np.full(5, 2.0) for s in range(3)})
    _, seats_t = learner_view(tracker, o, None)
    for s in seats_t:
        assert np.all(seats_n[s][:5] > seats_t[s][:5]) and np.allclose(seats_n[s][5:], seats_t[s][5:])
    rng = np.random.default_rng(0)
    folds = [sample_tilt(rng, extreme=1.0)[0] for _ in range(200)]
    assert max(folds) > 2.5 and min(folds) < -2.5


def test_sessions_persist_across_rollouts_and_freezeout_blinds_rise():
    from training import selfplay as SP
    weights = (HOLDEM / "bot" / "models" / "policy.npz").read_bytes()
    cfg = {"tables": 6, "p_self": 0.5, "p_pool": 0.0, "p_heads_up": 1.0, "population": True,
           "persist": True, "freezeout": 1.0, "freezeout_level_hands": 2}
    SP._PERSISTED.clear()
    SP.rollout((weights, [], 1, 150, cfg))
    first = list(SP._PERSISTED["sessions"])
    depth = [s.hand_number for s in first]
    SP.rollout((weights, [], 2, 150, cfg))
    second = SP._PERSISTED["sessions"]
    kept = [i for i, s in enumerate(second) if s is first[i]]
    assert kept, "no table survived into the next call"
    assert all(second[i].hand_number >= depth[i] for i in kept)
    deep = max(second, key=lambda s: s.hand_number)
    assert deep.freezeout and deep.bb > cfg.get("big_blind", 10) and len(set(deep.stacks)) > 1
    SP._PERSISTED.clear()
