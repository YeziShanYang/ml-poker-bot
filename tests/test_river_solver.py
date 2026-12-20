# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Tests for the heads-up river subgame solver (bot/nlhe/river_solver.py)."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "bot")))

from nlhe import cards, evaluator  # noqa: E402
from nlhe import river_solver as rs  # noqa: E402

P = cards.parse
TOY_BOARD = [P(c) for c in ("Kh", "Qd", "7c", "4s", "2h")]  # no straight or flush possible


def combo(a, b):
    return int(cards.COMBO_INDEX[P(a), P(b)])


def mass_freq(strategy_row, combos, weights):
    w = weights[combos]
    return float((w * strategy_row[combos]).sum() / w.sum())


# ------------------------------------------------------------------ polarized toy game

NUTS = [combo("Kc", "Kd"), combo("Kc", "Ks"), combo("Kd", "Ks")]  # set of kings
AIR = [combo("6" + x, "5" + y) for x in "cdhs" for y in "cdhs" if x != y]  # king high
CATCHERS = [combo("Q" + x, "J" + y) for x in "chs" for y in "cdhs"]  # pair of queens


def toy_ranges():
    r = np.zeros((2, cards.N_COMBOS))
    r[0, NUTS] = 1.0
    r[0, AIR] = 6.0 / len(AIR)  # more air than the equilibrium bluffs need
    r[1, CATCHERS] = 1.0
    return r


def solve_toy(bet, ranges=None, iterations=1000, **kw):
    """Player 0 checks (showdown) or bets `bet` into 100; player 1 folds or calls."""
    strengths = evaluator.combo_values(TOY_BOARD)
    ranges = toy_ranges() if ranges is None else ranges
    return rs.solve_river(
        strengths, ranges, actor=0, pot=100, bets=(0, 0), stacks=(bet, bet),
        raises_so_far=0, bet_fractions=(bet / 100.0,), max_raises=1,
        opponent_checked=True, iterations=iterations, time_limit_s=None, **kw)


def test_toy_hands_are_polarized():
    s = evaluator.combo_values(TOY_BOARD)
    assert s[NUTS].min() > s[CATCHERS].max()
    assert s[CATCHERS].min() > s[AIR].max()


@pytest.mark.parametrize("bet", [100, 50])
def test_polarized_toy_game_matches_theory(bet):
    r = toy_ranges()
    res = solve_toy(bet)
    assert res.actions == [("check", 0), ("raise", bet)]
    nut_bets = mass_freq(res.strategy[1], NUTS, r[0])
    bluffs = float((r[0, AIR] * res.strategy[1, AIR]).sum())
    value = float((r[0, NUTS] * res.strategy[1, NUTS]).sum())
    actor, actions, reply = res.strategy_after([1])
    assert actor == 1 and actions == [("fold", 0), ("call", bet)]
    call = mass_freq(reply[1], CATCHERS, r[1])

    assert nut_bets > 0.99
    assert bluffs / (bluffs + value) == pytest.approx(bet / (100.0 + 2 * bet), abs=0.01)
    assert call == pytest.approx(100.0 / (100.0 + bet), abs=0.02)
    assert res.exploitability_frac < 0.005
    assert res.value.sum() == pytest.approx(100.0, abs=1e-3)


# ------------------------------------------------------------------------ card removal


def brute_sums(strengths, opp):
    compat = np.zeros(cards.N_COMBOS)
    equity = np.zeros(cards.N_COMBOS)
    support = np.nonzero(opp)[0]
    for h in np.nonzero(strengths >= 0)[0]:
        a, b = cards.COMBOS[h]
        for j in support:
            if a in cards.COMBOS[j] or b in cards.COMBOS[j]:
                continue
            compat[h] += opp[j]
            if strengths[h] > strengths[j]:
                equity[h] += opp[j]
            elif strengths[h] == strengths[j]:
                equity[h] += 0.5 * opp[j]
    return compat, equity


def hand_picked_range():
    """Overlapping combos with shared cards and exact ties (same ranks, other suits)."""
    board = [P(c) for c in ("Ts", "9s", "5d", "3c", "2h")]
    picks = ["AsKs", "AhKd", "AcKc", "AdKh", "KsKd", "KhKc", "QsJs", "QdJh", "8s7s", "8d7d",
             "8h7c", "As4s", "Ad4c", "AhAs", "Tc9c", "Td5h", "6h4h", "6c4d", "JcJd", "Ac2c"]
    opp = np.zeros(cards.N_COMBOS)
    rng = np.random.default_rng(3)
    for text in picks:
        opp[combo(text[:2], text[2:])] = rng.uniform(0.2, 1.0)
    return evaluator.combo_values(board), opp


def test_card_removal_sums_match_brute_force():
    strengths, opp = hand_picked_range()
    compat, equity = rs.matchup_sums(strengths, opp)
    bc, be = brute_sums(strengths, opp)
    np.testing.assert_allclose(compat, bc, atol=1e-9)
    np.testing.assert_allclose(equity, be, atol=1e-9)


@pytest.mark.parametrize("outcome,added", [
    ("showdown", (40.0, 40.0)),
    ("showdown", (75.0, 30.0)),   # the opponent called all-in for less, net of refund
    ("fold", (25.0, 75.0)),
    ("opp_fold", (60.0, 20.0)),
])
def test_terminal_values_match_brute_force(outcome, added):
    strengths, opp = hand_picked_range()
    pot = 90.0
    d_self, d_opp = added
    got = rs.terminal_values(strengths, opp, pot, added, outcome)
    want = np.zeros(cards.N_COMBOS)
    support = np.nonzero(opp)[0]
    for h in np.nonzero(strengths >= 0)[0]:
        a, b = cards.COMBOS[h]
        for j in support:
            if a in cards.COMBOS[j] or b in cards.COMBOS[j]:
                continue
            if outcome == "fold":
                pay = -d_self
            elif outcome == "opp_fold":
                pay = pot + d_opp
            elif strengths[h] > strengths[j]:
                pay = pot + d_opp
            elif strengths[h] < strengths[j]:
                pay = -d_self
            else:
                pay = 0.5 * (pot + d_opp - d_self)
            want[h] += opp[j] * pay
    np.testing.assert_allclose(got, want, atol=1e-7)


def test_solved_values_match_brute_force_tree_walk():
    """Range EVs from the vectorized passes equal a pair-by-pair walk of the tree."""
    rng = np.random.default_rng(11)
    board = [int(c) for c in rng.choice(52, 5, replace=False)]
    strengths = evaluator.combo_values(board)
    live = np.nonzero(strengths >= 0)[0]
    ranges = np.zeros((2, cards.N_COMBOS))
    for p in (0, 1):
        pick = rng.choice(live, 14, replace=False)
        ranges[p, pick] = rng.uniform(0.1, 1.0, size=14)
    res = rs.solve_river(strengths, ranges, actor=1, pot=60, bets=(30, 0), stacks=(120, 150),
                         raises_so_far=1, min_raise_increment=30, iterations=60,
                         time_limit_s=None, dtype=np.float64)
    solver = res.solver
    sig = solver.average_sigmas()
    strat = {i: solver.node_strategy(i, sig) for i, nd in enumerate(solver.nodes)
             if nd["kind"] == rs.DECISION}

    def value0(node_id, i, j):
        nd = solver.nodes[node_id]
        if nd["kind"] == rs.DECISION:
            hand = i if nd["actor"] == 0 else j
            return sum(strat[node_id][k, hand] * value0(c, i, j)
                       for k, c in enumerate(nd["children"]))
        d0, d1 = nd["added"]
        if nd["kind"] == rs.FOLD_NODE:
            return -d0 if nd["folder"] == 0 else res.pot + d1
        if strengths[i] > strengths[j]:
            return res.pot + d1
        if strengths[i] < strengths[j]:
            return -d0
        return 0.5 * (res.pot + d1 - d0)

    total = weight = 0.0
    for i in np.nonzero(ranges[0])[0]:
        for j in np.nonzero(ranges[1])[0]:
            if set(cards.COMBOS[i]) & set(cards.COMBOS[j]):
                continue
            w = ranges[0, i] * ranges[1, j]
            total += w * value0(0, i, j)
            weight += w
    assert res.value[0] == pytest.approx(total / weight, abs=1e-6)
    assert res.value.sum() == pytest.approx(res.pot, abs=1e-6)


# ------------------------------------------------------------------ general convergence


def random_spot(seed, density=0.6):
    rng = np.random.default_rng(seed)
    board = [int(c) for c in rng.choice(52, 5, replace=False)]
    strengths = evaluator.combo_values(board)
    ranges = rng.uniform(0.0, 1.0, size=(2, cards.N_COMBOS))
    ranges *= rng.uniform(size=(2, cards.N_COMBOS)) < density
    ranges[:, strengths < 0] = 0.0
    return strengths, ranges


@pytest.mark.parametrize("seed,kw", [
    (1, dict(actor=0, pot=100, bets=(0, 0), stacks=(300, 300), raises_so_far=0)),
    (2, dict(actor=1, pot=150, bets=(50, 0), stacks=(400, 450), raises_so_far=1,
             min_raise_increment=50)),
    (3, dict(actor=1, pot=80, bets=(0, 0), stacks=(500, 900), raises_so_far=0,
             opponent_checked=True)),
])
def test_random_spots_converge(seed, kw):
    strengths, ranges = random_spot(seed)
    res = rs.solve_river(strengths, ranges, bet_fractions=(0.5, 1.0), max_raises=3,
                         iterations=300, time_limit_s=None, **kw)
    print("seed %d: %d iterations, %.3f s, exploitability %.3f%% of pot"
          % (seed, res.iterations, res.elapsed_s, 100 * res.exploitability_frac))
    assert res.exploitability_frac < 0.01
    assert res.value.sum() == pytest.approx(kw["pot"], rel=1e-4)
    assert np.allclose(res.strategy.sum(axis=0), 1.0, atol=1e-5)
    held = ranges[res.actor] > 0
    assert np.all(np.isfinite(res.ev[:, held]))


def test_exploitability_function_matches_result():
    strengths, ranges = random_spot(5)
    res = rs.solve_river(strengths, ranges, actor=0, pot=100, bets=(0, 0), stacks=(200, 200),
                         iterations=50, time_limit_s=None)
    report = rs.exploitability(res)
    assert report["exploitability"] == pytest.approx(res.exploitability, rel=1e-6)
    assert report["exploitability_frac"] == pytest.approx(res.exploitability_frac, rel=1e-6)
    assert report["nash_conv"] >= -1e-3
    assert np.all(report["br_value"] >= report["ev"] - 1e-3)


# ------------------------------------------------------------------------------ timing


def test_full_range_timing():
    rng = np.random.default_rng(0)
    board = [int(c) for c in rng.choice(52, 5, replace=False)]
    strengths = evaluator.combo_values(board)
    ranges = np.where(strengths >= 0, 1.0, 0.0)[None].repeat(2, axis=0)
    kw = dict(actor=0, pot=100, bets=(0, 0), stacks=(1000, 1000), raises_so_far=0,
              bet_fractions=(0.5, 1.0), max_raises=3)
    rs.solve_river(strengths, ranges, iterations=5, time_limit_s=None, **kw)  # warm up
    t0 = time.perf_counter()
    res = rs.solve_river(strengths, ranges, iterations=300, time_limit_s=None, **kw)
    elapsed = time.perf_counter() - t0
    print("full ranges (%d combos), %d nodes: %d iterations in %.3f s, exploitability %.3f%% of pot"
          % (res.solver.n, len(res.solver.nodes), res.iterations, elapsed,
             100 * res.exploitability_frac))
    capped = rs.solve_river(strengths, ranges, **kw)  # default iterations and 0.4 s limit
    print("default settings: %d iterations in %.3f s, exploitability %.3f%% of pot"
          % (capped.iterations, capped.elapsed_s, 100 * capped.exploitability_frac))
    assert elapsed < 3.0
    assert capped.elapsed_s < 1.0
    assert res.exploitability_frac < 0.005


# ----------------------------------------------------------------------------- legality


def walk_and_check(nodes, node_id, root_inc, inc, raises, max_raises):
    nd = nodes[node_id]
    if nd["kind"] != rs.DECISION:
        return
    a = nd["actor"]
    o = 1 - a
    bets, stacks = nd["bets"], nd["stacks"]
    to_call = bets[o] - bets[a]
    kinds = [k for k, _ in nd["actions"]]
    assert to_call >= 0
    assert ("fold" in kinds) == (to_call > 0)
    assert ("check" in kinds) == (to_call == 0)
    assert ("call" in kinds) == (to_call > 0)
    raise_amounts = [x for k, x in nd["actions"] if k == "raise"]
    if raise_amounts:
        assert raises < max_raises
        assert stacks[a] > to_call and stacks[o] > 0
    assert raise_amounts == sorted(set(raise_amounts))
    all_in = bets[a] + stacks[a]
    min_legal = min(bets[o] + inc, all_in)
    for x in raise_amounts:
        assert x <= all_in + 1e-9
        assert x >= min_legal - 1e-9
        assert x > bets[o]
    for (kind, amount), child in zip(nd["actions"], nd["children"]):
        if kind == "call":
            assert amount == min(to_call, stacks[a])
        if kind == "raise":
            raised_to = nodes[child]["bets"][a]  # may be the opponent's all-in, below `amount`
            walk_and_check(nodes, child, root_inc, max(inc, raised_to - bets[o]),
                           raises + 1, max_raises)
        else:
            walk_and_check(nodes, child, root_inc, inc, raises, max_raises)


@pytest.mark.parametrize("seed", range(40))
def test_action_legality(seed):
    rng = np.random.default_rng(100 + seed)
    pot = float(rng.integers(20, 400))
    stacks = [float(rng.integers(0, 800)), float(rng.integers(0, 800))]
    actor = int(rng.integers(2))
    bets = [0.0, 0.0]
    raises = 0
    if rng.uniform() < 0.5 and stacks[1 - actor] > 0:
        b = float(min(rng.integers(5, 200), stacks[1 - actor]))
        bets[1 - actor] = b
        stacks[1 - actor] -= b
        pot += b
        raises = 1
    inc = max(bets[1 - actor], 2.0)
    fracs = tuple(sorted(rng.choice([0.25, 0.33, 0.5, 0.75, 1.0, 1.5, 2.0], 2, replace=False)))
    max_raises = int(rng.integers(1, 5))
    nodes = rs.build_tree(actor, pot, bets, stacks, raises, bool(rng.integers(2)) and raises == 0,
                          fracs, max_raises, min_raise_increment=inc)
    walk_and_check(nodes, 0, inc, inc, raises, max_raises)
    for nd in nodes:
        if nd["kind"] == rs.SHOWDOWN:
            assert nd["bets"][0] == nd["bets"][1]


def test_short_opponent_all_in_descriptor_is_a_legal_raise():
    """Opponent has 10 behind after betting 100: the tree raises to their all-in (110),
    but a legal NLHE raise must reach 200, so the descriptor says 200."""
    nodes = rs.build_tree(actor=0, pot=200, bets=(0, 100), stacks=(1000, 10),
                          raises_so_far=1, min_raise_increment=100)
    root = nodes[0]
    assert root["actions"] == [("fold", 0), ("call", 100), ("raise", 200)]
    assert nodes[root["children"][2]]["bets"] == (110.0, 100.0)


def test_call_all_in_for_less_refunds_the_excess():
    nodes = rs.build_tree(actor=0, pot=300, bets=(0, 200), stacks=(80, 500), raises_so_far=1)
    root = nodes[0]
    assert root["actions"] == [("fold", 0), ("call", 80)]
    show = nodes[root["children"][1]]
    assert show["bets"] == (80.0, 80.0)
    assert show["added"] == (80.0, -120.0)


# ---------------------------------------------------------------- opponent modeling (RNR)


def test_exploit_weight_zero_equals_plain_solve():
    strengths, ranges = random_spot(7)
    kw = dict(actor=0, pot=100, bets=(0, 0), stacks=(300, 300), iterations=80,
              time_limit_s=None)
    plain = rs.solve_river(strengths, ranges, **kw)
    zero = rs.solve_river(strengths, ranges, exploit_player=1,
                          opponent_bias={"fold": -0.3, "passive": 0.2, "aggressive": 0.6},
                          exploit_weight=0.0, **kw)
    np.testing.assert_array_equal(plain.strategy, zero.strategy)
    np.testing.assert_array_equal(plain.ev, zero.ev)
    assert plain.exploitability == zero.exploitability
    assert zero.hero == 0 and zero.hero_ev_vs_model == pytest.approx(plain.value[0])


def test_biased_opponent_shifts_bluffing():
    r = toy_ranges()
    eq = solve_toy(100)
    calls = solve_toy(100, exploit_player=1, opponent_bias={"passive": 1.5}, exploit_weight=0.8)
    folds = solve_toy(100, exploit_player=1, opponent_bias={"fold": 1.5}, exploit_weight=0.8)

    def freqs(res):
        return mass_freq(res.strategy[1], AIR, r[0]), mass_freq(res.strategy[1], NUTS, r[0])

    eq_bluff, eq_value = freqs(eq)
    bluff, value = freqs(calls)
    assert bluff < eq_bluff - 0.15
    assert value >= eq_value - 0.01  # nut hands already bet every time
    bluff, value = freqs(folds)
    assert bluff > eq_bluff + 0.15
    assert value >= eq_value - 0.01
    assert calls.hero_ev_vs_model > calls.hero_equilibrium_ev
    assert folds.hero_ev_vs_model > folds.hero_equilibrium_ev


def test_calling_station_gets_thin_value_bets():
    """Add a thin-value class (pair of sevens) that beats the opponent's weak catchers
    (threes) but not the strong ones (queens). At equilibrium it checks; against an
    opponent biased toward calling it bets."""
    medium = [combo("7" + x, "6" + y) for x in "dhs" for y in "cdhs"]
    air = [combo("9" + x, "8" + y) for x in "cdhs" for y in "cdhs" if x != y]
    weak = [combo("3" + x, "3" + y) for i, x in enumerate("cdhs") for y in "cdhs"[i + 1:]]
    r = np.zeros((2, cards.N_COMBOS))
    r[0, NUTS] = 1.0
    r[0, medium] = 4.0 / len(medium)
    r[0, air] = 6.0 / len(air)
    r[1, CATCHERS] = 3.0 / len(CATCHERS)
    r[1, weak] = 7.0 / len(weak)
    eq = solve_toy(100, ranges=r, iterations=1500)
    calls = solve_toy(100, ranges=r, iterations=1500, exploit_player=1,
                      opponent_bias={"passive": 1.5}, exploit_weight=0.8)
    assert mass_freq(eq.strategy[1], medium, r[0]) < 0.05
    assert mass_freq(calls.strategy[1], medium, r[0]) > 0.9
    assert mass_freq(calls.strategy[1], air, r[0]) < mass_freq(eq.strategy[1], air, r[0]) - 0.15


@pytest.mark.parametrize("bias", [{"passive": 1.5}, {"fold": 1.5}])
def test_hero_exploitability_grows_with_weight(bias):
    expl = []
    for p in (0.0, 0.3, 0.6, 0.9):
        res = solve_toy(100, exploit_player=1, opponent_bias=bias, exploit_weight=p)
        expl.append(res.hero_exploitability_frac)
        assert res.hero_ev_vs_best_response <= res.hero_ev_vs_model + 1e-3
    print("bias %s: hero exploitability by weight %s" % (bias, ["%.4f" % e for e in expl]))
    for lo, hi in zip(expl, expl[1:]):
        assert hi >= lo - 0.002
    assert expl[1] < 0.01  # p = 0.3 stays close to the equilibrium
    assert expl[3] > expl[0] + 0.05
