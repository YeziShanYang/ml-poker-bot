# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""train_range.py: the session number and opponent name that `range_records` stores, the
generation config flags, and the slice selection of the report, on tiny inputs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe.features import F_ACTION, MAX_ACTIONS  # noqa: E402
from training import train_range as TR  # noqa: E402


def _ns(**kw):
    base = dict(format="both", population=False, pop_weights=None, agent_bots=None, agent_share=0.0,
                mix_pool=None, tilt_extreme=None, freezeout=None, freezeout_level_hands=None,
                deep_share=None, p_self=None, p_pool=None, p_six=None, tables=None, policy_range_model=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_default_cfg_is_unchanged_and_flags_build_the_training_mix():
    cfg = TR.build_cfg(_ns())
    assert (cfg["tables"], cfg["p_self"], cfg["p_pool"], cfg["p_heads_up"]) == (160, 0.3, 0.5, 0.6)
    assert cfg["session_hands"] == (40, 200) and "population" not in cfg and "p_six" not in cfg
    hu = TR.build_cfg(_ns(format="hu"))
    assert hu["p_heads_up"] == 1.0 and "p_six" not in hu
    six = TR.build_cfg(_ns(format="6max", population=True, pop_weights="nit=0.3,reg=0.2",
                           agent_bots="ehs_bot,sim_bot=0.5", agent_share=0.3, mix_pool=0.3, freezeout=0.6,
                           p_self=0.35, p_pool=0.3, tilt_extreme=0.25, deep_share=0.5))
    assert six["p_heads_up"] == 0.0 and six["p_six"] == 0.7 and six["population"]
    assert six["pop_weights"] == {"nit": 0.3, "reg": 0.2}
    assert six["agent_bots"] == {"ehs_bot": 1.0, "sim_bot": 0.5} and six["agent_share"] == 0.3
    assert (six["mix_pool"], six["freezeout"], six["p_self"], six["tilt_extreme"], six["deep_share"]) == \
        (0.3, 0.6, 0.35, 0.25, 0.5)
    with pytest.raises(SystemExit):
        TR.build_cfg(_ns(agent_bots="ehs_bot"))  # needs --population


def test_range_records_store_hand_number_and_opponent_name():
    from training import selfplay as SP
    weights = (HOLDEM / "bot" / "models" / "policy.npz").read_bytes()
    cfg = {"tables": 4, "p_self": 0.0, "p_pool": 0.0, "p_heads_up": 1.0, "population": True,
           "record_range": True, "session_hands": (6, 10), "agent_bots": {"ehs_bot": 1.0},
           "agent_share": 0.5, "pop_weights": {"nit": 1.0}}
    rows = SP.rollout((weights, [], 3, 120, cfg))[0]["range"]
    assert rows["hand_number"].min() >= 1 and rows["hand_number"].max() > 1
    assert rows["hand_number"].dtype.kind == "i"
    found = set(str(x) for x in np.unique(rows["opp_name"]))
    assert "ehs_bot" in found and all(x == "ehs_bot" or x.startswith("pop_") for x in found)
    data, names = TR.encode_names(dict(rows))
    assert "opp_name" not in data and data["opp_name_code"].dtype == np.int16
    assert np.array_equal(np.array(names)[data["opp_name_code"]], rows["opp_name"])


def _synthetic():
    """Seven rows; each action token: street one-hot at 6-9, code at 10-15, size at 16."""
    n = 7
    act = np.zeros((n, MAX_ACTIONS, F_ACTION), np.float16)
    flags = np.zeros((n, MAX_ACTIONS), bool)

    def tok(r, i, street, code, size, mine):
        act[r, i, 6 + street] = 1
        act[r, i, 10 + code] = 1
        act[r, i, 16] = min(6.0, size) / 2.0
        flags[r, i] = mine

    # 0: opponent bets 1.5x pot on the flop. 1: bets 0.5x pot. 2: bets 2x then calls (last action is a call).
    tok(0, 0, 1, 5, 1.5, True)
    tok(1, 0, 1, 5, 0.5, True)
    tok(2, 0, 1, 5, 2.0, True)
    tok(2, 1, 1, 4, 0.0, True)
    # 3: 3-bet pot preflop (two raises, the second by the target), preflop decision.
    tok(3, 0, 0, 5, 2.0, False)
    tok(3, 1, 0, 5, 3.0, True)
    # 4: the same pot, decision on the turn; the target last bet on the flop, nothing yet this street.
    tok(4, 0, 0, 5, 2.0, False)
    tok(4, 1, 0, 5, 3.0, True)
    tok(4, 2, 1, 5, 1.0, True)
    # 5, 6: no actions of the target.
    data = {"actions": act, "target_flags": flags,
            "street": np.array([1, 1, 1, 0, 2, 3, 0]),
            "n_opponents": np.array([1, 1, 2, 1, 3, 1, 1]),
            "hand_number": np.array([5, 60, 19, 50, 20, 49, -1]),
            "opp_name_code": np.array([0, 1, 2, 2, 3, 0, 0]),
            "site": np.array([-1, -1, -1, -1, -1, -1, 4])}  # the last row is a real hand
    return data, ["L", "pop_nit", "exploit_bot", "pool"]


def test_slice_selection():
    data, names = _synthetic()
    idx = np.arange(7)
    last_bet, size, pf = TR.action_facts(data, idx)
    assert list(last_bet) == [True, True, False, True, False, False, False]
    assert pf.tolist() == [0, 0, 0, 2, 2, 0, 0]
    m = TR.slice_masks(data, idx, names)
    sel = lambda k: np.flatnonzero(m[k]).tolist()  # noqa: E731
    assert sel("large bet (>= 1x pot) this street") == [0, 3]
    assert sel("3-bet+ pot (2+ preflop raises)") == [3, 4]
    assert sel("3-bet+ pot, preflop") == [3] and sel("3-bet+ pot, postflop") == [4]
    assert sel("multiway (2+ opponents)") == [2, 4]
    assert sel("late session (hand 50+)") == [1, 3]
    assert sel("early session (hand < 20)") == [0, 2]  # row 6 has no session number
    assert sel("street: flop") == [0, 1, 2]
    assert sel("opponent: policy copy") == [0, 5]
    assert sel("opponent: population nit") == [1] and sel("opponent: exploit_bot") == [2, 3]
    assert sel("opponent: checkpoint") == [4]
    assert 6 not in sel("all")  # real-hand rows never enter the report
