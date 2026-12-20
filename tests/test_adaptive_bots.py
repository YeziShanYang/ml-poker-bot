# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Adaptive weights for population archetypes and agent bots (ppo.py --adaptive-bots): the
weight function, the moving average, hand balancing toward the faded weights and the
checkpoint round trip."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")

from training.ppo import bot_weights, faded_weights, parse_adaptive, update_balance  # noqa: E402
from training.selfplay import update_bot_ema, update_field_ema  # noqa: E402


def test_faded_weights():
    weights = {"reg": 0.4, "nit": 0.2, "maniac": 0.1, "station": 0.0}
    ema = {"pop_reg": -50.0, "pop_nit": 150.0, "pop_maniac": 600.0, "pop_station": 300.0}
    w = faded_weights(weights, ema, cap=300.0, floor=0.25, prefix="pop_")
    assert w["reg"] == 0.4                         # not beaten: the configured weight
    assert w["nit"] == pytest.approx(0.1)          # beaten by half the cap: half of it
    assert w["maniac"] == pytest.approx(0.025)     # past the cap: the floor
    assert w["station"] == 0.0                     # a zero weight stays zero
    assert faded_weights({"cfr_bot": 1.0}, {}, 300.0, 0.25) == {"cfr_bot": 1.0}  # no result yet
    assert faded_weights(None, ema, 300.0, 0.25) is None


def test_parse_adaptive():
    assert parse_adaptive("300,0.25") == (300.0, 0.25)
    for bad in ("0,0.25", "300,1.5", "300,-0.1"):
        with pytest.raises(ValueError):
            parse_adaptive(bad)


def test_bot_weights_targets_and_draw():
    pop = {"reg": 0.5, "maniac": 0.5}
    agents = {"cfr_bot": 1.0, "sim_bot": 0.5}
    balance = {"pop_reg": 2.0, "sim_bot": 0.5}
    # without --adaptive-bots: the configured weights are the targets, as before
    pop_now, agents_now, targets = bot_weights(pop, agents, balance)
    assert targets == [{"pop_reg": 0.5, "pop_maniac": 0.5}, agents]
    assert pop_now == {"reg": 1.0, "maniac": 0.5} and agents_now == {"cfr_bot": 1.0, "sim_bot": 0.25}
    # with it: faded targets, drawn at the targets times the balance factors
    ema = {"pop_maniac": 300.0, "cfr_bot": 15.0}
    pop_now, agents_now, targets = bot_weights(pop, agents, balance, ema, cap=300.0, floor=0.25)
    assert targets[0] == {"pop_reg": 0.5, "pop_maniac": pytest.approx(0.125)}
    assert targets[1] == {"cfr_bot": pytest.approx(0.95), "sim_bot": 0.5}
    assert pop_now == {"reg": 1.0, "maniac": pytest.approx(0.125)}
    assert agents_now == {"cfr_bot": pytest.approx(0.95), "sim_bot": 0.25}
    assert bot_weights(None, None, {}, {}) == (None, None, [{}, {}])


def test_bot_moving_average():
    names = ["pop_reg", "pop_maniac", "cfr_bot"]
    row = lambda hands, bb: {"hands": hands, "bb_per_100": bb, "se": 1.0}  # noqa: E731
    results = {"pop_reg/hu": row(300, 60.0), "cfr_bot/hu": row(900, 20.0), "pool/hu": row(500, -40.0),
               "field/multi": row(400, 500.0), "self": row(100, 0.0), "seats:pop_reg": row(300, 0.0)}
    ema = update_field_ema({}, results, decay=0.9, names=names)
    assert ema == {"pop_reg": 60.0, "cfr_bot": 20.0}  # only results credited to one named bot
    ema = update_field_ema(ema, {"pop_reg/hu": row(50, 260.0)}, decay=0.9, names=names)
    assert ema["pop_reg"] == pytest.approx(0.9 * 60.0 + 0.1 * 260.0) and ema["cfr_bot"] == 20.0


def test_balance_steers_toward_the_faded_weights():
    """Two agent bots at the same configured weight. The learner beats b by 600 bb/100, so b's
    weight fades to the floor, a quarter of a's, and b's sessions last three times as long.
    Balancing brings b's share of hands to 0.25 / 1.25 = 0.2. A session drawn now is seen in
    the counts for the next 20 iterations, as in test_training_controls."""
    agents = {"a": 1.0, "b": 1.0}
    length = {"a": 1.0, "b": 3.0}
    result = {"a": 0.0, "b": 600.0}
    balance, seat_ema, bot_ema, recent = {}, {}, {}, []
    for _ in range(600):
        _, draw, targets = bot_weights(None, agents, balance, bot_ema, cap=300.0, floor=0.25)
        total = sum(draw.values())
        recent = (recent + [{k: v / total for k, v in draw.items()}])[-20:]
        hands = {k: 400 * length[k] * np.mean([r[k] for r in recent]) for k in agents}
        results = {f"seats:{k}": {"hands": h, "bb_per_100": 0.0} for k, h in hands.items()}
        results.update({f"{k}/hu": {"hands": h, "bb_per_100": result[k]} for k, h in hands.items()})
        balance, seat_ema = update_balance(balance, seat_ema, results, targets)
        bot_ema = update_field_ema(bot_ema, results, names=list(agents))
    assert targets[1] == {"a": 1.0, "b": pytest.approx(0.25)}
    assert hands["b"] / sum(hands.values()) == pytest.approx(0.2, abs=0.03)
    assert balance["b"] < balance["a"]


def test_resume_continues_the_bot_averages(tmp_path):
    out = tmp_path / "run"
    pop = {"reg": 0.5, "maniac": 0.5, "nit": 0.0, "lag": 0.0, "overbettor": 0.0, "station": 0.0, "limper": 0.0}
    cmd = [sys.executable, str(HOLDEM / "training" / "ppo.py"), "--out", str(out), "--snapshot", "1",
           "--workers", "1", "--samples", "200", "--tables", "8", "--p-self", "0", "--p-pool", "0",
           "--p-heads-up", "1", "--population", "--pop-weights", ",".join(f"{k}={w}" for k, w in pop.items()),
           "--adaptive-bots", "--balance-hands"]
    subprocess.run(cmd + ["--iters", "1"], check=True, capture_output=True, timeout=300)
    ck0 = torch.load(out / "checkpoint.pt", map_location="cpu")
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert ck0["iter"] == 0 and ck0["bot_ema"] == pytest.approx(log[0]["bot_ema"], abs=0.05)
    assert log[0]["bot_weights"] == {f"pop_{k}": w for k, w in pop.items()}  # no results yet
    # A random policy loses to both bots, which fades neither, so plant averages that do.
    ck0["bot_ema"] = {"pop_reg": 0.0, "pop_maniac": 600.0}
    ck0["bot_hands"] = {"pop_reg": 5000.0, "pop_maniac": 5000.0}  # past --adaptive-min-hands
    torch.save(ck0, out / "checkpoint.pt")
    subprocess.run(cmd + ["--iters", "2", "--resume", str(out / "checkpoint.pt")], check=True,
                   capture_output=True, timeout=300)
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in log] == [0, 1]
    # the resumed iteration draws with the weights faded by the saved averages ...
    faded = faded_weights(pop, ck0["bot_ema"], 300.0, 0.25, "pop_")
    assert faded["maniac"] == pytest.approx(0.125)
    assert log[1]["bot_weights"] == {f"pop_{k}": pytest.approx(w, abs=1e-4) for k, w in faded.items()}
    # ... and folds its results into them
    ck1 = torch.load(out / "checkpoint.pt", map_location="cpu")
    for name, before in ck0["bot_ema"].items():
        row = log[1]["results"].get(f"{name}/hu")
        kept = 0.97 * ck0["bot_hands"][name]
        after = before if row is None else (before * kept + row["bb_per_100"] * row["hands"]) / (kept + row["hands"])
        assert ck1["bot_ema"][name] == pytest.approx(after)
        assert ck1["bot_hands"][name] == pytest.approx(kept + (row["hands"] if row else 0))


def test_bot_average_weights_results_by_hands():
    row = lambda hands, bb: {"hands": hands, "bb_per_100": bb, "se": 1.0}  # noqa: E731
    ema, hands = update_bot_ema({}, {}, {"pop_lag/hu": row(200, 488.0)}, decay=0.97, names=["pop_lag", "cfr_bot"])
    assert ema == {"pop_lag": 488.0} and hands == {"pop_lag": 200.0}
    # 4,000 later hands at 50 bb/100 outweigh the first 200 hands' 488 almost entirely
    ema, hands = update_bot_ema(ema, hands, {"pop_lag/hu": row(4000, 50.0)}, decay=0.97, names=["pop_lag"])
    assert hands["pop_lag"] == pytest.approx(0.97 * 200 + 4000)
    assert ema["pop_lag"] == pytest.approx((488.0 * 194 + 50.0 * 4000) / 4194)
    assert ema["pop_lag"] < 75


def test_no_fading_before_the_minimum_hands():
    pop = {"lag": 0.25, "reg": 0.35}
    ema, hands = {"pop_lag": 488.0, "pop_reg": 400.0}, {"pop_lag": 200.0, "pop_reg": 2500.0}
    ready = {k: v for k, v in ema.items() if hands[k] >= 2000.0}  # as ppo.py filters before bot_weights
    _, _, targets = bot_weights(pop, None, {}, ready, cap=300.0, floor=0.25)
    assert targets[0]["pop_lag"] == 0.25                      # a thin sample keeps its weight
    assert targets[0]["pop_reg"] == pytest.approx(0.35 * 0.25)  # a real one fades
