# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How far the policy's short-stack preflop play is from the jam/fold equilibrium.

For each depth, every one of the 169 starting-hand classes is put in the two
jam/fold spots (button first to act; big blind facing an all-in) through the
engine and the SDK's `GameState`, and the policy's action probabilities are read
from the bot (no table, no solver, neutral opponent statistics). Reported per
depth, weighted by how often each class is dealt:

- as the button: the share of hands folded, limped, raised short of all in and
  moved all in, next to the equilibrium's all-in share;
- as the big blind: the share of hands that call an all-in, next to the equilibrium's;
- exactly, within the jam/fold game, how much the policy's calling strategy loses
  per hand to a button that best-responds to it, compared with the equilibrium
  (in big blinds); and, when the policy as the button only folds or moves all in,
  the same for its button strategy.

    python sim/pushfold_gap.py --depths 5,8,10,12,15,20,25
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from nlhe.actions import ALLIN, CALL, FOLD  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from training.build_pushfold import exploitability, game_value, pair_counts  # noqa: E402

BB = 10


def _deck(hole, seat):
    """A deck that deals `hole` to `seat` (seat s receives deck[2s] and deck[2s + 1])."""
    others = [c for c in range(52) if c not in hole]
    return list(hole) + others if seat == 0 else others[:2] + list(hole) + others[2:]


def policy_probs(bot, depth, cls, spot):
    """The bot's action probabilities for class `cls` at `depth` bb in `spot` ('jam' or 'call')."""
    combo = C.COMBOS[np.flatnonzero(C.COMBO_CLASS == cls)[0]]
    hole = (int(combo[0]), int(combo[1]))
    seat = 0 if spot == "jam" else 1  # dealer 0 is the button (small blind) heads-up
    deck = _deck(hole, seat)
    stack = int(round(depth * BB))
    hand = Hand([stack, stack], 0, BB // 2, BB, 0, deck, 1)
    if spot == "call":
        if not hand.act(0, "raise", hand.request_state(0)[1]["max_raise"]):
            raise RuntimeError("could not move all in")
    msg = hand.request(seat, request_id="gap")
    state = GameState.from_turn_request(msg, your_seat=seat, dealer_seat=0)
    bot.on_round_start({"state": hand.round_start_state(seat)})
    bot.decide(state)
    return np.asarray(bot.last["probs"], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="5,8,10,12,15,20,25")
    ap.add_argument("--table", default=str(HOLDEM / "bot" / "models" / "pushfold.npz"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from bot import TransformerBot

    data = np.load(args.table)
    eq = data["equity"].astype(np.float64)
    counts = pair_counts()
    w = counts.sum(1) / counts.sum()
    bot = TransformerBot(seed=0, solver=False, summary=False, pushfold_bb=0)
    bot.on_match_start({"game_config": {"small_blind": BB // 2, "big_blind": BB, "ante": 0},
                        "your_seat": 0, "seats": []})
    report = {}
    for depth in [float(d) for d in args.depths.split(",")]:
        i = int(np.argmin(np.abs(data["depths"] - depth)))
        nash_jam, nash_call = data["jam"][i].astype(float), data["call"][i].astype(float)
        sb = np.array([policy_probs(bot, depth, c, "jam") for c in range(169)])
        bb = np.array([policy_probs(bot, depth, c, "call") for c in range(169)])
        p_call = 1.0 - bb[:, FOLD]  # facing an all-in, every non-fold action is a call
        v_nash = game_value(nash_jam, nash_call, eq, counts, depth)
        gain, _ = exploitability(nash_jam, p_call, eq, counts, depth)
        # What a button best-responding to the policy's calls wins beyond the equilibrium value.
        call_loss = game_value(nash_jam, p_call, eq, counts, depth) + gain - v_nash
        shares = {"fold": float(w @ sb[:, FOLD]), "limp": float(w @ sb[:, CALL]),
                  "raise": float(w @ sb[:, 2:5].sum(1)), "all_in": float(w @ sb[:, ALLIN])}
        row = {"button": shares, "button_nash_all_in": float(w @ nash_jam),
               "bb_call": float(w @ p_call), "bb_nash_call": float(w @ nash_call),
               "bb_call_loss_bb": float(call_loss)}
        if shares["limp"] + shares["raise"] < 0.01:
            jam = sb[:, ALLIN] / np.maximum(sb[:, ALLIN] + sb[:, FOLD], 1e-9)
            _, e_bb = exploitability(jam, nash_call, eq, counts, depth)
            best_bb = game_value(jam, nash_call, eq, counts, depth) - e_bb
            row["button_loss_bb"] = float(v_nash - best_bb)
        report[depth] = row
        extra = f", button loses {row['button_loss_bb']:.3f} bb/hand" if "button_loss_bb" in row else ""
        print(f"{depth:5.1f} bb | button: fold {shares['fold']:.0%} limp {shares['limp']:.0%} "
              f"raise {shares['raise']:.0%} all in {shares['all_in']:.0%} (equilibrium all in "
              f"{row['button_nash_all_in']:.0%}) | big blind calls {row['bb_call']:.0%} (equilibrium "
              f"{row['bb_nash_call']:.0%}), loses {call_loss:.3f} bb/hand to a best response{extra}",
              flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
