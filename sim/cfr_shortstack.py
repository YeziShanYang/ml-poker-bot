# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""cfr_bot's preflop play at short stacks, next to the jam/fold equilibrium.

For each depth, every one of the 169 starting-hand classes is dealt into two heads-up
spots through the engine and the SDK's `GameState`, with both stacks at that depth:

- the button (small blind) first to act: the share of hands it folds, limps, raises
  short of all in and moves all in;
- the big blind facing a small-blind all-in: the share of hands it calls.

Shares are weighted by how often each class is dealt. `--bot cfr_bot` plays the
blueprint nearest each depth, `cfr_bot100` its 100 bb blueprint at every depth (as it
played before the other depths); both read the blueprint data from $CFR_BOT_DATA or
field/cfr_data ($CFR_BOT100_DATA, when set, for cfr_bot100). For these two the probabilities are the blueprint's own
(`CfrBot.action_probs`); other bots, such as the styled ones (`x:cfr_punisher`), are
sampled with `--samples` decisions per class.

The jam/fold equilibrium from `bot/models/pushfold.npz` is printed next to each share
as a reference point (the bot plays the full game, with limps and small raises). Also
reported: how much the big blind's calling strategy loses per hand to a button that
best-responds to it within the jam/fold game, beyond the equilibrium value (in big
blinds), and the hand classes where the bot's calls and all-ins differ from the
equilibrium's.

    python sim/cfr_shortstack.py --depths 10,15,20,30 --out new.json
    python sim/cfr_shortstack.py --bot cfr_bot100 --out old.json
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
from nlhe.engine import Hand  # noqa: E402
from training.build_pushfold import exploitability, game_value, pair_counts  # noqa: E402

BB = 10
KINDS = ("fold", "call", "raise", "all_in")
FOLD, CALL, RAISE, ALLIN = range(4)
NAMES = [C.class_name(k) for k in range(169)]


def spot_state(cls, depth, spot):
    """The SDK state for one class of `cls` in `spot` ('button' or 'call') at `depth` bb, and
    the round-start message for the seat."""
    combo = C.COMBOS[np.flatnonzero(C.COMBO_CLASS == cls)[0]]
    hole = [int(combo[0]), int(combo[1])]
    seat = 0 if spot == "button" else 1  # dealer 0 is the button (small blind) heads-up
    others = [c for c in range(52) if c not in hole]
    deck = hole + others if seat == 0 else others[:2] + hole + others[2:]
    stack = int(round(depth * BB))
    hand = Hand([stack, stack], 0, BB // 2, BB, 0, deck, 1)
    if spot == "call" and not hand.act(0, "raise", hand.request_state(0)[1]["max_raise"]):
        raise RuntimeError("could not move all in")
    msg = hand.request(seat, request_id="shortstack")
    return GameState.from_turn_request(msg, your_seat=seat, dealer_seat=0), hand.round_start_state(seat)


def action_kind(action, state):
    if action.action == "fold":
        return FOLD
    if action.action in ("check", "call"):
        return CALL
    return ALLIN if action.amount >= state.max_raise else RAISE


def probs(bot, state, round_start, samples):
    """(fold, check/call, raise short of all in, all in) probabilities of one decision: the
    blueprint's own when `samples` is 0 (falling back to 64 samples off the blueprint)."""
    out = np.zeros(4)
    got = bot.action_probs(state) if samples == 0 else None
    if got is not None:
        for action, p in got:
            out[action_kind(action, state)] += p
        return out
    n = samples or 64
    for _ in range(n):
        if hasattr(bot, "on_round_start"):
            bot.on_round_start({"state": round_start})
        out[action_kind(bot.decide(state), state)] += 1.0 / n
    return out


def make_bot(name, seed=0):
    """(bot, whether its blueprint probabilities are its real ones). A styled bot reweights
    the blueprint after `action_probs`, so it is sampled instead."""
    from field import cfr_bot, cfr_bot100
    if name in ("cfr_bot", "x:cfr_bot"):
        return cfr_bot.make(seed=seed, search=False), True
    if name in ("cfr_bot100", "x:cfr_bot100"):
        return cfr_bot100.make(seed=seed, search=False), True
    from field.styles import make
    bot = make(name, seed)
    return bot, type(bot) is cfr_bot.CfrBot


def class_list(mask, order, limit=14):
    names = [NAMES[k] for k in order if mask[k]]
    more = f" (+{len(names) - limit} more)" if len(names) > limit else ""
    return (", ".join(names[:limit]) + more) if names else "-"


def measure(bot, depth, table, samples):
    i = int(np.argmin(np.abs(table["depths"] - depth)))
    nash_jam, nash_call = table["jam"][i].astype(float), table["call"][i].astype(float)
    eq = table["equity"].astype(np.float64)
    counts = pair_counts()
    w = counts.sum(1) / counts.sum()
    sb = np.array([probs(bot, *spot_state(c, depth, "button"), samples) for c in range(169)])
    bb = np.array([probs(bot, *spot_state(c, depth, "call"), samples) for c in range(169)])
    p_call = 1.0 - bb[:, FOLD]
    v_nash = game_value(nash_jam, nash_call, eq, counts, depth)
    gain, _ = exploitability(nash_jam, p_call, eq, counts, depth)
    call_loss = game_value(nash_jam, p_call, eq, counts, depth) + gain - v_nash
    strength = np.argsort(-eq @ w)  # classes from strongest (equity against a random class)
    row = {"depth": depth, "button": {k: float(w @ sb[:, j]) for j, k in enumerate(KINDS)},
           "button_nash_all_in": float(w @ nash_jam), "bb_call": float(w @ p_call),
           "bb_nash_call": float(w @ nash_call), "bb_call_loss_bb": float(call_loss),
           "sb_probs": sb.tolist(), "bb_probs": bb.tolist()}
    tight = (nash_call > 0.5) & (p_call < 0.5)
    loose = (nash_call < 0.5) & (p_call > 0.5)
    row["bb_folds_nash_calls"] = float(w @ tight)
    row["bb_calls_nash_folds"] = float(w @ loose)
    jam = sb[:, ALLIN] > 0.5
    row["sb_jam_classes"] = [NAMES[k] for k in strength if jam[k]]
    used = getattr(bot, "S", None)
    row["blueprint"] = used.get("name") if isinstance(used, dict) else None
    print(f"\n{depth:g} bb effective" + (f" (plays {row['blueprint']})" if row["blueprint"] else ""))
    b = row["button"]
    print(f"  button first in: fold {b['fold']:.1%}  limp {b['call']:.1%}  raise {b['raise']:.1%}  "
          f"all in {b['all_in']:.1%}   (equilibrium all in {row['button_nash_all_in']:.1%})")
    print(f"    moves all in (>50%) with: {class_list(jam, strength)}")
    miss = (nash_jam > 0.5) & ~jam
    if miss.any():
        m = w * miss
        mix = (m @ sb) / m.sum()
        print(f"    equilibrium jams it does not ({w @ miss:.1%} of hands): fold {mix[FOLD]:.0%}, "
              f"limp {mix[CALL]:.0%}, raise {mix[RAISE]:.0%}, all in {mix[ALLIN]:.0%}; "
              f"strongest: {class_list(miss, strength, 8)}")
    print(f"  big blind facing an all-in: calls {row['bb_call']:.1%}   (equilibrium {row['bb_nash_call']:.1%}); "
          f"loses {call_loss:.3f} bb/hand to a best-responding button")
    print(f"    folds that the equilibrium calls ({row['bb_folds_nash_calls']:.1%} of hands): "
          f"{class_list(tight, strength)}")
    print(f"    calls that the equilibrium folds ({row['bb_calls_nash_folds']:.1%} of hands): "
          f"{class_list(loose, strength)}")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="cfr_bot", help="cfr_bot, or a field bot name such as x:cfr_punisher")
    ap.add_argument("--depths", default="10,15,20,30")
    ap.add_argument("--samples", type=int, default=0,
                    help="decisions sampled per class (0: the blueprint's probabilities where available)")
    ap.add_argument("--table", default=str(HOLDEM / "bot" / "models" / "pushfold.npz"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    table = np.load(args.table)
    bot, exact = make_bot(args.bot)
    samples = args.samples or (0 if exact else 64)
    bot.on_match_start({"game_config": {"small_blind": BB // 2, "big_blind": BB, "ante": 0},
                        "your_seat": 0, "seats": []})
    rows = [measure(bot, float(d), table, samples) for d in args.depths.split(",")]
    print("\ndepth  BB calls (equil.)  BB call loss  SB all in (equil.)  SB limp  SB raise")
    for r in rows:
        print(f"{r['depth']:5g}  {r['bb_call']:8.1%} ({r['bb_nash_call']:5.1%})  {r['bb_call_loss_bb']:8.3f} bb"
              f"  {r['button']['all_in']:9.1%} ({r['button_nash_all_in']:5.1%})  {r['button']['call']:7.1%}"
              f"  {r['button']['raise']:7.1%}")
    if args.out:
        Path(args.out).write_text(json.dumps({"bot": args.bot, "rows": rows}))


if __name__ == "__main__":
    main()
