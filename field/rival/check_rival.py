# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Smoke check for RivalBot: hand-built GameStates, printed decisions and timing.

Run: python field/rival/check_rival.py
Every returned action is asserted legal for its state.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chipzen import Card, GameState  # noqa: E402

from bot import RivalBot  # noqa: E402


def h(seat, action, amount, phase="preflop"):
    return {"seat": seat, "action": action, "amount": amount, "phase": phase, "is_timeout": False}


def blinds(sb_seat, bb_seat, sb=5, bb=10):
    return [h(sb_seat, "post_small_blind", sb), h(bb_seat, "post_big_blind", bb)]


def state(hole, board, pot, stack, opps, to_call, min_raise, max_raise, valid, history,
          seat=0, dealer=0, phase=None):
    if phase is None:
        phase = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(board)]
    return GameState(
        hand_number=1, phase=phase,
        hole_cards=[Card.from_str(c) for c in hole], board=[Card.from_str(c) for c in board],
        pot=pot, your_stack=stack, opponent_stacks=list(opps), your_seat=seat, dealer_seat=dealer,
        to_call=to_call, min_raise=min_raise, max_raise=max_raise, valid_actions=list(valid),
        action_history=history,
    )


SPOTS = []

# 1. Heads-up preflop open from the button / small blind (100 BB).
for hole in (["Ah", "Kd"], ["9s", "6s"], ["7c", "2d"]):
    SPOTS.append((f"HU SB open {''.join(hole)}", state(
        hole, [], 15, 995, [990], 5, 20, 1000, ["fold", "call", "raise"], blinds(0, 1))))

# 2. 6-max, UTG first in (seats 0..5, dealer 0, SB 1, BB 2, UTG 3).
for hole in (["Qs", "Qd"], ["Kc", "7d"]):
    SPOTS.append((f"6-max UTG open {''.join(hole)}", state(
        hole, [], 15, 1000, [1000, 995, 990, 1000, 1000], 10, 20, 1000,
        ["fold", "call", "raise"], blinds(1, 2), seat=3, dealer=0)))

# 3. Facing a 3-bet: we opened to 25 from the SB/button, the BB 3-bet to 90.
for hole in (["Qh", "Qc"], ["Ad", "Jc"], ["8h", "5c"]):
    SPOTS.append((f"HU facing 3-bet {''.join(hole)}", state(
        hole, [], 115, 975, [910], 65, 155, 1000, ["fold", "call", "raise"],
        blinds(0, 1) + [h(0, "raise", 25), h(1, "raise", 90)])))

# 4. Flop c-bet spot: SB opened to 25, BB called, BB checks the flop to us.
pre_called = blinds(0, 1) + [h(0, "raise", 25), h(1, "call", 15)]
for hole in (["Ac", "Kh"], ["Ah", "5d"], ["Jh", "Th"]):
    SPOTS.append((f"Flop c-bet K72r {''.join(hole)}", state(
        hole, ["Ks", "7d", "2c"], 50, 975, [975], 0, 10, 975, ["check", "raise"],
        pre_called + [h(1, "check", 0, "flop")])))
SPOTS.append(("Flop c-bet 9h8h6c JhTh (draw)", state(
    ["Jh", "Th"], ["9h", "8h", "6c"], 50, 975, [975], 0, 10, 975, ["check", "raise"],
    pre_called + [h(1, "check", 0, "flop")])))

# 5. River facing a shove: we are the BB, checked every street, SB shoves the river.
river_hist = pre_called + [
    h(1, "check", 0, "flop"), h(0, "raise", 25, "flop"), h(1, "call", 25, "flop"),
    h(1, "check", 0, "turn"), h(0, "raise", 70, "turn"), h(1, "call", 70, "turn"),
    h(1, "check", 0, "river"), h(0, "raise", 880, "river"),
]
for hole in (["Kd", "Qd"], ["As", "Kc"], ["5h", "5s"]):
    SPOTS.append((f"River facing shove {''.join(hole)}", state(
        hole, ["Kh", "9c", "4d", "2s", "Jc"], 1120, 880, [0], 880, 1760, 880, ["fold", "call"],
        river_hist, seat=1, dealer=0)))

# 6. Three-way pot: BTN(0) opens, SB(1) and BB(2, us) call; flop SB checks, we check,
#    BTN bets 40, SB calls; our turn.
three_hist = blinds(1, 2) + [h(0, "raise", 25), h(1, "call", 20), h(2, "call", 15),
                            h(1, "check", 0, "flop"), h(2, "check", 0, "flop"),
                            h(0, "raise", 40, "flop"), h(1, "call", 40, "flop")]
for hole in (["Td", "9d"], ["Qc", "Qh"], ["4c", "3d"]):
    SPOTS.append((f"3-way flop facing bet {''.join(hole)}", state(
        hole, ["Qd", "8d", "2h"], 155, 975, [935, 935], 40, 80, 1015, ["fold", "call", "raise"],
        three_hist, seat=2, dealer=0)))

# 7. Short stacks: 8 BB heads-up, first in from the SB; and the BB facing an 8 BB shove.
for hole in (["Kd", "8c"], ["Jc", "3d"]):
    SPOTS.append((f"Short SB 8bb first in {''.join(hole)}", state(
        hole, [], 15, 75, [1910], 5, 20, 80, ["fold", "call", "raise"], blinds(0, 1))))
for hole in (["Ah", "7d"], ["Qs", "4h"]):
    SPOTS.append((f"Short BB facing 8bb shove {''.join(hole)}", state(
        hole, [], 90, 1910, [0], 70, 150, 1920, ["fold", "call"],
        blinds(0, 1) + [h(0, "raise", 80)], seat=1, dealer=0)))

# 8. min_raise > max_raise: we have 40 chips total in the BB, SB raised to 30.
for hole in (["As", "Qs"], ["9d", "4c"]):
    SPOTS.append((f"min_raise>max_raise {''.join(hole)}", state(
        hole, [], 40, 30, [1930], 20, 50, 40, ["fold", "call", "raise"],
        blinds(0, 1) + [h(0, "raise", 30)], seat=1, dealer=0)))

# 9. Short all-in big blind: BB posted 3 chips (all in); to_call overstates the real cost.
SPOTS.append(("Short all-in BB (3 chips)", state(
    ["8c", "3h"], [], 8, 1985, [0], 5, 20, 1990, ["fold", "call"],
    [h(0, "post_small_blind", 5), h(1, "post_big_blind", 3)])))

# 10. Turn facing a check-raise with a flush draw, deep.
SPOTS.append(("Turn facing check-raise AhQh", state(
    ["Ah", "Qh"], ["Kh", "7h", "2c", "9s"], 330, 845, [665], 180, 360, 975, ["fold", "call", "raise"],
    pre_called + [h(1, "check", 0, "flop"), h(0, "raise", 30, "flop"), h(1, "call", 30, "flop"),
                  h(1, "check", 0, "turn"), h(0, "raise", 70, "turn"), h(1, "raise", 250, "turn")],
    seat=0, dealer=0)))


def legal(action, st):
    if action.action not in st.valid_actions:
        return False
    if action.action == "raise":
        lo = min(st.min_raise, st.max_raise)
        return lo <= action.amount <= st.max_raise
    return True


def main():
    bot = RivalBot(seed=0)
    bot.on_match_start({"game_config": {"small_blind": 5, "big_blind": 10, "ante": 0,
                                        "starting_stack": 1000, "num_players": 2}, "your_seat": 0})
    worst = 0.0
    for name, st in SPOTS:
        bot.on_round_start({"state": {"hand_number": 1}})
        t0 = time.perf_counter()
        act = bot.decide(st)
        ms = (time.perf_counter() - t0) * 1000.0
        worst = max(worst, ms)
        shown = f"raise_to({act.amount})" if act.action == "raise" else act.action
        print(f"{name:<40} -> {shown:<16} {ms:6.1f} ms")
        assert legal(act, st), f"illegal action {act} for {name}"
    # A warm second pass shows steady-state timing (tables and caches built).
    t0 = time.perf_counter()
    for _, st in SPOTS:
        bot.on_round_start({"state": {"hand_number": 2}})
        assert legal(bot.decide(st), st)
    avg = (time.perf_counter() - t0) * 1000.0 / len(SPOTS)
    print(f"\n{len(SPOTS)} spots, all legal. worst first-call {worst:.1f} ms, "
          f"warm average {avg:.1f} ms, internal errors {bot.errors}")
    assert bot.errors == 0, bot.last_error


if __name__ == "__main__":
    main()
