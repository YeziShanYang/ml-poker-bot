# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Replay a Chipzen match through the bot and show what it believed at its decisions.

Chipzen serves each finished match's hands as JSON:

    curl -s https://chipzen.ai/api/matches/<match id>/replay -o replay.json
    python sim/chipzen_replay.py replay.json --name MyBot --hands 2,11

The bot sees the match as it did live: every earlier hand goes through its hooks, so
its opponent tracking and per-opponent calibration match what it had. The replay
shows hole cards only at showdown, so in other hands the cards dealt are random
(this does not change what the bot learns about opponents, which comes from their
actions and shown cards). At each of the bot's decisions in the chosen hands it
prints the policy's mix, the action the bot would send now (the policy samples, so
it can differ from what was sent live), its read of each opponent in the hand and
its equity against that read and against the cards the opponent actually held,
when shown. The replay's action is then applied, whatever the bot chose.

Amounts in the replay are the chips each action added; the engine takes raise-to
totals, so a raise becomes the seat's current street bet plus the amount.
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
from nlhe.reads import equity_vs_ranges  # noqa: E402
from sim.engine import Hand  # noqa: E402
from sim.harness import Seat, _broadcast_events  # noqa: E402

NAMES = ("fold", "call", "raise 1/3", "raise 3/4", "raise 5/4", "all-in")
BLIND_ACTIONS = ("post_small_blind", "post_big_blind", "post_ante")
RANK = C.COMBOS // 4


def preflop_groups(r):
    """Share of a range in a few preflop classes."""
    r = r / r.sum()
    hi, lo = RANK.max(1), RANK.min(1)
    pair = hi == lo
    groups = {"AA/KK": pair & (hi >= 11), "QQ": pair & (hi == 10), "JJ": pair & (hi == 9),
              "TT-22": pair & (hi <= 8), "AK": (hi == 12) & (lo == 11) & ~pair}
    rest = ~np.any(np.stack(list(groups.values())), axis=0)
    groups["other"] = rest
    return ", ".join(f"{k} {100 * r[m].sum():.0f}%" for k, m in groups.items())


def _dealer(hand_json, live):
    """The button: the small blind heads-up, else the live seat before the small blind."""
    pre = hand_json["streets"][0]["actions"]
    sb = next((a["seat"] for a in pre if a["action_type"] == "post_small_blind"), None)
    bb = next((a["seat"] for a in pre if a["action_type"] == "post_big_blind"), None)
    if len(live) == 2:
        return sb if sb is not None else next(s for s in live if s != bb)
    anchor, back = (sb, 1) if sb is not None else (bb, 2)
    i = live.index(anchor)
    return live[(i - back) % len(live)]


def _deck(hand_json, n, rng):
    """A deck that deals the shown hole cards and the actual board; the rest is random."""
    shown = {int(s): [C.parse(c) for c in cards] for s, cards in (hand_json.get("hole_cards") or {}).items()}
    board = [C.parse(c) for c in hand_json["community_cards"]]
    used = set(board) | {c for cards in shown.values() for c in cards}
    spare = [c for c in rng.permutation(52) if c not in used]
    deck = []
    for s in range(n):
        deck += shown.get(s) or [spare.pop(), spare.pop()]
    deck += board + [spare.pop() for _ in range(5 - len(board))]
    return deck + spare, shown


def replay(data, me, bot, seed=0, hands=(), show=print):
    names = {p["seat"]: p["name"] for p in data["metadata"]["players"]}
    n = max(names) + 1
    seat = Seat(bot, seed)
    hands_json = data["hands"]
    first = hands_json[0]
    seat.call("on_match_start", {
        "type": "match_start", "match_id": data["metadata"].get("match_id", "replay"),
        "seats": [{"seat": s, "display_name": names[s], "participant_id": f"p_{s}", "is_self": s == me}
                  for s in range(n)],
        "game_config": {"variant": "nlhe", "starting_stack": first["starting_stacks"][0]["starting_stack"],
                        "small_blind": first["blinds"]["small_blind"], "big_blind": first["blinds"]["big_blind"],
                        "ante": 0, "num_players": n},
        "turn_timeout_ms": 5000, "your_seat": me})
    rng = np.random.default_rng(seed)
    for hj in hands_json:
        stacks = [0] * n
        for s in hj["starting_stacks"]:
            stacks[s["seat"]] = int(s["starting_stack"])
        if stacks[me] <= 0:
            continue
        live = [s for s in range(n) if stacks[s] > 0]
        deck, shown = _deck(hj, n, rng)
        hand = Hand(stacks, _dealer(hj, live), hj["blinds"]["small_blind"], hj["blinds"]["big_blind"], 0,
                    deck, hj["hand_number"])
        seat.call("on_round_start", {"type": "round_start", "round_id": f"r_{hand.hand_number}",
                                     "round_number": hand.hand_number, "state": hand.round_start_state(me)})
        sent = _broadcast_events(hand, [seat], 0)
        watch = hj["hand_number"] in hands
        if watch:
            bb = hand.bb
            show(f"=== hand {hand.hand_number}: blinds {hand.sb}/{bb}, stacks "
                 + ", ".join(f"{names[s]} {stacks[s]}" for s in live)
                 + f"; ours {[C.name(c) for c in hand.hole[me]] if me in shown else 'not shown (random)'}"
                 + f"; board {' '.join(hj['community_cards'])}")
        for street in hj["streets"]:
            for a in street["actions"]:
                kind = a["action_type"]
                if kind in BLIND_ACTIONS:
                    continue
                if hand.done:
                    break
                s = a["seat"]
                if s != hand.actor:
                    show(f"   (hand {hj['hand_number']}: replay and engine disagree on who acts; skipping rest)")
                    break
                amount = hand.bet[s] + int(a["amount"]) if kind == "raise" else 0
                if s == me and watch:
                    _inspect(hand, me, seat, bot, shown, names, rng, kind, amount, show)
                elif s == me:
                    msg = hand.request(s, request_id=f"req_{len(hand.history)}", timeout_ms=5000)
                    state = GameState.from_turn_request(msg, your_seat=s, dealer_seat=hand.dealer)
                    with seat.rng:
                        bot.decide(state)
                hand.act(s, kind, amount)
                sent = _broadcast_events(hand, [seat], sent)
        if hand.done:
            seat.call("on_round_result", {"type": "round_result", "round_id": f"r_{hand.hand_number}",
                                          "round_number": hand.hand_number, "result": hand.result})


def _inspect(hand, me, seat, bot, shown, names, rng, kind, amount, show):
    msg = hand.request(me, request_id=f"req_{len(hand.history)}", timeout_ms=5000)
    state = GameState.from_turn_request(msg, your_seat=me, dealer_seat=hand.dealer)
    with seat.rng:
        act = bot.decide(state)
    last = bot.last or {}
    bb = hand.bb
    to_call = hand.current_bet - hand.bet[me]
    pot = hand.pot
    street = ("preflop", "flop", "turn", "river")[hand.street]
    need = to_call / (pot + to_call) if to_call else 0.0
    mix = " ".join(f"{nm} {100 * p:.0f}%" for nm, p in zip(NAMES, last.get("probs", [])) if p >= 0.005)
    actual = f"{kind}{f' to {amount}' if kind == 'raise' else ''}"
    show(f"{street:<8}{' '.join(C.name(c) for c in hand.board):<15} pot {pot / bb:.1f} bb, to call {to_call / bb:.1f} bb"
         f"{f' (needs {100 * need:.0f}%)' if to_call else ''}")
    show(f"         policy: {mix}; would send {act.action}{f' {act.amount}' if act.action == 'raise' else ''};"
         f" live it did {actual}")
    for opp, r in (bot.last_range or {}).items():
        if r is None:
            continue
        eq = equity_vs_ranges(hand.hole[me], hand.board, [r], rng, 20000)
        line = f"         read of {names[opp]}: equity vs read {100 * eq:.0f}%"
        if opp in shown:
            actual_r = np.zeros(C.N_COMBOS)
            a, b = shown[opp]
            actual_r[C.COMBO_INDEX[a, b]] = 1.0
            line += f", vs their actual {' '.join(C.name(c) for c in shown[opp])} " \
                    f"{100 * equity_vs_ranges(hand.hole[me], hand.board, [actual_r], rng, 20000):.0f}%"
        if not hand.board:
            line += f"; {preflop_groups(r)}"
        show(line)
    t = last.get("tournament")
    if t:
        alt = f"check {t['check']:.3f}" if t.get("check") is not None else f"fold {t['fold']:.3f}"
        show(f"         tournament check: commit {t['commit']:.3f}, {alt}, veto {t['veto']}")
    if last.get("solver"):
        show(f"         river solver: {last['solver']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--name", required=True, help="our bot's name in the replay")
    ap.add_argument("--hands", required=True, help="comma-separated hand numbers to inspect")
    ap.add_argument("--solver", action="store_true", help="river solver on (as in older images)")
    ap.add_argument("--no-tournament", action="store_true", help="tournament layer off (as in older images)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from bot import TransformerBot
    data = json.loads(Path(args.replay).read_text())
    me = next(p["seat"] for p in data["metadata"]["players"] if p["name"] == args.name)
    kw = {"summary": False, "seed": args.seed, "solver": args.solver}
    if args.no_tournament:
        kw["tournament"] = False
    replay(data, me, TransformerBot(**kw), seed=args.seed, hands={int(h) for h in args.hands.split(",")})


if __name__ == "__main__":
    main()
