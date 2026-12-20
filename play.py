# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Play heads-up no-limit hold'em against the bot in the terminal.

    python play.py                 # 100 big blinds each, freezeout
    python play.py --stack 50 --no-solver --seed 3
    python play.py --reveal        # show the bot's mixed strategy and its cards

You are seat 0. The match runs through the same harness and protocol messages the
bot sees on Chipzen; you are just another `Bot` whose `decide` reads the keyboard.
Commands at your turn: f (fold), c (check or call), r <total> (raise to a total
for this street), a (all-in), p (pot-sized raise), h (half-pot raise), q (quit).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parent
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import Action, Bot  # noqa: E402

from bot import TransformerBot  # noqa: E402
from sim.harness import play_match  # noqa: E402

SUIT = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
COLOR = {"s": "\033[37m", "h": "\033[31m", "d": "\033[34m", "c": "\033[32m"}
RESET = "\033[0m"
BOLD = "\033[1m"


def show(cards, color=True):
    out = []
    for c in cards:
        text = str(c)
        r, s = text[0], text[1]
        r = "10" if r == "T" else r
        out.append(f"{COLOR[s]}{r}{SUIT[s]}{RESET}" if color else f"{r}{SUIT[s]}")
    return " ".join(out) if out else "-"


class Quit(BaseException):  # not swallowed by the harness's error handling
    pass


class RevealingBot(TransformerBot):
    """The bot, remembering its hole cards and describing its read of your range."""

    def on_hand_start(self, hand_number, hole_cards):
        self.hole_cards = [str(c) for c in hole_cards]

    def _decide(self, state, start):
        action = super()._decide(state, start)
        if self.last is not None and self.last_range:
            self.last["read"] = describe_range(next(iter(self.last_range.values())),
                                               [str(c) for c in state.board])
        return action


def describe_range(probs, board):
    """A short text summary of a predicted range: made hands on the board, else top classes."""
    from nlhe import cards as C
    from nlhe import evaluator as E
    if len(board) >= 3:
        values = E.combo_values([C.parse(c) for c in board])
        names = ("nothing", "pair", "two pair", "trips/set", "straight", "flush", "full house+")
        bucket = np.minimum(np.where(values >= 0, values >> 20, 0), 6)
        mass = np.bincount(bucket, weights=probs * (values >= 0), minlength=7)
        mass /= mass.sum()
        return ", ".join(f"{names[i]} {mass[i]:.0%}" for i in np.argsort(-mass)[:4] if mass[i] >= 0.02)
    by_class = np.bincount(C.COMBO_CLASS, weights=probs, minlength=169)
    top = np.argsort(-by_class)[:6]
    return "most likely " + ", ".join(f"{C.class_name(i)} {by_class[i]:.1%}" for i in top)


class HumanBot(Bot):
    def __init__(self, color=True, reveal_bot=None):
        self.color = color
        self.reveal_bot = reveal_bot
        self.seat = 0
        self.bb = 10
        self.hole = []

    def on_match_start(self, info):
        self.seat = info.get("your_seat", 0)
        cfg = info["game_config"]
        self.bb = cfg["big_blind"]
        print(f"\n{BOLD}Heads-up vs the transformer bot.{RESET} Blinds {cfg['small_blind']}/{cfg['big_blind']}, "
              f"stacks {cfg['starting_stack']} ({cfg['starting_stack'] // self.bb} BB).\n")

    def on_round_start(self, message):
        st = message["state"]
        self.hole = st["your_hole_cards"]
        you = st["stacks"][self.seat]
        them = st["stacks"][1 - self.seat]
        button = "you" if st["dealer_seat"] == self.seat else "bot"
        print(f"{BOLD}── Hand {st['hand_number']} ──{RESET}  you {you}  |  bot {them}  |  button: {button}")
        print(f"   Your cards: {show(self.hole, self.color)}")

    def on_turn_result(self, message):
        seat = message["seat"]
        d = message["details"]
        if seat == self.seat:
            return
        what = d["action"]
        if what == "raise":
            what = f"raises to {d['amount']}"
        elif what == "call":
            what = f"calls {d['amount']}"
        else:
            what = what + "s"
        print(f"   {BOLD}Bot {what}{RESET}   (pot {d['pot']})")
        last = self.reveal_bot.last if self.reveal_bot else None
        if last:
            from nlhe.actions import NAMES
            mix = ", ".join(f"{n} {p:.0%}" for n, p in zip(NAMES, last["probs"]) if p >= 0.005)
            if last.get("pushfold"):
                kind, depth, _ = last["pushfold"]
                print(f"      jam/fold table ({kind}, {depth:.1f} BB deep): {mix}")
            else:
                print(f"      policy: {mix}; hand value {last['value_bb']:+.1f} BB")
            if last.get("read"):
                print(f"      bot's read of you: {last['read']}")
            if last["solver"]:
                sv = last["solver"]
                print(f"      river solve: {sv['iterations']} iterations, exploit weight "
                      f"{sv['exploit_weight']:.2f}, chose {sv['action'][0]}")
            if last.get("tournament"):
                t = last["tournament"]
                verdict = "vetoed, folds or checks" if t["veto"] else "kept"
                print(f"      all-in check ({t['kind']}): equity {t['equity']:.0%}, opponent folds {t['fold_p']:.0%}, "
                      f"match-win chance if committing {t['commit']:.1%} vs folding {t['fold']:.1%} "
                      f"(edge k {t['k']:+.1f}): {verdict}")
            self.reveal_bot.last = None

    def on_phase_change(self, message):
        st = message["state"]
        print(f"   {st['phase'].capitalize():>7}: {show(st['board'], self.color)}")

    def on_round_result(self, message):
        r = message["result"]
        if self.reveal_bot is not None and not r["showdown"]:
            print(f"   (bot held {show(self.reveal_bot.hole_cards, self.color)})")
        for entry in r["showdown"]:
            who = "You" if entry["seat"] == self.seat else "Bot"
            print(f"   {who} show {show(entry['hole_cards'], self.color)}  ({entry['hand_rank']})")
        net = {p["seat"]: p["amount"] for p in r["payouts"]}
        won = net.get(self.seat, 0)
        if self.seat in r["winner_seats"] and len(r["winner_seats"]) == 1:
            print(f"   {BOLD}You win {won}.{RESET}")
        elif len(r["winner_seats"]) > 1:
            print("   Split pot.")
        else:
            print("   Bot wins the pot.")
        print()

    def decide(self, state):
        valid = state.valid_actions
        to_call = min(state.to_call, state.your_stack)
        lo, hi = min(state.min_raise, state.max_raise), state.max_raise
        print(f"   Board {show([str(c) for c in state.board], self.color)}  |  pot {state.pot}  |  "
              f"to call {to_call}  |  your stack {state.your_stack}")
        options = []
        if "fold" in valid:
            options.append("f")
        options.append("c" + (f" (call {to_call})" if to_call else " (check)"))
        if "raise" in valid:
            options.append(f"r <{lo}-{hi}>  a (all-in)  p/h (pot/half raise)")
        while True:
            try:
                raw = input(f"   Your move [{'  '.join(options)}]: ").strip().lower()
            except EOFError:
                raise Quit() from None
            if raw in ("q", "quit", "exit"):
                raise Quit()
            if raw == "f" and "fold" in valid:
                return Action.fold()
            if raw == "f":
                return Action.check()
            if raw in ("c", "k", ""):
                return Action.check() if "check" in valid else Action.call()
            if "raise" in valid and raw in ("a", "p", "h"):
                current = state.to_call + _my_bet(state)
                pot_after = state.pot + state.to_call
                total = {"a": hi, "p": current + pot_after, "h": current + pot_after // 2}[raw]
                return Action.raise_to(int(max(lo, min(hi, total))))
            if raw.startswith("r") and "raise" in valid:
                try:
                    total = int(raw[1:].strip())
                except ValueError:
                    print("   Type r followed by the total bet, e.g. r 60")
                    continue
                if total < lo or total > hi:
                    print(f"   Raise total must be between {lo} and {hi}.")
                    continue
                return Action.raise_to(total)
            print("   Not a legal move here.")


def _my_bet(state):
    """Chips we have already put in on this street, from the action history."""
    phase = state.phase
    bet = 0
    for h in state.action_history:
        if h["phase"] != phase or h["seat"] != state.your_seat:
            continue
        if h["action"] in ("post_small_blind", "post_big_blind", "call"):
            bet += h["amount"]
        elif h["action"] == "raise":
            bet = h["amount"]
    return bet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", type=int, default=100, help="starting stack in big blinds")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-solver", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--reveal", action="store_true",
                    help="show the bot's action probabilities and, after each hand, its cards")
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else int.from_bytes(__import__("os").urandom(4), "little")
    bot = RevealingBot(seed=seed, solver=not args.no_solver)
    human = HumanBot(color=not args.no_color, reveal_bot=bot if args.reveal else None)
    try:
        result = play_match([human, bot], seed=seed, starting_stack=args.stack * 10,
                            small_blind=5, big_blind=10)
    except Quit:
        print("\nBye.")
        return
    winner = "You win the match!" if result["winner"] == 0 else "The bot wins the match."
    print(f"{BOLD}{winner}{RESET}  ({result['hands']} hands)")


if __name__ == "__main__":
    main()
