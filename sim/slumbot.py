# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Play the bot against Slumbot through its public HTTP API, as an outside benchmark.

Slumbot (slumbot.com, Eric Jackson; the 2018 Annual Computer Poker Competition
no-limit winner) plays heads-up no-limit hold'em at 50/100 with 20,000-chip stacks
(200 big blinds) that reset every hand. The API has two endpoints:

- `POST /api/new_hand {"token"?}` returns `action`, `client_pos` (0: we are the big
  blind and Slumbot has already acted; 1: we are the small blind), `hole_cards`,
  `board` and a session `token`.
- `POST /api/act {"token", "incr"}` sends one action: `k` check, `c` call, `f` fold
  or `bN`, a bet or raise to N chips in total on the current street (blinds count
  preflop). The reply carries the whole action string so far, with streets
  separated by `/`. When the hand is over it adds `winnings` (our chips),
  `bot_hole_cards` (also after a fold) and `baseline_winnings`: our result minus
  what Slumbot won playing itself on the same cards from our seat. That baseline
  removes most of the card luck and is the main number reported here.

Each reply's action string is replayed through `nlhe.engine`. That builds the
bot's `GameState` and the event stream its hooks expect, as in a Chipzen match:
Slumbot is one opponent whose tendencies the tracker learns over the session.
Slumbot's cards and the unseen board are placeholders until revealed. At the end
the engine's result is checked against Slumbot's `winnings`.

The bot runs with the working-tree defaults except the tournament veto. The veto
maximizes the chance of winning a freezeout, and these hands are cash hands with
stacks reset every hand, so chip EV is the right objective here. Guards and the
4-bet prior stay on.

Requests go one at a time, with a pause between hands and exponential backoff on
network errors. A hand whose `act` request fails is abandoned (a retry could act
twice) and left out of the results. Every hand is appended to a JSONL log. A run
resumes from it and first replays the logged hands through the bot's hooks, so its
read of Slumbot carries over.

    python sim/slumbot.py --log runs/slumbot/v3.jsonl --hands 300
    python sim/slumbot.py --log runs/slumbot/v3.jsonl --report
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chipzen import GameState  # noqa: E402

from nlhe import cards as C  # noqa: E402
from sim.engine import Hand  # noqa: E402
from sim.harness import Seat, _broadcast_events  # noqa: E402
from sim.luck import allin_luck  # noqa: E402

HOST = "https://slumbot.com"
USER_AGENT = "holdem-benchmark/1.0"
STACK, SB, BB = 20000, 50, 100
HERO, BOT = 0, 1  # engine seats


class Desync(Exception):
    """The engine's replay of Slumbot's action string disagrees with the string."""


class APIError(Exception):
    pass


def parse_actions(action):
    """[(street, token)]: token is 'k', 'c', 'f' or an int (bet or raise to that street total)."""
    out, street, i = [], 0, 0
    while i < len(action):
        ch = action[i]
        if ch == "/":
            street += 1
            i += 1
        elif ch in "kcf":
            out.append((street, ch))
            i += 1
        elif ch == "b":
            j = i + 1
            while j < len(action) and action[j].isdigit():
                j += 1
            if j == i + 1:
                raise ValueError(f"bet without an amount in {action!r}")
            out.append((street, int(action[i + 1:j])))
            i = j
        else:
            raise ValueError(f"unexpected {ch!r} in {action!r}")
    return out


class SlumbotAPI:
    def __init__(self, host=HOST, timeout=30.0, retries=6):
        self.host, self.timeout, self.retries = host, timeout, retries
        self.token = None
        self.request_s = []

    def _post(self, path, body):
        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            resp = json.loads(r.read())
        self.request_s.append(time.perf_counter() - start)
        if "error_msg" in resp:
            raise APIError(resp["error_msg"])
        if resp.get("token"):
            self.token = resp["token"]
        return resp

    def new_hand(self):
        """Retried with backoff: a lost reply only costs Slumbot's session an unplayed hand."""
        delay = 2.0
        for attempt in range(self.retries):
            try:
                return self._post("/api/new_hand", {"token": self.token} if self.token else {})
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, APIError) as exc:
                if attempt == self.retries - 1:
                    raise
                print(f"new_hand failed ({exc!r}); retrying in {delay:.0f} s", file=sys.stderr, flush=True)
                if isinstance(exc, APIError):
                    self.token = None  # a stale token: start a fresh session
                time.sleep(delay)
                delay = min(2 * delay, 300.0)

    def act(self, incr):
        """Not retried: the request may have reached the server, and a retry could act twice."""
        return self._post("/api/act", {"token": self.token, "incr": incr})


def new_engine_hand(client_pos, hole, rng, number):
    """A hand whose seat HERO holds our cards; Slumbot's cards and the board are placeholders."""
    rest = [c for c in rng.permutation(52) if c not in hole]
    deck = list(hole) + rest
    dealer = HERO if client_pos == 1 else BOT
    return Hand([STACK, STACK], dealer, SB, BB, 0, deck, number)


def sync_cards(hand, board, bot_cards, rng):
    """Put the revealed board (and Slumbot's cards, once shown) into the engine's deck."""
    board = [C.parse(c) for c in board]
    bot = [C.parse(c) for c in bot_cards] if bot_cards else None
    known = set(hand.hole[HERO]) | set(board) | set(bot or [])
    if not bot:
        bot = [c for c in hand.hole[BOT] if c not in known]
    full = list(board) + [c for c in hand.full_board[len(board):] if c not in known and c not in bot]
    used = known | set(bot) | set(full)
    spare = [c for c in rng.permutation(52) if c not in used]
    while len(bot) < 2:
        bot.append(spare.pop())
    while len(full) < 5:
        full.append(spare.pop())
    hand.hole[BOT] = (bot[0], bot[1])
    hand.full_board = full[:5]
    if hand.street > 0:  # cards already on the engine's board must match
        if [int(c) for c in hand.board] != full[:len(hand.board)]:
            raise Desync(f"board {hand.board} vs revealed {board}")


def apply_tokens(hand, tokens, start, seat):
    """Apply tokens[start:] to the engine, delivering events to the bot's seat wrapper."""
    for street, tok in tokens[start:]:
        if hand.done:
            raise Desync("action after the engine finished the hand")
        if street != hand.street:
            raise Desync(f"token on street {street}, engine on street {hand.street}")
        s = hand.actor
        if tok == "k":
            ok = hand.act(s, "check")
        elif tok == "c":
            ok = hand.act(s, "call")
        elif tok == "f":
            ok = hand.act(s, "fold")
        else:
            ok = hand.act(s, "raise", tok)
            if ok and hand.bet[s] != tok:
                raise Desync(f"raise to {tok} became {hand.bet[s]}")
        if not ok:
            raise Desync(f"{tok!r} not legal for seat {s}")
        if seat is not None:
            seat.sent = _broadcast_events(hand, [seat], seat.sent)


def to_incr(hand, action):
    """Our Chipzen-style action as a Slumbot increment and the engine token it should produce."""
    valid, to_call, lo, hi = hand.legal(HERO)
    if action.action == "raise" and "raise" in valid:
        total = int(max(min(lo, hi), min(hi, int(action.amount))))
        return f"b{total}", total
    if action.action == "call" and to_call > 0:
        return "c", "c"
    if action.action in ("check", "call", "fold") and to_call == 0:
        return "k", "k"  # never fold when checking is free
    if action.action == "fold":
        return "f", "f"
    return ("k", "k") if "check" in valid else ("f", "f")


def start_hand(bot, seat, hand):
    seat.sent = 0
    seat.call("on_round_start", {"type": "round_start", "round_id": f"r_{hand.hand_number}",
                                 "round_number": hand.hand_number, "state": hand.round_start_state(HERO)})
    seat.sent = _broadcast_events(hand, [seat], 0)


def end_hand(seat, hand):
    seat.call("on_round_result", {"type": "round_result", "round_id": f"r_{hand.hand_number}",
                                  "round_number": hand.hand_number, "result": hand.result})


def play_hand(api, bot, seat, number, rng, luck_rng):
    resp = api.new_hand()
    hole = [C.parse(c) for c in resp["hole_cards"]]
    hand = new_engine_hand(resp["client_pos"], hole, rng, number)
    start_hand(bot, seat, hand)
    record = {"n": number, "client_pos": resp["client_pos"], "hole": resp["hole_cards"], "decisions": []}
    applied = 0
    while True:
        record["action"] = resp["action"]
        tokens = parse_actions(resp["action"])
        sync_cards(hand, resp.get("board") or [], resp.get("bot_hole_cards"), rng)
        apply_tokens(hand, tokens, applied, seat)
        applied = len(tokens)
        if "winnings" in resp:
            break
        if hand.done or hand.actor != HERO:
            raise Desync("Slumbot waits for us but the engine does not")
        msg = hand.request(HERO, request_id=f"req_{number}_{len(hand.history)}", timeout_ms=5000)
        state = GameState.from_turn_request(msg, your_seat=HERO, dealer_seat=hand.dealer)
        t = time.perf_counter()
        with seat.rng:
            action = bot.decide(state)
        ms = (time.perf_counter() - t) * 1000
        incr, expected = to_incr(hand, action)
        last = bot.last or {}
        record["decisions"].append({"street": hand.street, "incr": incr, "ms": round(ms, 1),
                                    "probs": [round(float(p), 4) for p in last.get("probs", [])]})
        resp = api.act(incr)
        sent = parse_actions(resp["action"])
        if len(sent) <= applied or sent[applied][1] != expected:
            raise Desync(f"sent {incr}, Slumbot recorded {resp['action']!r}")
    if not hand.done:
        raise Desync("Slumbot ended the hand but the engine did not")
    end_hand(seat, hand)
    info = {}
    luck = allin_luck(hand, luck_rng, info).get(HERO, 0.0)
    record.update(board=resp.get("board") or [], bot_hole=resp.get("bot_hole_cards"),
                  winnings=resp["winnings"], baseline=resp.get("baseline_winnings"), luck=round(luck, 1),
                  allin=({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()} or None),
                  engine_winnings=hand.stacks[HERO] - STACK, time=round(time.time(), 1))
    record["mismatch"] = record["engine_winnings"] != record["winnings"]
    return record


def warm(bot, seat, records, rng):
    """Replay logged hands through the bot's hooks so its read of Slumbot carries over a resume."""
    for r in records:
        if r.get("abandoned") or not r.get("bot_hole"):
            continue
        hand = new_engine_hand(r["client_pos"], [C.parse(c) for c in r["hole"]], rng, r["n"])
        start_hand(bot, seat, hand)
        try:
            sync_cards(hand, r["board"], r["bot_hole"], rng)
            apply_tokens(hand, parse_actions(r["action"]), 0, seat)
        except Desync:
            continue
        if hand.done:
            end_hand(seat, hand)


def load(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def report(records, out=print):
    done = [r for r in records if not r.get("abandoned")]
    abandoned = len(records) - len(done)
    if not done:
        out(f"no finished hands ({abandoned} abandoned)")
        return {}
    w = np.array([r["winnings"] for r in done], dtype=float) / BB
    adj = w - np.array([r.get("luck") or 0.0 for r in done]) / BB
    base = np.array([r["baseline"] for r in done if r.get("baseline") is not None], dtype=float) / BB
    stats = {}
    for name, x in (("raw", w), ("all-in luck adjusted", adj), ("Slumbot baseline", base)):
        m, h = _interval(x)
        sd = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
        stats[name] = (100 * m, 100 * h, sd)
        need = int(np.ceil((1.96 * sd * 100 / 10) ** 2)) if sd == sd else 0
        out(f"{name:<22}{100 * m:+8.1f} ± {100 * h:6.1f} bb/100   sd {sd:5.2f} bb/hand   "
            f"hands for ±10 bb/100: {need}")
    ms = [d["ms"] for r in done for d in r["decisions"]]
    mism = sum(r.get("mismatch", False) for r in done)
    out(f"{len(done)} hands ({abandoned} abandoned, {mism} engine/Slumbot result mismatches), "
        f"{len(ms)} decisions, max {max(ms) if ms else 0:.0f} ms")
    if len(done) > 1:
        span_h = (done[-1]["time"] - done[0]["time"]) / 3600
        if span_h > 0:
            out(f"about {len(done) / span_h:.0f} hands per hour over this log (includes pauses)")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="JSONL file; appended to and resumed from")
    ap.add_argument("--hands", type=int, default=300, help="stop when the log holds this many hands")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between hands")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="only summarize the log")
    ap.add_argument("--report-every", type=int, default=100)
    args = ap.parse_args()
    records = load(args.log)
    if args.report:
        report(records)
        return
    from bot import TransformerBot
    bot = TransformerBot(seed=args.seed, summary=False, tournament=False, tournament_table=False)
    seat = Seat(bot, args.seed)
    seat.call("on_match_start", {
        "type": "match_start", "match_id": "slumbot",
        "seats": [{"seat": s, "display_name": ("hero", "slumbot")[s], "participant_id": f"p_{s}",
                   "is_self": s == HERO} for s in (0, 1)],
        "game_config": {"variant": "nlhe", "starting_stack": STACK, "small_blind": SB, "big_blind": BB,
                        "ante": 0, "num_players": 2},
        "turn_timeout_ms": 5000, "your_seat": HERO})
    rng = np.random.default_rng(args.seed + len(records))
    luck_rng = np.random.default_rng(args.seed + 1 + len(records))
    if records:
        warm(bot, seat, records, rng)
        print(f"resumed: replayed {len(records)} logged hands through the bot", flush=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    api = SlumbotAPI()
    failures = 0
    with open(args.log, "a") as f:
        while len(records) < args.hands:
            number = len(records) + 1
            try:
                record = play_hand(api, bot, seat, number, rng, luck_rng)
                failures = 0
            except (Desync, APIError, urllib.error.URLError, TimeoutError, ConnectionError,
                    json.JSONDecodeError, ValueError) as exc:
                failures += 1
                record = {"n": number, "abandoned": repr(exc), "time": round(time.time(), 1)}
                print(f"hand {number} abandoned: {exc!r}", file=sys.stderr, flush=True)
                if failures >= 10:
                    print("10 failures in a row; stopping", file=sys.stderr, flush=True)
                    break
                time.sleep(min(300.0, 2.0 ** failures))
            records.append(record)
            f.write(json.dumps(record) + "\n")
            f.flush()
            if number % args.report_every == 0:
                req = api.request_s[-200:]
                print(f"--- {number} hands; mean request {np.mean(req) * 1000 if req else 0:.0f} ms", flush=True)
                report(records)
            time.sleep(args.delay)
    report(records)


if __name__ == "__main__":
    main()
