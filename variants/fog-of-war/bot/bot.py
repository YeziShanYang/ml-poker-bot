# cython: language_level=3str
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fog of War chess bot: the Chipzen side. The playing strength is in engine/, a C++ process.

Each request is passed to the engine as the board we see and a deadline. When the engine is late,
missing or wrong, `fallback_move` answers from the request alone, so a turn is never missed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import sys
import time

from chipzen import FogOfWarBot
from chipzen.chess_uci import UciEngine, UciEngineError
from chipzen.client import run_bot

log = logging.getLogger("fog")

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 1000}
SQUARES = [f + r for r in "12345678" for f in "abcdefgh"]
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

NETWORK_MS = 150  # kept back from every turn for the network and the SDK's own margin
REPLY_MS = 60  # after its deadline, how long the engine may take to print a move
MIN_THINK_MS = 40
BANK_KEEP_MS = 8_000  # the bank is not spent below this
MAX_FAILURES = 40  # engine failures in one game before it is left alone


FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
PLAIN_ENGINE = os.path.join(FOLDER, "engine")  # runs on any x86-64 CPU


def engine_path():
    """The engine build for this CPU: the faster one where its instructions exist."""
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((line for line in f if line.startswith("flags")), "").split()
    except OSError:
        flags = []
    fast = os.path.join(FOLDER, "engine-v3")
    if {"avx2", "bmi1", "bmi2", "fma", "movbe", "abm"} <= set(flags) and os.path.exists(fast):
        return fast
    return PLAIN_ENGINE


def think_ms(window_ms, bank_ms, ply):
    """How long to search: the free window, plus a share of what is left in the bank."""
    free = window_ms - NETWORK_MS - REPLY_MS
    moves_left = max(12, 30 - ply // 2)
    share = max(0, bank_ms - BANK_KEEP_MS) / moves_left
    return max(MIN_THINK_MS, free + share)


def en_passant(legal_moves, pieces):
    """The square a pawn of ours can take en passant on, or '-'."""
    for m in legal_moves:
        if m[0] != m[2] and m[2:4] not in pieces and pieces.get(m[:2], "").lower() == "p":
            return m[2:4]
    return "-"


def board_text(pieces, visible):
    """The board as the engine reads it: a1 to h8, '?' where we cannot see."""
    seen = set(visible)
    return "".join(pieces.get(s, "." if s in seen else "?") for s in SQUARES)


class FogBot(FogOfWarBot):
    supported_games = ["fogofwar"]

    def __init__(self):
        self.rng = random.Random()
        self.command = [os.environ.get("FOG_ENGINE") or engine_path()]
        self.engine = None
        self.synced = False  # the engine has followed this game so far
        self.failures = 0
        self.pace = 1.0  # share of the planned thinking time to use; lower after late replies
        self.expected = 0  # own moves the engine knows of
        self.sent = None  # the last of them
        self.launch()

    def launch(self):
        """Start the engine. Loading it here keeps the first move inside its window."""
        self.synced = False
        if self.engine is not None:
            self.engine.close(0.05)
        engine = UciEngine(self.command)
        try:
            engine.start()
        except UciEngineError as exc:
            log.error("engine: %s", exc)
            self.engine = None
            return False
        engine.send("ready")
        self.engine = engine
        return True

    def begin(self, state):
        """Set the engine up for this game."""
        if self.engine is None or not self.engine.alive:
            if not self.launch():
                return False
        fen = getattr(state, "start_fen", None) or START
        # A bracket's third game: a draw is a win for Black, and White has the larger bank.
        rules = str(getattr(getattr(self, "game_config", None), "rule_set_id", ""))
        self.engine.send("draws black" if "armageddon" in rules else "draws even")
        self.expected, self.sent = 0, None
        return self.engine.send(f"new {state.side} {self.rng.getrandbits(48)} {fen}")

    def choose_move(self, state):
        started = time.monotonic()
        mine = list(state.my_moves)
        for move in state.legal_moves:  # a king in reach wins the game
            if state.pieces.get(move[2:4], "").lower() == "k":
                return move
        if not mine:
            self.failures, self.pace = 0, 1.0
            self.synced = self.begin(state)
        in_step = self.synced and len(mine) == self.expected and (not mine or mine[-1] == self.sent)
        if not in_step or not self.engine.alive:
            self.synced = self.resume(state, len(mine))
        if not self.synced:
            return self.fallback_move(state)

        clock = state.clock
        think = max(MIN_THINK_MS, self.pace * think_ms(clock.window_ms, clock.my_bank_ms, state.ply))
        end = started + think / 1000
        castling = state.castling or "-"
        ep = en_passant(state.legal_moves, state.pieces)
        self.engine.send(f"turn {board_text(state.pieces, state.visible)} {castling} {ep} {end * 1000:.1f}")
        line = self.engine.read_until("bestmove", end + self.patience(clock))
        words = line.split(None, 2) if line else []
        move = words[1] if len(words) > 1 else None
        if move not in state.legal_moves:
            self.failed(line, state.ply, move)
            return self.fallback_move(state)
        self.pace = min(1.0, self.pace * 1.05)
        self.engine.send(f"played {move}")
        self.expected, self.sent = len(mine) + 1, move
        log.info("ply %s %s %s", state.ply, move, words[2] if len(words) > 2 else "")
        return move

    def failed(self, line, ply, move):
        """After no usable reply: get the engine ready for the next turn."""
        self.failures += 1
        self.synced = False
        alive = self.engine.alive
        log.warning("ply %s: engine gave %s (%s), using the fallback", ply, move, "running" if alive else "stopped")
        if not alive and os.path.basename(self.command[0]) == "engine-v3" and os.path.exists(PLAIN_ENGINE):
            self.command = [PLAIN_ENGINE]  # in case it was this CPU
        if alive and line is None:
            self.pace = max(0.3, self.pace * 0.7)
        if line is None:  # a late reply to this turn must not answer the next one
            self.launch()

    @staticmethod
    def patience(clock):
        """Seconds past its deadline to wait for the engine: longer while the bank can pay."""
        return (REPLY_MS + min(500, max(0, clock.my_bank_ms) * 0.1)) / 1000

    def resume(self, state, moves):
        """Pick up a game the engine did not follow. It rebuilds a rough belief from the view."""
        if self.failures > MAX_FAILURES or not self.begin(state):
            return False
        self.expected = moves
        return self.engine.send(f"resume {moves}")

    def fallback_move(self, state):
        """Without the engine: the king, then the best capture or promotion, else a random quiet move."""
        best, choice = None, []
        for move in state.legal_moves:
            target = state.pieces.get(move[2:4], "")
            piece = state.pieces.get(move[:2], "p").lower()
            score = 10 * VALUE[target.lower()] if target else 0
            score += 80 if move.endswith("q") else 0
            score -= {"k": 6, "q": 4, "r": 2}.get(piece, 0)
            if best is None or score > best:
                best, choice = score, [move]
            elif score == best:
                choice.append(move)
        return self.rng.choice(choice)


def main():
    """Entry point, called by the Dockerfile ENTRYPOINT."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run_bot(url, FogBot(), token=os.environ.get("CHIPZEN_TOKEN"), ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
