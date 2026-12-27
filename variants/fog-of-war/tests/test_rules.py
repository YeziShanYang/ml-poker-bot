# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The engine's moves and visibility against python-chess and the SDK's recorded requests."""

import json
import random
import time
from pathlib import Path

import chess
import chipzen
import pytest

FIXTURE = Path(chipzen.__file__).parent / "fixtures" / "fogofwar" / "move.json"


def expected(board):
    """Moves and visible squares by the Chipzen rules, worked out with python-chess."""
    us = board.turn
    moves = {m.uci() for m in board.pseudo_legal_moves if not board.is_castling(m)}
    back = 0 if us else 56
    if board.has_kingside_castling_rights(us) and not any(board.piece_at(back + f) for f in (5, 6)):
        moves.add(chess.Move(back + 4, back + 6).uci())
    if board.has_queenside_castling_rights(us) and not any(board.piece_at(back + f) for f in (1, 2, 3)):
        moves.add(chess.Move(back + 4, back + 2).uci())
    seen = set(chess.SquareSet(board.occupied_co[us])) | {chess.parse_square(m[2:4]) for m in moves}
    for m in board.pseudo_legal_moves:
        if board.is_en_passant(m):
            seen.add(chess.square(chess.square_file(m.to_square), chess.square_rank(m.from_square)))
    return moves, seen


def inspect(engine, fen):
    words = engine.ask(f"inspect {fen}").split()
    seen = int(words[1], 16)
    return set(words[2:]), {s for s in range(64) if seen >> s & 1}


def test_random_games_match_python_chess(engine):
    rng = random.Random(1)
    ep = castles = 0
    for _ in range(60):
        board = chess.Board()
        for _ in range(120):
            moves, seen = expected(board)
            assert inspect(engine, board.fen(en_passant="fen")) == (moves, seen), board.fen()
            ep += any(board.is_en_passant(m) for m in board.pseudo_legal_moves)
            castles += any(m in moves for m in ("e1g1", "e1c1", "e8g8", "e8c8"))
            move = chess.Move.from_uci(rng.choice(sorted(moves)))
            if board.piece_type_at(move.to_square) == chess.KING:
                break
            board.push(move)
    assert ep > 10 and castles > 10


@pytest.mark.skipif(not FIXTURE.exists(), reason="the SDK ships no recorded requests")
def test_recorded_requests(engine):
    pairs = json.loads(FIXTURE.read_text())["pairs"]
    assert pairs
    for pair in pairs:
        s = pair["request"]["state"]
        own = {q for q, c in s["pieces"].items() if c.isupper() == (s["side"] == "white")}
        shown = own | {m[2:4] for m in s["legal_moves"]}
        extra = set(s["visible"]) - shown
        assert not shown - set(s["visible"])
        for q in extra:  # only a pawn that can be taken en passant
            assert s["pieces"][q].lower() == "p"


def board_of(fen):
    board = chess.Board(fen)
    _, seen = expected(board)
    return "".join(board.piece_at(s).symbol() if board.piece_at(s) else "." if s in seen else "?" for s in range(64))


@pytest.mark.parametrize(
    "draws, fen, draws_now",
    [
        # One quiet move from the 50-move draw; only a pawn move plays on.
        ("even", "7k/8/8/8/8/1q6/7P/7K w - - 99 80", True),  # a queen down: take the draw
        ("black", "7k/8/8/8/8/1q6/7P/7K w - - 99 80", False),  # it would be a loss
        ("even", "3r2k1/5ppp/8/8/8/8/K5P1/4r3 b - - 99 80", False),  # ahead: play on
        ("black", "3r2k1/5ppp/8/8/8/8/K5P1/4r3 b - - 99 80", True),  # it is a win
    ],
)
def test_what_a_draw_is_worth(engine, draws, fen, draws_now):
    side = "white" if " w " in fen else "black"
    engine.p.stdin.write(f"draws {draws}\n")
    assert engine.ask(f"new {side} 1 {fen}") == "newok"
    move = engine.ask(f"turn {board_of(fen)} - - {time.monotonic() * 1000 + 500:.1f}").split()[1]
    board = chess.Board(fen)
    m = chess.Move.from_uci(move)
    quiet = board.piece_type_at(m.from_square) != chess.PAWN and not board.is_capture(m)
    assert quiet == draws_now, move
