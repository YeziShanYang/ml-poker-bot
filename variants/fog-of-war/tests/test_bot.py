# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Whole games through bot.py, on a clock, with a referee that hides the board."""

import random
import re
import signal
import time
from types import SimpleNamespace

import chess
import pytest
from test_rules import expected

import bot as fog


def state_of(board, mine, bank, window=300):
    moves, seen = expected(board)
    names = chess.square_name
    pieces = {names(s): board.piece_at(s).symbol() for s in seen if board.piece_at(s)}
    own = "".join(c for c in board.castling_xfen() if c != "-" and c.isupper() == board.turn) or "-"
    return SimpleNamespace(
        side="white" if board.turn else "black", ply=board.ply(), start_fen=chess.STARTING_FEN, my_moves=list(mine),
        visible=sorted(names(s) for s in seen), pieces=pieces, castling=own, legal_moves=sorted(moves),
        clock=SimpleNamespace(window_ms=window, my_bank_ms=bank, opp_bank_ms=bank),
    )


@pytest.fixture
def player(binary, monkeypatch):
    monkeypatch.setenv("FOG_ENGINE", binary)
    p = fog.FogBot()
    yield p
    if p.engine:
        p.engine.close(0.1)


def play(player, color, seed, each_turn=None, plies=80, window=300):
    """A game against random moves. Returns the winner, or None if it was cut off."""
    rng = random.Random(seed)
    board, mine, bank = chess.Board(), [], 9_000
    while board.ply() < plies:
        moves, _ = expected(board)
        if board.turn == color:
            s = state_of(board, mine, bank, window)
            if each_turn:
                each_turn(player, len(mine))
            began = time.monotonic()
            move = player.choose_move(s)
            bank -= max(0, (time.monotonic() - began) * 1000 - window)
            assert bank > 0
            assert move in moves
            mine.append(move)
        else:
            move = rng.choice(sorted(moves))
        m = chess.Move.from_uci(move)
        if board.piece_type_at(m.to_square) == chess.KING:
            return board.turn
        board.push(m)
    return None


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_beats_random_moves(player, color):
    for seed in range(2):  # the same bot object plays match after match
        assert play(player, color, seed) == color
    assert player.failures == 0


def test_engine_killed_mid_game(player):
    def kill(p, n):
        if n == 5:
            p.engine._proc.kill()
            p.engine._proc.wait()

    play(player, chess.WHITE, 3, kill, plies=30)
    assert player.engine.alive and player.synced


def test_engine_frozen_again_and_again(player):
    """A stalled engine costs a move and some bank, never the game, and is used again after."""
    for seed in range(20):  # moves made without the engine are weak: some games end within a few
        back = []

        def freeze(p, n):
            if n < 5:
                p.engine._proc.send_signal(signal.SIGSTOP)
            elif n > 5:
                back.append(p.synced)  # the engine answered the turn before

        play(player, chess.WHITE, seed, freeze, plies=20)
        if back:
            break
    assert player.failures == 5  # of the last game
    assert player.engine.alive and back and all(back)  # it still plays after more than a few failures


def test_a_crashing_fast_build_is_swapped_for_the_plain_one(binary, tmp_path, monkeypatch):
    fast = tmp_path / "engine-v3"
    fast.write_text("#!/bin/sh\nread a; echo readyok; read b; echo newok; read c; kill -ILL $$\n")
    fast.chmod(0o755)
    monkeypatch.setattr(fog, "PLAIN_ENGINE", binary)
    monkeypatch.setenv("FOG_ENGINE", str(fast))
    p = fog.FogBot()
    play(p, chess.WHITE, 7, plies=12)
    assert p.command == [binary] and p.synced and p.failures == 1
    p.engine.close(0.1)


def test_move_replaced_by_the_sdk(player):
    """If another move than ours was sent, the engine must not carry on from ours."""
    board = chess.Board()
    first = player.choose_move(state_of(board, [], 9_000))
    other = "a2a3" if first != "a2a3" else "h2h3"
    for m in (other, "e7e5"):
        board.push_uci(m)
    assert player.choose_move(state_of(board, [other], 9_000)) in expected(board)[0]
    assert player.synced and player.expected == 2


def test_plays_without_an_engine(monkeypatch):
    monkeypatch.setenv("FOG_ENGINE", "/nonexistent")
    play(fog.FogBot(), chess.BLACK, 4, plies=60)


def test_fallback_prefers_the_king():
    s = SimpleNamespace(legal_moves=["a1a2", "a1a8", "a1h1"], pieces={"a1": "R", "a8": "k", "h1": "q"})
    b = fog.FogBot.__new__(fog.FogBot)
    b.rng = random.Random(1)
    assert b.fallback_move(s) == "a1a8"


def test_time_is_never_planned_past_the_bank():
    for bank in (0, 500, 8_000, 60_000):
        for ply in (0, 40, 299):
            assert fog.think_ms(1000, bank, ply) <= 1000 - fog.NETWORK_MS + max(0, bank - fog.BANK_KEEP_MS) / 12


def test_en_passant_is_read_from_the_legal_moves():
    pieces = {"g5": "P", "f5": "p", "d1": "K", "b2": "B"}
    assert fog.en_passant(["d1d2", "g5f6", "g5g6"], pieces) == "f6"
    assert fog.en_passant(["d1e2", "b2a3", "g5g6"], pieces) == "-"


def test_no_turn_ends_on_a_shallow_search(binary, monkeypatch, caplog):
    """A turn uses its time or searches to the end. Version 4 played a quarter of its moves after one ply."""
    monkeypatch.setenv("FOG_ENGINE", binary)
    caplog.set_level("INFO", logger="fog")
    shallow = turns = 0
    sides = [fog.FogBot(), fog.FogBot()]
    for p in sides:
        p.rng.seed(5)
    board, mine = chess.Board(), ([], [])
    while board.ply() < 60:
        s = state_of(board, mine[board.turn], 9_000, 400)
        caplog.clear()
        began = time.monotonic()
        move = sides[board.turn].choose_move(s)
        took = time.monotonic() - began
        depth = [int(d) for m in caplog.messages for d in re.findall(r"depth=(\d+)", m)]
        mine[board.turn].append(move)
        m = chess.Move.from_uci(move)
        if board.piece_type_at(m.to_square) == chess.KING:
            break
        turns += 1
        shallow += depth[0] < 8 and took < 0.1  # 190 ms were planned
        board.push(m)
    for p in sides:
        p.engine.close(0.1)
    assert turns > 25 and shallow <= 1, (turns, shallow)


@pytest.mark.parametrize("rules, said", [("fogofwar-1.0", "draws even"), ("fogofwar-armageddon-1.0", "draws black"), (None, "draws even")])
def test_the_engine_is_told_of_a_tie_break(player, rules, said):
    """In a bracket's third game a draw is a win for Black."""
    if rules:
        player.game_config = SimpleNamespace(rule_set_id=rules)
    sent, send = [], player.engine.send
    player.engine.send = lambda line: sent.append(line) or send(line)
    assert play(player, chess.WHITE, 1, plies=2) is None
    assert sent.count(said) == 1 and sent.index(said) < next(i for i, x in enumerate(sent) if x.startswith("new "))
