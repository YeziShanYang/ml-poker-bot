# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The habits tool: what it counts, and that its table compiles into the belief. And what the belief remembers."""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
GAMES = "1 1 d2d4 d7d5 c1f4 g8f6 e2e3 b8c6\n0 1 d2d4 g8f6 c1f4 d7d5 e2e3 b8c6\n1 1 d2d4 d7d5 c2c4 d5c4\n"


def test_habits_count_moves_by_own_arrangement(tmp_path):
    shutil.copytree(ROOT / "bot" / "engine", tmp_path / "bot" / "engine")
    shutil.copytree(ROOT / "tools", tmp_path / "tools")
    games = tmp_path / "games.txt"
    games.write_text(GAMES)
    tool, table = tmp_path / "habits", tmp_path / "bot" / "engine" / "habits_table.h"

    def build():
        subprocess.run(["g++", "-O2", "-std=c++17", "-pthread", str(tmp_path / "tools" / "habits.cpp"), "-o", str(tool)], check=True)

    build()
    subprocess.run([str(tool), "write", str(table), str(games)], check=True)
    rows = [tuple(int(x, 0) for x in r) for r in re.findall(r"\{(0x\w+)ULL, (\d+), (\d+), (\d+)\}", table.read_text())]
    count = {}
    for _, start, end, n in rows:
        count[start, end] = count.get((start, end), 0) + n
    assert count[11, 27] == 3  # d2d4 in every game
    assert count[2, 29] == 2 and count[10, 26] == 1  # after d4: Bf4 twice, c4 once
    # Black's knight reaches c6 from one arrangement, whichever way round d5 and Nf6 came.
    assert [r[3] for r in rows if r[1:3] == (57, 42)] == [2]
    assert (35, 26) not in count  # captures depend on the opponent and are not habits
    build()  # the written table is valid C++
    out = subprocess.run([str(tool), "score", str(games), "-", "3", "500"], check=True, capture_output=True, text=True).stdout
    assert "all" in out


def test_the_belief_remembers_the_opponents_last_move(tmp_path):
    (tmp_path / "p.cpp").write_text(r"""
#include "bot/engine/player.h"
#include "bot/engine/habits_table.h"
#include "bot/engine/weights.h"
const fog::Tables fog::T;
using namespace fog;
int main(int argc, char** argv) {
    Pos p;
    p.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    Belief b;
    b.par.cap = 3000;
    b.start(p, WHITE);
    for (int i = 1; i < argc; i++) {
        Move m = parse_uci(argv[i]);
        if (p.side == WHITE) {
            View v;
            v.of(p, WHITE);
            b.see(v);
            b.play(m);
        }
        p.make(m);
    }
    View v;
    v.of(p, WHITE);
    b.see(v);
    for (const Particle& x : b.at) if (x.p.hash() == p.hash()) printf("%d %d %d\n", x.own.from, x.own.to, int(x.own.took));
}
""")
    subprocess.run(["g++", "-O1", "-std=c++17", "-I", str(ROOT), "-o", str(tmp_path / "p"), str(tmp_path / "p.cpp")], check=True)

    def last(moves):
        return subprocess.run([str(tmp_path / "p"), *moves.split()], check=True, capture_output=True, text=True).stdout.split()

    # The knight reaches d5 only from f6; on e4 it takes our pawn.
    assert last("d2d4 g8f6 c2c4 f6d5") == ["45", "35", "0"]
    assert last("e2e4 g8f6 d2d4 f6e4") == ["45", "28", "1"]


def test_a_move_that_loses_the_queen_is_not_expected(tmp_path):
    (tmp_path / "p.cpp").write_text(r"""
#include "bot/engine/player.h"
#include "bot/engine/habits_table.h"
#include "bot/engine/weights.h"
const fog::Tables fog::T;
using namespace fog;
int main() {
    Pos p;
    p.from_fen("4k3/8/8/3q4/8/8/2P1P3/4K3 b - - 0 1");  // the pawns guard d3
    MoveList l;
    p.generate(l);
    float with[256], without[256];
    Search search;
    move_probabilities(p, l, 0, FITTED, with, Last(), Own(), &search);
    move_probabilities(p, l, 0, FITTED, without);
    for (int i = 0; i < l.n; i++) if (l.m[i] == parse_uci("d5d3")) printf("%g %g\n", with[i], without[i]);
    // Without time for any search the belief still works.
    for (double ms : {500., -1.}) {
        Belief b;
        b.par.search_ms = ms;
        p.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        b.start(p, WHITE);
        for (const char* m : {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"}) {
            if (p.side == WHITE) { View v; v.of(p, WHITE); b.see(v); b.play(parse_uci(m)); }
            p.make(parse_uci(m));
        }
        View v;
        v.of(p, WHITE);
        double sum = 0;
        printf("%d", int(b.see(v)));
        for (const Particle& x : b.at) sum += x.w;
        printf(" %.3f\n", sum);
    }
}
""")
    subprocess.run(["g++", "-O1", "-std=c++17", "-I", str(ROOT), "-o", str(tmp_path / "p"), str(tmp_path / "p.cpp")], check=True)
    out = subprocess.run([str(tmp_path / "p")], check=True, capture_output=True, text=True).stdout.split()
    assert float(out[0]) < float(out[1]) / 4
    assert out[2:] == ["1", "1.000"] * 2
