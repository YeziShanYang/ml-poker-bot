# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The habits tool: what it counts, and that its table compiles into the belief."""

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
