# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
import subprocess
import sys
from pathlib import Path

import pytest

BOT = Path(__file__).parents[1] / "bot"
sys.path.insert(0, str(BOT))


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    out = tmp_path_factory.mktemp("engine") / "engine"
    subprocess.run(["g++", "-O2", "-std=c++17", str(BOT / "engine" / "main.cpp"), "-o", str(out)], check=True)
    return str(out)


@pytest.fixture
def engine(binary):
    class Engine:
        def __init__(self):
            self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

        def ask(self, line):
            self.p.stdin.write(line + "\n")
            return self.p.stdout.readline().strip()

    e = Engine()
    yield e
    e.p.stdin.close()
    e.p.wait(5)
