# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "bot"))

pytest.importorskip("poker_agent_sdk", reason="needs the event SDK; see README > Setup")


class State(SimpleNamespace):
    """A hand-built GameState: only the attributes a test needs, plus `can`."""

    def can(self, kind):
        return self.legal.get(kind)


@pytest.fixture
def make_state():
    return State
