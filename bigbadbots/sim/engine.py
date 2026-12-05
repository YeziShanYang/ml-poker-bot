"""The arena's engine is the bot's own fitted engine (``bot/b3/engine.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

_BOT = Path(__file__).resolve().parents[1] / "bot"
if str(_BOT) not in sys.path:
    sys.path.insert(0, str(_BOT))

from b3.engine import *  # noqa: E402,F401,F403
from b3.engine import Build, Engine, Fighter  # noqa: E402,F401
