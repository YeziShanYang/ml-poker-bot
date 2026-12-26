# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Loading bots for the arena, and calling them the way the SDK client does.

A bot is named ``path/to/file.py:ClassName`` or by a short alias. The arena
calls ``on_match_start``, then ``decide()`` on each parsed ``turn_request``
(the SDK's own parser), then ``on_match_end``. A bot that raises or returns a
malformed answer gets the protocol default for that call, as on the platform.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import time
from pathlib import Path

from chipzen.bigbadbots import parse_bigbadbots_turn_request

ROOT = Path(__file__).resolve().parents[1]

ALIASES = {
    "b3": f"{ROOT / 'bot' / 'bot.py'}:B3Bot",
    "b3v2": f"{ROOT / 'field' / 'b3v2' / 'bot.py'}:B3Bot",
    "b3v1": f"{ROOT / 'field' / 'b3v1' / 'bot.py'}:B3Bot",
    "librarian": f"{ROOT / 'field' / 'clone.py'}:TheLibrarian",
    "shadowboxer": f"{ROOT / 'field' / 'clone.py'}:ShadowBoxer",
    "nobrakes": f"{ROOT / 'field' / 'clone.py'}:NoBrakes",
    "overthinker": f"{ROOT / 'field' / 'clone.py'}:Overthinker",
    "librarian-s": f"{ROOT / 'field' / 'clone.py'}:TheLibrarianSampled",
    "shadowboxer-s": f"{ROOT / 'field' / 'clone.py'}:ShadowBoxerSampled",
    "rusher": f"{ROOT / 'field' / 'rusher.py'}:Rusher",
    "zoner": f"{ROOT / 'field' / 'zoner.py'}:Zoner",
    "turtle": f"{ROOT / 'field' / 'turtle.py'}:Turtle",
    "idler": f"{ROOT / 'field' / 'baselines.py'}:Idler",
    "random": f"{ROOT / 'field' / 'baselines.py'}:RandomBot",
    "masher": f"{ROOT / 'field' / 'baselines.py'}:Masher",
    "blocker": f"{ROOT / 'field' / 'baselines.py'}:Blocker",
}

_CLASSES: dict[str, type] = {}


def _inside(module, folder: Path) -> bool:
    file = getattr(module, "__file__", None)
    return file is not None and folder in Path(file).resolve().parents


def load_class(spec: str):
    spec = ALIASES.get(spec, spec)
    if spec in _CLASSES:
        return _CLASSES[spec]
    path, _, name = spec.rpartition(":")
    path = Path(path).resolve()
    # A bot folder may import its own modules (bot.py imports b3). Two folders
    # can hold different versions under one name, so the names of this folder
    # are cleared while it loads, and the other bot's put back after.
    folder = str(path.parent)
    own = {p.stem for p in path.parent.iterdir() if p.suffix in (".py", ".so") or (p / "__init__.py").exists()}
    others = {k: m for k, m in sys.modules.items() if k.split(".")[0] in own and not _inside(m, path.parent)}
    for k in others:
        del sys.modules[k]
    sys.path.insert(0, folder)
    module_name = f"arena_bot_{abs(hash(str(path)))}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
        sys.modules.update(others)
    cls = getattr(module, name)
    _CLASSES[spec] = cls
    return cls


DEFAULTS = {"choose_body": None, "bid": 0, "fit": {}, "act": "idle"}


class Player:
    """One bot in one match."""

    def __init__(self, spec: str, label: str | None = None):
        self.spec = spec
        self.label = label or spec
        self.bot = load_class(spec)()
        self.decide_ms: list[float] = []
        self.errors = 0
        self.last_fight_action = "idle"

    def match_start(self, message: dict) -> None:
        self._hook("on_match_start", message)

    def match_end(self, message: dict) -> None:
        self._hook("on_match_end", message)

    def _hook(self, name: str, message: dict) -> None:
        """Call a lifecycle hook, keeping its printed log lines for inspection."""
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                getattr(self.bot, name)(message)
        except Exception:
            self.errors += 1
        self.log = getattr(self, "log", "") + buffer.getvalue()

    def ask(self, request: dict):
        """The bot's answer as (action, params), or None for the protocol default."""
        start = time.perf_counter()
        try:
            state = parse_bigbadbots_turn_request(request)
            answer = self.bot.decide(state)
        except Exception:
            self.errors += 1
            return None
        finally:
            self.decide_ms.append((time.perf_counter() - start) * 1000.0)
        if answer is None or getattr(answer, "action", None) not in request["valid_actions"]:
            self.errors += 1
            return None
        return answer.action, dict(answer.params or {})
