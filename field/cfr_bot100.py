# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""cfr_bot on its main blueprint (blueprint.npz, 100 bb) at every stack depth, as it played
before the blueprints at other depths: a baseline for comparisons. Opponent name
`x:cfr_bot100`. $CFR_BOT100_DATA, when set, names its data directory (otherwise it reads
the one cfr_bot reads), so the baseline can keep the original blueprint while cfr_bot
plays retrained ones."""

import os

try:
    from .cfr_bot import make as _make
except ImportError:  # imported as a top-level module
    from cfr_bot import make as _make


def make(seed=0, **kw):
    kw.setdefault("depths", False)
    kw.setdefault("data", os.environ.get("CFR_BOT100_DATA") or None)
    return _make(seed=seed, **kw)
