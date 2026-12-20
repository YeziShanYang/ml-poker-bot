# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Small-ball grinder on cfr_bot's blueprint (`field/cfr_styles.py`, style "grinder").

For training: `ppo.py --population --agent-bots cfr_grinder --agent-share ...`; for evaluation:
opponent name `x:cfr_grinder`."""

try:
    from .cfr_styles import make as _make
except ImportError:  # imported as a top-level module
    from cfr_styles import make as _make


def make(seed=0, **kw):
    return _make("grinder", seed=seed, **kw)
