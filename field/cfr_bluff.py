# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Bluff-heavy big-bettor on cfr_bot's blueprint (`field/cfr_styles.py`, style "bluff").

For training: `ppo.py --population --agent-bots cfr_bluff --agent-share ...`; for evaluation:
opponent name `x:cfr_bluff`."""

try:
    from .cfr_styles import make as _make
except ImportError:  # imported as a top-level module
    from cfr_styles import make as _make


def make(seed=0, **kw):
    return _make("bluff", seed=seed, **kw)
