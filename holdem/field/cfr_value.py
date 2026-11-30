"""Value-heavy big-bettor on cfr_bot's blueprint (`field/cfr_styles.py`, style "value").

For training: `ppo.py --population --agent-bots cfr_value --agent-share ...`; for evaluation:
opponent name `x:cfr_value`."""

try:
    from .cfr_styles import make as _make
except ImportError:  # imported as a top-level module
    from cfr_styles import make as _make


def make(seed=0, **kw):
    return _make("value", seed=seed, **kw)
