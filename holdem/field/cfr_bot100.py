"""cfr_bot on its main blueprint (blueprint.npz, 100 bb) at every stack depth, as it played
before the blueprints at other depths: a baseline for comparisons. Opponent name
`x:cfr_bot100`."""

try:
    from .cfr_bot import make as _make
except ImportError:  # imported as a top-level module
    from cfr_bot import make as _make


def make(seed=0, **kw):
    kw.setdefault("depths", False)
    return _make(seed=seed, **kw)
