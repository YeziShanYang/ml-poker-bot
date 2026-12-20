# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""What an episode pays, and a potential for per-hand reward shaping.

v7 trains each format on the result the event actually scores instead of chips:

- heads-up matches and single-elimination brackets pay 1 for winning the freezeout and 0
  for losing it (`MatchWin`);
- 6-max tournament tables (`nlhe`/6-max code implements its own `Objective`): a first-round
  table plays until `advance` players remain, who carry their chips to the next round; the
  final table pays the winner only.

A match is long and pays once, so per-hand rewards come from a potential Phi over the public
tournament state at hand boundaries (Ng, Harada and Russell, 1999):

    r(hand) = Phi(state after the hand) - Phi(state before it),  Phi(terminal) = payoff.

The rewards of an episode add up to payoff - Phi(start), and shaping of this form leaves the
optimal policy unchanged whatever Phi is; a Phi close to the true expected payoff only makes
the signal denser and less noisy. When a hand ends in an all-in before the river, the
realized runout is replaced by its expectation (`expected_phi`: the equity-weighted Phi of
the win and lose outcomes), which removes that card luck without bias.

Phi is a fitted estimate of the eventual payoff from the public state (`fit`), refit from the
policy's own episodes between training stages. Objectives travel to rollout workers as plain
dicts (`to_dict` / `from_dict`).
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
TOURNAMENT_MODEL = HOLDEM / "bot" / "models" / "tournament.npz"


@dataclass(frozen=True)
class TourneyState:
    """The public tournament state at a hand boundary.

    `stacks`: chips per seat (0 for a busted seat); `bb`: the big blind of the next hand (of the
    hand just played, at the end); `advance`: how many players finish the table (1: the winner
    takes all); `final`: whether this table pays only its winner (a heads-up match or a final
    table) rather than sending `advance` players on with their chips; `extra`: anything an
    objective needs beyond that (round number, field size, ...)."""

    stacks: tuple
    bb: int
    advance: int = 1
    final: bool = True
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def total(self):
        return int(sum(self.stacks))

    @property
    def players_left(self):
        return sum(1 for x in self.stacks if x > 0)

    @property
    def done(self):
        return self.players_left <= self.advance

    def share(self, seat):
        return self.stacks[seat] / max(1, self.total)


class Objective:
    """Payoff of a finished table and a potential over unfinished ones (see the module notes)."""

    kind = "base"

    def payoff(self, st, seat):
        """What the finished table `st` pays `seat`."""
        raise NotImplementedError

    def potential(self, st, seat):
        """Estimated eventual payoff of `seat` from the unfinished state `st`."""
        raise NotImplementedError

    def phi(self, st, seat):
        """Phi: the payoff once the table is over, else the potential."""
        return float(self.payoff(st, seat) if st.done else self.potential(st, seat))

    def shaped_reward(self, before, after, seat):
        return self.phi(after, seat) - self.phi(before, seat)

    def expected_phi(self, outcomes, seat):
        """Phi in expectation over an all-in runout: `outcomes` is [(probability, state)]."""
        return float(sum(p * self.phi(st, seat) for p, st in outcomes))

    def fit(self, samples):
        """A refit copy from `samples` [(state, seat, payoff)]: the potential at each hand
        boundary of the policy's episodes and what the episode finally paid."""
        return self

    def to_dict(self):
        raise NotImplementedError


def win_prob(share, k):
    """W(s) = (1 - exp(-k s)) / (1 - exp(-k)): the chance of winning a winner-take-all
    freezeout from chip share s for a player whose edge is k (k > 0: concave, k = 0: s)."""
    share = np.clip(np.asarray(share, dtype=np.float64), 0.0, 1.0)
    if abs(k) < 1e-4:
        return share + k * share * (1 - share) / 2
    return np.expm1(-k * share) / np.expm1(-k)


def default_edge_scale(path=TOURNAMENT_MODEL):
    """The heads-up match-win model's edge at its reference depth for opponents with no
    history (`nlhe.tournament`), the starting point for `MatchWin`; 1.0 without the model."""
    try:
        import sys
        if str(HOLDEM / "bot") not in sys.path:
            sys.path.insert(0, str(HOLDEM / "bot"))
        from nlhe.features import DEFAULT_OPPONENT
        from nlhe.tournament import TournamentModel
        m = TournamentModel(path)
        return float(m.edge(DEFAULT_OPPONENT, m.ref_total_bb)), float(m.ref_total_bb)
    except Exception:  # noqa: BLE001
        return 1.0, 200.0


class MatchWin(Objective):
    """A winner-take-all freezeout (heads-up matches, brackets and final tables): payoff 1 for
    holding every chip at the end, else 0. Potential W(share; k) with the edge k = scale x
    (total chips in big blinds) / ref_total_bb, so the edge an advantage brings shrinks as
    the blinds rise (the form of `nlhe.tournament`, without tendency inputs)."""

    kind = "match_win"

    def __init__(self, scale=None, ref_total_bb=None):
        if scale is None or ref_total_bb is None:
            s, r = default_edge_scale()
            scale = s if scale is None else scale
            ref_total_bb = r if ref_total_bb is None else ref_total_bb
        self.scale, self.ref_total_bb = float(scale), float(ref_total_bb)

    def edge(self, st):
        return self.scale * (st.total / max(1, st.bb)) / self.ref_total_bb

    def payoff(self, st, seat):
        return 1.0 if st.stacks[seat] > 0 and st.players_left == 1 else 0.0

    def potential(self, st, seat):
        return float(win_prob(st.share(seat), self.edge(st)))

    def fit(self, samples, grid=np.linspace(-4.0, 12.0, 161)):
        """Maximum-likelihood edge scale for the episodes' outcomes (a grid, then a local refine)."""
        rows = [(st.share(seat), st.total / max(1, st.bb), y) for st, seat, y in samples if not st.done]
        if len(rows) < 50:
            return MatchWin(self.scale, self.ref_total_bb)
        s = np.array([r[0] for r in rows])
        tbb = np.array([r[1] for r in rows])
        y = np.array([r[2] for r in rows], dtype=np.float64)

        def nll(c):
            w = np.clip(np.array([win_prob(si, c * ti / self.ref_total_bb) for si, ti in zip(s, tbb)]),
                        1e-6, 1 - 1e-6)
            return -float(np.sum(y * np.log(w) + (1 - y) * np.log(1 - w)))

        best = min(grid, key=nll)
        step = grid[1] - grid[0]
        lo, hi = best - step, best + step
        for _ in range(30):  # golden-section refine
            a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
            if nll(a) < nll(b):
                hi = b
            else:
                lo = a
        return MatchWin(0.5 * (lo + hi), self.ref_total_bb)

    def to_dict(self):
        return {"kind": self.kind, "scale": self.scale, "ref_total_bb": self.ref_total_bb}


REGISTRY = {MatchWin.kind: MatchWin}


def register(cls):
    """Make an Objective subclass available to `from_dict` (the 6-max objective registers here)."""
    REGISTRY[cls.kind] = cls
    return cls


def from_dict(d):
    d = dict(d)
    kind = d.pop("kind")
    if kind not in REGISTRY:
        raise ValueError(f"unknown objective {kind!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[kind](**d)


def allin_outcomes(start_stacks, contrib, seats, equity):
    """[(probability, stacks after)] of a two-player all-in from `start_stacks` with `contrib`
    put in by each seat this hand: `seats` = (a, b), `equity` = a's pot share. Chips other
    seats put in (dead money) go to the winner; a tie splits the matched part. Heads-up
    callers only (multiway all-ins keep their realized result)."""
    a, b = seats
    m = min(contrib[a], contrib[b])
    dead = sum(contrib) - contrib[a] - contrib[b]
    base = list(start_stacks)
    for s in range(len(base)):
        base[s] -= contrib[s]
    base[a] += contrib[a] - m  # uncalled chips come back
    base[b] += contrib[b] - m
    win_a, win_b = list(base), list(base)
    win_a[a] += 2 * m + dead
    win_b[b] += 2 * m + dead
    eq = float(min(1.0, max(0.0, equity)))
    return [(eq, tuple(win_a)), (1.0 - eq, tuple(win_b))]


def log_loss(objective, samples):
    """Mean negative log-likelihood of the episodes' payoffs (0/1) under the potential: a fit check."""
    out = []
    for st, seat, y in samples:
        if st.done:
            continue
        w = min(1 - 1e-6, max(1e-6, objective.potential(st, seat)))
        out.append(-(y * math.log(w) + (1 - y) * math.log(1 - w)))
    return float(np.mean(out)) if out else float("nan")
