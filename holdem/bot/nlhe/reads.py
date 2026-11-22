"""Range reads: the range model's prediction turned into features the policy can use.

`read_batch` runs the range model on heads-up decisions and returns, per decision, the
predicted distribution over the opponent's real combos (5% mixed with uniform as a
hedge), our pot share against it and how concentrated it is. The live bot and the
trainer both call it, so the policy sees the same features in both.

Pot share against a distribution is exact on the river (every combo evaluated, weighted)
and sampled earlier: `EQUITY_SAMPLES` combos drawn from the distribution, each with its
own random runout.
"""

import numpy as np

from . import cards as C
from . import evaluator as E
from .features import EQUITY_SAMPLES
from .range_model import canonical_combo_index

UNIFORM_SHARE = 0.05


def predicted_ranges(model, obs, encs, memories):
    """(B, 1326) probabilities over real combos, blockers removed, 5% uniform mixed in."""
    cards = np.stack([e[0] for e in encs])
    numeric = np.stack([e[1] for e in encs])
    actions = np.stack([e[2] for e in encs])
    action_valid = np.stack([e[3] for e in encs])
    memory = np.stack([m[0] for m in memories])
    memory_valid = np.stack([m[1] for m in memories])
    logits = model.forward(cards, numeric, actions, action_valid, memory, memory_valid)
    out = np.zeros((len(obs), C.N_COMBOS))
    for i, o in enumerate(obs):
        real = logits[i][canonical_combo_index(o.hole, o.board)]
        live = ~C.blocked_mask(list(o.hole) + list(o.board))
        real = np.where(live, real, -np.inf)
        p = np.exp(real - real.max())
        p /= p.sum()
        out[i] = (1 - UNIFORM_SHARE) * p + UNIFORM_SHARE * live / live.sum()
    return out


def concentration(probs, obs):
    """1 - entropy / log(live combos): 0 for a uniform guess, 1 for a single combo."""
    out = np.zeros(len(obs))
    for i, o in enumerate(obs):
        p = probs[i][probs[i] > 0]
        out[i] = 1.0 - float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 1.0
    return out


def equity_vs_ranges(holes, boards, probs, rng, samples=EQUITY_SAMPLES):
    """Pot share of each hole against its opponent distribution (rows of `probs`)."""
    out = np.zeros(len(holes))
    groups = {}
    for i, b in enumerate(boards):
        groups.setdefault(len(b), []).append(i)
    for k, idx in groups.items():
        if k == 5:
            for i in idx:
                values = E.combo_values(list(boards[i]))
                mine = E.evaluate_one(list(holes[i]) + list(boards[i]))
                p = probs[i] * (values >= 0)
                win = (values < mine) + 0.5 * (values == mine)
                out[i] = float((p * win).sum() / p.sum())
            continue
        g = len(idx)
        hole = np.array([holes[i] for i in idx], dtype=np.int64)
        board = np.array([boards[i] for i in idx], dtype=np.int64).reshape(g, k)
        draws = np.empty((g, samples), dtype=np.int64)
        u = rng.random((g, samples))
        for r, i in enumerate(idx):
            cum = np.cumsum(probs[i])
            draws[r] = np.minimum(np.searchsorted(cum, u[r] * cum[-1]), C.N_COMBOS - 1)
        opp = C.COMBOS[draws].astype(np.int64)  # (g, S, 2)
        missing = 5 - k
        known = np.concatenate([np.broadcast_to(hole[:, None], (g, samples, 2)),
                                np.broadcast_to(board[:, None], (g, samples, k)), opp], axis=-1)
        run = rng.integers(0, 52, size=(g, samples, missing))
        for _ in range(64):
            if missing == 0:
                break
            bad = (run[..., None] == known[..., None, :]).any(-1)
            for j in range(1, missing):
                bad[..., j] |= (run[..., :j] == run[..., j:j + 1]).any(-1)
            if not bad.any():
                break
            run[bad] = rng.integers(0, 52, size=int(bad.sum()))
        full = np.concatenate([np.broadcast_to(board[:, None], (g, samples, k)), run], axis=-1)
        mine = E.evaluate(np.concatenate([np.broadcast_to(hole[:, None], (g, samples, 2)), full], -1))
        theirs = E.evaluate(np.concatenate([opp, full], axis=-1))
        share = np.where(mine > theirs, 1.0, np.where(mine == theirs, 0.5, 0.0))
        out[idx] = share.mean(axis=1)
    return out


def read_batch(model, obs, encs, memories, rng):
    """(probs (B, 1326), [(equity vs range, concentration)] per decision)."""
    probs = predicted_ranges(model, obs, encs, memories)
    eq = equity_vs_ranges([o.hole for o in obs], [o.board for o in obs], probs, rng)
    conc = concentration(probs, obs)
    return probs, list(zip(eq.tolist(), conc.tolist()))
