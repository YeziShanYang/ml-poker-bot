"""The abstract action set the policy chooses from, and its translation to Chipzen.

Seven actions: fold, check/call, four raise sizes and all-in. A raise of fraction f
goes to `current bet + f * (pot after calling)`, so the fractions 1/3, 3/4 and 5/4
give 2, 2.5 and 3.5 big-blind opens heads-up, 3-bets of about 4.2, 6.3 and 8.8 big
blinds against a 2.5 big-blind open, and 33%, 75% and 125% pot bets after the flop;
the fourth size, twice the pot, is the large bet short of all-in. Sizes are clamped
into the legal range. A size that reaches the all-in, or that duplicates a smaller
size after clamping, is masked so each legal Chipzen action appears once.

The 2x size was added after the first policies were trained, so it takes index 6,
after all-in: weights with six outputs keep their meaning, and `legal_mask(o, 6)`
is exactly the six-action mask those weights were trained with (the first six
entries of the seven-action mask). Code that pairs a model's logits with a mask
slices the mask to the model's output count.
"""

import numpy as np

FOLD, CALL, SMALL, MEDIUM, LARGE, ALLIN, XLARGE = range(7)
N_ACTIONS = 7
NAMES = ("fold", "check/call", "raise 1/3", "raise 3/4", "raise 5/4", "all-in", "raise 2x")
FRACTIONS = (0.33, 0.75, 1.25, 2.0)
SIZE_ACTIONS = (SMALL, MEDIUM, LARGE, XLARGE)  # raise sizes in order of size, as FRACTIONS
AGGRESSIVE = (SMALL, MEDIUM, LARGE, ALLIN, XLARGE)


def raise_totals(o):
    """Raise-to totals for the sizes in SIZE_ACTIONS (before masking)."""
    pot_after_call = o.pot + o.to_call
    low = min(o.min_raise, o.max_raise)
    out = []
    for f in FRACTIONS:
        total = int(round(o.current_bet + f * pot_after_call))
        out.append(max(low, min(o.max_raise, total)))
    return out


def raise_total(o, action):
    """Raise-to total for one size action."""
    return raise_totals(o)[SIZE_ACTIONS.index(action)]


def aggressive(n_actions=N_ACTIONS):
    """Indices of the raising actions among the first `n_actions`."""
    return [a for a in AGGRESSIVE if a < n_actions]


def legal_mask(o, n_actions=N_ACTIONS):
    """Legal abstract actions among the first `n_actions` (a model's output count)."""
    mask = np.zeros(n_actions, dtype=bool)
    mask[FOLD] = "fold" in o.valid
    mask[CALL] = "check" in o.valid or "call" in o.valid
    if "raise" in o.valid:
        mask[ALLIN] = True
        previous = None
        for action, total in zip(SIZE_ACTIONS, raise_totals(o)):
            if action >= n_actions:
                continue
            if total < o.max_raise and total != previous:
                mask[action] = True
            previous = total
    if not mask.any():
        mask[CALL] = True
    return mask


def to_chipzen(o, action):
    """(action name, raise-to amount) on the wire for an abstract action."""
    if action == FOLD and "fold" in o.valid:
        return "fold", 0
    if action in SIZE_ACTIONS and "raise" in o.valid:
        return "raise", raise_total(o, action)
    if action == ALLIN and "raise" in o.valid:
        return "raise", o.max_raise
    if "check" in o.valid:
        return "check", 0
    if "call" in o.valid:
        return "call", 0
    return ("fold", 0) if "fold" in o.valid else ("check", 0)
