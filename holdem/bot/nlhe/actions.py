"""The abstract action set the policy chooses from, and its translation to Chipzen.

Six actions: fold, check/call, three raise sizes and all-in. A raise of fraction f
goes to `current bet + f * (pot after calling)`, so the same three fractions give
2, 2.5 and 3.5 big-blind opens heads-up, 3-bets of about 4.2, 6.3 and 8.8 big
blinds against a 2.5 big-blind open, and 33%, 75% and 125% pot bets after the flop.
Sizes are clamped into the legal range. A size that reaches the all-in, or that
duplicates a smaller size after clamping, is masked so each legal Chipzen action
appears once.
"""

import numpy as np

FOLD, CALL, SMALL, MEDIUM, LARGE, ALLIN = range(6)
N_ACTIONS = 6
NAMES = ("fold", "check/call", "raise 1/3", "raise 3/4", "raise 5/4", "all-in")
FRACTIONS = (0.33, 0.75, 1.25)


def raise_totals(o):
    """Raise-to totals for the three sizes (before masking)."""
    pot_after_call = o.pot + o.to_call
    low = min(o.min_raise, o.max_raise)
    out = []
    for f in FRACTIONS:
        total = int(round(o.current_bet + f * pot_after_call))
        out.append(max(low, min(o.max_raise, total)))
    return out


def legal_mask(o):
    mask = np.zeros(N_ACTIONS, dtype=bool)
    mask[FOLD] = "fold" in o.valid
    mask[CALL] = "check" in o.valid or "call" in o.valid
    if "raise" in o.valid:
        mask[ALLIN] = True
        previous = None
        for k, total in enumerate(raise_totals(o)):
            if total < o.max_raise and total != previous:
                mask[SMALL + k] = True
            previous = total
    if not mask.any():
        mask[CALL] = True
    return mask


def to_chipzen(o, action):
    """(action name, raise-to amount) on the wire for an abstract action."""
    if action == FOLD and "fold" in o.valid:
        return "fold", 0
    if action in (SMALL, MEDIUM, LARGE) and "raise" in o.valid:
        return "raise", raise_totals(o)[action - SMALL]
    if action == ALLIN and "raise" in o.valid:
        return "raise", o.max_raise
    if "check" in o.valid:
        return "check", 0
    if "call" in o.valid:
        return "call", 0
    return ("fold", 0) if "fold" in o.valid else ("check", 0)
