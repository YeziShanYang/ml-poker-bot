# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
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

An optional all-in rule (`allin_allowed`, parameters K and B) narrows the action set: the
all-in as a bet or raise is offered only when it is close to the largest regular size or
the stacks are short. A policy trained with it carries (K, B) in its weight file
(`ALLIN_RULE_KEY`), and every consumer that turns its logits into probabilities applies
the rule from there (`apply_allin_rule`), so the policy plays with the action set it was
trained on. Weights without that entry play the unrestricted set.
"""

import numpy as np

from .obs import opponents_in_hand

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


ALLIN_RULE_KEY = "cfg_allin_rule"  # weight-file entry [K, B] of a policy trained with the all-in rule
ALLIN_RULE_DEFAULT = (2.5, 20.0)


def allin_allowed(o, rule, n_actions=N_ACTIONS):
    """Whether the all-in action is offered under the all-in rule `rule` = (K, B).

    The all-in is measured the way the regular sizes are: by how far it raises the current
    bet, in pots after calling (the 2x size raises by 2.0). Only chips some opponent still
    in the hand can match count, so covering a short stack is not an overbet. It is offered
    when any of these holds:

    - that raise is at most K pots after calling;
    - the effective stack at the start of the hand (ours against the deepest opponent still
      in it) is at most B big blinds;
    - one of the model's regular sizes (the first `n_actions` actions), clamped into the
      legal range, already reaches the effective all-in. Those sizes are masked in favor
      of ALLIN by `legal_mask`, so this keeps a size that exceeds the stack playable.

    Calling, including calling an all-in, is a different action and never restricted.
    `rule` None means no rule."""
    if rule is None or "raise" not in o.valid:
        return True
    k, b = rule
    me = o.seat
    opps = opponents_in_hand(o)
    if not opps:
        return True
    effective = min(o.start_stacks[me], max(o.start_stacks[s] for s in opps))
    if effective <= b * o.bb:
        return True
    target = min(o.max_raise, max(o.stacks[s] + o.bets[s] for s in opps))
    if target - o.current_bet <= k * (o.pot + o.to_call):
        return True
    return any(total >= target for action, total in zip(SIZE_ACTIONS, raise_totals(o)) if action < n_actions)


def apply_allin_rule(mask, o, rule, n_actions=N_ACTIONS):
    """`mask` (a legal mask) with ALLIN removed when the rule does not offer it; the same
    array when nothing changes. Masking it never leaves no legal action: fold or check/call
    is always legal when the all-in is."""
    if rule is None or ALLIN >= len(mask) or not mask[ALLIN] or allin_allowed(o, rule, n_actions):
        return mask
    out = mask.copy()
    out[ALLIN] = False
    return out if out.any() else mask


def parse_allin_rule(value):
    """(K, B) from "K,B", "on" (the defaults) or a pair; None for None, False, "" or "off"."""
    if value is None or value is False:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "off", "none"):
            return None
        if text == "on":
            return ALLIN_RULE_DEFAULT
        value = text.split(",")
    k, b = (float(x) for x in value)
    if k <= 0 or b < 0:
        raise ValueError(f"all-in rule needs K > 0 and B >= 0, not {k}, {b}")
    return k, b


def allin_rule_from_npz(data):
    """The (K, B) a policy weight file (an opened .npz) was trained with, or None."""
    if ALLIN_RULE_KEY not in data.files:
        return None
    return parse_allin_rule([float(x) for x in np.asarray(data[ALLIN_RULE_KEY]).ravel()[:2]])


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
