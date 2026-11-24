"""End-of-match lines for the Chipzen match log.

The platform keeps what the bot writes to stderr. At match end the bot writes the
outcome as the server reported it, its own counters, each opponent's observed
tendencies (raw frequencies, not the prior-smoothed rates the model sees) and our
stack over the match.

`result_line` accepts both `match_end` shapes in the SDK: the transport spec's
(`results[]` with `net_chips`, `final_stack`, `hands_won`, plus `finishing_order`
and `total_hands_played`) and the conformance suite's (`results[]` with `rank`
and `score`). Missing fields are left out.
"""

import numpy as np

from .opponents import (AGGRESSIVE, FACED_BET, FOLDED_TO_BET, HANDS, PASSIVE, PFR, RERAISE_CHANCES,
                        RERAISES, VPIP)

STACK_POINTS = 20  # how many points of the stack history to print


def _pct(num, den):
    return f"{100.0 * num / den:.0f}%" if den else "-"


def result_line(message, my_seat):
    results = [r for r in (message.get("results") or []) if isinstance(r, dict)]
    order = [f for f in (message.get("finishing_order") or []) if isinstance(f, dict)]
    mine = next((r for r in results if r.get("seat") == my_seat), None)
    parts = [f"match result: {message.get('reason', 'no reason given')}"]
    if message.get("mode"):
        parts.append(f"mode {message['mode']}")
    place = next((f.get("place") for f in order if f.get("seat") == my_seat), None)
    if place is None and mine is not None:
        place = mine.get("rank")
    if place is not None:
        parts.append(f"place {place} of {max(len(results), len(order))}")
    if mine is not None:
        for key, label in (("net_chips", "net chips"), ("final_stack", "final stack"),
                           ("score", "score"), ("hands_won", "hands won")):
            if key in mine:
                parts.append(f"{label} {mine[key]}")
        if mine.get("bot_errors"):
            parts.append(f"actions rejected by the server {len(mine['bot_errors'])}")
        latency = mine.get("decision_latency_samples_ms") or []
        if latency:
            parts.append(f"server-measured latency max {max(latency):.0f} ms")
    if "total_hands_played" in message:
        parts.append(f"{message['total_hands_played']} hands")
    return ", ".join(parts)


def opponent_lines(tracker, names, my_seat):
    lines = []
    for seat in sorted(tracker.counts):
        c = tracker.counts[seat]
        hands = int(c[HANDS])
        if seat == my_seat or hands == 0:
            continue
        lines.append(
            f"opponent seat {seat} {names.get(seat, '')!r}: {hands} hands, "
            f"VPIP {_pct(c[VPIP], hands)}, preflop raise {_pct(c[PFR], hands)}, "
            f"reraise {_pct(c[RERAISES], c[RERAISE_CHANCES])}, "
            f"postflop aggression {_pct(c[AGGRESSIVE], c[AGGRESSIVE] + c[PASSIVE])}, "
            f"fold to a bet {_pct(c[FOLDED_TO_BET], c[FACED_BET])}")
    return lines


def stack_line(history):
    """history: list of (hand number, our stack after the hand, big blind in that hand)."""
    if not history:
        return None
    idx = np.unique(np.linspace(0, len(history) - 1, min(len(history), STACK_POINTS)).round().astype(int))
    points = ", ".join(f"{history[i][0]}: {history[i][1]} ({history[i][2]})" for i in idx)
    return f"our stack after hand (big blind): {points}"
