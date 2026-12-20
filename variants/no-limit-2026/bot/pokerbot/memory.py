# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent tendencies, carried between decisions in the table's memory bytes.

The platform keeps nothing between calls: any copy of the bot may answer any turn. The
only state is the `memory` bytes returned with each action and handed back on the bot's
next turn at that table. They hold per-seat action counts, updated from `state.events`
(everything that happened since our last turn), and serialize to under 1 KB.

Layout: {"s": {seat: [hands seen, VPIP hands, PFR hands, postflop raises, postflop calls]},
         "c": [street, seen this hand, voluntarily in this hand, raised this hand]}
"""

import json


def update(state, memory):
    """Parse `memory` defensively and fold in the events since our last turn."""
    try:
        m = json.loads(memory) if memory else {}
        if not isinstance(m, dict):
            m = {}
    except Exception:  # noqa: BLE001 - truncated or corrupt memory starts over.
        m = {}
    stats = m.get("s")
    if not isinstance(stats, dict):
        stats = {}
    current = m.get("c")
    if not isinstance(current, list) or len(current) != 4:
        current = [0, [], [], []]
    street, seen, voluntary, raised = current
    try:
        for e in state.events:
            kind = e.kind
            if kind == "hand":
                street, seen, voluntary, raised = 0, [], [], []
            elif kind == "board":
                street += 1
            elif kind in ("fold", "check", "call", "raise") and e.seat is not None:
                key = str(e.seat)
                row = stats.get(key)
                if not isinstance(row, list) or len(row) != 5:
                    row = [0, 0, 0, 0, 0]
                    stats[key] = row
                if street == 0:
                    if e.seat not in seen:
                        seen.append(e.seat)
                        row[0] += 1
                    if kind in ("call", "raise") and e.seat not in voluntary:
                        voluntary.append(e.seat)
                        row[1] += 1
                    if kind == "raise" and e.seat not in raised:
                        raised.append(e.seat)
                        row[2] += 1
                else:
                    if kind == "raise":
                        row[3] += 1
                    elif kind == "call":
                        row[4] += 1
    except Exception:  # noqa: BLE001
        pass
    return {"s": stats, "c": [street, seen, voluntary, raised]}


def encode(stats, limit):
    """Serialize for the platform; drop memory entirely rather than send a cut blob."""
    out = json.dumps(stats, separators=(",", ":")).encode()
    if len(out) > min(16000, limit):
        out = b""
    return out


def tendencies(stats, seat):
    """(VPIP, PFR, postflop aggression) for a seat, shrunk toward population priors.

    Each rate is a Beta-prior posterior mean: 8 pseudo-hands at a 30% VPIP and 15% PFR,
    and 6 pseudo-actions at 40% aggression, so a seat seen for a few hands stays near
    the population and a seat seen for hundreds is read from its own record.
    """
    row = stats["s"].get(str(seat)) if isinstance(stats.get("s"), dict) else None
    if not isinstance(row, list) or len(row) != 5:
        row = [0, 0, 0, 0, 0]
    hands, vpip_hands, pfr_hands, raises, calls = row
    vpip = (vpip_hands + 0.30 * 8) / (hands + 8)
    pfr = (pfr_hands + 0.15 * 8) / (hands + 8)
    aggression = (raises + 0.4 * 6) / (raises + calls + 6)
    return vpip, pfr, aggression
