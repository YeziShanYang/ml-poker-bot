# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""End-of-match lines for the Chipzen match log.

The platform keeps what the bot writes to stderr. At match end the bot writes the
outcome as the server reported it, its own counters, each opponent's observed
tendencies (raw frequencies, not the prior-smoothed rates the model sees), our
stack over the match, and the hands where the bot lost at least 20 big blinds or
was all in and called (cards, action, cards shown, and our equity against the shown
cards when the chips went in before the river). The hand lines are built between
hands, from `round_result`, so they take no decision time.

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


# ------------------------------------------------------------------ big pots
BIG_POT_BB = 20      # record hands where we lost at least this many big blinds, or were all in and called
BIG_POT_LINES = 15   # print at most this many, the largest losses
EQUITY_SAMPLES = 1000  # sampled runouts when the chips went in preflop; later streets are exact
STREETS = ("preflop", "flop", "turn", "river")
STREET_TAGS = {"preflop": "P", "flop": "F", "turn": "T", "river": "R"}


def position_names(live, dealer):
    """{seat: label} for the seats dealt in, from the dealer (heads-up the button posts the small blind)."""
    k = len(live)
    if dealer not in live or k < 2:
        return {s: f"s{s}" for s in live}
    d = live.index(dealer)
    if k == 2:
        labels = ["BTN", "BB"]
    else:
        labels = ["BTN", "SB", "BB"] + {3: [], 4: ["CO"], 5: ["UTG", "CO"]}.get(k, ["UTG"] + ["MP"] * (k - 6) + ["HJ", "CO"])
    return {s: labels[(i - d) % k] for i, s in enumerate(live)}


def _bb(chips, bb):
    x = chips / bb
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def _equity(hole, others, board, rng):
    """Our share of the pot against the shown hands over the runouts of `board` (ties split)."""
    from itertools import combinations

    from . import evaluator as E
    known = list(hole) + [c for h in others for c in h] + list(board)
    rest = [c for c in range(52) if c not in set(known)]
    missing = 5 - len(board)
    if missing == 0:
        runouts = np.zeros((1, 0), dtype=np.int64)
    elif missing <= 2:
        runouts = np.array(list(combinations(rest, missing)), dtype=np.int64)
    else:
        runouts = E.sample_cards(rng, known, missing, EQUITY_SAMPLES)
    full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (len(runouts), len(board))), runouts], 1)
    values = np.stack([E.evaluate(np.concatenate([np.broadcast_to(np.array(h, dtype=np.int64), (len(full), 2)), full], 1))
                       for h in [hole] + list(others)])
    best = values.max(axis=0)
    ours = values[0] == best
    return float(np.mean(ours / (values == best).sum(axis=0)))


def big_pot_record(result, me, hand_number, bb, dealer, start_stacks, hole, board, rng=None):
    """A dict describing the hand when we lost at least BIG_POT_BB or were all in, else None.

    result: the round_result payload (`action_history`, `showdown`, `stacks`).
    start_stacks: every seat's stack when the hand started; hole and board: card strings."""
    history = result.get("action_history") or []
    stacks = result.get("stacks") or []
    bb = max(1, int(bb or 1))
    if not (0 <= me < len(stacks) and 0 <= me < len(start_stacks)):
        return None
    n = len(start_stacks)
    contrib, bets, street = [0] * n, [0] * n, "preflop"
    names = position_names([s for s in range(n) if start_stacks[s] > 0], dealer)
    parts, current = [], []
    for h in history:
        s, kind, amount = int(h.get("seat", -1)), h.get("action", ""), int(h.get("amount", 0) or 0)
        phase = h.get("phase", "preflop")
        if phase != street:
            if current:
                parts.append(current)
            street, bets, current = phase, [0] * n, []
        if not 0 <= s < n:
            continue
        if kind in ("post_small_blind", "post_big_blind"):
            contrib[s] += amount
            bets[s] += amount
            continue
        if kind == "post_ante":
            contrib[s] += amount
            continue
        who = "us" if s == me else names.get(s, f"s{s}")
        if kind == "call":
            contrib[s] += amount
            bets[s] += amount
            act = "c"
        elif kind == "raise":
            contrib[s] += max(0, amount - bets[s])
            bets[s] = amount
            act = f"r{_bb(amount, bb)}"
        else:
            act = {"fold": "f", "check": "x"}.get(kind, kind)
        if kind in ("call", "raise") and contrib[s] >= start_stacks[s]:
            act += " ai"
        if not current:
            current.append(STREET_TAGS.get(street, street))
        current.append(f"{who} {act}")
    if current:
        parts.append(current)
    net = int(stacks[me]) - int(start_stacks[me])
    shown = {int(e.get("seat", -1)): list(e.get("hole_cards") or []) for e in (result.get("showdown") or [])
             if isinstance(e, dict)}
    # All in and called: the whole stack was at stake at a showdown, whatever the result.
    at_risk = start_stacks[me] > 0 and contrib[me] >= start_stacks[me] and me in shown
    if net > -BIG_POT_BB * bb and not at_risk:
        return None
    others = {s: c for s, c in shown.items() if s != me and len(c) == 2}
    rec = {"hand": int(hand_number), "bb": bb, "position": names.get(me, "?"), "players": len(names),
           "hole": "".join(hole), "board": "".join(board), "net_bb": net / bb,
           "actions": " | ".join(f"{p[0]}: " + ", ".join(p[1:]) for p in parts),
           "shown": ", ".join(f"{names.get(s, f's{s}')} {''.join(c)}" for s, c in sorted(others.items())),
           "equity": None, "street": None}
    last = next((h.get("phase", "preflop") for h in reversed(history)
                 if h.get("action") not in ("post_small_blind", "post_big_blind", "post_ante")), None)
    if me in shown and others and len(hole) == 2 and last in STREETS[:3]:
        from . import cards as C
        cut = {"preflop": 0, "flop": 3, "turn": 4}[last]
        rng = rng if rng is not None else np.random.default_rng(hand_number)
        rec["equity"] = _equity([C.parse(c) for c in hole], [[C.parse(c) for c in h] for h in others.values()],
                                [C.parse(c) for c in board[:cut]], rng)
        rec["street"] = last
    return rec


def big_pot_lines(records, limit=BIG_POT_LINES):
    """The `limit` largest losses among the recorded hands, in hand order."""
    if not records:
        return []
    worst = sorted(sorted(records, key=lambda r: r["net_bb"])[:limit], key=lambda r: r["hand"])
    lines = [f"big pots (lost {BIG_POT_BB}+ bb, or all in and called): {len(records)} hands"
             + (f", the {len(worst)} largest losses" if len(records) > len(worst) else "")]
    for r in worst:
        line = (f"hand {r['hand']} (bb {r['bb']}, {r['players']} players): us {r['position']} {r['hole'] or '??'}"
                f", board {r['board'] or '-'}, {r['net_bb']:+.1f} bb; {r['actions']}")
        if r["shown"]:
            line += f"; shown {r['shown']}"
        if r["equity"] is not None:
            line += f"; our equity {r['equity']:.2f} when the chips went in ({r['street']})"
        lines.append(line)
    return lines
