# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""``turn_request`` messages as the server builds them (protocol section 4.3).

Each seat sees its own side in full and the opponent masked (section 5): the
opponent's offer and fitting never, its bid on the current lot never, and a
wind-up only as ``"attack"`` in ``"startup"`` with ``frames_left`` null and
its stamina, special, last attack, repeats and buffs frozen at their values
from before the move. Under ``intent_reveal: "after_hit"`` the first active
tick is masked too.

A fighter is shown on the row it plays next: the head of its queue, or free
(action and phase null) when its queue is empty and its input on the coming
tick will be taken. Replaying the bot's own platform matches with this view
reproduces its recorded inputs on every tick where its choice is
deterministic; showing the row just played instead reproduces about 60%.
"""

from __future__ import annotations

import os

# frames_left is the rows the fighter has left until it is free, counted from
# the shown row and across all its remaining phases (startup, active and
# recovery together), the same for both seats. The SDK's conformance fixtures
# (``chipzen/fixtures/bigbadbots/act.json``) show it: a kick_low reads startup
# 7, then active 5, then recovery 4 down to 1, then free. Replaying the bot's
# six platform matches with this count reproduces every tick whose choice
# depends on the opponent's frames_left. ARENA_FRAMES_LEFT_SHIFT adds a
# constant, to test that the bot does not depend on it.
FRAMES_LEFT_SHIFT = int(os.environ.get("ARENA_FRAMES_LEFT_SHIFT", "0"))

FIGHT_ACTIONS = ["idle", "move_in", "move_out", "block", "punch_high", "uppercut", "kick_high", "kick_low", "throw", "special"]
CHIP_FIELDS = {"pot": 0, "to_call": 0, "min_raise": 0, "max_raise": 0, "your_stack": 0, "opponent_stacks": [0]}


def _envelope(match_id: str, seat: int, seq: int, valid: list[str], state: dict, timeout_ms: int) -> dict:
    full = {"board": [], "your_hole_cards": [], **CHIP_FIELDS, **state}
    return {
        "type": "turn_request",
        "match_id": match_id,
        "seq": seq,
        "server_ts": "2026-12-04T00:00:00.000Z",
        "seat": seat,
        "request_id": f"req_{seq:05d}",
        "timeout_ms": timeout_ms,
        "valid_actions": list(valid),
        "state": full,
    }


def side(g, seat: int, viewer: int) -> dict:
    """A gear-up Side, masked when ``seat`` is not the viewer."""
    mine = seat == viewer
    body = g.body[seat]
    slots = g.slots(seat)
    return {
        "credits": g.credits[seat],
        "offer": list(g.offers[seat]) if mine else [],
        "body": body,
        "owned": list(g.owned[seat]),
        "fitted": [None] * len(slots),
    }


def body_shop_request(g, seat: int, seq: int) -> dict:
    offer = [dict(id=b, **g.rules["bodies"][b]) for b in g.offers[seat]]
    state = {
        "phase": "body_shop",
        "offer": offer,
        "me": side(g, seat, seat),
        "opp": {**side(g, 1 - seat, seat), "body": None},
        "lot_index": 0,
        "lots_total": len(g.lots),
        "history": [],
    }
    state["me"]["body"] = None
    state["me"]["fitted"] = []
    state["opp"]["fitted"] = []
    return _envelope(g.match_id, seat, seq, ["choose_body"], state, 1000)


def _history(g, seat: int) -> list[dict]:
    rows = []
    for sold in g.history:
        bids = sold["bids"]
        winner = sold["winner"]
        rows.append(
            {
                "part": sold["part"],
                "my_bid": bids[seat],
                "opp_bid": bids[1 - seat],
                "winner": None if winner is None else ("me" if winner == seat else "opp"),
            }
        )
    return rows


def _part(g, part_id: str) -> dict:
    p = g.rules["parts"][part_id]
    return {"id": part_id, "slot": p["slot"], "bonus": dict(p.get("bonus", {})), "effects": dict(p.get("effects", {}))}


def auction_request(g, seat: int, seq: int, lot_index: int) -> dict:
    state = {
        "phase": "auction",
        "lot": _part(g, g.lots[lot_index]),
        "me": side(g, seat, seat),
        "opp": side(g, 1 - seat, seat),
        "lot_index": lot_index,
        "lots_total": len(g.lots),
        "history": _history(g, seat),
    }
    return _envelope(g.match_id, seat, seq, ["bid"], state, 1000)


def fitting_request(g, seat: int, seq: int) -> dict:
    state = {
        "phase": "fitting",
        "owned": [_part(g, pid) for pid in g.owned[seat]],
        "slots": g.slots(seat),
        "me": side(g, seat, seat),
        "opp": side(g, 1 - seat, seat),
        "lot_index": len(g.lots),
        "lots_total": len(g.lots),
        "history": _history(g, seat),
    }
    return _envelope(g.match_id, seat, seq, ["fit"], state, 1000)


def next_row(f) -> tuple[str | None, str | None, int, bool]:
    """(action, phase, rows of that phase from it on, is it the move's first
    active row) for the row ``f`` plays next, or free."""
    if f.free():
        return None, None, 0, False
    action, phase = f.queue[0]
    run = 0
    for row in f.queue:
        if row != (action, phase):
            break
        run += 1
    first = phase == "active" and action == f.move and not (f.phase == "active" and f.action == action)
    return action, phase, run, first


def fighter_view(f, masked: bool) -> dict:
    action, phase, _, _ = next_row(f)
    view = {
        "body": f.body,
        "special": f.special,
        "x": round(f.x, 3),
        "hp": round(max(0.0, f.hp), 2),
        "max_hp": round(f.max_hp, 2),
        "stamina": round(f.stamina, 2),
        "max_stamina": round(f.max_stamina, 2),
        "action": action,
        "phase": phase,
        "frames_left": max(0, len(f.queue) + FRAMES_LEFT_SHIFT) if phase is not None else 0,
        "special_used": f.special_used,
        "last_attack": f.last_attack,
        "repeats": f.repeats,
        "strike_range": round(f.strike_range, 3),
        "move_rate": round(f.move_rate, 3),
        "attrs": dict(f.attrs),
        "buffs": dict(f.buffs),
    }
    if masked:
        snap = f.snapshot
        view.update(
            action="attack",
            phase="startup",
            frames_left=None,
            stamina=round(snap["stamina"], 2),
            special_used=snap["special_used"],
            last_attack=snap["last_attack"],
            repeats=snap["repeats"],
            buffs=dict(snap["buffs"]),
        )
    return view


def is_masked(f, intent_reveal: str) -> bool:
    action, phase, _, first = next_row(f)
    if phase == "startup" and action not in ("hitstun", "dazed"):
        return True
    return intent_reveal == "after_hit" and first


def fight_request(e, seat: int, seq: int, timeout_ms: int) -> dict:
    me, opp = e.fighters[seat], e.fighters[1 - seat]
    state = {
        "phase": "fight",
        "tick": e.tick,
        "round": e.round,
        "rounds_won": [e.rounds_won[seat], e.rounds_won[1 - seat]],
        "me": fighter_view(me, masked=False),
        "opp": fighter_view(opp, masked=is_masked(opp, e.intent_reveal)),
        "distance": round(abs(opp.x - me.x), 3),
        "facing": 1 if opp.x > me.x else -1,
        "walls": [e.walls[0], e.walls[1]],
    }
    return _envelope(e.match_id, seat, seq, FIGHT_ACTIONS, state, timeout_ms)
