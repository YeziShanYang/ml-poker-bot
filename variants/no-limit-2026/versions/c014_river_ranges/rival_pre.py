# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Rival bot for the three-card flop-discard-reveal SNG.

Preflop: precomputed strength percentile of the 3-card hand (tables.json) plus a bucket
equity matrix, position/stack aware ranges, push/fold when short, ICM for all-in calls.
Select: shared-sample Monte Carlo over the three keep-pairs; reveal the less telling card.
Postflop: Monte Carlo equity vs opponents' revealed card plus a hidden card drawn from a
range that tightens with their aggression; pot odds, a few bet sizes.
"""

import itertools
import json
import os
import random
import time

import eval7
import poker_agent_sdk
from poker_agent_sdk import Action, GameState

RANKS = "23456789TJQKA"
SUITS = "cdhs"
IDX = {r + s: i * 4 + j for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}
CARDS = [eval7.Card(r + s) for r in RANKS for s in SUITS]
EV = eval7.evaluate
PAIRS = ((0, 1), (0, 2), (1, 2))
RNG = random.Random()
PERF = time.perf_counter

PCT: dict = {}
B = 1
M = [[0.5]]
try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.json")) as f:
        _d = json.load(f)
    PCT = dict(zip(itertools.combinations(range(52), 3), _d["pct"]))
    B = int(_d["B"])
    M = _d["M"]
    del _d
except Exception:  # noqa: BLE001
    PCT = {}

EQ_PREFIX = tuple(tuple(itertools.accumulate(reversed(row), initial=0.0)) for row in M)
try:  # Keep the large lookup tables out of the cyclic GC's full collections.
    import gc

    gc.collect()
    gc.freeze()
except Exception:  # noqa: BLE001
    pass


def strength3(cards):
    try:
        key = tuple(sorted(IDX[c] for c in cards))
        if key in PCT:
            return PCT[key]
    except Exception:  # noqa: BLE001
        pass
    # Fallback heuristic: high cards and pairs.
    rs = sorted((IDX[c] // 4 for c in cards if c in IDX), reverse=True)
    if not rs:
        return 0.5
    s = sum(rs) / (13.0 * len(rs))
    if len(set(rs)) < len(rs):
        s += 0.3
    return min(0.99, s)


def eq_vs_top(p, x):
    """Equity of a hand at percentile p vs a range of the top fraction x of hands."""
    hb = min(B - 1, max(0, int(p * B)))
    row = M[hb]
    w = max(0.02, min(1.0, x)) * B
    whole = int(w)
    acc = EQ_PREFIX[hb][whole]
    if whole < B:
        acc += (w - whole) * row[B - whole - 1]
    return acc / w


def icm_hero(stacks, h, payouts):
    if stacks[h] <= 0:
        return 0.0
    pl = [i for i, s in enumerate(stacks) if s > 0]
    k = min(len(payouts), len(pl))
    if k > 4:
        return poker_agent_sdk.icm(stacks, payouts)[h]
    sh = stacks[h]

    def rec(rem, excl, place, prob):
        e = prob * sh / rem * payouts[place]
        if place + 1 < k:
            for j in pl:
                if j == h or j in excl:
                    continue
                sj = stacks[j]
                e += rec(rem - sj, excl + (j,), place + 1, prob * sj / rem)
        return e

    return rec(float(sum(stacks[i] for i in pl)), (), 0, 1.0)


def icm_threshold(state, me, vseat, to_call):
    """Equity needed to call an all-in, from ICM on the resulting stacks."""
    payouts = state.config.payouts
    seats = state.seats
    n = max(s.seat for s in seats) + 1
    base = [0] * n
    for s in seats:
        base[s.seat] = s.stack
    S = me.stack
    c = min(to_call, S)
    refund = max(0, to_call - S)
    P = state.pot
    Peff = P - refund
    h = state.seat
    alive = sum(1 for s in seats if s.stack > 0 or s.status == "all_in")
    fold = list(base)
    fold[vseat] += P
    win = list(base)
    win[h] = S + Peff
    win[vseat] += refund
    lose = list(base)
    lose[h] = S - c
    lose[vseat] += refund + Peff + c
    ef = icm_hero(fold, h, payouts)
    ew = icm_hero(win, h, payouts)
    if lose[h] <= 0:
        el = payouts[alive - 1] if 0 < alive <= len(payouts) else 0.0
    else:
        el = icm_hero(lose, h, payouts)
    if ew - el <= 1e-9:
        return 1.0
    return (ef - el) / (ew - el)


# ---------------------------------------------------------------- memory / stats

def update_stats(state, memory):
    try:
        m = json.loads(memory) if memory else {}
        if not isinstance(m, dict):
            m = {}
    except Exception:  # noqa: BLE001
        m = {}
    st = m.get("s")
    if not isinstance(st, dict):
        st = {}
    cur = m.get("c")
    if not isinstance(cur, list) or len(cur) != 4:
        cur = [0, [], [], []]
    street, seen, vp, pf = cur
    try:
        for e in state.events:
            k = e.kind
            if k == "hand":
                street, seen, vp, pf = 0, [], [], []
            elif k == "board":
                street += 1
            elif k in ("fold", "check", "call", "raise") and e.seat is not None:
                key = str(e.seat)
                row = st.get(key)
                if not isinstance(row, list) or len(row) != 5:
                    row = [0, 0, 0, 0, 0]
                    st[key] = row
                if street == 0:
                    if e.seat not in seen:
                        seen.append(e.seat)
                        row[0] += 1
                    if k in ("call", "raise") and e.seat not in vp:
                        vp.append(e.seat)
                        row[1] += 1
                    if k == "raise" and e.seat not in pf:
                        pf.append(e.seat)
                        row[2] += 1
                else:
                    if k == "raise":
                        row[3] += 1
                    elif k == "call":
                        row[4] += 1
    except Exception:  # noqa: BLE001
        pass
    m = {"s": st, "c": [street, seen, vp, pf]}
    return m


def seat_stats(m, seat):
    row = m["s"].get(str(seat)) if isinstance(m.get("s"), dict) else None
    if not isinstance(row, list) or len(row) != 5:
        row = [0, 0, 0, 0, 0]
    opp, vp, pf, ag, pa = row
    vpip = (vp + 0.30 * 8) / (opp + 8)
    pfr = (pf + 0.15 * 8) / (opp + 8)
    agg = (ag + 0.4 * 6) / (ag + pa + 6)
    return vpip, pfr, agg


# ---------------------------------------------------------------- helpers

def seat_map(state):
    return {s.seat: s for s in state.seats}


def orders(state):
    alive = sorted(s.seat for s in state.seats if s.status != "busted")
    btn = state.button
    if btn in alive:
        i = alive.index(btn)
    else:
        i = next((k for k, s in enumerate(alive) if s > btn), 0) - 1
    from_btn = alive[i + 1:] + alive[:i + 1]  # SB, BB, ..., BTN
    if len(alive) == 2:
        pre = [from_btn[-1], from_btn[0]]
    else:
        pre = from_btn[2:] + from_btn[:2]
    return pre, from_btn


def do_raise(state, amt, allow_call=True):
    ra = state.can("raise")
    if ra:
        amt = int(max(ra.min_amount, min(ra.max_amount, amt)))
        if amt >= 0.75 * ra.max_amount:
            amt = ra.max_amount
        return Action.raise_to(amt)
    if allow_call and state.can("call"):
        return Action.call()
    if state.can("check"):
        return Action.check()
    return Action.call() if state.can("call") else Action.fold()


def passive(state):
    if state.can("check"):
        return Action.check()
    return Action.fold()


def call_or_check(state):
    if state.can("call"):
        return Action.call()
    if state.can("check"):
        return Action.check()
    return Action.fold()


def jam(state):
    ra = state.can("raise")
    if ra:
        return Action.raise_to(ra.max_amount)
    return call_or_check(state)


# ---------------------------------------------------------------- preflop

OPEN = {0: 1.0, 1: 0.42, 2: 0.32, 3: 0.25, 4: 0.20, 5: 0.16, 6: 0.13, 7: 0.11, 8: 0.10, 9: 0.09}


def preflop(state, m, me, sm):
    bb = max(1, state.blinds.big_blind)
    p = strength3(state.cards)
    top = 1.0 - p
    total = me.stack + me.bet
    in_hand = [s for s in state.seats if s.seat != state.seat and s.status in ("active", "all_in")]
    if not in_hand:
        return call_or_check(state)
    max_opp = max(s.stack + s.bet for s in in_hand)
    eff = min(total, max_opp) / bb
    pre, _ = orders(state)
    raises = []
    callers = 0
    for e in state.history:
        if e.kind == "board":
            break
        if e.kind == "raise":
            raises.append(e)
        elif e.kind == "call":
            callers += 1
    me_i = pre.index(state.seat) if state.seat in pre else 0
    behind = [s for s in pre[me_i + 1:] if sm.get(s) is not None and sm[s].status == "active"]
    to_call = state.to_call

    if not raises:
        nb = len(behind)
        base = OPEN.get(nb, 0.09)
        if behind:
            avg_vp = sum(seat_stats(m, s)[0] for s in behind) / nb
            base *= max(0.7, min(1.4, 1.0 + (0.30 - avg_vp) * 1.5))
        if callers:
            base *= 0.6
        if eff <= 13:
            shove = min(0.85, base * (1.0 + (13 - eff) / 8.0))
            if callers:
                shove *= 0.8
            if top <= shove:
                return jam(state)
            if state.can("check"):
                return Action.check()
            return Action.fold()
        if top <= base:
            size = (2.2 if eff <= 25 else 2.5) * bb + callers * bb
            if state.can("check") and not callers:
                size = 3 * bb
            return do_raise(state, max(size, me.bet + to_call + bb))
        if state.can("check"):
            return Action.check()
        # Cheap completion from the small blind with a decent hand.
        if nb <= 1 and to_call <= bb / 2 and top <= 0.6 and eff > 13:
            return Action.call()
        return Action.fold()

    # Facing at least one raise.
    last = raises[-1]
    rseat = last.seat
    rs = sm.get(rseat)
    _, pfr, _ = seat_stats(m, rseat)
    nr = len(raises)
    if nr == 1:
        r = pfr * 1.2
    elif nr == 2:
        r = pfr * 0.35
    else:
        r = pfr * 0.2
    r_stack_bb = ((rs.stack + rs.bet) / bb) if rs else 50
    raiser_allin = rs is not None and (rs.status == "all_in" or rs.stack == 0)
    if raiser_allin:
        r = max(r, min(0.5, 0.12 + 1.6 / max(1.0, r_stack_bb)))
    r = max(0.025, min(0.7, r))
    eq = eq_vs_top(p, r)
    others = len([s for s in in_hand if s.seat != rseat and s.bet >= last.amount])
    if others:
        eq *= eq_vs_top(p, min(0.7, r * 1.8)) ** min(others, 3) * 1.1
    nbh = len([x for x in behind if x != rseat])
    if nbh:
        eq *= 0.97 ** nbh
    S = me.stack
    big = to_call >= 0.4 * S or raiser_allin or (S - to_call) / bb < 8
    if big:
        try:
            need = icm_threshold(state, me, rseat, to_call)
        except Exception:  # noqa: BLE001
            need = to_call / max(1, state.pot + to_call)
        if eq >= need + 0.02:
            if not raiser_allin and state.can("raise"):
                return jam(state)
            return Action.call()
        return passive(state)
    need = to_call / max(1, state.pot + to_call)
    # Value re-raise with the top of their range.
    if top <= r * 0.3 and state.can("raise"):
        if eff <= 25 or nr >= 2:
            return jam(state)
        mult = 3.0 if nr == 1 else 2.3
        return do_raise(state, last.amount * mult + callers * bb)
    if eq >= need + 0.06 and to_call <= 0.25 * S:
        return Action.call()
    return passive(state)


