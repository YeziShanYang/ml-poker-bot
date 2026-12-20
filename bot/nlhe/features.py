# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Transformer inputs for one decision. Shared by the live bot and the trainer.

A decision becomes a sequence of typed tokens:

    [STATE] [HOLE] [HOLE] [FLOP] x3 [TURN] [RIVER] [ACTION] ...

- The STATE token carries the current numeric facts (street, pot, price, stacks,
  position, players left, equity estimates, made-hand class, board texture), the
  match-long tendencies of the opponents still in the hand (`opponents.py`), the
  table around us this street (`table_features`: who is still to act, callers,
  all-in players, opponents' stacks, postflop order), and one block per opponent
  seat in clockwise order from us (`seat_features`: whether they are in the hand,
  chips, bet, position, and their own tendencies with confidences).
  The same vector also feeds the output heads directly, so current facts reach
  the decision without passing through attention.
- Card tokens carry a card id. Suits are relabelled in order of first appearance
  (hole cards, then board), so suit-isomorphic situations look identical.
- Each ACTION token is one `action_history` entry (blinds included): who acted
  (us or not, and position), street, action type, size relative to the pot and in
  big blinds, the actor's stack afterwards, all-in and timeout flags, and the actor's
  seat slot (0 us, then 1-5 clockwise from us, the order of `seat_features`). At most
  the last `MAX_ACTIONS` entries are kept.
- After the per-seat blocks the state vector holds one range summary per opponent seat
  (`seat_range_rows`, filled from the range model's reads) and one row per abstract
  action describing what it would actually do (`candidate_rows`). Models with opponent
  tokens build one token per seat from its block and range summary; models with a
  candidate head score each action from its row.

Equity is a Monte Carlo pot share against uniformly random hands (preflop: a
precomputed table by starting-hand class and opponent count). It is computed
outside `encode` so the trainer can batch it across many decisions.
"""

import math

import numpy as np

from . import cards as C
from . import evaluator as E
from .actions import ALLIN, CALL, FOLD, FRACTIONS, N_ACTIONS, SIZE_ACTIONS, legal_mask, raise_totals
from .obs import effective_behind, opponents_in_hand, position_kind
from .opponents import N_SEAT_STATS, Tracker

DEFAULT_OPPONENT = Tracker().features([])
DEFAULT_SEAT_STATS = Tracker().seat_row(-1)

MAX_ACTIONS = 32
N_CARD_SLOTS = 7  # two hole cards, then flop, turn, river
MAX_TOKENS = 1 + N_CARD_SLOTS + MAX_ACTIONS
NO_CARD = 52
KIND_STATE, KIND_HOLE, KIND_FLOP, KIND_TURN, KIND_RIVER, KIND_ACTION = range(6)
N_KINDS = 6
# Token kind by sequence position: state, 2 hole, 3 flop, turn, river, then actions.
TOKEN_KINDS = np.array([KIND_STATE, KIND_HOLE, KIND_HOLE, KIND_FLOP, KIND_FLOP, KIND_FLOP,
                        KIND_TURN, KIND_RIVER] + [KIND_ACTION] * MAX_ACTIONS, dtype=np.int64)
# 46 situation features, opponents.N_FEATURES tendency features, 3 range-read features
# (equity against the range model's prediction, whether there is one, its concentration),
# 8 table features (`table_features`), then SEAT_SLOTS blocks of F_SEAT per-seat features
# (`seat_features`). Models trained before a group was added read only the leading
# columns they know.
F_TABLE = 8
TABLE_START = 55
SEAT_SLOTS = 5
SEAT_DYNAMIC = 8
F_SEAT = SEAT_DYNAMIC + N_SEAT_STATS
SEATS_START = TABLE_START + F_TABLE
# One range summary per opponent seat (`seat_range_rows`), then one row per abstract
# action (`candidate_rows`).
F_SEAT_RANGE = 12
SEAT_RANGE_START = SEATS_START + SEAT_SLOTS * F_SEAT
F_CAND = 8
CAND_START = SEAT_RANGE_START + SEAT_SLOTS * F_SEAT_RANGE
F_STATE = CAND_START + N_ACTIONS * F_CAND
# Action-token columns: 21 describing the action, then the actor's seat slot one-hot
# (0 us, 1-5 clockwise from us). Models trained before the slots read the first 21.
N_SEAT_IDS = SEAT_SLOTS + 1
ACTION_SLOT_START = 21
F_ACTION = ACTION_SLOT_START + N_SEAT_IDS
# Opponent-token layout: [STATE] [7 cards] [5 seats] [actions].
KIND_SEAT = 6
N_KINDS_SEATS = 7
MAX_TOKENS_SEATS = MAX_TOKENS + SEAT_SLOTS
TOKEN_KINDS_SEATS = np.array(list(TOKEN_KINDS[:1 + N_CARD_SLOTS]) + [KIND_SEAT] * SEAT_SLOTS
                             + [KIND_ACTION] * MAX_ACTIONS, dtype=np.int64)
EQUITY_SAMPLES = 64


def _log(x, scale=5.0):
    return math.log1p(max(0.0, x)) / scale


def suit_map(hole, board):
    mapping = {}
    for c in list(hole) + list(board):
        s = c & 3
        if s not in mapping:
            mapping[s] = len(mapping)
    for s in range(4):
        if s not in mapping:
            mapping[s] = len(mapping)
    return mapping


def canonical(card, mapping):
    return (card >> 2) * 4 + mapping[card & 3]


def board_texture(board):
    """(paired, 3+ of a suit, 4+ of a suit, 3+ ranks inside some 5-rank straight window)."""
    if not board:
        return 0.0, 0.0, 0.0, 0.0
    ranks = {c >> 2 for c in board}
    suits = [c & 3 for c in board]
    paired = float(len(ranks) < len(board))
    most = max(suits.count(s) for s in range(4))
    if 12 in ranks:
        ranks = ranks | {-1}  # the ace also plays low
    straighty = any(sum(1 for r in range(low, low + 5) if r in ranks) >= 3
                    for low in range(-1, 9))
    return paired, float(most >= 3), float(most >= 4), float(straighty)


def flush_draw(hole, board):
    if len(board) < 3 or len(board) >= 5:
        return 0.0
    for s in range(4):
        n_board = sum(1 for c in board if c & 3 == s)
        n_hole = sum(1 for c in hole if c & 3 == s)
        if n_hole and n_board + n_hole == 4:
            return 1.0
    return 0.0


def equity_request(o):
    """(hole, board, opponents) for the equity estimate this decision needs."""
    return o.hole, o.board, max(1, len(opponents_in_hand(o)))


def encode(o, eq_multi, eq_hu, opponent=None, read=None, seats=None):
    """Model inputs for one decision.

    `opponent` is the mean tendency row over the opponents in the hand
    (`Tracker.features`) and `seats` maps opponent seats to their own rows
    (`Tracker.seat_row`); either may be None for the no-history values.

    Returns (cards (7,) int64 with NO_CARD for undealt slots, numeric (F_STATE,),
    actions (MAX_ACTIONS, F_ACTION) left-aligned, action_valid (MAX_ACTIONS,) bool,
    legal mask (N_ACTIONS,) bool). The model turns these into the token sequence.
    """
    mapping = suit_map(o.hole, o.board)
    cards = np.full(N_CARD_SLOTS, NO_CARD, dtype=np.int64)
    hole = sorted(o.hole, key=lambda c: (c >> 2, mapping[c & 3]), reverse=True)
    for i, c in enumerate(hole):
        cards[i] = canonical(c, mapping)
    for i, c in enumerate(o.board):
        cards[2 + i] = canonical(c, mapping)
    numeric = state_vector(o, eq_multi, eq_hu, opponent, read, seats)
    actions = np.zeros((MAX_ACTIONS, F_ACTION), dtype=np.float32)
    action_valid = np.zeros(MAX_ACTIONS, dtype=bool)
    rows = action_rows(o)[-MAX_ACTIONS:]
    if rows:
        actions[:len(rows)] = rows
        action_valid[:len(rows)] = True
    return cards, numeric, actions, action_valid, legal_mask(o)


def state_vector(o, eq_multi, eq_hu, opponent=None, read=None, seats=None):
    v = np.zeros(F_STATE, dtype=np.float32)
    bb = float(o.bb)
    me = o.seat
    v[o.street] = 1.0
    n_live = len(o.live)
    opps = opponents_in_hand(o)
    v[4] = n_live / 6.0
    v[5] = len(o.active) / 6.0
    v[6] = float(len(o.active) == 2)
    unacted = [s for s in opps if o.stacks[s] > 0 and s not in o.acted_street]
    v[7] = len(unacted) / 5.0
    v[8] = o.position.get(me, 0) / max(1, n_live - 1)
    v[9 + position_kind(o, me)] = 1.0
    pot = max(1, o.pot)
    v[13] = _log(o.pot / bb)
    v[14] = _log(o.to_call / bb)
    v[15] = o.to_call / (o.pot + o.to_call) if o.to_call else 0.0
    v[16] = _log(o.stacks[me] / bb)
    eff = effective_behind(o)
    v[17] = _log(eff / bb)
    v[18] = _log(eff / pot, 3.0)
    v[19] = min(3.0, o.bets[me] / pot)
    v[20] = min(3.0, o.current_bet / pot)
    v[21] = min(1.5, o.raises_street / 4.0)
    v[22] = min(1.5, o.raises_hand / 6.0)
    v[23] = float(o.aggressor == me)
    v[24] = float(o.street_aggressor == me)
    v[25] = float(o.aggressor >= 0 and o.aggressor != me)
    v[26] = eq_multi
    v[27] = eq_hu
    if o.board:
        value = E.evaluate_one(list(o.hole) + list(o.board))
        v[28 + E.category(value)] = 1.0
    paired, flush3, flush4, straighty = board_texture(o.board)
    v[37] = paired
    v[38] = flush3
    v[39] = flush4
    v[40] = flush_draw(o.hole, o.board)
    v[41] = straighty
    v[42] = float("raise" in o.valid)
    v[43] = _log(min(o.min_raise, o.max_raise) / bb)
    v[44] = float(o.to_call > 0 and o.to_call >= o.stacks[me])
    v[45] = min(1.0, o.contrib[me] / pot)
    # Tendencies of the opponents still in the hand over this match (VPIP, preflop
    # raise, re-raise, postflop aggression, fold to a bet, confidence).
    v[46:52] = DEFAULT_OPPONENT if opponent is None else opponent
    set_read(v, eq_hu, read)
    v[TABLE_START:TABLE_START + F_TABLE] = table_features(o)
    v[SEATS_START:SEATS_START + SEAT_SLOTS * F_SEAT] = seat_features(o, seats).ravel()
    v[CAND_START:CAND_START + N_ACTIONS * F_CAND] = candidate_rows(o).ravel()
    return v


def seat_order(o):
    """The other seats dealt into this hand, clockwise from us (the next seat first)."""
    live = o.live
    i = live.index(o.seat) if o.seat in live else 0
    return [s for s in live[i + 1:] + live[:i] if s != o.seat]


def seat_features(o, seats=None):
    """(SEAT_SLOTS, F_SEAT): one row per opponent dealt in, clockwise from us; empty
    slots are zero.

    0 present, 1 still in the hand, 2 all in, 3 still to act this street (has chips and
    has not acted or faces a larger bet), 4 chips (behind plus this street's bet) in big
    blinds, 5 bet this street and 6 contribution this hand relative to the pot, 7
    position (0 the button, as `obs.position`), then that seat's tendencies
    (`Tracker.seat_row`: five rates, confidence by hands, by bets faced after the flop
    and by postflop actions), from `seats` or the no-history values."""
    out = np.zeros((SEAT_SLOTS, F_SEAT), dtype=np.float32)
    pot = max(1, o.pot)
    n_live = len(o.live)
    for k, s in enumerate(seat_order(o)[:SEAT_SLOTS]):
        row = out[k]
        in_hand = s not in o.folded
        row[0] = 1.0
        row[1] = float(in_hand)
        row[2] = float(in_hand and o.stacks[s] <= 0)
        row[3] = float(in_hand and o.stacks[s] > 0 and (s not in o.acted_street or o.bets[s] < o.current_bet))
        row[4] = _log((o.stacks[s] + o.bets[s]) / o.bb)
        row[5] = min(3.0, o.bets[s] / pot)
        row[6] = min(1.0, o.contrib[s] / pot)
        row[7] = o.position.get(s, 0) / max(1, n_live - 1)
        stats = None if seats is None else seats.get(s)
        row[SEAT_DYNAMIC:] = DEFAULT_SEAT_STATS if stats is None else stats
    return out


def _postflop_order(o, seat):
    """0 for the first to act after the flop (the seat left of the button), up to last (the button)."""
    return (o.position.get(seat, 0) - 1) % max(1, len(o.live))


def table_features(o):
    """The players around us on this street, mostly for 3- to 6-seat tables.

    0 opponents still to act this street (those who have not acted, plus those who
    acted but face a bet larger than theirs), 1 whether no one is (a check or call
    from us closes the street), 2 opponents who called the current bet this street
    (callers since the last raise, or limpers), 3 opponents all in, 4-5 the shortest
    and the deepest active opponent's chips (behind plus this street's bet) in big
    blinds, 6 active opponents with chips who act after us on later streets, 7 whether
    we act last on later streets."""
    out = np.zeros(F_TABLE, dtype=np.float32)
    me = o.seat
    opps = opponents_in_hand(o)
    with_chips = [s for s in opps if o.stacks[s] > 0]
    to_act = [s for s in with_chips if s not in o.acted_street or o.bets[s] < o.current_bet]
    callers = set()
    for (s, _, kind, _, _, street, _, _) in o.history:
        if street != o.street:
            continue
        if kind == "raise":
            callers = set()
        elif kind == "call":
            callers.add(s)
    callers &= set(opps)
    out[0] = len(to_act) / 5.0
    out[1] = float(not to_act)
    out[2] = len(callers) / 5.0
    out[3] = sum(1 for s in opps if o.stacks[s] <= 0) / 5.0
    if opps:
        chips = [o.stacks[s] + o.bets[s] for s in opps]
        out[4] = _log(min(chips) / o.bb)
        out[5] = _log(max(chips) / o.bb)
    after = [s for s in with_chips if _postflop_order(o, s) > _postflop_order(o, me)]
    out[6] = len(after) / 5.0
    out[7] = float(not after)
    return out


def set_read(v, eq_hu, read):
    """Range-read features in place: (equity vs the predicted range, concentration) or
    None, which leaves equity vs a random hand and marks the read as missing."""
    if read is None:
        v[52], v[53], v[54] = eq_hu, 0.0, 0.0
    else:
        v[52], v[53], v[54] = read[0], 1.0, read[1]


def action_rows(o):
    rows = []
    n_live = len(o.live)
    stacks = list(o.start_stacks)
    slot = {s: k + 1 for k, s in enumerate(seat_order(o)[:SEAT_SLOTS])}
    slot[o.seat] = 0
    for (s, code, kind, amount, added, street, pot_before, timeout) in o.history:
        stacks[s] -= added
        row = np.zeros(F_ACTION, dtype=np.float32)
        row[0] = float(s == o.seat)
        row[1] = o.position.get(s, 0) / max(1, n_live - 1)
        row[2 + position_kind(o, s)] = 1.0
        row[6 + street] = 1.0
        row[10 + code] = 1.0
        row[16] = min(6.0, added / max(1, pot_before)) / 2.0
        row[17] = _log(amount / o.bb)
        row[18] = _log(max(0, stacks[s]) / o.bb)
        row[19] = float(stacks[s] <= 0 and code in (0, 4, 5))
        row[20] = float(timeout)
        if s in slot:
            row[ACTION_SLOT_START + slot[s]] = 1.0
        rows.append(row)
    return rows


def candidate_rows(o):
    """(N_ACTIONS, F_CAND): what each abstract action would actually do; zero rows for
    illegal actions.

    0 legal, 1 chips we add relative to the pot (capped at 6, halved), 2 chips we add
    relative to our stack, 3 the price it offers an opponent (the raise increment over the
    pot they would face), 4 the stack-to-pot ratio left behind if it is called (log
    scale), 5 whether it puts us all in, 6 whether the nominal raise size was clamped
    (to the minimum raise or our stack), 7 the share of opponents in the hand who would
    be all in calling it."""
    out = np.zeros((N_ACTIONS, F_CAND), dtype=np.float32)
    mask = legal_mask(o)
    me = o.seat
    pot = max(1, o.pot)
    behind = max(0, o.stacks[me])
    opps = opponents_in_hand(o)
    opp_chips = [o.stacks[s] + o.bets[s] for s in opps] or [0]
    deepest = max(opp_chips)
    totals = {}
    nominal = {}
    if "raise" in o.valid:
        pot_after_call = o.pot + o.to_call
        for a, total, f in zip(SIZE_ACTIONS, raise_totals(o), FRACTIONS):
            totals[a] = total
            nominal[a] = o.current_bet + f * pot_after_call
        totals[ALLIN] = o.max_raise
    for a in range(N_ACTIONS):
        if not mask[a]:
            continue
        row = out[a]
        row[0] = 1.0
        if a == FOLD:
            continue
        if a == CALL:
            added = min(o.to_call, behind)
            total = o.bets[me] + added
        else:
            total = totals[a]
            added = min(behind, max(0, total - o.bets[me]))
            increment = max(0, total - o.current_bet)
            row[3] = increment / (pot + added + increment)
            if a in nominal:
                row[6] = float(abs(total - nominal[a]) > 0.1 * max(1.0, nominal[a] - o.current_bet))
            row[7] = sum(1 for c in opp_chips if c <= total) / max(1, len(opps))
        row[1] = min(6.0, added / pot) / 2.0
        row[2] = added / max(1, behind) if behind else 1.0
        left = max(0, min(behind + o.bets[me], deepest) - total)
        row[4] = _log(left / (pot + added), 3.0)
        row[5] = float(added >= behind)
    return out


# Strength buckets for preflop range summaries: a combo's equity against one random
# hand, cut into seven bands (the last is roughly 99+ / AK and better).
PREFLOP_BANDS = np.array([0.40, 0.46, 0.52, 0.58, 0.64, 0.72])
PREFLOP_NUTS = 0.77  # JJ and better
POSTFLOP_BUCKETS = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6])  # evaluator category -> 7 buckets
NUT_SHARE = 0.05  # postflop near-nut combos: the top 5% of live combos on this board


def seat_range_rows(o, ranges, preflop_vs1):
    """(SEAT_SLOTS, F_SEAT_RANGE): a summary of each opponent's predicted range, in
    `seat_order` slots; zero rows for seats without a read.

    `ranges` maps seat -> probabilities over the 1,326 real combos (`reads.read_batch`),
    `preflop_vs1` is each starting-hand class's equity against one random hand
    (`Tables.preflop[:, 0]`).

    0 has a read, 1 concentration (0 uniform, 1 a single combo), 2 share of the range
    ahead of our hand (preflop: stronger starting hands), 3 share tied with it, 4-10 the
    range by made-hand class on this board (high card, pair, two pair, trips, straight,
    flush, full house or better; preflop: seven strength bands), 11 near-nut share."""
    out = np.zeros((SEAT_SLOTS, F_SEAT_RANGE), dtype=np.float32)
    if not ranges:
        return out
    if o.board:
        values = E.combo_values(list(o.board))
        mine = E.evaluate_one(list(o.hole) + list(o.board))
        live = values >= 0
        live &= ~C.blocked_mask(list(o.hole))
        bucket = POSTFLOP_BUCKETS[np.maximum(values, 0) >> 20]
        nut_line = np.quantile(values[live], 1.0 - NUT_SHARE) if live.any() else np.inf
        ahead, tied, nuts = values > mine, values == mine, values >= nut_line
    else:
        strength = preflop_vs1[C.COMBO_CLASS]
        mine = preflop_vs1[C.hand_class(*o.hole)]
        bucket = np.searchsorted(PREFLOP_BANDS, strength, side="right")
        ahead = strength > mine + 1e-6
        tied = np.abs(strength - mine) <= 1e-6
        nuts = strength >= PREFLOP_NUTS
    for k, s in enumerate(seat_order(o)[:SEAT_SLOTS]):
        p = ranges.get(s)
        if p is None:
            continue
        p = np.asarray(p, dtype=np.float64)
        total = p.sum()
        if total <= 0:
            continue
        p = p / total
        row = out[k]
        row[0] = 1.0
        q = p[p > 0]
        row[1] = 1.0 - float(-(q * np.log(q)).sum() / np.log(len(q))) if len(q) > 1 else 1.0
        row[2] = p[ahead].sum()
        row[3] = p[tied].sum()
        row[4:11] = np.bincount(bucket, weights=p, minlength=7)[:7]
        row[11] = p[nuts].sum()
    return out


def set_seat_ranges(v, o, ranges, preflop_vs1):
    """Fill the per-seat range summaries of state vector `v` in place."""
    v[SEAT_RANGE_START:SEAT_RANGE_START + SEAT_SLOTS * F_SEAT_RANGE] = \
        seat_range_rows(o, ranges, preflop_vs1).ravel()


# ------------------------------------------------------------------ equity
class Tables:
    """Precomputed lookups shipped in models/tables.npz."""

    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.preflop = data["preflop_equity"]  # (169, 5): vs 1..5 random hands


def equity_pair(o, tables, rng, samples=EQUITY_SAMPLES):
    """(equity vs every opponent still in, equity vs one opponent)."""
    hole, board, opponents = equity_request(o)
    if not board:
        row = tables.preflop[C.hand_class(*hole)]
        return float(row[min(opponents, 5) - 1]), float(row[0])
    multi = E.equity_vs_random(hole, board, opponents, samples, rng)
    hu = multi if opponents == 1 else E.equity_vs_random(hole, board, 1, samples, rng)
    return multi, hu


def equity_batch(requests, tables, rng, samples=EQUITY_SAMPLES):
    """Vectorized `equity_pair` for many decisions: list of (hole, board, opponents).

    Returns an array (n, 2). Decisions are grouped by board size and opponent count
    and sampled together; the estimator matches `equity_pair` in distribution.
    """
    out = np.zeros((len(requests), 2), dtype=np.float32)
    groups = {}
    for i, (hole, board, opponents) in enumerate(requests):
        if not board:
            row = tables.preflop[C.hand_class(*hole)]
            out[i] = row[min(opponents, 5) - 1], row[0]
            continue
        groups.setdefault((len(board), opponents), []).append(i)
    for (n_board, opponents), idx in groups.items():
        holes = np.array([requests[i][0] for i in idx], dtype=np.int64)
        boards = np.array([requests[i][1] for i in idx], dtype=np.int64)
        multi = _group_equity(holes, boards, opponents, samples, rng)
        hu = multi if opponents == 1 else _group_equity(holes, boards, 1, samples, rng)
        out[idx, 0] = multi
        out[idx, 1] = hu
    return out


def _group_equity(holes, boards, opponents, samples, rng):
    g = len(holes)
    known = np.concatenate([holes, boards], axis=1)  # (g, k)
    missing = 5 - boards.shape[1]
    m = missing + 2 * opponents
    draw = rng.integers(0, 52, size=(g, samples, m))
    for _ in range(64):
        bad = (draw[..., None] == known[:, None, None, :]).any(axis=-1)
        for j in range(1, m):
            bad[..., j] |= (draw[..., :j] == draw[..., j:j + 1]).any(axis=-1)
        if not bad.any():
            break
        draw[bad] = rng.integers(0, 52, size=int(bad.sum()))
    full_board = np.concatenate(
        [np.broadcast_to(boards[:, None, :], (g, samples, boards.shape[1])), draw[..., :missing]],
        axis=-1,
    )
    mine = E.evaluate(np.concatenate(
        [np.broadcast_to(holes[:, None, :], (g, samples, 2)), full_board], axis=-1))
    best = np.full((g, samples), -1, dtype=np.int64)
    n_best = np.zeros((g, samples), dtype=np.int64)
    for k in range(opponents):
        theirs = E.evaluate(np.concatenate(
            [draw[..., missing + 2 * k: missing + 2 * k + 2], full_board], axis=-1))
        better = theirs > best
        n_best = np.where(better, 1, np.where(theirs == best, n_best + 1, n_best))
        best = np.maximum(best, theirs)
    share = np.where(mine > best, 1.0, np.where(mine == best, 1.0 / (n_best + 1), 0.0))
    return share.mean(axis=1)
