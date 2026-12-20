# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""v7: one network per format that reads its opponents and decides (NumPy forward pass).

Trained by `training/v7_net.py` (PyTorch twin `V7Net`). Two trunks:

- Public trunk: the opponent model (`nlhe.opponent_model`): a per-hand encoder, an opponent
  state per opponent seat (the mean of its earlier hands' vectors, every hand weighted
  equally, plus log(1 + hands) / 5) and a range transformer over the public situation, the
  board and the action history, which never sees our hole cards. For each opponent still in
  the hand it gives a range over all 1,326 combos and a decision encoding z.
- Policy trunk: a transformer over a state token (the decision's situation and table facts,
  our made hand and board texture, equity against a uniform range, and `extra`: equity against
  the predicted ranges and the tournament situation), our hole cards and the board, one token
  per opponent seat (its chips, bet and position, its opponent state, z and our equity against
  its predicted range) and the action history. Heads: action logits over the seven abstract
  actions with the candidate-action head, a value (expected payoff of the episode under its
  objective) and, in training, a privileged value that also sees the opponents' cards.

Quantities derived from the model's own beliefs are computed the same way in training and play
(`Equity`): our pot share against a range is exact on the turn and river, uses a fixed set of
runouts on the flop (every turn card with one river card drawn from a stream seeded by the
cards) and the preflop pair table (`training/build_v7_tables.py`) before the flop. With two or
more opponents in the hand (6-max), the pot share against all of their predicted ranges together
(`Equity.joint`) multiplies, on each runout, the exact chance of beating each opponent's range
(the opponents' holdings taken as independent) and averages over the same runouts, with 128
boards seeded by our cards before the flop; a given state and ranges give one fixed number.

No tracked statistics, read calibration, 4-bet prior, match memory, guards or post-policy
rules feed or override v7.
"""

import io
import math
from types import SimpleNamespace

import numpy as np

from . import cards as C
from . import evaluator as E
from .evaluator import _FLUSH_VALUES, _NF_KEYS, _NF_VALUES, _RANK_BIT, _RANK_KEY, _SUIT_KEY
from .features import (ACTION_SLOT_START, CAND_START, F_CAND, F_SEAT, F_TABLE, N_SEAT_IDS, NO_CARD, SEAT_DYNAMIC,
                       SEAT_SLOTS, SEATS_START, TABLE_START, encode, seat_order)
from .obs import opponents_in_hand
from .opponent_model import OpponentModel, combo_features, mask_logits, spectator_buckets, spectator_cards
from .range_model import target_inputs
from .transformer import _gelu, _layer_norm, encoder

FORMAT = 1
# State-vector columns the policy trunk reads: the situation (0-45; 26 and 27 hold equity against
# a uniform range, computed by `Equity`) and the table (55-62). The tracked tendencies and old
# read (46-54), the per-seat tendency columns and the old range summaries are not used.
POLICY_IDX = np.array(list(range(46)) + list(range(TABLE_START, TABLE_START + F_TABLE)), dtype=np.int64)
F_POLICY_NUM = len(POLICY_IDX)
# extra: 0 equity against the predicted ranges of every opponent in the hand, 1 that minus equity
# against uniform ranges, 2 mean concentration of those ranges (1 - log(effective combos) /
# log(1326)), 3 our share of the chips at the table, 4 log(1 + table chips in big blinds) / 5,
# 5 log(1 + mean stack in big blinds) / 5, 6 players left at the table / 6, 7 players the table
# pays or advances / 6, 8 whether the table pays only its winner, 9 reserved.
F_EXTRA = 10
F_SEAT_EQ = 3  # per seat: equity against its range, concentration, whether a range was read
N_SLOTS = SEAT_SLOTS
POLICY_KINDS = np.array([0] + [1] * 2 + [2] * 3 + [3, 4] + [5] * N_SLOTS + [6] * 64, dtype=np.int64)


def _blocked(cards):
    return C.blocked_mask([int(c) for c in cards])


def concentration(p):
    """1 - log(effective number of combos) / log(1326) of a distribution."""
    p = np.asarray(p, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    q = p[p > 0] / s
    h = -float(np.sum(q * np.log(q)))
    return float(1.0 - h / math.log(C.N_COMBOS))


_COMBO_RANK_KEY = _RANK_KEY[C.COMBOS[:, 0]] + _RANK_KEY[C.COMBOS[:, 1]]
_COMBO_SUIT_KEY = _SUIT_KEY[C.COMBOS[:, 0]] + _SUIT_KEY[C.COMBOS[:, 1]]
_COMBO_SUIT_MASK = np.stack([((C.COMBOS[:, 0] & 3) == s) * _RANK_BIT[C.COMBOS[:, 0]]
                             | ((C.COMBOS[:, 1] & 3) == s) * _RANK_BIT[C.COMBOS[:, 1]] for s in range(4)], axis=1)


def runout_values(boards):
    """Value of every combo on each 5-card board: (R, 5) -> (R, 1326), -1 for combos that use a
    board card. The evaluator's rank and suit keys add over cards, so a board's sums plus each
    combo's give the 7-card keys without building the hands (same values as
    `evaluator.combo_values`)."""
    boards = np.asarray(boards, dtype=np.int64)
    rank = _RANK_KEY[boards].sum(1)[:, None] + _COMBO_RANK_KEY[None]
    suit = _SUIT_KEY[boards].sum(1)[:, None] + _COMBO_SUIT_KEY[None]
    idx = np.minimum(np.searchsorted(_NF_KEYS, rank), len(_NF_KEYS) - 1)
    values = _NF_VALUES[idx]
    for s in range(4):
        flush = ((suit >> (4 * s)) & 15) >= 5
        if flush.any():
            bmask = np.bitwise_or.reduce(((boards & 3) == s) * _RANK_BIT[boards], axis=1)
            masks = bmask[:, None] | _COMBO_SUIT_MASK[None, :, s]
            values = np.where(flush, _FLUSH_VALUES[masks], values)
    used = C.CARD_IN_COMBO[boards].any(axis=1)  # (R, 1326)
    return np.where(used, -1, values)


JOINT_PREFLOP_BOARDS = 128  # seeded boards the multiway estimate averages over before the flop


def _card_seed(hole, board, salt=0):
    return sum((c + 1) * 53 ** i for i, c in enumerate(sorted(int(x) for x in hole) + sorted(int(x) for x in board))) \
        + salt


class Equity:
    """Our pot share against opponent ranges, the same in training and play (module notes)."""

    def __init__(self, pairs_path):
        data = np.load(pairs_path, allow_pickle=False)
        self.pairs = data["pairs"].astype(np.float32)

    @staticmethod
    def runouts(hole, board):
        """The boards (R, 5) the estimate averages over."""
        board = [int(c) for c in board]
        if len(board) == 5:
            return np.array([board], dtype=np.int64)
        known = set(board) | {int(c) for c in hole}
        rest = [c for c in range(52) if c not in known]
        if len(board) == 4:
            return np.array([board + [r] for r in rest], dtype=np.int64)
        seed = sum((c + 1) * 53 ** i for i, c in enumerate(sorted(hole) + sorted(board)))
        rng = np.random.default_rng(seed)
        out = []
        for t in rest:
            pool = [c for c in rest if c != t]
            out.append(board + [t, int(pool[int(rng.integers(len(pool)))])])
        return np.array(out, dtype=np.int64)

    @staticmethod
    def preflop_boards(hole, n=JOINT_PREFLOP_BOARDS):
        """Seeded boards (n, 5) without our cards, for the multiway estimate before the flop."""
        rest = np.array([c for c in range(52) if c not in {int(x) for x in hole}], dtype=np.int64)
        rng = np.random.default_rng(_card_seed(hole, (), 7))
        return np.stack([rest[rng.permutation(len(rest))[:5]] for _ in range(n)])

    def joint(self, hole, board, ranges):
        """Pot share against every range in `ranges` at once, and against as many uniform ranges:
        (eq, eq_u). On each runout, the chance of beating each opponent comes exactly from its
        range (combos that use our, the board's or the runout's cards dropped), the opponents'
        holdings are taken as independent (the card removal between opponents is ignored), and we
        win when we beat all of them; a tie with some and a win against the rest counts half.
        Averaged over the runouts `runouts` uses (seeded boards before the flop)."""
        h = int(C.COMBO_INDEX[int(hole[0]), int(hole[1])])
        dead = _blocked(list(hole) + list(board))
        boards = self.runouts(hole, board) if board else self.preflop_boards(hole)
        vals = runout_values(boards)  # (R, 1326), -1 where a combo uses a board card
        ours = vals[:, h][:, None]
        valid = (vals >= 0) & ~dead[None]
        better = np.where(valid, (ours > vals).astype(np.float64), 0.0)
        tie = np.where(valid, (ours == vals).astype(np.float64), 0.0)
        out = []
        for weights in (list(ranges), [None] * len(ranges)):
            p_win = np.ones(len(boards))
            p_not_lose = np.ones(len(boards))
            for p in weights:
                w = (~dead).astype(np.float64) if p is None else np.where(dead, 0.0, np.asarray(p, np.float64))
                if w.sum() <= 0:
                    w = (~dead).astype(np.float64)
                tot = valid @ w
                ok = tot > 0
                win = np.where(ok, better @ w / np.where(ok, tot, 1.0), 0.5)
                tw = np.where(ok, tie @ w / np.where(ok, tot, 1.0), 0.0)
                p_win *= win
                p_not_lose *= win + tw
            out.append(float(np.mean(p_win + 0.5 * (p_not_lose - p_win))))
        return out[0], out[1]

    def against(self, hole, board, ranges):
        """[pot share against each range in `ranges`] plus against a uniform range (last).
        Ranges are (1326,) weights over real combos; combos using our or the board's cards
        are ignored."""
        h = int(C.COMBO_INDEX[int(hole[0]), int(hole[1])])
        dead = _blocked(list(hole) + list(board))
        weights = [np.where(dead, 0.0, np.asarray(p, dtype=np.float64)) for p in ranges]
        weights.append((~dead).astype(np.float64))
        if not board:
            row = self.pairs[h].astype(np.float64)
            ok = ~np.isnan(row)
            per_combo = np.where(ok, row, 0.0)
        else:
            boards = self.runouts(hole, board)
            vals = runout_values(boards)  # (R, 1326)
            ours = vals[:, h][:, None]
            valid = vals >= 0
            score = np.where(valid, (ours > vals) + 0.5 * (ours == vals), 0.0)
            n = valid.sum(0)
            ok = (n > 0) & ~dead
            per_combo = np.where(ok, score.sum(0) / np.maximum(n, 1), 0.0)
        out = []
        for w in weights:
            w = np.where(ok, w, 0.0)
            s = w.sum()
            out.append(float((w * per_combo).sum() / s) if s > 0 else 0.5)
        return out


def opponent_from_arrays(arrays):
    """An `OpponentModel` from its weight arrays (the export's names, without a file)."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    return OpponentModel(buf)


class V7Model:
    """The NumPy v7 network: `pub` (the opponent model) and the policy trunk."""

    def __init__(self, src):
        data = np.load(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, allow_pickle=False)
        if int(data["v7_format"]) != FORMAT:
            raise ValueError(f"v7 weights of format {int(data['v7_format'])}, this code reads {FORMAT}")
        self.pub = opponent_from_arrays({k[2:]: data[k] for k in data.files if k.startswith("p_")})
        self.w = {k[2:]: data[k].astype(np.float32) for k in data.files if k.startswith("q_")}
        self.d = int(data["qc_d"])
        self.heads = int(data["qc_heads"])
        self.layers = int(data["qc_layers"])
        self.allin_rule = None
        self.strength = None

    @property
    def n_actions(self):
        return int(self.w["pol_w"].shape[0])

    @property
    def privileged(self):
        return "pval_in_w" in self.w

    @property
    def d_state(self):
        return self.pub.d_state

    def policy(self, cards, numeric, actions, action_valid, extra, seat_in, seat_valid, priv=None):
        """(logits (B, 7), value (B,)) and the privileged value when `priv` is given.
        cards (B,7) policy labelling, numeric (B,F_STATE), actions (B,32,F_ACTION), action_valid
        (B,32), extra (B,F_EXTRA), seat_in (B,N_SLOTS,F_SEAT_IN), seat_valid (B,N_SLOTS)."""
        w = self.w
        B = cards.shape[0]
        num = np.concatenate([numeric[:, POLICY_IDX], extra], axis=1).astype(np.float32)
        used = max(1, int(action_valid.sum(axis=1).max())) if B else 1
        act = actions[:, :used].astype(np.float32)
        a = act @ w["act_w"].T + w["act_b"] + act[..., ACTION_SLOT_START:ACTION_SLOT_START + N_SEAT_IDS] @ w["slot_emb"]
        s_tok = seat_in.astype(np.float32) @ w["seat_w"].T + w["seat_b"] + w["slot_emb"][1:][None]
        x = np.concatenate([(num @ w["state_w"].T + w["state_b"])[:, None], w["card_emb"][cards], s_tok, a], axis=1)
        T = x.shape[1]
        x = x + w["kind_emb"][POLICY_KINDS[:T]][None] + w["pos_emb"][:T][None]
        mask = np.concatenate([np.ones((B, 1), bool), cards != NO_CARD, seat_valid, action_valid[:, :used]], axis=1)
        x = encoder(w, x, mask, self.layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        z = _gelu(np.concatenate([s, num], axis=-1) @ w["head_w"].T + w["head_b"])
        logits = z @ w["pol_w"].T + w["pol_b"]
        n = logits.shape[1]
        cand = numeric[:, CAND_START:CAND_START + n * F_CAND].reshape(B, n, F_CAND).astype(np.float32)
        zc = np.concatenate([np.broadcast_to(z[:, None], (B, n, z.shape[1])), cand], axis=-1)
        logits = logits + (_gelu(zc @ w["cand_in_w"].T + w["cand_in_b"]) @ w["cand_out_w"].T + w["cand_out_b"])[..., 0]
        value = (z @ w["val_w"].T + w["val_b"])[:, 0]
        if priv is None:
            return logits, value
        hidden = _gelu(np.concatenate([z, priv.astype(np.float32)], axis=-1) @ w["pval_in_w"].T + w["pval_in_b"])
        pvalue = (z @ w["pval_base_w"].T + w["pval_base_b"] + hidden @ w["pval_out_w"].T + w["pval_out_b"])[:, 0]
        return logits, value, pvalue


def seat_feature_dim(d_state, head):
    return SEAT_DYNAMIC + d_state + 1 + head + F_SEAT_EQ


def tourney_extra(o, tour):
    """extra[3:9]: the table's chips and how it pays, from the hand's starting stacks."""
    tour = tour or {}
    start = [max(0, int(x)) for x in o.start_stacks]
    total = max(1, sum(start))
    left = sum(1 for x in start if x > 0)
    out = np.zeros(6, dtype=np.float32)
    out[0] = start[o.seat] / total
    out[1] = math.log1p(total / max(1, o.bb)) / 5.0
    out[2] = math.log1p(total / max(1, left) / max(1, o.bb)) / 5.0
    out[3] = left / 6.0
    out[4] = int(tour.get("advance", 1)) / 6.0
    out[5] = float(tour.get("final", True))
    return out


def prepare(o, opp_states, d_state):
    """Everything about one decision that does not need the network: the policy-format
    encoding, the public trunk's card slots and buckets, and per opponent seat in the hand
    its slot, target inputs and opponent state (`opp_states`: seat -> state or None)."""
    enc = encode(o, 0.5, 0.5)
    cards_s, hero_s, canon_s = spectator_cards(o.board, o.hole)
    order = seat_order(o)[:N_SLOTS]
    slot_of = {s: k for k, s in enumerate(order)}
    targets = []
    for t in opponents_in_hand(o):
        if t not in slot_of:
            continue
        flags, facts = target_inputs(o, t)
        st = opp_states.get(t) if opp_states else None
        targets.append({"seat": t, "slot": slot_of[t], "flags": flags, "target": facts,
                        "state": np.zeros(d_state + 1, np.float32) if st is None else np.asarray(st, np.float32)})
    return SimpleNamespace(o=o, enc=enc, cards_s=cards_s, hero_s=hero_s, canon_s=canon_s,
                           buckets=spectator_buckets(cards_s), targets=targets, order=order)


def public_pass(model, decisions, strength):
    """Run the public trunk for every (decision, opponent in the hand): fills each target's
    z, its range over real combos (`p`, our and the board's cards removed) and the masked
    canonical logits."""
    rows = [(i, t) for i, dec in enumerate(decisions) for t in dec.targets]
    if not rows:
        return
    pub = model.pub if hasattr(model, "pub") else model
    cards = np.stack([decisions[i].cards_s for i, _ in rows])
    numeric = np.stack([decisions[i].enc[1] for i, _ in rows])
    actions = np.stack([decisions[i].enc[2] for i, _ in rows])
    valid = np.stack([decisions[i].enc[3] for i, _ in rows])
    flags = np.stack([t["flags"] for _, t in rows]).astype(np.float32)
    facts = np.stack([t["target"] for _, t in rows])
    states = np.stack([t["state"] for _, t in rows])
    buckets = np.stack([decisions[i].buckets for i, _ in rows])
    feats = combo_features(cards, buckets, strength)
    logits, z = pub.forward(cards, numeric, actions, valid, flags, facts, states, feats)
    for k, (i, t) in enumerate(rows):
        dec = decisions[i]
        lg = mask_logits(logits[k], dec.cards_s, dec.hero_s)
        lg = lg - lg.max()
        pc = np.exp(lg)
        pc /= pc.sum()
        t["z"] = z[k].astype(np.float32)
        t["p"] = pc[dec.canon_s]  # canonical combo of each real combo
        t["conc"] = concentration(t["p"])


def finish(decisions, equity, tours=None, max_targets=1):
    """Equity and the policy trunk's inputs for `decisions` after `public_pass`, in the stored
    form `training/v7_net.INPUTS` uses (per opponent in the hand, up to `max_targets`), plus the
    public trunk's z (`z`, (B, S, head)) and the card-prediction inputs. `seat_inputs` builds the
    policy's seat tokens from these."""
    B = len(decisions)
    if not B:
        return {}
    d_state = head = None
    for dec in decisions:
        if dec.targets:
            d_state, head = len(dec.targets[0]["state"]) - 1, len(dec.targets[0]["z"])
            break
    d_state = 64 if d_state is None else d_state
    head = 256 if head is None else head
    S = max_targets
    out = {k: [] for k in ("cards", "numeric", "actions", "action_valid", "mask", "extra", "seat_dyn", "seat_valid",
                           "tslot", "tflags", "target", "opp_state", "seat_eq", "z", "pub_cards", "hero_s", "buckets")}
    for j, dec in enumerate(decisions):
        o = dec.o
        if len(dec.targets) > S:
            raise ValueError(f"{len(dec.targets)} opponents in the hand, at most {S} stored")
        ranges = [t["p"] for t in dec.targets]
        eqs = equity.against(o.hole, o.board, ranges)  # head-to-head against each range, then uniform
        eq_u = eqs[-1]
        numeric = dec.enc[1].copy()
        extra = np.zeros(F_EXTRA, dtype=np.float32)
        if len(ranges) > 1:  # 26: against every opponent in the hand (uniform ranges); 27: against one
            eq_r, eq_um = equity.joint(o.hole, o.board, ranges)
            numeric[26], numeric[27] = eq_um, eq_u
        else:
            eq_r = eqs[0] if ranges else eq_u
            eq_um = eq_u
            numeric[26] = numeric[27] = eq_u
        extra[0] = eq_r
        extra[1] = eq_r - eq_um
        extra[2] = float(np.mean([t["conc"] for t in dec.targets])) if dec.targets else 0.0
        extra[3:9] = tourney_extra(o, (tours[j] if tours else None))
        blocks = numeric[SEATS_START:SEATS_START + N_SLOTS * F_SEAT].reshape(N_SLOTS, F_SEAT)
        seat_dyn = blocks[:, :SEAT_DYNAMIC].copy()
        tslot = np.full(S, -1, dtype=np.int8)
        tflags = np.zeros((S, len(dec.enc[3])), dtype=bool)
        target = np.zeros((S, 8), dtype=np.float32)
        opp_state = np.zeros((S, d_state + 1), dtype=np.float32)
        seat_eq = np.zeros((S, F_SEAT_EQ), dtype=np.float32)
        z = np.zeros((S, head), dtype=np.float32)
        for i, (t, e) in enumerate(zip(dec.targets, eqs[:-1])):
            tslot[i] = t["slot"]
            tflags[i] = t["flags"]
            target[i] = t["target"]
            opp_state[i] = t["state"]
            seat_eq[i] = (e, t["conc"], 1.0)
            z[i] = t["z"]
        for k, v in (("cards", dec.enc[0]), ("numeric", numeric), ("actions", dec.enc[2]),
                     ("action_valid", dec.enc[3]), ("mask", dec.enc[4]), ("extra", extra), ("seat_dyn", seat_dyn),
                     ("seat_valid", blocks[:, 0] > 0.5), ("tslot", tslot), ("tflags", tflags), ("target", target),
                     ("opp_state", opp_state), ("seat_eq", seat_eq), ("z", z), ("pub_cards", dec.cards_s),
                     ("hero_s", dec.hero_s), ("buckets", dec.buckets)):
            out[k].append(v)
    return {k: np.stack(v) for k, v in out.items()}


def seat_inputs(seat_dyn, tslot, opp_state, z, seat_eq):
    """(B, N_SLOTS, F_SEAT_IN) seat-token inputs: each slot's facts, and for each opponent in the
    hand (its slot in `tslot`) its opponent state, the public trunk's z and our equity against
    its range."""
    B, S = tslot.shape
    dim = SEAT_DYNAMIC + opp_state.shape[-1] + z.shape[-1] + F_SEAT_EQ
    out = np.zeros((B, N_SLOTS, dim), dtype=np.float32)
    out[:, :, :SEAT_DYNAMIC] = seat_dyn
    feats = np.concatenate([opp_state, z, seat_eq], axis=-1)
    for s in range(S):
        rows = np.flatnonzero(tslot[:, s] >= 0)
        out[rows, tslot[rows, s].astype(np.int64), SEAT_DYNAMIC:] = feats[rows, s]
    return out


def preflop_strength(tables):
    """Per-combo preflop strength the public trunk's combo features use."""
    return tables.preflop[C.COMBO_CLASS.astype(np.int64), 0]
