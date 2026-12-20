# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Opponent model: a learned running state per opponent, a range over all 1,326 combos,
and each combo's response to our candidate actions (NumPy forward pass).

Trained by `training/train_opponent.py` and mirrored in PyTorch by
`training/opponent_torch.OpponentNet`. It uses no tracked statistics, match-memory
summaries, read calibration or 4-bet prior.

Per-hand encoder. After each hand, the hand is encoded from the observer's side
(`hand_record`): one hand token (the target's position, the effective stack, whether the
hand reached showdown, whether the target's cards were shown, the target's result in big
blinds, whether they folded, players dealt in), the board and the target's hole cards
only if shown (card tokens), and the hand's actions in the policy's action-token format
with a flag on the target's actions. A small transformer turns these tokens into one
vector.

Opponent state. The mean of those vectors over every earlier hand against that
opponent, each hand weighted equally, followed by log(1 + hands) / 5. With no history
it is zeros. A decision in hand t uses only hands before t.

Range transformer. It never sees our hole cards: the target cannot see them, so the
range given the public play is the same with or without them, and they only remove
the combos that use them. The bot masks those combos afterwards, which gives the exact
posterior, and the same network can be trained on recorded matches where nobody's cards
are known. Tokens: a state token (the decision's public situation and table features:
no equity, made-hand class or flush draw of ours, no tracked tendencies, old range-read
features or per-seat blocks; plus 8 facts about the target now), an opponent-state
token, the board in card slots labelled by suit order on the board alone
(`spectator_cards`, hole slots empty) and the action tokens with the target flag. The encoding z then scores combos
through a shared per-combo network: each combo c gets an embedding of its two cards and
a projection of its features on this board (`combo_features`: made-hand bucket, preflop
strength, how many of its cards share the board's main suit, flush draw). Heads:

- combo: one logit per combo in the decision's canonical suit labelling (1,326): a
  factored base (a score per card plus a score per starting-hand class, from z) plus a
  per-combo score from two GELU layers over (projection of z + c's embedding + c's
  features). The per-combo network lets suits, blockers and board-relative strength
  interact without a free parameter per combo, which memorized its training sessions;
- response: for a combo c and our candidate action a, logits over the target's reply in
  the same seven-action abstraction (fold, check/call, raise 0.33 / 0.75 / 1.25 pot,
  all in, raise 2x pot), from two GELU layers over (another projection of z + c's
  embedding + c's features + a projection of a's chip effects
  (`features.candidate_rows`) and identity).
"""

import math
from types import SimpleNamespace

import numpy as np

from . import cards as C
from . import evaluator as E
from .features import (ACTION_SLOT_START, MAX_ACTIONS, NO_CARD, TABLE_START, F_TABLE, CAND_START, F_CAND,
                       action_rows, canonical, suit_map)
from .obs import observe, position_kind
from .transformer import _gelu, _layer_norm, encoder

N_ACTIONS = 7
F_TARGET = 8
# The state vector's public entries: not our equity (26, 27), made-hand class (28-36) or flush
# draw (40), which depend on our hole cards.
HOLE_DEPENDENT = (26, 27) + tuple(range(28, 37)) + (40,)
STATE_IDX = np.array([i for i in range(46) if i not in HOLE_DEPENDENT]
                     + list(range(TABLE_START, TABLE_START + F_TABLE)), dtype=np.int64)
F_STATE_IN = len(STATE_IDX) + F_TARGET
F_ACT = ACTION_SLOT_START + 1  # the action-token columns before the seat slots, then the target flag
F_HAND = 10
N_HAND_TOKENS = 1 + 7 + MAX_ACTIONS
HAND_KINDS = np.array([0] + [1] * 5 + [2] * 2 + [3] * MAX_ACTIONS, dtype=np.int64)
# range-transformer tokens: [STATE] [OPPONENT] 7 card slots, actions
RANGE_KINDS = np.array([0, 1, 2, 2, 3, 3, 3, 4, 5] + [6] * MAX_ACTIONS, dtype=np.int64)
F_COMBO = 13  # bucket one-hot (7) and "no bucket", preflop strength, cards in the board's main suit (3), flush draw


_BUCKETS = np.array([0, 1, 2, 3, 4, 5, 6, 6, 6], dtype=np.uint8)  # full house or better merged


def spectator_cards(board, hole=()):
    """The opponent model's card slots for a decision: hole slots empty and the board in a
    suit labelling by order of appearance on the board alone. Returns (cards (7,), our hole
    cards in that labelling (2,) or NO_CARD, real combo -> canonical combo index (1326,))."""
    mapping = suit_map((), board)
    cards = np.full(7, NO_CARD, dtype=np.int64)
    for i, c in enumerate(board[:5]):
        cards[2 + i] = canonical(c, mapping)
    hero = np.full(2, NO_CARD, dtype=np.int64)
    for i, c in enumerate(list(hole)[:2]):
        hero[i] = canonical(c, mapping)
    canon = np.array([canonical(c, mapping) for c in range(52)], dtype=np.int64)
    return cards, hero, C.COMBO_INDEX[canon[C.COMBOS[:, 0]], canon[C.COMBOS[:, 1]]]


def spectator_buckets(cards):
    """Made-hand bucket of every canonical combo on the board in `cards` (7 slots, hole slots
    ignored): 255 before the flop and for combos that use a board card."""
    board = [int(c) for c in cards[2:] if c < 52]
    out = np.full(C.N_COMBOS, 255, dtype=np.uint8)
    if len(board) >= 3:
        values = E.combo_values(board)
        live = values >= 0
        out[live] = _BUCKETS[values[live] >> 20]
    return out


def mask_logits(logits, cards, hero=None):
    """Combo logits with combos that use a board card (from `cards`) or one of our hole
    cards (`hero`, canonical, NO_CARD for none) set to -inf."""
    out = np.array(logits, dtype=np.float64, copy=True)
    used = [int(c) for c in list(np.ravel(cards)) + list(np.ravel(hero if hero is not None else [])) if c < 52]
    if used:
        out[..., C.blocked_mask(used)] = -np.inf
    return out


def _signed_log(x, scale=5.0):
    return math.copysign(math.log1p(abs(x)), x) / scale


def hand_record(history, start_stacks, dealer, bb, board, observer, target, shown_hole=None, net=0):
    """The target's play in one finished hand, as the observer saw it.

    `history`: the hand's action history as the protocol sends it (dicts with seat,
    action, amount, phase); `start_stacks`: stacks when the hand began; `board`: dealt
    board cards (ints); `shown_hole`: the target's two cards if shown at showdown, else
    None; `net`: the target's chip result. Returns (cards (7,), numeric (F_HAND,),
    actions (MAX_ACTIONS, F_ACT), valid (MAX_ACTIONS,))."""
    n = len(start_stacks)
    added = [0] * n
    bets = [0] * n
    street = None
    for h in history:
        s = int(h.get("seat", -1))
        if h.get("phase") != street:
            street = h.get("phase")
            bets = [0] * n
        if not 0 <= s < n:
            continue
        kind, amount = h.get("action", ""), int(h.get("amount", 0))
        if kind in ("post_small_blind", "post_big_blind", "post_ante", "call"):
            add = amount
        elif kind == "raise":
            add = max(0, amount - bets[s])
        else:
            add = 0
        if kind != "post_ante":
            bets[s] += add
        added[s] += add
    stacks = [start_stacks[s] - added[s] for s in range(n)]
    last_phase = history[-1].get("phase", "preflop") if history else "preflop"
    state = SimpleNamespace(
        hole_cards=[], board=[C.name(c) for c in board], phase=last_phase, pot=sum(added),
        your_seat=observer, dealer_seat=dealer, your_stack=stacks[observer],
        opponent_stacks=[stacks[s] for s in range(n) if s != observer], action_history=history,
        min_raise=0, max_raise=0, valid_actions=[], to_call=0)
    o = observe(state, bb)
    rows = action_rows(o)
    seats = [h[0] for h in o.history]
    actions = np.zeros((MAX_ACTIONS, F_ACT), dtype=np.float32)
    valid = np.zeros(MAX_ACTIONS, dtype=bool)
    keep = list(range(len(rows)))[-MAX_ACTIONS:]
    for i, r in enumerate(keep):
        actions[i, :ACTION_SLOT_START] = rows[r][:ACTION_SLOT_START]
        actions[i, ACTION_SLOT_START] = float(seats[r] == target)
        valid[i] = True
    hole = tuple(shown_hole) if shown_hole is not None else ()
    mapping = suit_map(hole, board)
    cards = np.full(7, NO_CARD, dtype=np.int64)
    for i, c in enumerate(board[:5]):
        cards[i] = canonical(c, mapping)
    for i, c in enumerate(sorted(hole, key=lambda c: (c >> 2, mapping[c & 3]), reverse=True)):
        cards[5 + i] = canonical(c, mapping)
    v = np.zeros(F_HAND, dtype=np.float32)
    v[position_kind(o, target)] = 1.0
    v[4] = math.log1p(min(start_stacks[observer], start_stacks[target]) / bb) / 5.0
    folded = target in o.folded
    v[5] = float(len(o.active) >= 2)
    v[6] = float(shown_hole is not None)
    v[7] = _signed_log(net / bb)
    v[8] = float(folded)
    v[9] = len(o.live) / 6.0
    return cards, v, actions, valid


def combo_features(cards, buckets, preflop_strength):
    """Per-combo features on each decision's board: cards (B,7) canonical, buckets (B,1326)
    made-hand buckets (255 = none), preflop_strength (1326,) -> (B, 1326, F_COMBO)."""
    cards = np.asarray(cards).astype(np.int64)
    b = np.asarray(buckets).astype(np.int64)
    B = len(cards)
    out = np.zeros((B, C.N_COMBOS, F_COMBO), dtype=np.float32)
    idx = np.where(b == 255, 7, np.minimum(b, 6))
    np.put_along_axis(out, idx[..., None], 1.0, axis=-1)
    out[..., 8] = preflop_strength
    board = cards[:, 2:7]
    valid = board < 52
    counts = np.stack([((board & 3) == s) & valid for s in range(4)], axis=1).sum(-1)
    top = counts.argmax(1)
    top_n = counts.max(1)
    n_board = valid.sum(1)
    combos = C.COMBOS.astype(np.int64)
    match = ((combos[None, :, 0] & 3) == top[:, None]).astype(np.int64) + ((combos[None, :, 1] & 3) == top[:, None])
    flop_on = (n_board >= 3)[:, None]
    np.put_along_axis(out[..., 9:12], match[..., None], 1.0, axis=-1)
    out[..., 9:12] *= flop_on[..., None]
    out[..., 12] = (((top_n[:, None] + match) == 4) & flop_on & (n_board < 5)[:, None]).astype(np.float32)
    return out


class OpponentModel:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        w = {k: data[k].astype(np.float32) for k in data.files if not k.startswith("cfg_")}
        self.d = int(data["cfg_d"])
        self.heads = int(data["cfg_heads"])
        self.layers = int(data["cfg_layers"])
        self.hand_layers = int(data["cfg_hand_layers"])
        self.d_state = int(data["cfg_d_state"])
        self.w = w
        self.wh = {k[2:]: v for k, v in w.items() if k.startswith("h_")}
        self.wr = {k[2:]: v for k, v in w.items() if k.startswith("r_")}
        from .cards import COMBOS
        self.combo_cards = COMBOS.astype(np.int64)

    # per-hand encoder and opponent state
    def encode_hands(self, cards, numeric, actions, valid):
        """(N,7), (N,F_HAND), (N,MAX_ACTIONS,F_ACT), (N,MAX_ACTIONS) -> (N, d_state)."""
        w = self.wh
        N = cards.shape[0]
        if N == 0:
            return np.zeros((0, self.d_state), dtype=np.float32)
        used = max(1, int(valid.sum(axis=1).max()))
        x = np.concatenate([(numeric @ w["hand_w"].T + w["hand_b"])[:, None], w["card_emb"][cards],
                            actions[:, :used] @ w["act_w"].T + w["act_b"]], axis=1)
        T = x.shape[1]
        x = x + w["kind_emb"][HAND_KINDS[:T]][None] + w["pos_emb"][:T][None]
        mask = np.concatenate([np.ones((N, 1), dtype=bool), cards != NO_CARD, valid[:, :used]], axis=1)
        x = encoder(w, x, mask, self.hand_layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        return s @ w["out_w"].T + w["out_b"]

    def state(self, vectors):
        """Opponent state from the vectors of every earlier hand: (d_state + 1,)."""
        out = np.zeros(self.d_state + 1, dtype=np.float32)
        if len(vectors):
            out[:self.d_state] = np.mean(vectors, axis=0)
        out[self.d_state] = math.log1p(len(vectors)) / 5.0
        return out

    # range transformer
    def forward(self, cards, numeric, actions, action_valid, target_flags, target, opp_state, combo_feats):
        """Policy-format decision inputs plus target facts, opponent state and
        `combo_features` -> (canonical combo logits (B,1326), decision encoding z (B, head))."""
        w = self.wr
        B = cards.shape[0]
        num = np.concatenate([numeric[:, STATE_IDX], target], axis=1).astype(np.float32)
        used = max(1, int(action_valid.sum(axis=1).max()))
        acts = np.concatenate([actions[:, :used, :ACTION_SLOT_START], target_flags[:, :used, None]], axis=2)
        x = np.concatenate([(num @ w["state_w"].T + w["state_b"])[:, None],
                            (opp_state @ w["opp_w"].T + w["opp_b"])[:, None],
                            w["card_emb"][cards], acts @ w["act_w"].T + w["act_b"]], axis=1)
        T = x.shape[1]
        x = x + w["kind_emb"][RANGE_KINDS[:T]][None] + w["pos_emb"][:T][None]
        mask = np.concatenate([np.ones((B, 2), dtype=bool), cards != NO_CARD, action_valid[:, :used]], axis=1)
        x = encoder(w, x, mask, self.layers, self.heads, self.d)
        s = _layer_norm(x[:, 0], w["lnf_w"], w["lnf_b"])
        z = _gelu(np.concatenate([s, num, opp_state], axis=-1) @ w["head_w"].T + w["head_b"])
        base = z @ w["base_w"].T + w["base_b"]
        cc = self.combo_cards
        logits = base[:, cc[:, 0]] + base[:, cc[:, 1]] + base[:, 52 + C.COMBO_CLASS.astype(np.int64)]
        ec = w["rcard_emb"][cc[:, 0]] + w["rcard_emb"][cc[:, 1]]
        fc = combo_feats @ w["rf_w"].T + w["rf_b"]
        h = _gelu((z @ w["cz_w"].T + w["cz_b"])[:, None] + ec[None] + fc)
        h = _gelu(h @ w["c1_w"].T + w["c1_b"])
        return logits + (h @ w["c2_w"].T + w["c2_b"])[..., 0], z

    def response(self, z, cand, combo_feats, combos=None):
        """Response logits (B, K, N_ACTIONS ours, N_ACTIONS theirs) for combos `combos`
        (indices into the canonical 1,326; default all) and every candidate action.

        `cand`: (B, N_ACTIONS, F_CAND) candidate rows; `combo_feats`: (B, K, F_COMBO) for
        those combos."""
        w = self.wr
        combos = np.arange(C.N_COMBOS) if combos is None else np.asarray(combos)
        cc = self.combo_cards[combos]
        zr = z @ w["rz_w"].T + w["rz_b"]
        ec = w["rcard_emb"][cc[:, 0]] + w["rcard_emb"][cc[:, 1]]
        fc = combo_feats @ w["rf_w"].T + w["rf_b"]
        onehot = np.broadcast_to(np.eye(N_ACTIONS, dtype=np.float32), (cand.shape[0], N_ACTIONS, N_ACTIONS))
        fa = np.concatenate([cand, onehot], axis=-1) @ w["ra_w"].T + w["ra_b"]
        h = _gelu(zr[:, None, None] + ec[None, :, None] + fc[:, :, None] + fa[:, None, :])
        h = _gelu(h @ w["r1_w"].T + w["r1_b"])
        return h @ w["r2_w"].T + w["r2_b"]


def candidate_block(numeric):
    """(B, N_ACTIONS, F_CAND) candidate rows from policy-format state vectors."""
    return numeric[:, CAND_START:CAND_START + N_ACTIONS * F_CAND].reshape(-1, N_ACTIONS, F_CAND)
