# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""EhsBot: a Loki/Poki-style effective-hand-strength bot for no-limit hold'em.

Postflop it enumerates every opponent holding on the current board, weights each
holding by a per-opponent weight table (Poki's re-weighting, rebuilt from the
action history at every decision), and computes
  HS    the weighted probability we beat one opponent now,
  PPot  chance we are behind now and ahead at the river (sampled runouts),
  NPot  chance we are ahead now and behind at the river,
  EHS   HS + (1 - HS) * PPot - HS * NPot,
with multiway EHS the product of the per-opponent values. Bets, calls and raises
come from EHS against pot odds, with semi-bluffs driven by PPot. Preflop uses a
percentile ranking of the 169 starting hands (equity against a random hand) with
position-dependent open ranges, 3-bet/4-bet ranges scaled by the estimated width
of the raiser's range, and an equity-versus-range decision when stacks are short.
Opponent stats (open, 3-bet, bet and fold frequencies, bluff share at showdown)
tune the weight tables and the bluffing frequency.
"""

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.obs import observe

N = C.N_COMBOS

# Tunable constants (tuned against the local field benchmark).
P = dict(floor_add=0.04, thr_v=0.58, bluff_mult=0.5, semi_mult=0.7, open_hu=0.88,
         thr3=0.32, call_r=0.70, raise_ehs=0.72, b_mult=1.2, m1=-0.055, m2=-0.07, m3=-0.085, big_frac=0.85, riv_frac=0.95, real_ip=0.92, real_oop=0.80, thr_eq3=0.58, thr_eq4=0.62, bluff3=0.5)


# ---------------------------------------------------------------- preflop ranking
def _build_pct():
    rng = np.random.default_rng(20240607)
    cls_eq = {}
    cls_n = {}
    rep = {}
    for i, (a, b) in enumerate(C.COMBOS):
        k = int(C.COMBO_CLASS[i])
        cls_n[k] = cls_n.get(k, 0) + 1
        rep.setdefault(k, (int(a), int(b)))
    for k, hole in rep.items():
        cls_eq[k] = E.equity_vs_random(list(hole), [], 1, 4000, rng)
    order = sorted(cls_eq, key=lambda k: cls_eq[k])
    pct_cls = {}
    below = 0
    for k in order:
        pct_cls[k] = (below + 0.5 * cls_n[k]) / N
        below += cls_n[k]
    return np.array([pct_cls[int(k)] for k in C.COMBO_CLASS]), cls_eq


PCT, _CLASS_EQ = _build_pct()   # PCT[combo] in (0, 1), 1 is the best hand


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _top_weights(frac, soft=0.03, floor=0.02):
    """Weight over combos for 'the top `frac` of hands' by preflop rank."""
    return floor + (1 - floor) * _sig((PCT - (1.0 - frac)) / soft)


# Open-raise range (top fraction) by number of players left to act behind us.
OPEN_BEHIND = {0: 1.0, 1: 0.50, 2: 0.42, 3: 0.28, 4: 0.21, 5: 0.17, 6: 0.15, 7: 0.14, 8: 0.13}
OPEN_HU = P['open_hu']


def _prior_open(behind, k):
    if k == 2:
        return OPEN_HU if behind == 1 else 1.0
    return OPEN_BEHIND.get(behind, 0.15)


class EhsBot(Bot):
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.big_blind = 0
        self.n_seats = 2
        self.stats = {}
        self._board = []
        self._cache = {}

    # ------------------------------------------------------------- bookkeeping
    def on_match_start(self, match_info):
        try:
            cfg = match_info.get("game_config") or {}
            self.big_blind = int(cfg.get("big_blind", 0))
            self.n_seats = int(cfg.get("num_players", len(match_info.get("seats", [])) or 2))
        except Exception:
            pass
        self.stats = {}

    def _stat(self, seat):
        s = self.stats.get(seat)
        if s is None:
            s = dict(h=0, vpip=0, open_opp=0, open=0, tb_opp=0, tb=0, bet_opp=0, bet=0,
                     face=0, fold=0, rr=0, sd=0, sd_weak=0)
            self.stats[seat] = s
        return s

    def _hat(self, seat, num, den, prior, k):
        s = self._stat(seat)
        return (s[num] + prior * k) / (s[den] + k)

    def on_round_result(self, message):
        try:
            self._update_stats(message.get("result") or {})
        except Exception:
            pass
        self._board = []

    def _update_stats(self, result):
        history = result.get("action_history") or []
        seats = {int(h["seat"]) for h in history if "seat" in h}
        if not seats:
            return
        n = max(max(seats) + 1, self.n_seats)
        me = getattr(self, "_me", -1)
        for s in seats:
            if s != me:
                self._stat(s)["h"] += 1
        street = "preflop"
        rc = 0
        bets = [0] * n
        current = 0
        vp = set()
        for h in history:
            s = int(h["seat"])
            kind = h.get("action")
            amount = int(h.get("amount", 0))
            ph = h.get("phase", "preflop")
            if ph != street:
                street = ph
                bets = [0] * n
                current = 0
            if kind in ("post_small_blind", "post_big_blind", "post_ante"):
                if kind != "post_ante":
                    bets[s] += amount
                    current = max(current, bets[s])
                continue
            st = self._stat(s) if s != me else None
            if street == "preflop":
                if st is not None:
                    if kind in ("call", "raise") and s not in vp:
                        vp.add(s)
                        st["vpip"] += 1
                    if rc == 0 and kind != "check":
                        st["open_opp"] += 1
                        if kind == "raise":
                            st["open"] += 1
                    elif rc == 1:
                        st["tb_opp"] += 1
                        if kind == "raise":
                            st["tb"] += 1
                if kind == "raise":
                    rc += 1
            else:
                if st is not None:
                    if current > bets[s]:
                        st["face"] += 1
                        if kind == "fold":
                            st["fold"] += 1
                        elif kind == "raise":
                            st["rr"] += 1
                    elif kind in ("check", "raise"):
                        st["bet_opp"] += 1
                        if kind == "raise":
                            st["bet"] += 1
            if kind == "call":
                bets[s] += amount
            elif kind == "raise":
                bets[s] = amount
                current = max(current, amount)
        # Showdown: how weak were hands that bet the river?
        show = result.get("showdown") or []
        if show and len(self._board) == 5:
            vals = E.combo_values(np.array([C.parse(c) for c in self._board]))
            valid = vals >= 0
            last_bettor = None
            for h in history:
                if h.get("phase") == "river" and h.get("action") == "raise":
                    last_bettor = int(h["seat"])
            for sd in show:
                s = int(sd["seat"])
                if s == me or s != last_bettor:
                    continue
                cards = [C.parse(c) for c in sd["hole_cards"]]
                v = E.evaluate_one(cards + [C.parse(c) for c in self._board])
                q = float((vals[valid] < v).mean())
                st = self._stat(s)
                st["sd"] += 1
                st["sd_weak"] += 1 if q < 0.5 else 0

    # ------------------------------------------------------------ weight tables
    def _opp_open(self, seat, behind, k):
        return float(np.clip(self._hat(seat, "open", "open_opp", _prior_open(behind, k), 6), 0.04, 1.0))

    def _preflop_weights(self, o, seat, w):
        rc = 0
        k = len(o.live)
        vpip_hat = self._hat(seat, "vpip", "h", 0.30 if k > 2 else 0.6, 8)
        tb_hat = float(np.clip(self._hat(seat, "tb", "tb_opp", 0.09, 8), 0.02, 0.4))
        for (s, code, kind, amount, added, hs, pot_before, to) in o.history:
            if hs != 0:
                break
            if kind in ("post_small_blind", "post_big_blind", "post_ante"):
                continue
            if s == seat:
                p = o.position.get(s, 3)
                if kind == "raise":
                    if rc == 0:
                        behind = self._behind(o, s)
                        frac = self._opp_open(seat, behind, k)
                    elif rc == 1:
                        frac = tb_hat
                    else:
                        frac = max(0.015, tb_hat * 0.45 / (rc - 1))
                    big = amount >= 0.45 * max(o.start_stacks[s], 1)
                    if big and rc >= 1:
                        frac = min(frac, 0.12 / max(1, rc - 0.5))
                    w = w * _top_weights(frac, soft=0.03, floor=0.04 if rc >= 1 else 0.02)
                elif kind == "call":
                    if rc == 0:
                        w = w * (1.0 - 0.55 * _top_weights(0.07, floor=0.0))
                    else:
                        c = float(np.clip(vpip_hat * 0.75 / (1 + 0.5 * (rc - 1)), 0.04, 0.6))
                        wc = _top_weights(c, soft=0.05, floor=0.02)
                        w = w * wc * (1.0 - 0.6 * _top_weights(min(0.5 * tb_hat, 0.06), floor=0.0))
            if kind == "raise":
                rc += 1
        return w

    def _behind(self, o, seat):
        k = len(o.live)
        p = o.position.get(seat, 3)
        if k == 2:
            return 1 if p == 0 else 0
        if p == 0:
            return 2
        if p == 1:
            return 1
        if p == 2:
            return 0
        return k - p + 2

    def _pct_in_range(self, vals, w):
        """Weighted strength percentile (0 weakest, 1 strongest) for each combo."""
        idx = np.nonzero(w > 0)[0]
        q = np.zeros(N)
        if len(idx) == 0:
            return q
        order = idx[np.argsort(vals[idx], kind="stable")]
        cw = np.cumsum(w[order])
        total = cw[-1]
        q[order] = (cw - 0.5 * w[order]) / total
        return q

    def _opp_weights(self, o, seat, hole_block):
        w = np.where(hole_block, 0.0, 1.0)
        w = self._preflop_weights(o, seat, w)
        if not o.board:
            return w
        n = o.n_seats
        street = 0
        bets = [0] * n
        current = 0
        board_vals = {}
        k_op = len(o.live)
        bet_hat = float(np.clip(self._hat(seat, "bet", "bet_opp", 0.38, 6), 0.08, 0.9))
        rr_hat = float(np.clip(self._hat(seat, "rr", "face", 0.11, 6), 0.03, 0.5))
        fold_hat = self._hat(seat, "fold", "face", 0.42, 6)
        sd_n = self._stat(seat)["sd"]
        bluff = (self._stat(seat)["sd_weak"] + 0.2 * 4) / (sd_n + 4)
        floor = float(np.clip(0.05 + 0.35 * (bluff - 0.1) + P['floor_add'], 0.03, 0.4))
        first_post = True
        for (s, code, kind, amount, added, hs, pot_before, to) in o.history:
            if hs == 0:
                continue
            if hs != street:
                street = hs
                bets = [0] * n
                current = 0
            if s == seat and kind in ("check", "call", "raise"):
                nb = 2 + hs
                bd = tuple(o.board[:nb])
                if bd not in board_vals:
                    board_vals[bd] = E.combo_values(np.array(bd))
                vals = board_vals[bd]
                valid = (vals >= 0) & (w > 0)
                wv = np.where(valid, w, 0.0)
                q = self._pct_in_range(vals, wv)
                facing = current > bets[s]
                pot_b = max(pot_before, 1)
                if kind == "raise":
                    frac = added / pot_b
                    adj = float(np.clip(1.25 - 0.5 * frac, 0.3, 1.3))
                    b = float(np.clip((rr_hat if facing else bet_hat) * adj * P['b_mult'], 0.04, 0.9))
                    w = w * (floor + (1 - floor) * _sig((q - (1 - b)) / 0.06))
                elif kind == "call":
                    callv = current - bets[s]
                    fprime = callv / max(pot_b, 1)
                    prior_fold = fprime / (1 + fprime)
                    fold_here = float(np.clip(prior_fold * fold_hat / 0.42, 0.03, 0.93))
                    wt = 0.04 + 0.96 * _sig((q - fold_here) / 0.05)
                    top = 1.0 - 0.55 * _sig((q - (1 - rr_hat * 0.8)) / 0.04)
                    w = w * wt * top
                else:  # check, giving up the bet
                    b = bet_hat
                    w = w * (1.0 - 0.45 * _sig((q - (1 - b * 0.7)) / 0.06))
                if w.sum() < 1e-9:
                    w = np.where(hole_block | (vals < 0), 0.0, 1.0)
            if kind == "call":
                bets[s] += amount
            elif kind == "raise":
                bets[s] = amount
                current = max(current, amount)
            elif kind in ("post_small_blind", "post_big_blind"):
                bets[s] += amount
                current = max(current, bets[s])
        return w

    # ------------------------------------------------------------ hand strength
    def _ehs(self, hole, board, wlist):
        """(EHS, HS, PPot, NPot) over opponents with weight vectors `wlist`."""
        board_a = np.array(board, dtype=np.int64)
        hole_a = np.array(hole, dtype=np.int64)
        vals = E.combo_values(board_a)
        mine = E.evaluate_one(list(hole) + list(board))
        miss = 5 - len(board)
        K, M = (60, 200)
        if miss:
            known = list(hole) + list(board)
            runs = E.sample_cards(self.rng, known, miss, K)
            full = np.concatenate([np.broadcast_to(board_a, (K, len(board))), runs], axis=1)
            mine_final = E.evaluate(np.concatenate([np.broadcast_to(hole_a, (K, 2)), full], axis=1))
        ehs_all, hs_all, pp_all, np_all = 1.0, 1.0, [], []
        for w in wlist:
            w = np.where(vals >= 0, w, 0.0)
            tot = w.sum()
            if tot <= 0:
                w = (vals >= 0).astype(float)
                tot = w.sum()
            hs = float((w[vals < mine].sum() + 0.5 * w[vals == mine].sum()) / tot)
            ppot = npot = 0.0
            if miss:
                idx = self.rng.choice(N, size=M, p=w / tot)
                hands = C.COMBOS[idx].astype(np.int64)                    # (M, 2)
                now = np.sign(mine - vals[idx])                            # 1 ahead, 0 tie, -1 behind
                ok = ~((hands[None, :, 0:1] == full[:, None, :]).any(axis=2)
                       | (hands[None, :, 1:2] == full[:, None, :]).any(axis=2))   # (K, M)
                allc = np.concatenate(
                    [np.broadcast_to(hands[None], (K, M, 2)), np.broadcast_to(full[:, None, :], (K, M, len(board) + miss))],
                    axis=2)
                theirs = E.evaluate(allc)                                   # (K, M)
                fin = np.sign(mine_final[:, None] - theirs)                 # (K, M)
                okf = ok.astype(float)
                nowb = np.broadcast_to(now[None, :], (K, M))
                def cnt(a, b):
                    return float((okf * ((nowb == a) & (fin == b))).sum())
                tb = cnt(-1, -1) + cnt(-1, 0) + cnt(-1, 1)
                tt = cnt(0, -1) + cnt(0, 0) + cnt(0, 1)
                ta = cnt(1, -1) + cnt(1, 0) + cnt(1, 1)
                den_b = tb + tt / 2
                den_a = ta + tt / 2
                if den_b > 0:
                    ppot = (cnt(-1, 1) + cnt(-1, 0) / 2 + cnt(0, 1) / 2) / den_b
                if den_a > 0:
                    npot = (cnt(1, -1) + cnt(0, -1) / 2 + cnt(1, 0) / 2) / den_a
            e = hs + (1 - hs) * ppot - hs * npot
            ehs_all *= e
            hs_all *= hs
            pp_all.append(ppot)
            np_all.append(npot)
        return ehs_all, hs_all, float(np.mean(pp_all)), float(np.mean(np_all))

    def _equity_vs_ranges(self, hole, board, wlist, samples=1600):
        """Monte Carlo equity against opponents drawn from weight tables."""
        n = len(wlist)
        miss = 5 - len(board)
        S = samples
        hands = []
        for w in wlist:
            w = np.array(w, dtype=float)
            w[C.blocked_mask(list(hole) + list(board))] = 0.0
            if w.sum() <= 0:
                w = (~C.blocked_mask(list(hole) + list(board))).astype(float)
            idx = self.rng.choice(N, size=S, p=w / w.sum())
            hands.append(C.COMBOS[idx].astype(np.int64))
        known = list(hole) + list(board)
        runs = E.sample_cards(self.rng, known, miss, S) if miss else np.zeros((S, 0), dtype=np.int64)
        full = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (S, len(board))), runs], axis=1)
        allcards = np.concatenate(hands + [full, np.broadcast_to(np.array(hole), (S, 2))], axis=1)
        srt = np.sort(allcards, axis=1)
        ok = (np.diff(srt, axis=1) != 0).all(axis=1)
        mine = E.evaluate(np.concatenate([np.broadcast_to(np.array(hole, dtype=np.int64), (S, 2)), full], axis=1))
        best = np.full(S, -1, dtype=np.int64)
        nbest = np.zeros(S)
        for h in hands:
            t = E.evaluate(np.concatenate([h, full], axis=1))
            nbest = np.where(t > best, 1, np.where(t == best, nbest + 1, nbest))
            best = np.maximum(best, t)
        share = np.where(mine > best, 1.0, np.where(mine == best, 1.0 / (nbest + 1), 0.0))
        if ok.sum() < 50:
            return float(share.mean())
        return float(share[ok].mean())

    # ------------------------------------------------------------------ actions
    def _act_raise(self, state, o, total):
        valid = state.valid_actions
        if "raise" not in valid:
            return self._passive(state)
        lo, hi = int(state.min_raise), int(state.max_raise)
        total = int(max(lo, min(hi, total)))
        mine = o.stacks[o.seat] + o.bets[o.seat]
        if total >= 0.62 * mine or hi - total <= o.bb * 2:
            total = hi
        return Action.raise_to(total)

    def _passive(self, state):
        if "check" in state.valid_actions:
            return Action.check()
        return Action.fold()

    def _call_or_fold(self, state, call):
        if call and "call" in state.valid_actions:
            return Action.call()
        return self._passive(state)

    # ----------------------------------------------------------------- decision
    def decide(self, state):
        try:
            return self._decide(state)
        except Exception:
            try:
                return self._passive(state)
            except Exception:
                return Action.fold()

    def _decide(self, state):
        o = observe(state, self.big_blind)
        self._me = o.seat
        self._board = [C.name(c) for c in o.board]
        if self.big_blind <= 0:
            self.big_blind = o.bb
        hole = list(o.hole)
        opps = [s for s in o.active if s != o.seat]
        if not opps:
            return self._passive(state)
        block = C.blocked_mask(hole + list(o.board))
        wlist = [self._opp_weights(o, s, block) for s in opps]
        if o.street == 0:
            return self._preflop(state, o, hole, opps, wlist)
        return self._postflop(state, o, hole, opps, wlist)

    # ---------------------------------------------------------------- preflop
    def _preflop(self, state, o, hole, opps, wlist):
        bb = o.bb
        me = o.seat
        t = 1.0 - float(PCT[C.COMBO_INDEX[hole[0], hole[1]]])   # top fraction, small is strong
        mine_tot = o.stacks[me] + o.bets[me]
        eff_chips = min(mine_tot, max(o.stacks[s] + o.bets[s] for s in opps))
        eff = eff_chips / bb
        to_call = o.to_call
        rc = o.raises_hand
        k = len(o.live)
        behind = self._behind(o, me)
        callers = sum(1 for h in o.history if h[2] == "call" and h[5] == 0)
        n_opp = len(opps)

        if rc == 0:
            open_top = _prior_open(behind, k)
            if callers:
                open_top *= 0.8
            if to_call == 0:  # big blind with the option
                if callers and t <= 0.22:
                    return self._act_raise(state, o, o.bets[me] + (3 + callers) * bb)
                return self._passive(state)
            if t <= open_top:
                size = (2.5 + callers) * bb
                if k > 2 and behind == 1 and callers == 0:
                    size = 3.0 * bb
                if k > 2 and behind == 0:
                    size = 3.0 * bb
                if eff <= 11:
                    return self._act_raise(state, o, int(state.max_raise))
                return self._act_raise(state, o, int(size))
            if eff <= 7 and t <= open_top * 1.25:
                return self._act_raise(state, o, int(state.max_raise))
            return self._call_or_fold(state, False)

        # facing a raise: equity against the raiser's weight table versus pot odds
        eq = self._equity_vs_ranges(hole, [], wlist, 2400)
        po = to_call / (o.pot + to_call) if to_call else 0.0
        ip = behind >= 2 or (k == 2 and behind == 1)
        committed = to_call >= 0.33 * mine_tot or eff <= 16
        real = 1.0 if committed else (P['real_ip'] if ip else P['real_oop'])
        need = po / real + 0.015 * (n_opp - 1)
        thr_r = {1: P['thr_eq3'], 2: P['thr_eq4']}.get(rc, 0.64) + 0.04 * (n_opp - 1)
        raiser = o.street_aggressor if o.street_aggressor >= 0 else opps[0]
        w = wlist[opps.index(raiser)] if raiser in opps else wlist[0]
        W = float(np.clip(w.sum() / 1225.0, 0.02, 1.0))
        if eq >= thr_r and "raise" in state.valid_actions:
            if rc == 1 and eff > 30:
                mult = 3.0 if ip else 4.0
                return self._act_raise(state, o, int(o.current_bet * mult + callers * o.current_bet))
            if rc >= 2 and eff > 60:
                return self._act_raise(state, o, int(o.current_bet * 2.3))
            return self._act_raise(state, o, int(state.max_raise))
        if rc == 1 and "raise" in state.valid_actions:
            hi_c, lo_c = max(hole[0] >> 2, hole[1] >> 2), min(hole[0] >> 2, hole[1] >> 2)
            suited = (hole[0] & 3) == (hole[1] & 3)
            if suited and hi_c == 12 and lo_c <= 3 and W >= 0.25 and n_opp == 1 and eff > 25 \
                    and self.rng.random() < P['bluff3']:
                return self._act_raise(state, o, int(o.current_bet * (3.0 if ip else 4.0)))
        return self._call_or_fold(state, eq >= need)

    # --------------------------------------------------------------- postflop
    def _postflop(self, state, o, hole, opps, wlist):
        me = o.seat
        board = list(o.board)
        ehs, hs, ppot, npot = self._ehs(hole, board, wlist)
        n = len(opps)
        to_call = o.to_call
        pot = o.pot
        street = o.street
        mine_tot = o.stacks[me] + o.bets[me]
        eff_chips = min(mine_tot, max(o.stacks[s] + o.bets[s] for s in opps))
        spr = (eff_chips - o.bets[me]) / max(pot, 1)
        valid = state.valid_actions
        # opponent traits (averaged over opponents still in)
        fold_hat = float(np.mean([self._hat(s, "fold", "face", 0.42, 6) for s in opps]))
        bet_hat = float(np.mean([self._hat(s, "bet", "bet_opp", 0.38, 6) for s in opps]))
        rnd = self.rng.random()
        was_raiser = self._pf_raiser(o) == me

        if to_call > 0:
            po = to_call / (pot + to_call)
            margin = P['m%d' % street] + 0.02 * (n - 1)
            if ehs >= P['raise_ehs'] or (ehs >= P['raise_ehs'] - 0.08 and spr < 1.2):
                if "raise" in valid and (spr < 3 or ehs >= 0.86 or street < 3):
                    size = o.bets[me] + to_call + 0.9 * (pot + to_call)
                    return self._act_raise(state, o, int(size))
            if "raise" in valid and street < 3 and n == 1 and ppot >= 0.30 and ehs < 0.62 \
                    and spr > 1.5 and rnd < 0.25 * min(1.5, fold_hat / 0.4):
                size = o.bets[me] + to_call + 0.85 * (pot + to_call)
                return self._act_raise(state, o, int(size))
            if ehs >= po + margin:
                return self._call_or_fold(state, True)
            return self._call_or_fold(state, False)

        # no bet to face
        if "raise" not in valid:
            return self._passive(state)
        thr = P['thr_v'] if n == 1 else P['thr_v'] - 0.08
        if ehs >= thr:
            if ehs >= 0.88:
                frac = P['big_frac'] if street < 3 else P['riv_frac']
            elif ehs >= 0.76:
                frac = 0.70
            elif ehs >= 0.66:
                frac = 0.55
            else:
                frac = 0.38
            if spr < 1.6:
                frac = max(frac, 1.2)
            size = o.bets[me] + frac * pot
            return self._act_raise(state, o, int(size))
        if street < 3 and ppot >= 0.14 and ehs < thr:
            p = P['semi_mult'] * (0.55 if n == 1 else 0.28) * min(1.4, fold_hat / 0.4 + 0.2)
            if rnd < p and spr > 0.8:
                return self._act_raise(state, o, int(o.bets[me] + 0.6 * pot))
        # pure bluffs
        if n == 1 and hs < 0.35:
            p = 0.10 + (0.30 if was_raiser and street == 1 else 0.0)
            p *= min(1.6, (fold_hat / 0.42) ** 2)
            if street == 3:
                p = 0.10 * min(1.6, (fold_hat / 0.42) ** 2)
            p *= P['bluff_mult']
            if rnd < p:
                return self._act_raise(state, o, int(o.bets[me] + 0.66 * pot))
        return Action.check() if "check" in valid else Action.fold()

    def _pf_raiser(self, o):
        last = -1
        for (s, code, kind, amount, added, hs, pot_before, to) in o.history:
            if hs == 0 and kind == "raise":
                last = s
        return last


def make(seed=0):
    return EhsBot(seed=seed)
