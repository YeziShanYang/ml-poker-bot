# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""CfrBot: an MCCFR blueprint with action translation and a river re-solve.

Heads-up (or two players left postflop) the bot plays the blueprint trained by
`field/cfr_train.py`: it rebuilds the abstract game state from the action history,
maps each real raise onto the abstract sizes with pseudo-harmonic translation, looks
up the bucket of its hand and samples from the blueprint's average strategy. On the
river it can instead re-solve the actual subgame over all 1,326 combos (see
`search_river` below). With three or more players it falls back to an equity-based
rule set with tighter continuing ranges as players are added. Any exception falls
back to check, else fold.

Stack depth: the data directory holds blueprint.npz (100 big blinds) and optionally
blueprints trained at other depths (blueprint_s<bb>.npz, `cfr_train.py --stack`).
Each hand the bot plays the one whose depth is nearest, in log terms, to the
effective stack at the start of the hand in big blinds (the smaller of the two
players' stacks). The distance is in log terms because what changes with depth
depends on the ratio of stack to blinds: the price of calling an all-in ((S - 1) / 2S
of the final pot against a small-blind shove of S big blinds) and the share of the
stack that an open or a 3-bet of a given size commits. So 15 and 20 big blinds are as
far apart as 75 and 100. On the chosen tree the bot maps chips as it did at 100 bb:
preflop the blinds are 0.5 and 1 bb and real raises map onto the tree as fractions of
the pot, a raise to the effective stack maps to the tree's all-in, each later street
starts at the tree's root with the same stack-to-pot ratio, and abstract raises go
back to real chips as the same pot fractions. With only blueprint.npz present, play
is as before.
"""

import math
import os
import random
import time
from pathlib import Path

import numpy as np
from chipzen import Action, Bot

from nlhe import cards as C
from nlhe import evaluator as E
from nlhe.obs import observe

try:
    from . import cfr_train as T
except ImportError:  # imported as a top-level module
    import cfr_train as T

DATA = Path(__file__).resolve().parent / "cfr_data"
_SHARED = {}


def _load(path, d, main):
    z = np.load(path)
    k = int(z["k"]) if "k" in z.files else 80
    T.configure(k)
    tree = T.Tree(stack=float(z["stack"]) if "stack" in z.files else T.STACK)
    if int(z["n_nodes"]) != tree.n:
        raise RuntimeError(f"{path.name} does not match the abstract tree")
    return {
        "table": z["table"].astype(np.float32),
        "seen": z["seen"],
        "buckets": (T.Buckets(z["flop"], z["turn"]) if "flop" in z.files
                    else T.Buckets.load(d / "buckets.npz")),
        "tree": tree,
        "edges": 1.0 - (1.0 - np.arange(1, k) / k) ** 1.5,
        "k": k,
        "stack": tree.S,
        "main": main,
        "name": path.name,
    }


def blueprints(data=None):
    """Every blueprint in a data directory, loaded once per process and sorted by stack
    depth: blueprint.npz (the main one, 100 bb unless it records another depth) and any
    blueprint_s<bb>.npz. Each entry holds the tables, buckets and tree."""
    d = Path(data or os.environ.get("CFR_BOT_DATA") or DATA)
    key = str(d)
    if key not in _SHARED:
        entries = [_load(d / "blueprint.npz", d, True)]
        entries += [_load(p, d, False) for p in sorted(d.glob("blueprint_s*.npz"))]
        _SHARED[key] = sorted(entries, key=lambda e: e["stack"])
    return _SHARED[key]


def shared(data=None):
    """The main blueprint (blueprint.npz) of a data directory."""
    return next(e for e in blueprints(data) if e["main"])


def hand_big_blind(history, default):
    """The big blind of this hand from the posted blinds (twice the small blind when the big
    blind was posted short), else `default`. Blinds rise during a freezeout, so the blind
    from the match start can be stale."""
    bb = sb = 0
    for e in history or ():
        kind = e.get("action")
        if kind == "post_big_blind":
            bb = max(bb, int(e.get("amount", 0)))
        elif kind == "post_small_blind":
            sb = max(sb, int(e.get("amount", 0)))
    return max(bb, 2 * sb) or max(1, int(default))


def nearest_depth(entries, eff_bb):
    """The entry whose stack depth is nearest to `eff_bb` in log terms."""
    x = math.log(max(eff_bb, 1e-3))
    return min(entries, key=lambda e: abs(x - math.log(e["stack"])))


class CfrBot(Bot):
    def __init__(self, seed=0, search=True, floor=0.02, search_ms=85.0, mix=0.5, data=None, min_mass=0.0,
                 depths=True):
        """`depths`: play the blueprint nearest the hand's stack depth (False: the main
        blueprint at every depth, as before the other depths existed)."""
        self.min_mass = min_mass
        self.mix = mix
        self.seed = seed
        self.search = search
        self.search_ms = search_ms
        self.floor = floor
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.big_blind = 0
        self.errors = 0
        self._own = {}
        self._hand = None
        self._cache = {}
        self.stats = {"bp": 0, "multi": 0, "off": 0, "search": 0}
        self.S = shared(data)
        self.depths = blueprints(data) if depths else [self.S]
        self.depth_counts = {}  # blueprint depth (bb) -> heads-up decisions played on it

    # ------------------------------------------------------------------ hooks
    def on_match_start(self, match_info):
        self.big_blind = int((match_info.get("game_config") or {}).get("big_blind", 0))

    def on_round_result(self, message):
        self._own = {}
        self._cache = {}

    # ------------------------------------------------------------------ entry
    def decide(self, state):
        try:
            return self._decide(state)
        except Exception:
            self.errors += 1
            if "check" in state.valid_actions:
                return Action.check()
            return Action.fold()

    def _observe(self, state):
        """The observation, starting fresh per-hand memory when a new hand begins."""
        o = observe(state, self.big_blind)
        key = (tuple(o.hole), getattr(state, "hand_number", 0))
        if key != self._hand:
            self._hand = key
            self._own = {}
            self._cache = {}
        return o

    def _select_depth(self, state, o):
        """Point `self.S` at the blueprint for this hand's effective stack (see the module
        docstring). It depends only on the stacks at the start of the hand, so it stays the
        same for the whole hand."""
        if len(self.depths) == 1:
            return
        roles = self._roles(o)
        if roles is None:
            return
        bb = hand_big_blind(state.action_history, o.bb)
        eff = min(o.start_stacks[s] for s in roles) / bb
        entry = nearest_depth(self.depths, eff)
        if entry is not self.S:
            self.S = entry
            self._cache = {}  # buckets can differ between blueprints
        key = int(round(entry["stack"]))
        self.depth_counts[key] = self.depth_counts.get(key, 0) + 1

    def _decide(self, state):
        o = self._observe(state)
        n_active = len(o.active)
        hu_table = o.n_seats == 2
        if (o.street == 0 and hu_table) or (o.street > 0 and n_active == 2):
            self._select_depth(state, o)
            res = self._blueprint(state, o)
            if res is not None:
                return res
        else:
            self.stats["multi"] += 1
        return self._fallback(state, o)

    # ------------------------------------------------------------------ roles
    def _roles(self, o):
        """seat -> player index (0 button/in position, 1 big blind/out of position)."""
        act = o.active
        if o.street == 0:
            if o.n_seats != 2:
                return None
            return {o.dealer: 0, [s for s in o.live if s != o.dealer][0]: 1}
        k = len(o.live)
        key = {s: (o.position[s] - 1) % k for s in act}
        a, b = sorted(act, key=lambda s: key[s])
        return {a: 1, b: 0}

    # ------------------------------------------------------------------ blueprint
    def _blueprint(self, state, o):
        roles = self._roles(o)
        if roles is None or o.seat not in roles:
            return None
        tree = self.S["tree"]
        if self.search and o.street == 3 and o.n_seats == 2:
            res = self._search(state, o, roles)
            if res is not None:
                self.stats["search"] += 1
                return res
        got = self._policy(state, o, roles)
        if got is None:
            return None
        node, p = got
        a = int(self.np_rng.choice(len(p), p=p))
        self._own[len(state.action_history)] = a
        self.stats["bp"] += 1
        return self._to_real(state, o, tree.labels[node][a], tree.fracs[node][a])

    def _policy(self, state, o, roles):
        """(node, probability of each of its actions) from the blueprint for this decision,
        after the floor; None when the history left the tree or the row was never trained."""
        tree = self.S["tree"]
        node, ok = self._walk(state, o, roles)
        if not ok or node is None or tree.kind[node] != roles[o.seat]:
            self.stats["off"] += 1
            return None
        row = tree.base[node] + self._bucket(o)
        if not self.S["seen"][row]:
            return None
        na = tree.nact[node]
        p = self.S["table"][row, :na].astype(np.float64)
        p[p < self.floor] = 0.0
        if p.sum() <= 0:
            return None
        return node, p / p.sum()

    def action_probs(self, state):
        """The blueprint's probability of each real action at a heads-up decision, as
        [(Action, probability)], or None where the bot would not play the blueprint (the
        river search, multiway pots, off the tree). Draws no random numbers, so measuring
        does not change later decisions."""
        o = self._observe(state)
        if not ((o.street == 0 and o.n_seats == 2) or (o.street > 0 and len(o.active) == 2)):
            return None
        if self.search and o.street == 3 and o.n_seats == 2:
            return None
        roles = self._roles(o)
        if roles is None or o.seat not in roles:
            return None
        self._select_depth(state, o)
        got = self._policy(state, o, roles)
        if got is None:
            return None
        node, p = got
        tree = self.S["tree"]
        return [(self._to_real(state, o, tree.labels[node][a], tree.fracs[node][a]), float(p[a]))
                for a in range(len(p)) if p[a] > 0]

    def _street_geometry(self, o, street):
        """Real pot and chips behind at the start of `street`, for the two active seats."""
        if street == 0:
            return 0.0, None
        contrib = [0] * o.n_seats
        for (s, code, kind, amount, added, hs, pot_before, to) in o.history:
            if hs < street:
                contrib[s] += added
        pot = float(sum(contrib))
        return pot, contrib

    def _root_for(self, o, street, roles):
        tree = self.S["tree"]
        pot, contrib = self._street_geometry(o, street)
        seats = list(roles)
        behind = min(o.start_stacks[s] - contrib[s] for s in seats)
        spr = behind / max(pot, 1e-9)
        b = tree.bin_pot(T.pot_from_spr(spr, tree.S))
        for d in range(60):
            for bb in (b - d, b + d):
                r = tree.roots.get((street, bb))
                if r is not None:
                    return r
        return None

    def _walk(self, state, o, roles, street=None, record=None):
        """Abstract node for the current decision, following this street's actions.
        Returns (node, ok); ok is False when the history left the abstract tree."""
        tree = self.S["tree"]
        street = o.street if street is None else street
        if street == 0:
            node = tree.root
            bets = {s: 0.0 for s in roles}
            pot_start = 0.0
        else:
            node = self._root_for(o, street, roles)
            if node is None:
                return None, False
            bets = {s: 0.0 for s in roles}
            pot_start = self._street_geometry(o, street)[0]
        raw = state.action_history
        if street == 0:
            eff_cap = min(o.start_stacks[s] for s in roles)
        else:
            contrib = self._street_geometry(o, street)[1]
            eff_cap = min(o.start_stacks[s] - contrib[s] for s in roles)
        for idx, e in enumerate(raw):
            ph = e.get("phase", "preflop")
            if T_STREETS.get(ph, 0) != street:
                continue
            kind = e.get("action", "")
            s = int(e.get("seat", -1))
            amt = int(e.get("amount", 0))
            if kind in ("post_small_blind", "post_big_blind"):
                if s in bets:
                    bets[s] += amt
                continue
            if kind == "post_ante":
                continue
            if s not in roles:
                return None, False
            if tree.kind[node] != roles[s]:
                return None, False
            labels, fracs = tree.labels[node], tree.fracs[node]
            cur = max(bets.values())
            pot_now = pot_start + sum(bets.values())
            to_call = cur - bets[s]
            if kind == "fold":
                a = labels.index("F") if "F" in labels else labels.index("C")
            elif kind in ("check", "call"):
                a = labels.index("C")
                bets[s] = cur
            elif kind == "raise":
                a = self._translate(o, s, e, idx, labels, fracs, amt, cur, pot_now, to_call, eff_cap)
                if a is None:
                    return None, False
                bets[s] = amt
            else:
                return None, False
            if s == o.seat and idx in self._own:
                a = self._own[idx]
            if record is not None:
                record.append((street, node, a))
            node = tree.children[node][a]
            if tree.kind[node] >= 2:
                return node, False
        return node, True

    def _translate(self, o, seat, e, idx, labels, fracs, amount, cur, pot_now, to_call, eff_cap):
        """Pseudo-harmonic mapping of a real raise-to onto the node's raise options."""
        raise_ids = [i for i, l in enumerate(labels) if l in ("R", "A")]
        if not raise_ids:
            return None
        a_id = [i for i in raise_ids if labels[i] == "A"]
        if amount >= eff_cap - 1e-9 and a_id:
            return a_id[0]
        denom = max(pot_now + to_call, 1e-9)
        x = (amount - cur) / denom
        opts = [(0.0, None)] + [(fracs[i], i) for i in raise_ids if labels[i] == "R"]
        if a_id:
            fa = max((eff_cap - cur) / denom, opts[-1][0] + 1e-6)
            opts.append((fa, a_id[0]))
        if x >= opts[-1][0]:
            return opts[-1][1]
        for j in range(len(opts) - 1):
            lo, hi = opts[j][0], opts[j + 1][0]
            if lo <= x <= hi:
                if hi - lo < 1e-9:
                    return opts[j + 1][1]
                p_lo = ((hi - x) * (1 + lo)) / ((hi - lo) * (1 + x))
                r = random.Random(hash((tuple(o.hole), idx, self.seed)) & 0xFFFFFFFF).random()
                pick = opts[j] if r < p_lo else opts[j + 1]
                if pick[1] is None:  # mapped to the call
                    return labels.index("C")
                return pick[1]
        return opts[-1][1]

    # ------------------------------------------------------------------ search
    def _combo_buckets(self, street, o):
        """Bucket of every one of the 1,326 combos on this street's board."""
        if street == 0:
            return C.COMBO_CLASS.astype(np.int64)
        n = {1: 3, 2: 4, 3: 5}[street]
        board = list(o.board[:n])
        key = ("tab", street, tuple(board))
        if key not in self._cache:
            if street == 3:
                self._cache[key] = self._river_bucket(np.maximum(T.pct_all(board), 0.0))
            else:
                m, q = T.next_card_features(board)
                self._cache[key] = self.S["buckets"].assign(street, m, q)
        return self._cache[key]

    def _ranges(self, state, o, roles):
        """Reach weight of each combo for each player: the blueprint's probability of
        every action that player took, replayed along the whole hand."""
        tree, table, seen = self.S["tree"], self.S["table"], self.S["seen"]
        steps = []
        for st in range(o.street + 1):
            self._walk(state, o, roles, street=st, record=steps)
        w = {0: np.ones(T.N_COMBOS), 1: np.ones(T.N_COMBOS)}
        for (st, node, a) in steps:
            role = tree.kind[node]
            rows = tree.base[node] + self._combo_buckets(st, o)
            na = tree.nact[node]
            p = table[rows, a].astype(np.float64)
            p = np.where(seen[rows], p, 1.0 / na)
            w[role] = w[role] * (0.97 * p + 0.03 / na)
        return w

    def _search(self, state, o, roles):
        t0 = time.perf_counter()
        me = roles[o.seat]
        opp_seat = [s for s in roles if s != o.seat][0]
        w = self._ranges(state, o, roles)
        w_me, w_opp = w[me], w[1 - me]
        board = list(o.board)
        ok_me = ~C.blocked_mask(board)
        ok_opp = ok_me & ~C.blocked_mask(list(o.hole))
        w_me = np.where(ok_me, w_me, 0.0)
        w_opp = np.where(ok_opp, w_opp, 0.0)
        if w_opp.sum() <= 1e-9 or w_me.sum() <= 1e-9:
            return None
        mass = float(w_opp.sum() / max(ok_opp.sum(), 1))
        self.stats.setdefault("mass", []).append(mass)
        if mass < self.min_mass:
            return None
        ci = int(C.COMBO_INDEX[o.hole[0], o.hole[1]])
        if w_me[ci] <= 0:
            return None
        street_hist = [h for h in o.history if h[5] == o.street]
        cur_prev, cur, last_inc = 0, 0, 0
        for (s, code, kind, amount, added, hs, pb, to) in street_hist:
            if kind == "raise":
                cur_prev, cur = cur, amount
                last_inc = cur - cur_prev
        nacts = sum(1 for h in street_hist if h[2] in ("fold", "check", "call", "raise"))
        pot_before, contrib = self._street_geometry(o, 3)
        sunk = [contrib[o.seat], contrib[opp_seat]]
        cap = min(o.stacks[o.seat] + o.bets[o.seat], o.stacks[opp_seat] + o.bets[opp_seat])
        bets = [o.bets[o.seat], o.bets[opp_seat]]
        min_raise = min(state.min_raise, state.max_raise)
        tree = RiverTree(sunk, cap, bets, 0, o.raises_street, last_inc or o.bb, nacts, o.bb, min_raise)
        left_ms = self.search_ms - (time.perf_counter() - t0) * 1000
        root, iters = solve_river(tree, board, w_me, w_opp, ms=max(30.0, left_ms))
        p = root[ci].copy()
        bp_node, bp_ok = self._walk(state, o, roles)
        if self.mix > 0 and bp_ok and bp_node is not None:
            # Safety: pull the solve toward the blueprint's own mix for this hand.
            btree = self.S["tree"]
            row = btree.base[bp_node] + self._bucket(o)
            if self.S["seen"][row]:
                q = np.zeros(len(p))
                labs_b, fr_b = btree.labels[bp_node], btree.fracs[bp_node]
                labs_s, fr_s = tree.labels[tree.root], tree.fr[tree.root]
                for j, lab in enumerate(labs_b):
                    pj = float(self.S["table"][row, j])
                    same = [i for i, l in enumerate(labs_s) if l == lab] if lab in ("F", "C", "A") else \
                        [i for i, l in enumerate(labs_s) if l in ("R", "A")]
                    if not same:
                        same = list(range(len(labs_s)))
                    q[min(same, key=lambda i: abs(fr_s[i] - fr_b[j]))] += pj
                if q.sum() > 0:
                    p = (1 - self.mix) * p + self.mix * q / q.sum()
        p[p < self.floor] = 0.0
        if p.sum() <= 0:
            return None
        p /= p.sum()
        a = int(self.np_rng.choice(len(p), p=p))
        label, amt, frac = tree.labels[tree.root][a], tree.amt[tree.root][a], tree.fr[tree.root][a]
        # record the matching abstract action for later translation of our own raise
        ok = bp_ok
        if ok and bp_node is not None:
            labs, fr = self.S["tree"].labels[bp_node], self.S["tree"].fracs[bp_node]
            cand = [i for i, l in enumerate(labs) if l == label] if label in ("F", "C", "A") else \
                [i for i, l in enumerate(labs) if l in ("R", "A")]
            if cand:
                self._own[len(state.action_history)] = min(cand, key=lambda i: abs(fr[i] - frac))
        valid = state.valid_actions
        if label == "F":
            return Action.check() if "check" in valid else Action.fold()
        if label == "C" or "raise" not in valid:
            if "check" in valid:
                return Action.check()
            return Action.call() if "call" in valid else Action.fold()
        amount = state.max_raise if label == "A" else amt
        amount = int(round(max(min(state.min_raise, state.max_raise), min(state.max_raise, amount))))
        return Action.raise_to(amount)

    # ------------------------------------------------------------------ buckets
    def _river_bucket(self, pct):
        return np.searchsorted(self.S["edges"], pct, side="right").clip(0, self.S["k"] - 1)

    def _bucket(self, o):
        key = (tuple(o.hole), tuple(o.board))
        if key in self._cache:
            return self._cache[key]
        a, b = o.hole
        ci = int(C.COMBO_INDEX[a, b])
        st = o.street
        if st == 0:
            r = int(C.COMBO_CLASS[ci])
        elif st == 3:
            r = int(self._river_bucket(np.array([my_pct(o.board, ci)]))[0])
        else:
            m, q = my_features(o.board, ci)
            r = int(self.S["buckets"].assign(st, np.array([m]), np.array([q]))[0])
        self._cache[key] = r
        return r

    # ------------------------------------------------------------------ real actions
    def _to_real(self, state, o, label, frac):
        valid = state.valid_actions
        to_call = state.to_call
        can_raise = "raise" in valid
        if label == "F":
            if "check" in valid:
                return Action.check()
            return Action.fold()
        if label == "C" or not can_raise:
            if "check" in valid:
                return Action.check()
            if "call" in valid:
                return Action.call()
            return Action.fold()
        mine = o.bets[o.seat]
        if label == "A":
            amount = state.max_raise
        else:
            amount = mine + to_call + frac * (state.pot + to_call)
            if amount >= T.SNAP * state.max_raise:
                amount = state.max_raise
        amount = int(round(max(min(state.min_raise, state.max_raise), min(state.max_raise, amount))))
        return Action.raise_to(amount)

    # ------------------------------------------------------------------ fallback
    def _preflop_multi(self, state, o, to_call, pot_odds, can_raise, raise_to, passive):
        """Preflop with three or more players: ranking-based open, call and 3-bet ranges."""
        valid = state.valid_actions
        bb = o.bb
        pct = PRE_PCT[int(C.COMBO_CLASS[C.COMBO_INDEX[o.hole[0], o.hole[1]]])]
        k = len(o.live)
        order = {s: (o.position[s] - 3) % k for s in o.live}
        mine = order[o.seat]
        behind = sum(1 for s in o.active if order[s] > mine)
        mybet = o.bets[o.seat]
        if o.raises_hand == 0:
            frac = {0: 0.0, 1: 0.35, 2: 0.40, 3: 0.28, 4: 0.20}.get(behind, 0.15)
            limpers = sum(1 for s in o.active if s != o.seat and o.bets[s] > 0 and o.position[s] > 2)
            if pct >= 1.0 - frac and can_raise:
                return raise_to((2.5 + limpers) * bb)
            if "check" in valid:
                return Action.check()
            return Action.fold()
        big_blind_seat = to_call <= 2 * bb and mybet >= bb
        call_top = 0.12 + (0.10 if big_blind_seat else 0.0) - 0.015 * max(0, len(o.active) - 3)
        if o.raises_hand >= 2:
            call_top, raise_top = 0.045, 0.02
        else:
            raise_top = 0.035
        if pct >= 1.0 - raise_top and can_raise:
            if o.raises_hand >= 2 or pct >= 0.985:
                return raise_to(state.max_raise)
            return raise_to(3.0 * (to_call + mybet) + sum(o.bets) - to_call - mybet)
        if pct >= 1.0 - call_top and "call" in valid and pot_odds < 0.45:
            return Action.call()
        if "check" in valid:
            return Action.check()
        return Action.fold()

    def _fallback(self, state, o):
        """Equity-based play for multiway pots and off-tree situations."""
        valid = state.valid_actions
        opps = max(1, len(o.active) - 1)
        eq = E.equity_vs_random(list(o.hole), list(o.board), opps, 240, self.np_rng)
        fair = 1.0 / (opps + 1)
        r = eq / fair
        to_call = min(state.to_call, state.your_stack)
        pot_odds = to_call / (state.pot + to_call) if to_call else 0.0
        can_raise = "raise" in valid
        bb = o.bb
        rnd = self.rng.random

        def raise_to(amount):
            amount = int(round(max(min(state.min_raise, state.max_raise), min(state.max_raise, amount))))
            return Action.raise_to(amount)

        def passive():
            if "check" in valid:
                return Action.check()
            if "call" in valid and eq > pot_odds * 1.1 + 0.03 * (opps - 1) + 0.06 * (to_call > 0):
                return Action.call()
            return Action.fold()

        if o.street == 0:
            return self._preflop_multi(state, o, to_call, pot_odds, can_raise, raise_to, passive)
        # postflop
        if to_call == 0:
            if r >= 1.8 and can_raise and rnd() < 0.85:
                return raise_to(o.bets[o.seat] + 0.66 * state.pot)
            if r >= 1.35 and can_raise and rnd() < 0.25:
                return raise_to(o.bets[o.seat] + 0.4 * state.pot)
            return passive()
        if r >= 3.0 and can_raise and rnd() < 0.7:
            return raise_to(o.bets[o.seat] + to_call + 0.75 * (state.pot + to_call))
        need = pot_odds * 1.1 + 0.04 * (opps - 1) + (0.08 if opps == 1 else 0.0)
        if eq > need and "call" in valid:
            return Action.call()
        return Action.fold()


# ====================================================================== river search
class Showdown:
    """Showdown sums over all 1,326 combos with exact card removal.

    For weights W (1326 x L), `sums(W)` returns, for every combo h and column, the
    weight of the opponent combos h beats, ties and is compatible with (shares no
    card with). It sorts combos by strength once; the weight of combos sharing a card
    with h comes from per-card prefix sums, and the combo itself is added back once.
    """

    def __init__(self, board):
        v = E.combo_values(list(board))
        self.valid = v >= 0
        self.order = np.argsort(v, kind="stable")
        sv = v[self.order]
        self.less = np.searchsorted(sv, v, "left")
        self.le = np.searchsorted(sv, v, "right")
        combos = C.COMBOS
        cc = np.zeros((52, 51), np.int64)
        for c in range(52):
            ids = np.nonzero((combos[:, 0] == c) | (combos[:, 1] == c))[0]
            cc[c] = ids[np.argsort(v[ids], kind="stable")]
        self.cc = cc
        svc = v[cc]
        n = len(v)
        self.c0 = combos[:, 0].astype(np.int64)
        self.c1 = combos[:, 1].astype(np.int64)
        self.l0 = np.zeros(n, np.int64); self.l1 = np.zeros(n, np.int64)
        self.e0 = np.zeros(n, np.int64); self.e1 = np.zeros(n, np.int64)
        for c in range(52):
            ids = cc[c]
            lo = np.searchsorted(svc[c], v[ids], "left")
            hi = np.searchsorted(svc[c], v[ids], "right")
            first = combos[ids, 0] == c
            self.l0[ids[first]] = lo[first]; self.e0[ids[first]] = hi[first]
            self.l1[ids[~first]] = lo[~first]; self.e1[ids[~first]] = hi[~first]

    def sums(self, W):
        W = np.where(self.valid[:, None], W, 0.0)
        L = W.shape[1]
        P = np.zeros((len(W) + 1, L)); np.cumsum(W[self.order], axis=0, out=P[1:])
        PC = np.zeros((52, 52, L)); np.cumsum(W[self.cc], axis=1, out=PC[:, 1:])
        tot = P[-1]
        less = P[self.less]
        le = P[self.le]
        lessc = PC[self.c0, self.l0] + PC[self.c1, self.l1]
        lec = PC[self.c0, self.e0] + PC[self.c1, self.e1]
        wct = PC[:, 51]
        compat = tot - (wct[self.c0] + wct[self.c1]) + W
        less_c = less - lessc
        eq_c = (le - less) - (lec - lessc) + W
        return less_c, eq_c, compat


class RiverTree:
    """Betting tree of one river from the current decision, in real chips. Player 0 is
    the bot, player 1 the opponent. Kinds: 0/1 decision, 2 fold, 3 showdown."""

    def __init__(self, sunk, cap, bets, actor, k, last_inc, nacts, min_bet, min_raise=None):
        self.sunk, self.cap, self.min_bet = sunk, cap, min_bet
        self.kind, self.children, self.labels, self.fr, self.amt, self.leaf = [], [], [], [], [], []
        self.root = self._expand(tuple(bets), actor, k, last_inc, nacts, True, min_raise)

    def _new(self, kind, leaf=None):
        self.kind.append(kind); self.children.append([]); self.labels.append([])
        self.fr.append([]); self.amt.append([]); self.leaf.append(leaf)
        return len(self.kind) - 1

    def _expand(self, b, actor, k, last_inc, nacts, root=False, min_raise=None):
        sunk, cap = self.sunk, self.cap
        node = self._new(actor)
        cur = max(b)
        to_call = cur - b[actor]
        left = cap - b[actor]
        pot_now = sunk[0] + sunk[1] + b[0] + b[1]
        kids, labs, frs, amts = [], [], [], []
        if to_call > 0:
            # (payoff for player 0, payoff for player 1) when `actor` folds
            if actor == 0:
                leaf = (-(sunk[0] + b[0]), sunk[0] + b[0])
            else:
                leaf = (sunk[1] + b[1], -(sunk[1] + b[1]))
            kids.append(self._new(2, leaf)); labs.append("F"); frs.append(0.0); amts.append(0)
        if to_call >= left > 0 or (to_call > 0 and cur >= cap):
            kids.append(self._new(3, (sunk[1] + cur, sunk[0] + cur)))
        elif (to_call > 0) or (nacts >= 1):
            kids.append(self._new(3, (sunk[1] + cur, sunk[0] + cur)))
        else:
            nb = list(b); nb[actor] = cur
            kids.append(self._expand(tuple(nb), 1 - actor, k, last_inc, nacts + 1))
        labs.append("C"); frs.append(0.0); amts.append(cur)
        if k < T.MAX_RAISES[3] and left > to_call:
            fr = T.FRACS[3][k] if k < len(T.FRACS[3]) else ()
            lo = cur + max(last_inc, self.min_bet)
            if root and min_raise is not None:
                lo = max(lo, min_raise)
            cand = set()
            for f in fr:
                a = cur + f * (pot_now + to_call)
                a = max(a, lo)
                cand.add(cap if a >= T.SNAP * cap else int(round(a)))
            cand.add(cap)
            for a in sorted(cand):
                nb = list(b); nb[actor] = a
                kids.append(self._expand(tuple(nb), 1 - actor, k + 1, a - cur, nacts + 1))
                labs.append("A" if a >= cap else "R"); frs.append((a - cur) / (pot_now + to_call)); amts.append(a)
        self.children[node], self.labels[node], self.fr[node], self.amt[node] = kids, labs, frs, amts
        return node


def solve_river(tree, board, w_me, w_opp, ms=100.0, min_iters=12, max_iters=400, return_all=False):
    """Discounted CFR over the river subgame; returns the average root strategy
    per combo for player 0 (rows over combos, columns over root actions)."""
    sd = Showdown(board)
    N = len(w_me)
    nodes = len(tree.kind)
    acts = [i for i in range(nodes) if tree.kind[i] < 2]
    leaves = [i for i in range(nodes) if tree.kind[i] >= 2]
    lidx = {n: j for j, n in enumerate(leaves)}
    reg = {i: np.zeros((N, len(tree.children[i]))) for i in acts}
    ssum = {i: np.zeros((N, len(tree.children[i]))) for i in acts}
    w_me = w_me / max(w_me.sum(), 1e-12)
    w_opp = w_opp / max(w_opp.sum(), 1e-12)
    sd_leaf = [j for j, n in enumerate(leaves) if tree.kind[n] == 3]
    fd_leaf = [j for j, n in enumerate(leaves) if tree.kind[n] == 2]
    win0 = np.array([tree.leaf[leaves[j]][0] for j in range(len(leaves))], float)
    win1 = np.array([tree.leaf[leaves[j]][1] for j in range(len(leaves))], float)
    t0 = time.perf_counter()
    t = 0
    while True:
        t += 1
        pos = t ** 1.5 / (t ** 1.5 + 1.0)
        sig = {}
        for i in acts:
            r = np.maximum(reg[i], 0.0)
            tot = r.sum(1, keepdims=True)
            sig[i] = np.where(tot > 0, r / np.maximum(tot, 1e-30), 1.0 / r.shape[1])
        rm = [None] * nodes; ro = [None] * nodes
        rm[tree.root] = w_me; ro[tree.root] = w_opp
        for i in range(nodes):
            if tree.kind[i] < 2 and rm[i] is not None:
                for a, c in enumerate(tree.children[i]):
                    if tree.kind[i] == 0:
                        rm[c] = rm[i] * sig[i][:, a]; ro[c] = ro[i]
                    else:
                        rm[c] = rm[i]; ro[c] = ro[i] * sig[i][:, a]
        Wo = np.stack([ro[n] for n in leaves], 1)
        Wm = np.stack([rm[n] for n in leaves], 1)
        l0, e0, c0 = sd.sums(Wo)   # for the bot, against the opponent's reach
        l1, e1, c1 = sd.sums(Wm)   # for the opponent, against the bot's reach
        U0 = np.empty((N, len(leaves))); U1 = np.empty((N, len(leaves)))
        for j in sd_leaf:
            w0, wl0 = win0[j], win1[j]   # leaf = (gain if the bot wins, gain if the opponent wins)
            U0[:, j] = w0 * l0[:, j] - wl0 * (c0[:, j] - l0[:, j] - e0[:, j])
            U1[:, j] = wl0 * l1[:, j] - w0 * (c1[:, j] - l1[:, j] - e1[:, j])
        for j in fd_leaf:
            U0[:, j] = win0[j] * c0[:, j]
            U1[:, j] = win1[j] * c1[:, j]
        u0 = [None] * nodes; u1 = [None] * nodes
        for n, j in lidx.items():
            u0[n] = U0[:, j]; u1[n] = U1[:, j]
        for i in reversed(range(nodes)):
            if tree.kind[i] < 2:
                ch = tree.children[i]
                if tree.kind[i] == 0:
                    a0 = sum(sig[i][:, a] * u0[c] for a, c in enumerate(ch))
                    a1 = sum(u1[c] for c in ch)
                    u0[i], u1[i] = a0, a1
                    gain = np.stack([u0[c] - a0 for c in ch], 1)
                    reg[i] = np.where(reg[i] > 0, reg[i] * pos, reg[i] * 0.5) + gain
                    ssum[i] = ssum[i] * ((t - 1) / t) ** 2 + rm[i][:, None] * sig[i]
                else:
                    a0 = sum(u0[c] for c in ch)
                    a1 = sum(sig[i][:, a] * u1[c] for a, c in enumerate(ch))
                    u0[i], u1[i] = a0, a1
                    gain = np.stack([u1[c] - a1 for c in ch], 1)
                    reg[i] = np.where(reg[i] > 0, reg[i] * pos, reg[i] * 0.5) + gain
                    ssum[i] = ssum[i] * ((t - 1) / t) ** 2 + ro[i][:, None] * sig[i]
        if t >= max_iters or (t >= min_iters and (time.perf_counter() - t0) * 1000 > ms):
            break
    s = ssum[tree.root]
    tot = s.sum(1, keepdims=True)
    root = np.where(tot > 0, s / np.maximum(tot, 1e-30), 1.0 / s.shape[1])
    if return_all:
        avg = {}
        for i in acts:
            tt = ssum[i].sum(1, keepdims=True)
            avg[i] = np.where(tt > 0, ssum[i] / np.maximum(tt, 1e-30), 1.0 / ssum[i].shape[1])
        return root, t, avg
    return root, t


def river_exploitability(tree, board, w_me, w_opp, avg):
    """Exact best-response gain against the average strategies `avg` (chips, mean of
    the two players); ranges are normalized and held fixed."""
    sd = Showdown(board)
    nodes = len(tree.kind)
    w_me = w_me / w_me.sum(); w_opp = w_opp / w_opp.sum()
    leaves = [i for i in range(nodes) if tree.kind[i] >= 2]
    out = []
    for br in (0, 1):
        # reach of the other player under avg, and the best responder's reach set to its range
        reach = [None] * nodes
        reach[tree.root] = w_opp if br == 0 else w_me
        for i in range(nodes):
            if tree.kind[i] < 2 and reach[i] is not None:
                for a, c in enumerate(tree.children[i]):
                    reach[c] = reach[i] * avg[i][:, a] if tree.kind[i] == 1 - br else reach[i]
        W = np.stack([reach[n] for n in leaves], 1)
        less, eq, compat = sd.sums(W)
        U = np.empty((len(w_me), len(leaves)))
        for j, n in enumerate(leaves):
            g0, g1 = tree.leaf[n]
            if tree.kind[n] == 3:
                win, lose = (g0, g1) if br == 0 else (g1, g0)
                U[:, j] = win * less[:, j] - lose * (compat[:, j] - less[:, j] - eq[:, j])
            else:
                U[:, j] = (g0 if br == 0 else g1) * compat[:, j]
        u = [None] * nodes
        for j, n in enumerate(leaves):
            u[n] = U[:, j]
        for i in reversed(range(nodes)):
            if tree.kind[i] < 2:
                ch = tree.children[i]
                if tree.kind[i] == br:
                    u[i] = np.max(np.stack([u[c] for c in ch], 1), axis=1)
                else:
                    u[i] = sum(u[c] for c in ch)
        mine = w_me if br == 0 else w_opp
        out.append(float((mine * u[tree.root]).sum()))
    return (out[0] + out[1]) / 2.0


def mine_bet(o):
    return o.bets[o.seat]


def _pre_pct():
    t = np.load(Path(__file__).resolve().parents[1] / "bot" / "models" / "tables.npz")["preflop_equity"][:, 0]
    n = np.bincount(C.COMBO_CLASS, minlength=169).astype(float)
    below = np.array([(n * (t < t[k])).sum() + 0.5 * (n * (t == t[k])).sum() for k in range(169)])
    return below / n.sum()


PRE_PCT = _pre_pct()
T_STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


def my_pct(board, ci):
    v = E.combo_values(list(board))
    vh = v[ci]
    valid = v >= 0
    n = valid.sum()
    return ((v[valid] < vh).sum() + 0.5 * (v[valid] == vh).sum()) / n


def my_features(board, ci):
    hole = C.COMBOS[ci]
    s = q = n = 0.0
    for c in range(52):
        if c in board or c == hole[0] or c == hole[1]:
            continue
        p = my_pct(list(board) + [c], ci)
        s += p; q += p * p; n += 1
    return s / n, q / n


def make(seed=0, **kw):
    """A fresh bot. Search is on unless `search=False` or CFR_BOT_SEARCH=0 is set; the
    blueprints at other depths are played unless `depths=False` or CFR_BOT_DEPTHS=0."""
    if "search" not in kw:
        kw["search"] = os.environ.get("CFR_BOT_SEARCH", "1") != "0"
    if "depths" not in kw:
        kw["depths"] = os.environ.get("CFR_BOT_DEPTHS", "1") != "0"
    return CfrBot(seed=seed, **kw)
