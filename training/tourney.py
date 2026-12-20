# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""The 6-max tournament objective (v7) and a tournament simulator that fits it.

Chipzen's 6-max events, as the recorded tables show (training/runs/chipzen_top_cards):

- rated single tables: six players with 10,000 chips each, winner takes all;
- multi-table tournaments: first-round tables of four to six players with 10,000 chips each
  play until `advance` players remain (3 at most tables, 2 at the rest), who carry their chips
  to the next round; the final table (six players, unequal stacks) pays its winner only.
  Larger fields add a middle round of tables that also stop at three.
- blinds start at 50/100 and rise every 20 hands (`TOURNEY_LEVELS`); a later round's tables
  continue from the level the previous round reached.

The 6-max model plays while three or more players are left; once a final table is down to
two, the heads-up model plays on (as in deployment), so a 6-max episode of a final table ends
there: `TourneyState(advance=2, final=True)`, the two going on to a heads-up finish rather than
to another round. Payoffs (`SixMaxTourney.payoff`), all from the seat's point of view:

- busted: 0;
- a finished first-round or middle-round table: the value of carrying c chips into the rest
  of the tournament, taken as the chance of winning a winner-take-all final table from the
  share c / (all chips in the tournament), `win_prob(share, k)` with the edge k fitted from
  simulated final tables (`fit`) rather than assumed zero (chip-proportional). With an edge,
  the curve is concave: the first chips that keep us in are worth more than extra chips;
- a final table down to two: the heads-up win probability from the share of the chips
  (`objective.MatchWin`, the heads-up model's objective); down to one (two players out in one
  hand, or a table played to the end with `advance=1`): 1 for the winner.

The potential over unfinished tables is that payoff's form applied to the current chips (the
value of the chips as if carried, or the final table's win probability from the current share),
corrected on the logit scale by a linear function of a few public facts (players left above the
advance count, bubble, stack size and rank, the shortest opponent), all fitted from episodes
(`fit`): the correction captures what the base misses, such as survival on the bubble. With the
correction at zero the potential is the base.

The simulator plays tables with the engine and the same seats as `sim.harness`, from any
stacks and blind level, until the advance count is reached, and builds whole small
tournaments (round-one tables, then a final table of their advancers). `fit` runs it with a
hero bot (default the shipped v6 6-max image) against a Chipzen-like field and refits the
objective; `sample_episode` draws the tables v7 6-max training plays.

    python training/tourney.py fit --out training/runs/tourney_fit --tables 300 --finals 300

The hero can be a v7 model folder (`--hero-v7`, with `--fallback` a v6 models folder for the
format it has no v7 model for). `eval` plays the same first-round and final tables (same seeds,
fields, seats and cards) with one hero and writes each table's result, so two heroes compare
table by table (`compare`):

    python training/tourney.py eval --out a.json --hero-v7 runs/x/models/v7_0100 --fallback runs/chipzen_v6/bot/models
    python training/tourney.py eval --out b.json --finals-from a.json
    python training/tourney.py compare a.json b.json
"""

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from training.objective import MatchWin, Objective, TourneyState, register, win_prob  # noqa: E402

# Big blinds as multiples of the first level's 100, every 20 hands (read from recorded 6-max
# tournament tables: 50/100, 75/150, 100/200, ... 10000/20000); past the end the last level holds.
TOURNEY_LEVELS = (1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 20, 30, 40, 60, 100, 160, 200)
LEVEL_HANDS = 20
START_STACK = 10000
SMALL_BLIND, BIG_BLIND = 50, 100
# First-round table sizes and advance counts in the recorded multi-table events.
TABLE_SIZES = {6: 0.5, 5: 0.43, 4: 0.07}
ADVANCE = {3: 0.7, 2: 0.3}
# Episode kinds v7 6-max training plays (`sample_episode`).
EPISODE_KINDS = {"first_round": 0.5, "final": 0.3, "single_table": 0.2}
# A Chipzen-like field for the simulator: the 6-max field models, the rival and population archetypes.
FIELD = {"znit": 1.0, "zreg": 1.0, "zstation": 1.0, "rival": 0.5, "pop_reg": 0.5, "pop_nit": 0.5,
         "pop_lag": 0.4, "pop_station": 0.4, "pop_limper": 0.3, "pop_maniac": 0.2, "pop_overbettor": 0.2}
HERO_MODELS = HOLDEM / "training" / "runs" / "chipzen_v6" / "bot" / "models"
FEATURES = ("bubble", "above_advance", "log_stack_bb", "rank", "short_ratio", "table_share")
L2 = 1e-2


def blinds(level):
    """(small blind, big blind) of level index `level` (0 = 50/100)."""
    mult = TOURNEY_LEVELS[min(max(0, int(level)), len(TOURNEY_LEVELS) - 1)]
    return int(round(SMALL_BLIND * mult)), int(round(BIG_BLIND * mult))


def level_at(start_level, hand_number):
    """Level index of a table's hand `hand_number` (1-based) when it started at `start_level`."""
    return int(start_level) + (int(hand_number) - 1) // LEVEL_HANDS


def _logit(p):
    p = min(1 - 1e-6, max(1e-6, float(p)))
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -40 else 0.0


def features(st, seat):
    """The public facts the potential's correction reads (`FEATURES`), from `seat`'s side."""
    alive = [x for x in st.stacks if x > 0]
    me = st.stacks[seat]
    left = len(alive)
    stop = st.advance
    opp = [x for s, x in enumerate(st.stacks) if x > 0 and s != seat]
    rank = sum(1 for x in opp if x > me) / max(1, len(opp))
    short = min(opp) if opp else me
    return np.array([
        float(left == stop + 1),                               # one more bust ends the table
        (left - stop) / 4.0,                                   # players to go
        math.log1p(me / max(1, st.bb)) / 5.0,                  # our stack in big blinds
        rank,                                                  # 0 = chip leader, 1 = shortest
        math.tanh(math.log(max(1, me) / max(1, short)) / 2.0),  # us against the shortest opponent
        me / max(1, st.total),                                 # share of the table's chips
    ])


@register
class SixMaxTourney(Objective):
    """The 6-max tournament objective (see the module notes). Parameters: the final-table
    edge (`final_scale`, per `final_ref_total_bb` of chips in big blinds, as `MatchWin`), the
    heads-up edge used at the heads-up hand-off, and the potential's logit corrections for
    first-round tables and final tables (`coef_table`, `coef_final`, one weight per
    `FEATURES` entry plus a bias)."""

    kind = "tourney6"

    def __init__(self, final_scale=1.0, final_ref_total_bb=200.0, hu_scale=None, hu_ref_total_bb=None,
                 coef_table=None, coef_final=None, carry_scale=None):
        self.final_scale, self.final_ref_total_bb = float(final_scale), float(final_ref_total_bb)
        # With `carry_scale`, carried chips are valued by one fitted edge for the rest of the event
        # (`training/event6.py objective`), not the final table's edge at the table's depth in big blinds.
        self.carry_scale = None if carry_scale is None else float(carry_scale)
        self.hu = MatchWin(hu_scale, hu_ref_total_bb)
        n = len(FEATURES) + 1
        self.coef_table = np.zeros(n) if coef_table is None else np.asarray(coef_table, dtype=np.float64)
        self.coef_final = np.zeros(n) if coef_final is None else np.asarray(coef_final, dtype=np.float64)

    # -- the value of chips
    def final_win(self, share, total_bb):
        """Chance of winning a winner-take-all final table from `share` of its chips."""
        return float(win_prob(share, self.final_scale * total_bb / self.final_ref_total_bb))

    def carry_value(self, chips, field_chips, bb):
        """Value of carrying `chips` into the rest of a tournament of `field_chips` in all."""
        if self.carry_scale is not None:
            return float(win_prob(chips / max(1, field_chips), self.carry_scale))
        return self.final_win(chips / max(1, field_chips), field_chips / max(1, bb))

    @staticmethod
    def field_chips(st):
        return int(st.extra.get("field_chips", st.total))

    def payoff(self, st, seat):
        if st.stacks[seat] <= 0:
            return 0.0
        if st.final:
            if st.players_left == 1:
                return 1.0
            return float(self.hu.potential(st, seat))  # the heads-up model plays on
        return self.carry_value(st.stacks[seat], self.field_chips(st), st.extra.get("next_bb", st.bb))

    def base(self, st, seat):
        """The payoff's form at the current chips."""
        if st.final:
            return self.final_win(st.share(seat), st.total / max(1, st.bb))
        return self.carry_value(st.stacks[seat], self.field_chips(st), st.bb)

    def potential(self, st, seat):
        if st.stacks[seat] <= 0:
            return 0.0
        coef = self.coef_final if st.final else self.coef_table
        x = features(st, seat)
        return _sigmoid(_logit(self.base(st, seat)) + coef[0] + float(coef[1:] @ x))

    # -- fitting
    def fit(self, samples, final_samples=None, hu_samples=None):
        """A refit copy. `samples` [(state, seat, payoff)] at hand boundaries of 6-max episodes
        (as the interface passes them) fit the potential's corrections; `final_samples`
        [(state, seat, won)] from final tables played to their end fit the final-table edge,
        and `hu_samples` [(state, seat, won)] from heads-up endings the heads-up edge (both
        optional; without them those edges stay). Payoffs in `samples` were computed under the
        current edges, so a refit edge reaches first-round payoffs at the next refit (a fixed-
        point iteration, one step behind)."""
        new = SixMaxTourney(self.final_scale, self.final_ref_total_bb, self.hu.scale, self.hu.ref_total_bb,
                            self.coef_table, self.coef_final, self.carry_scale)
        if final_samples:
            new.final_scale = _fit_scale([(st.share(seat), st.total / max(1, st.bb), y)
                                          for st, seat, y in final_samples if st.stacks[seat] > 0],
                                         self.final_ref_total_bb, self.final_scale)
        if hu_samples:
            new.hu = self.hu.fit([(st, seat, y) for st, seat, y in hu_samples])
        for final in (False, True):
            rows = [(st, seat, y) for st, seat, y in samples
                    if bool(st.final) == final and st.stacks[seat] > 0 and not st.done]
            if len(rows) < 50:
                continue
            X = np.array([np.concatenate([[1.0], features(st, seat)]) for st, seat, _ in rows])
            off = np.array([_logit(new.base(st, seat)) for st, seat, _ in rows])
            y = np.array([y for _, _, y in rows], dtype=np.float64)
            coef = _logistic(X, off, y, new.coef_final if final else new.coef_table)
            if final:
                new.coef_final = coef
            else:
                new.coef_table = coef
        return new

    def to_dict(self):
        return {"kind": self.kind, "final_scale": self.final_scale, "final_ref_total_bb": self.final_ref_total_bb,
                "hu_scale": self.hu.scale, "hu_ref_total_bb": self.hu.ref_total_bb,
                "coef_table": [float(c) for c in self.coef_table], "coef_final": [float(c) for c in self.coef_final],
                **({"carry_scale": self.carry_scale} if self.carry_scale is not None else {})}


def _fit_scale(rows, ref, start, grid=np.linspace(-4.0, 12.0, 161)):
    """Maximum-likelihood edge scale for rows (share, total chips in big blinds, outcome in [0, 1])."""
    if len(rows) < 30:
        return start
    s = np.array([r[0] for r in rows])
    t = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], dtype=np.float64)

    def nll(c):
        w = np.clip(np.array([win_prob(si, c * ti / ref) for si, ti in zip(s, t)]), 1e-6, 1 - 1e-6)
        return -float(np.sum(y * np.log(w) + (1 - y) * np.log(1 - w)))

    best = min(grid, key=nll)
    step = grid[1] - grid[0]
    lo, hi = best - step, best + step
    for _ in range(30):
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return float(0.5 * (lo + hi))


def _logistic(X, offset, y, start, iters=50):
    """Logistic regression with a fixed offset and soft targets y in [0, 1] (Newton, L2)."""
    w = np.array(start, dtype=np.float64)
    reg = L2 * len(y)
    for _ in range(iters):
        z = np.clip(offset + X @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + reg * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def soft_log_loss(objective, samples):
    """Mean cross-entropy of payoffs in [0, 1] under the potential (unfinished states only)."""
    out = []
    for st, seat, y in samples:
        if st.stacks[seat] <= 0 or st.done:
            continue
        p = min(1 - 1e-6, max(1e-6, objective.potential(st, seat)))
        out.append(-(y * math.log(p) + (1 - y) * math.log(1 - p)))
    return float(np.mean(out)) if out else float("nan")


# ---------------------------------------------------------------- episodes for training

def sample_episode(rng, pool=None):
    """One table for v7 6-max training: dict(kind, stacks, start_level, advance, final,
    field_chips). Final tables draw carried stacks and a level from `pool` (a list of
    (stacks, start_level) from simulated first rounds, `fit`'s finals.json) when given, else
    from a Dirichlet over six players at a level the first round typically reaches."""
    kind = _draw(rng, EPISODE_KINDS)
    if kind == "single_table":  # winner-take-all; the 6-max episode stops at two (heads-up follows)
        return {"kind": kind, "stacks": [START_STACK] * 6, "start_level": 0, "advance": 2, "final": True,
                "field_chips": 6 * START_STACK}
    if kind == "first_round":
        n = _draw(rng, TABLE_SIZES)
        advance = _draw(rng, ADVANCE)
        tables = 6 // advance  # first-round tables that fill a final table of six
        entrants = int(sum(_draw(rng, TABLE_SIZES) for _ in range(tables - 1))) + n
        return {"kind": kind, "stacks": [START_STACK] * n, "start_level": 0, "advance": advance, "final": False,
                "field_chips": entrants * START_STACK}
    if pool:
        stacks, level = pool[int(rng.integers(len(pool)))]
        stacks = [int(x) for x in stacks]
    else:
        entrants = int(rng.integers(8, 19))
        share = rng.dirichlet(np.full(6, 2.0))
        stacks = [max(1, int(round(s * entrants * START_STACK))) for s in share]
        level = int(rng.integers(3, 10))
    return {"kind": "final", "stacks": stacks, "start_level": int(level), "advance": 2, "final": True,
            "field_chips": int(sum(stacks))}


def _draw(rng, weights):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def state_of(episode, stacks, bb, next_bb=None):
    """The TourneyState of an episode's table at a hand boundary."""
    extra = {"field_chips": int(episode["field_chips"]), "kind": episode["kind"]}
    if next_bb is not None:
        extra["next_bb"] = int(next_bb)
    return TourneyState(tuple(int(x) for x in stacks), int(bb), int(episode["advance"]), bool(episode["final"]), extra)


# ---------------------------------------------------------------- simulator

def play_table(bots, stacks, start_level, stop, seed, first_dealer=None, max_hands=1500):
    """Play one table with `bots[s]` in seat s from `stacks` (0 = empty seat) at level index
    `start_level` until at most `stop` players have chips. Returns the hand-boundary
    (stacks, big blind of the next hand) pairs from the start, the end stacks, the last
    hand's big blind, the hands played and the seats' decision errors."""
    from nlhe.engine import Hand, next_dealer
    from sim.harness import Seat, _deck, _match_start, _seat_seeds, play_hand, stable_seed
    seats = [Seat(b, sd) for b, sd in zip(bots, _seat_seeds(seed, len(bots)))]
    live = [s for s, x in enumerate(stacks) if x > 0]
    sb0, bb0 = blinds(start_level)
    _match_start(seats, {"variant": "nlhe", "starting_stack": int(np.mean([stacks[s] for s in live])),
                         "small_blind": sb0, "big_blind": bb0, "ante": 0}, 5000)
    deck_rng = np.random.default_rng(stable_seed(seed, "deck"))
    stacks = [int(x) for x in stacks]
    dealer = live[(seed // 7) % len(live)] if first_dealer is None else first_dealer
    boundaries = []
    hands, bb = 0, bb0
    while sum(1 for x in stacks if x > 0) > stop and hands < max_hands:
        hands += 1
        sb, bb = blinds(level_at(start_level, hands))
        boundaries.append((tuple(stacks), bb))
        hand = Hand(stacks, dealer, sb, bb, 0, _deck(deck_rng), hands)
        play_hand(hand, seats)
        stacks = list(hand.stacks)
        dealer = next_dealer(stacks, dealer)
    for seat in seats:
        seat.call("on_match_end", {"type": "match_end", "final_stacks": stacks})
    return {"boundaries": boundaries, "end": tuple(stacks), "end_bb": bb, "hands": hands,
            "next_level": level_at(start_level, hands + 1), "errors": [s.errors for s in seats]}


def _hero(spec, seed):
    from sim.evaluate import _bot_factory
    return _bot_factory(spec, seed)()


def _field_bots(names, seed):
    from field.styles import make
    return [make(nm, seed + 1 + i) for i, nm in enumerate(names)]


def hero_spec_v7(folder, fallback=HERO_MODELS, sixmax_tour=None):
    """A v7 bot (`bot/v7_bot.py`) from a model folder; formats without a v7 model play `fallback`."""
    return {"kind": "v7", "models": str(folder), "fallback": str(fallback) if fallback else None,
            "sixmax_tour": sixmax_tour}


def hero_spec(models=HERO_MODELS, equity_samples=1000):
    """The v6.1 image's bot (6-max policy, heads-up policy for two-player hands, all-in check on)."""
    m = Path(models)
    return {"kind": "transformer", "solver": False, "fixed_work": True, "tournament": 0.02,
            "tournament_model": str(m / "tournament.npz"), "tournament_table": str(m / "tournament_table.npz"),
            "tournament_check": True, "guards": False, "raise_prior": True, "equity_samples": int(equity_samples),
            "models": str(m), "hu_models": str(m / "hu") if (m / "hu").exists() else None}


def first_round_job(job):
    """One first-round table: job (hero spec or None, field names, advance, seed). The hero
    (if any) sits in a random seat. Returns the table record with the hero's seat."""
    spec, names, advance, seed = job
    rng = np.random.default_rng(seed)
    n = len(names) + (1 if spec else 0)
    hero = int(rng.integers(n)) if spec else -1
    bots = _field_bots(names, seed)
    if spec:
        bots.insert(hero, _hero(spec, seed))
    rec = play_table(bots, [START_STACK] * n, 0, advance, seed)
    rec.update(hero=hero, advance=advance, n=n)
    return rec


def final_job(job):
    """One final table played to its winner: job (hero spec, field names, stacks, start
    level, hero seat, seed). Records the hand boundaries until two are left and after."""
    spec, names, stacks, level, hero, seed = job
    bots = _field_bots(names, seed)
    bots.insert(hero, _hero(spec, seed))
    rec = play_table(bots, list(stacks), level, 1, seed)
    rec.update(hero=hero)
    return rec


def _field(rng, k, field=FIELD):
    names = list(field)
    p = np.array([field[nm] for nm in names], dtype=float)
    return [names[i] for i in rng.choice(len(names), size=k, p=p / p.sum())]


def simulate(out, tables, finals, workers, seed, spec, field=FIELD):
    """Round-one tables with the hero, field-only round-one tables whose advancers seed final
    tables (the hero takes one finalist's seat and chips), and those final tables played out."""
    rng = np.random.default_rng(seed)
    r1_jobs = []
    for i in range(tables):
        n = _draw(rng, TABLE_SIZES)
        r1_jobs.append((spec, _field(rng, n - 1, field), _draw(rng, ADVANCE), int(seed * 1000 + i)))
    # field-only first rounds: pairs (advance 3) or triples (advance 2) of tables make a final of six
    seeds_jobs, groups = [], []
    while len(groups) < finals:
        advance = _draw(rng, ADVANCE)
        g = []
        for _ in range(6 // advance):
            n = _draw(rng, TABLE_SIZES)
            g.append(len(seeds_jobs))
            seeds_jobs.append((None, _field(rng, n, field), advance, int(seed * 1000 + 500000 + len(seeds_jobs))))
        groups.append(g)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        r1 = pool.map(first_round_job, r1_jobs, chunksize=1)
        fo = pool.map(first_round_job, seeds_jobs, chunksize=4)
        print(f"  first rounds done in {time.time() - t0:.0f}s", flush=True)
        final_specs = []
        for gi, g in enumerate(groups):
            carried = [x for j in g for x in fo[j]["end"] if x > 0]
            if len(carried) < 3:
                continue
            level = max(fo[j]["next_level"] for j in g)
            hero = int(rng.integers(len(carried)))
            final_specs.append((spec, _field(rng, len(carried) - 1, field), carried, level, hero,
                                int(seed * 1000 + 900000 + gi)))
        fin = pool.map(final_job, final_specs, chunksize=1)
    print(f"  finals done in {time.time() - t0:.0f}s", flush=True)
    data = {"first_round": r1, "finals": fin, "final_specs": [(s[2], s[3]) for s in final_specs],
            "field_entrants": [sum(len(fo[j]["end"]) for j in g) for g in groups]}
    (Path(out) / "sim.json").write_text(json.dumps(data))
    return data


def samples_from(data, objective, field_entrants=None):
    """Hand-boundary samples [(state, hero seat, payoff)] of the hero's 6-max episodes under
    `objective`, final-table samples to the end [(state, seat, won)] and heads-up samples."""
    samples, final_samples, hu_samples = [], [], []
    rng = np.random.default_rng(0)
    entrants = field_entrants or [12]
    for rec in data["first_round"]:
        h = rec["hero"]
        fc = int(entrants[int(rng.integers(len(entrants)))]) * START_STACK
        fc = max(fc, START_STACK * rec["n"])
        ep = {"field_chips": fc, "advance": rec["advance"], "final": False, "kind": "first_round"}
        next_bb = blinds(rec["next_level"])[1]
        end = state_of(ep, rec["end"], rec["end_bb"], next_bb)
        y = objective.payoff(end, h)
        for stacks, bb in rec["boundaries"]:
            samples.append((state_of(ep, stacks, bb), h, y))
    for rec in data["finals"]:
        h = rec["hero"]
        won = float(rec["end"][h] > 0)
        ep = {"field_chips": int(sum(rec["boundaries"][0][0])) if rec["boundaries"] else 1, "advance": 2,
              "final": True, "kind": "final"}
        bnd = rec["boundaries"]
        two = next((i for i, (st, _) in enumerate(bnd) if sum(1 for x in st if x > 0) <= 2), None)
        six_part = bnd if two is None else bnd[:two]
        if two is not None:
            st2 = state_of(ep, bnd[two][0], bnd[two][1])
            y = objective.payoff(st2, h)
            hu_ep = dict(ep, advance=1)  # the heads-up finish runs to one player
            for stacks, bb in bnd[two:]:
                hu_samples.append((state_of(hu_ep, stacks, bb), h, won))
        else:
            y = won
        for stacks, bb in six_part:
            st = state_of(ep, stacks, bb)
            samples.append((st, h, y))
            final_samples.append((st, h, won))
    return samples, final_samples, hu_samples


def curves(objective, data, samples):
    """Text tables: the carry value, the final-table win chance against what the simulated
    finals showed, and the first-round potential against the episodes' payoffs."""
    lines = []
    shares = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
    lines.append(f"final-table edge scale {objective.final_scale:.3f} (per {objective.final_ref_total_bb:.0f} bb of "
                 f"chips), heads-up edge scale {objective.hu.scale:.3f} (per {objective.hu.ref_total_bb:.0f} bb)")
    for tbb in (60, 150, 400):
        vals = ", ".join(f"{s:.2f}: {objective.final_win(s, tbb):.3f}" for s in shares)
        lines.append(f"  final-table win chance by share, {tbb} bb of chips in play: {vals}")
    rows = []
    for rec in data["finals"]:  # each final from the hero's first hand
        if rec["boundaries"]:
            stacks, bb = rec["boundaries"][0]
            rows.append((stacks[rec["hero"]] / max(1, sum(stacks)), sum(stacks) / max(1, bb),
                         float(rec["end"][rec["hero"]] > 0)))
    if rows:
        bins = [(0, 0.1), (0.1, 0.17), (0.17, 0.25), (0.25, 0.4), (0.4, 1.01)]
        parts = []
        for lo, hi in bins:
            sel = [r for r in rows if lo <= r[0] < hi]
            if sel:
                emp = np.mean([r[2] for r in sel])
                fit = np.mean([objective.final_win(r[0], r[1]) for r in sel])
                parts.append(f"{lo:.2f}-{hi:.2f}: won {emp:.3f} fit {fit:.3f} (n={len(sel)})")
        lines.append("  simulated finals by the hero's starting share: " + "; ".join(parts))
    by = {}
    for st, seat, y in samples:
        if st.final or st.stacks[seat] <= 0 or st.done:
            continue
        key = (st.players_left - st.advance, min(3, int(st.share(seat) * st.players_left / 0.5)))
        by.setdefault(key, []).append((objective.potential(st, seat), objective.base(st, seat), y))
    lines.append("first-round potential by players above the advance count and stack (x average share): "
                 "potential / base / payoff")
    for k in sorted(by):
        v = np.array(by[k])
        if len(v) >= 30:
            lines.append(f"  {k[0]} above, stack {['<0.5', '0.5-1', '1-1.5', '>1.5'][k[1]]} x avg: "
                         f"{v[:, 0].mean():.4f} / {v[:, 1].mean():.4f} / {v[:, 2].mean():.4f} (n={len(v)})")
    return "\n".join(lines)


def spec_from_args(args):
    if getattr(args, "hero_v7", None):
        return hero_spec_v7(args.hero_v7, args.fallback)
    return hero_spec(args.hero_models, args.equity_samples)


def evaluate_hero(out, tables, finals, workers, seed, spec, finals_from=None, field=FIELD):
    """Each first-round table and final table with `spec` as the hero, seeded so another hero
    plays exactly the same tables (`finals_from`: reuse another evaluation's final tables rather
    than simulating field-only first rounds again). Writes and returns the per-table results."""
    rng = np.random.default_rng(seed)
    r1_jobs = []
    for i in range(tables):
        n = _draw(rng, TABLE_SIZES)
        r1_jobs.append((spec, _field(rng, n - 1, field), _draw(rng, ADVANCE), int(seed * 1000 + i)))
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        if finals_from:
            final_tables = json.loads(Path(finals_from).read_text())["final_tables"][:finals]
        else:
            seeds_jobs, groups = [], []
            while len(groups) < finals:
                advance = _draw(rng, ADVANCE)
                g = []
                for _ in range(6 // advance):
                    n = _draw(rng, TABLE_SIZES)
                    g.append(len(seeds_jobs))
                    seeds_jobs.append((None, _field(rng, n, field), advance,
                                       int(seed * 1000 + 500000 + len(seeds_jobs))))
                groups.append(g)
            fo = pool.map(first_round_job, seeds_jobs, chunksize=4)
            final_tables = []
            for gi, g in enumerate(groups):
                carried = [x for j in g for x in fo[j]["end"] if x > 0]
                if len(carried) < 3:
                    continue
                level = max(fo[j]["next_level"] for j in g)
                hero = int(rng.integers(len(carried)))
                final_tables.append({"names": _field(rng, len(carried) - 1, field), "stacks": carried,
                                     "level": level, "hero": hero, "seed": int(seed * 1000 + 900000 + gi)})
        r1 = pool.map(first_round_job, r1_jobs, chunksize=1)
        fin = pool.map(final_job, [(spec, f["names"], f["stacks"], f["level"], f["hero"], f["seed"])
                                   for f in final_tables], chunksize=1)
    first = [{"seed": job[3], "n": rec["n"], "advance": rec["advance"], "advanced": bool(rec["end"][rec["hero"]] > 0),
              "share": rec["end"][rec["hero"]] / max(1, sum(rec["end"])), "hands": rec["hands"],
              "errors": int(sum(rec["errors"]))} for job, rec in zip(r1_jobs, r1)]
    fins = [{"seed": f["seed"], "won": bool(rec["end"][rec["hero"]] > 0),
             "start_share": f["stacks"][f["hero"]] / max(1, sum(f["stacks"])), "hands": rec["hands"],
             "errors": int(sum(rec["errors"]))} for f, rec in zip(final_tables, fin)]
    data = {"hero": spec, "seed": seed, "first_round": first, "finals": fins, "final_tables": final_tables,
            "seconds": round(time.time() - t0, 1)}
    Path(out).write_text(json.dumps(data))
    return data


def _mean_ci(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if not len(xs):
        return float("nan"), float("nan")
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def summary_lines(a, b=None, label_a="a", label_b="b"):
    """Advance rate, final wins and their table-by-table differences."""
    lines = []
    for lab, d in ((label_a, a), (label_b, b)):
        if d is None:
            continue
        m1, h1 = _mean_ci([r["advanced"] for r in d["first_round"]])
        m2, h2 = _mean_ci([r["won"] for r in d["finals"]])
        err = sum(r["errors"] for r in d["first_round"] + d["finals"])
        lines.append(f"{lab}: advanced from {100 * m1:.1f} ± {100 * h1:.1f}% of {len(d['first_round'])} first-round "
                     f"tables; won {100 * m2:.1f} ± {100 * h2:.1f}% of {len(d['finals'])} final tables; "
                     f"decision errors {err}")
    if b is not None:
        ra = {r["seed"]: r for r in a["first_round"]}
        fa = {r["seed"]: r for r in a["finals"]}
        d1 = [float(ra[r["seed"]]["advanced"]) - float(r["advanced"]) for r in b["first_round"] if r["seed"] in ra]
        d2 = [float(fa[r["seed"]]["won"]) - float(r["won"]) for r in b["finals"] if r["seed"] in fa]
        m1, h1 = _mean_ci(d1)
        m2, h2 = _mean_ci(d2)
        lines.append(f"{label_a} minus {label_b}, table by table: advance {100 * m1:+.1f} ± {100 * h1:.1f} points "
                     f"({len(d1)} tables), final wins {100 * m2:+.1f} ± {100 * h2:.1f} points ({len(d2)} tables)")
    return lines


def cmd_eval(args):
    spec = spec_from_args(args)
    data = evaluate_hero(args.out, args.tables, args.finals, args.workers, args.seed, spec, args.finals_from)
    print("\n".join(summary_lines(data, label_a="hero")))


def cmd_compare(args):
    a, b = (json.loads(Path(f).read_text()) for f in (args.files[0], args.files[1]))
    print("\n".join(summary_lines(a, b, Path(args.files[0]).stem, Path(args.files[1]).stem)))


def cmd_fit(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = spec_from_args(args)
    sim = out / "sim.json"
    if sim.exists() and not args.resimulate:
        data = json.loads(sim.read_text())
    else:
        data = simulate(out, args.tables, args.finals, args.workers, args.seed, spec)
    obj = SixMaxTourney()
    entrants = data.get("field_entrants")
    samples, final_samples, hu_samples = samples_from(data, obj, entrants)
    for _ in range(3):  # the fixed point: edges, then payoffs under them, then corrections
        obj = obj.fit(samples, final_samples, hu_samples)
        samples, final_samples, hu_samples = samples_from(data, obj, entrants)
    obj = obj.fit(samples)  # corrections for the final payoffs
    base_only = SixMaxTourney(obj.final_scale, obj.final_ref_total_bb, obj.hu.scale, obj.hu.ref_total_bb)
    before, after = soft_log_loss(base_only, samples), soft_log_loss(obj, samples)
    hero_wins = [float(r["end"][r["hero"]] > 0) for r in data["finals"]]
    adv = [float(r["end"][r["hero"]] > 0) for r in data["first_round"]]
    errors = sum(sum(r["errors"]) for r in data["first_round"] + data["finals"])
    report = [f"6-max tournament objective fit: {len(data['first_round'])} first-round tables with the hero, "
              f"{len(data['finals'])} final tables (hero in one finalist's seat), decision errors {errors}",
              f"hero advanced from {np.mean(adv):.3f} of first-round tables; won {np.mean(hero_wins):.3f} of finals "
              f"(even share {np.mean([1 / len(r['end']) for r in data['finals']]):.3f})",
              f"potential cross-entropy on the episodes' payoffs (first-round and final samples): base alone "
              f"{before:.4f}, with the fitted correction {after:.4f}",
              f"coefficients ({', '.join(('bias',) + FEATURES)}): first round {np.round(obj.coef_table, 3).tolist()}, "
              f"final {np.round(obj.coef_final, 3).tolist()}",
              curves(obj, data, samples)]
    (out / "tourney.json").write_text(json.dumps(obj.to_dict(), indent=1))
    (out / "finals.json").write_text(json.dumps(data["final_specs"]))
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("fit", "eval", "compare"))
    ap.add_argument("files", nargs="*", help="compare: two eval files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tables", type=int, default=300, help="first-round tables with the hero")
    ap.add_argument("--finals", type=int, default=300, help="final tables with the hero")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7100)
    ap.add_argument("--hero-models", default=str(HERO_MODELS))
    ap.add_argument("--equity-samples", type=int, default=1000)
    ap.add_argument("--resimulate", action="store_true", help="simulate again even if sim.json exists")
    ap.add_argument("--hero-v7", default=None, help="a v7 model folder as the hero (bot/v7_bot.py)")
    ap.add_argument("--fallback", default=str(HERO_MODELS),
                    help="v6 models folder for the format the v7 hero has no model for")
    ap.add_argument("--finals-from", default=None, help="eval: reuse the final tables of an earlier eval file")
    args = ap.parse_args()
    if args.command != "compare" and not args.out:
        ap.error("--out is required")
    {"fit": cmd_fit, "eval": cmd_eval, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
