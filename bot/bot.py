# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# cython: language_level=3str
"""Chipzen no-limit hold'em bot: a transformer policy with a heads-up river solver.

Decision flow (`TransformerBot.decide`):

1. `nlhe.obs.observe` rebuilds the state from the SDK's `GameState`.
2. The transformer scores the abstract actions from the hand's token sequence,
   the current numeric facts and the opponents' match tendencies; an action is
   sampled from its mixed strategy (actions under 3% dropped). Hands dealt to two
   players use the heads-up policy in models/hu/, with the weights of the opponent's
   specialist when models/hu/specialists/index.json lists their name. A policy trained with
   the all-in rule (`nlhe.actions.allin_allowed`) carries it in its weight file and
   samples from the same restricted action set here; `allin_rule` overrides that.
3. With the solver on (`SOLVER`, off by default), heads-up on the river `nlhe.river`
   re-solves the remaining betting with CFR and its action replaces the policy's when
   the solve completes within the time budget. In a hand dealt heads-up our range comes
   from Bayes over our own pipeline (`nlhe.own_range`, updated after each decision),
   the opponent's from the range model's read, with the policy's raise sizes
   (`river_ranges="exact"`); `river_ranges="estimate"` is the earlier re-solve, with
   both ranges from `nlhe.ranges` and a tilt toward the opponent's tendencies;
   `river_ranges="safe"` re-solves against the policy's own strategy with a safe gadget
   (`nlhe.safe_resolve`), which needs no opponent range.
   With `GUARDS` on (off by default), `nlhe.guards` then plays a raise size that
   would leave less than half the street's effective stack behind as all-in, and,
   in large pots where no betting can follow a call, calls instead of folding when
   our equity against the read range beats the price.
4. Optionally (`TOURNAMENT`), heads-up, an action that would put a whole stack in
   the middle is checked against `nlhe.tournament`: when folding gives a better chance
   of winning the match than committing, the bot folds, or checks when that is free (a free
   check is valued at showdown equity against the read, `TOURNAMENT_CHECK`).
   `TOURNAMENT_TABLE` does the same with three or more players left, when one
   opponent remains in the hand, using the chance of finishing first.
5. A legality layer turns the choice into an action in `valid_actions`; any
   exception anywhere falls back to check, else fold, and is counted.

The platform injects CHIPZEN_WS_URL and CHIPZEN_TOKEN (or CHIPZEN_TICKET).
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from chipzen import Action, Bot
from chipzen.client import run_bot

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nlhe.actions import ALLIN, CALL, FOLD, allin_allowed, parse_allin_rule, to_chipzen  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe.calibration import ReadCalibrator  # noqa: E402
from nlhe.features import DEFAULT_OPPONENT  # noqa: E402
from nlhe.guards import commit_raise, price_call  # noqa: E402
from nlhe.match_log import big_pot_lines, big_pot_record, opponent_lines, result_line, stack_line  # noqa: E402
from nlhe.memory import MatchMemory  # noqa: E402
from nlhe.reads import read_batch  # noqa: E402
from nlhe.obs import big_blind_from_history, observe, opponents_in_hand  # noqa: E402
from nlhe.opponents import Tracker  # noqa: E402
from nlhe.policy import Policy  # noqa: E402
from nlhe.ranges import tendency_bias  # noqa: E402

DECISION_BUDGET_S = 1.5  # river: range estimation + solving; the platform clock is 5 s end to end
WARM_BUDGET_S = 0.6      # flop and turn: scoring the betting ahead of the river
# The river solver models the opponent as near-equilibrium play tilted by their
# tendencies, which cannot represent a player who never folds or always bets. Against
# an opponent whose postflop fold or aggression rate differs from ours by more than
# this many logits, the policy (trained against such players) decides instead. In
# local tests, players close to sound measured 0.0-0.85 and a calling station or
# maniac 1.5-2.0 after 100 hands; the solver lost 430 bb/100 to the station.
SOLVER_MAX_OFFSET = 1.0
# The river solver is off by default: with it on, the bot lost 36 bb/100 to its own
# policy playing alone and 58-103 bb/100 against four field bots, paired on the same
# cards, and it won fewer freezeouts (PLAN.md, Rules after the policy).
SOLVER = False
OWN_RANGE_SAMPLES = 128   # deals behind the recomputed flop and turn features for our own range
OWN_RANGE_BUDGET_S = 2.5  # our range update after each heads-up decision ends by this point of the 5 s
RIVER_FRACTIONS = (0.33, 0.75, 1.25, 2.0)  # the policy's raise sizes (nlhe.actions.FRACTIONS)
SAFE_ITERATIONS = 400  # DCFR iterations of the safe re-solve (river_ranges="safe")
SAFE_BUDGET_S = 3.5    # the safe re-solve stops iterating by this point of the decision's 5 s
PUSHFOLD_MAX_BB = 0  # effective stack (bb) at or below which the jam/fold table decides; 0 is off
PUSHFOLD_SPOTS = ("jam", "call")  # button first to act, big blind facing an all-in
FIXED_SOLVER_ITERATIONS = 200  # fixed-work (reproducible) evaluation mode
TOURNAMENT = True  # heads-up veto on stack-risking all-ins that lower the chance of winning the match
TOURNAMENT_MARGIN = 0.02  # veto only when folding is better by more than this in match-win probability
TOURNAMENT_TABLE = True  # the same veto with three or more players left (models/tournament_table.npz)
TOURNAMENT_CHECK = True  # when checking is free, compare the all-in with checking down, not with folding
# nlhe.guards: raises that commit most of the stack go all in; no folds at a clear price.
# Off: on the same seeds, turning them off placed first more often at the Chipzen-like
# 6-max tables and left heads-up match wins unchanged (PLAN.md, Rules after the policy).
GUARDS = False
RAISE_PRIOR = True  # nlhe.raise_prior: blend a tight prior into the read of a deep preflop 4-bet or more
# Monte Carlo deals for the postflop equity features and the read's pot share. Training uses 64
# (about ±6% standard error), and the policy's mix moved by tens of points between repeated calls
# on one state; 8,000 brings the error to about ±0.6%. The deals are seeded from the decision
# state, so repeated calls on one state give the same mix.
EQUITY_SAMPLES = 8000


def safe_default(state):
    if "check" in state.valid_actions:
        return Action.check()
    if "fold" in state.valid_actions:
        return Action.fold()
    if "call" in state.valid_actions:
        return Action.call()
    return Action.fold()


def legal_action(state, name, amount):
    """The final guard: only actions in `valid_actions`, raises clamped into range."""
    valid = state.valid_actions
    if name == "raise" and "raise" in valid:
        low = min(state.min_raise, state.max_raise)
        return Action.raise_to(int(max(low, min(state.max_raise, int(amount)))))
    if name == "check" and "check" in valid:
        return Action.check()
    if name == "call" and "call" in valid:
        return Action.call()
    if name == "fold" and "fold" in valid:
        return Action.fold()
    return safe_default(state)


class TransformerBot(Bot):
    def __init__(self, models=None, seed=None, solver=SOLVER, verbose=False, summary=True,
                 range_model=True, query=True, query_policy=False, fixed_work=False,
                 pushfold_bb=PUSHFOLD_MAX_BB, pushfold_spots=PUSHFOLD_SPOTS,
                 tournament=TOURNAMENT, tournament_margin=TOURNAMENT_MARGIN, tournament_table=TOURNAMENT_TABLE,
                 tournament_check=TOURNAMENT_CHECK,
                 guards=GUARDS, raise_prior=RAISE_PRIOR, equity_samples=EQUITY_SAMPLES, seeded_features=True,
                 tendency_inputs=True, hu_models=None, allin_rule=None, hu_equity_samples=None,
                 hu_specialists=True, river_ranges="exact", river_fractions=None, river_exploit=None,
                 river_opponent="read", copies=None, safe_gadget="maxmargin"):
        models = Path(models) if models else HERE / "models"
        # The transformer policy decides. The hand-query network (a distilled copy of it),
        # when present, computes our own range for the river solver in one batched pass
        # instead of one pass per hand. With query_policy=True it also decides; measured
        # against the held-out rival that was not better (it has no range-read input).
        self.query_model = None
        if query and (models / "query.npz").exists():
            from nlhe.query_model import QueryModel
            self.query_model = QueryModel(models / "query.npz")
        if query_policy and self.query_model is not None:
            from nlhe.policy import QueryPolicy
            self.policy = QueryPolicy(models / "query.npz", models / "tables.npz", seed=seed)
            self.policy.model = self.query_model
        else:
            self.policy = Policy(models / "policy.npz", models / "tables.npz", seed=seed)
        self.equity_samples = int(equity_samples)
        self.policy.equity_samples = self.equity_samples
        self.policy.state_seeded = bool(seeded_features)
        # Heads-up at short stacks, the first preflop decision (jam or fold as the button,
        # call or fold against a jam as the big blind) comes from the jam/fold equilibrium.
        self.pushfold = None
        if pushfold_bb and (models / "pushfold.npz").exists():
            from nlhe.pushfold import PushFold
            self.pushfold = PushFold(models / "pushfold.npz", pushfold_bb, pushfold_spots)
        # Heads-up, all-ins that lower the chance of winning the match are vetoed.
        # `tournament` may be True (models/tournament.npz) or a path to a model file.
        self.tournament = None
        self.tournament_margin = float(tournament_margin)
        self.tournament_check = bool(tournament_check)
        if tournament:
            path = Path(tournament) if isinstance(tournament, (str, Path)) else models / "tournament.npz"
            if path.exists():
                from nlhe.tournament import TournamentModel
                self.tournament = TournamentModel(path)
        # With three or more players left, the table model (chance of finishing first) does the same.
        self.tournament_table = None
        if tournament_table:
            path = (Path(tournament_table) if isinstance(tournament_table, (str, Path))
                    else models / "tournament_table.npz")
            if path.exists():
                from nlhe.tournament import TournamentModel
                self.tournament_table = TournamentModel(path)
        self.tournament_rng = np.random.default_rng(None if seed is None else seed + 7)  # keeps policy sampling unchanged
        self.guards = guards
        self.raise_prior = raise_prior
        # False is a diagnostic: the policy and its range read get the no-history tendency
        # values instead of the tracked ones (the all-in veto still reads the tracker).
        self.tendency_inputs = tendency_inputs
        self.guard_rng = np.random.default_rng(None if seed is None else seed + 11)
        self.range_model = None
        if range_model and (models / "range.npz").exists():
            from nlhe.range_model import RangeModel
            self.range_model = RangeModel(models / "range.npz")
        # A separate heads-up policy: hands dealt to two players use the policy (and the
        # range model, when it has one) in `hu_models`, or in models/hu/ when that exists.
        # A hand dealt to more players keeps the main policy even once two remain.
        if hu_models is None and (models / "hu" / "policy.npz").exists():
            hu_models = models / "hu"
        # Its equity deals: `hu_equity_samples`, else "equity_samples" in the folder's config.json
        # (a policy trained with a different deal count reads with that count), else the main count.
        self.hu_policy, self.hu_range_model = None, None
        self.hu_equity_samples = self.equity_samples
        if hu_models is not None and Path(hu_models).resolve() != models.resolve():
            hu_models = Path(hu_models)
            self.hu_policy = Policy(hu_models / "policy.npz", models / "tables.npz", seed=seed)
            if hu_equity_samples is None and (hu_models / "config.json").exists():
                hu_equity_samples = json.loads((hu_models / "config.json").read_text()).get("equity_samples")
            if hu_equity_samples is not None:
                self.hu_equity_samples = int(hu_equity_samples)
            self.hu_policy.equity_samples = self.hu_equity_samples
            self.hu_policy.state_seeded = bool(seeded_features)
            if range_model and (hu_models / "range.npz").exists():
                from nlhe.range_model import RangeModel
                self.hu_range_model = RangeModel(hu_models / "range.npz")
        self.hu_model = self.hu_policy.model if self.hu_policy is not None else None
        # Per-opponent heads-up weights: specialists/index.json in the heads-up folder (or the folder
        # `hu_specialists` names) maps a display name to a weight file beside it. In a hand dealt to
        # two players whose opponent's name is listed, the heads-up policy plays that file's weights
        # (same architecture; the range model, deal count and all-in rule stay the heads-up folder's).
        # A file loads the first time its opponent is faced and stays cached.
        self.hu_specialists, self.hu_specialist_dir, self._specialist_cache = {}, None, {}
        if self.hu_policy is not None and hu_specialists:
            folder = (Path(hu_specialists) if isinstance(hu_specialists, (str, Path))
                      else hu_models / "specialists")
            if (folder / "index.json").exists():
                try:
                    index = json.loads((folder / "index.json").read_text())
                    if not isinstance(index, dict):
                        raise ValueError("not a JSON object")
                    self.hu_specialists = {str(k).strip(): v for k, v in index.items() if isinstance(v, str)}
                    self.hu_specialist_dir = folder
                except Exception as exc:  # noqa: BLE001 - play with the heads-up policy alone
                    print(f"heads-up specialists off: {folder / 'index.json'} unreadable ({exc!r})", file=sys.stderr)
        # Each policy follows the all-in rule in its own weights unless `allin_rule` overrides it.
        self.set_allin_rule(allin_rule)
        self._range_now = self.range_model
        self._samples_now = self.equity_samples  # the deciding policy's equity deals, for the read's pot share
        self.memory = MatchMemory(self.policy.tables.preflop)
        self.calibrator = ReadCalibrator()
        self.my_seat = None
        self.dealer = None
        self.board = []
        self.last_range = None  # the most recent predicted opponent range (for display)
        self.solver_enabled = solver
        self.verbose = verbose
        self.summary = summary  # print counters at match end (shows in the Chipzen match log)
        self.river = None
        self.own_range, self.river_fractions, self.river_exploit = None, None, True
        self.opp_range, self.copy_keys = None, {}
        self.safe_gadget = None
        self.start_bb = 0
        if solver:
            try:
                from nlhe.river import RiverPlayer
                self.river = RiverPlayer(self.policy)
                self.river.opponent_from_model = self.range_model is not None
                if self.query_model is not None:
                    from nlhe.ranges import QueryRangeEstimator
                    self.river.ranges = QueryRangeEstimator(self.policy, self.query_model)
                if fixed_work:
                    self.river.fixed_iterations = FIXED_SOLVER_ITERATIONS
                # "exact": our range by Bayes over our own pipeline (nlhe.own_range), the opponent's from
                # the range model's read, the policy's bet sizes and no tendency tilt; "estimate": the
                # earlier re-solve (RangeEstimator, two sizes, tilt).
                # "safe": the policy's own strategy as blueprint and a safe re-solve against it
                # (nlhe.safe_resolve, gadget `safe_gadget`), which needs no opponent range.
                self.safe_gadget = safe_gadget if river_ranges == "safe" else None
                if river_ranges in ("exact", "safe"):
                    from nlhe.own_range import OwnRange
                    self.own_range = OwnRange(samples=OWN_RANGE_SAMPLES)
                self.river_fractions = (RIVER_FRACTIONS if river_ranges == "exact" else None) \
                    if river_fractions is None else tuple(river_fractions)
                self.river_exploit = (river_ranges != "exact") if river_exploit is None else bool(river_exploit)
                # The opponent's range for the exact re-solve: the range model's read ("read"), or Bayes
                # over the copy network ("copy": `copies` or copies.npz beside the heads-up policy, with
                # copies.json mapping display names to the network's bot keys; anyone unlisted plays the
                # population vector; a "*" entry names the key for every opponent, for evaluations).
                if river_ranges == "exact" and river_opponent == "copy":
                    self._load_copies(copies, hu_models if self.hu_policy is not None else models)
            except Exception as exc:  # noqa: BLE001 - run without the solver rather than not at all
                print(f"river solver unavailable: {exc!r}", file=sys.stderr)
        self.tracker = Tracker()
        self.names = {}  # seat -> display name, for the match log
        self.hand_number = 0
        self.stack_history = []  # (hand number, our stack after it, big blind), for the match log
        self.big_pots = []  # hands we lost 20+ bb in or were all in, for the match log
        self.hole = []
        self.start_stacks = []
        self.last = None  # the most recent decision: policy mix, value, solver use
        self.small_blind = 0
        self.big_blind = 0
        self.ante = 0
        self.stats = {"decisions": 0, "errors": 0, "pushfold": 0, "solver_eligible": 0, "solver_used": 0,
                      "solver_skipped_unbalanced": 0,
                      "solver_changed": 0, "solver_failed": 0, "tournament_checked": 0, "tournament_vetoes": 0,
                      "commit_allin": 0, "price_calls": 0, "raise_prior": 0, "hu_policy": 0,
                      "hu_specialist": 0, "max_ms": 0.0, "total_ms": 0.0}

    def set_allin_rule(self, rule=None):
        """The all-in rule of the main and heads-up policies (nlhe.actions.allin_allowed).

        None: each policy plays the rule its weights were trained with (none for weights
        without one). False or "off": no rule. (K, B), "K,B" or "on" (the defaults): that
        rule for both policies. A heads-up specialist plays the heads-up policy's rule."""
        forced = None if rule is None else parse_allin_rule(rule)
        for policy, model in ((self.policy, getattr(self.policy, "model", None)), (self.hu_policy, self.hu_model)):
            if policy is not None:
                policy.allin_rule = getattr(model, "allin_rule", None) if rule is None else forced

    def _specialist(self, seat):
        """The heads-up specialist's weights for the opponent in `seat`, or None.

        Looks up the opponent's display name (surrounding whitespace stripped, case kept) in the
        index and loads the file on first use. A file that fails to load is logged once and cached
        as None, so the heads-up policy plays. Never raises."""
        if not self.hu_specialists:
            return None
        try:
            file = self.hu_specialists.get(str(self.names.get(seat) or "").strip())
            if file is None:
                return None
            if file not in self._specialist_cache:
                self._specialist_cache[file] = self._load_specialist(file)
            return self._specialist_cache[file]
        except Exception as exc:  # noqa: BLE001
            print(f"heads-up specialist lookup failed for seat {seat} ({exc!r})", file=sys.stderr)
            return None

    def _load_specialist(self, file):
        """A specialist's weights, checked against the heads-up policy's architecture, or None."""
        try:
            from nlhe.transformer import Transformer
            if Path(file).name != file:
                raise ValueError("the index names a path, not a file in the specialists folder")
            model = Transformer(self.hu_specialist_dir / file)
            base = self.hu_model
            if (model.d, model.heads, model.layers) != (base.d, base.heads, base.layers):
                raise ValueError("model size differs from the heads-up policy")
            if model.w.keys() != base.w.keys():
                raise ValueError("weight names differ from the heads-up policy")
            for k, v in model.w.items():
                if v.shape != base.w[k].shape:
                    raise ValueError(f"{k} has shape {v.shape}, the heads-up policy {base.w[k].shape}")
                if not np.isfinite(v).all():
                    raise ValueError(f"{k} holds non-finite values")
            return model
        except Exception as exc:  # noqa: BLE001 - the heads-up policy plays instead
            print(f"heads-up specialist {file} not loaded ({exc!r}); the heads-up policy plays", file=sys.stderr)
            return None

    # ------------------------------------------------------------ match hooks
    def on_match_start(self, match_info):
        config = match_info.get("game_config") or {}
        self.small_blind = int(config.get("small_blind", 0) or 0)
        self.big_blind = int(config.get("big_blind", 0) or 0)
        self.start_bb = self.big_blind
        self.ante = int(config.get("ante", 0) or 0)
        self.tracker = Tracker()
        self.memory = MatchMemory(self.policy.tables.preflop)
        self.calibrator = ReadCalibrator()
        self.stack_history = []
        self.big_pots = []
        seats = [s for s in (match_info.get("seats") or []) if isinstance(s, dict)]
        self.names = {s.get("seat"): str(s.get("display_name", "")) for s in seats}
        start = int(config.get("starting_stack", 0) or 0)
        self.start_stacks = [start] * len(seats) if start and seats else []
        if "your_seat" in match_info:
            self.my_seat = int(match_info["your_seat"])
        else:
            mine = [s.get("seat") for s in seats if s.get("is_self")]
            if mine:
                self.my_seat = int(mine[0])
        if len(seats) == 2:  # a heads-up match: load the opponent's specialist before the first decision
            self._specialist(next((s.get("seat") for s in seats if s.get("seat") != self.my_seat), None))

    def on_reconnected(self, message):
        self.on_match_start(message)
        self.start_stacks = []  # unknown mid-match until the next round_start or round_result

    def on_round_start(self, message):
        state = message.get("state") or {}
        self.dealer = state.get("dealer_seat")
        self.hand_number = int(state.get("hand_number", self.hand_number + 1) or 0)
        self.board = []
        self.hole = [str(c) for c in (state.get("your_hole_cards") or [])]
        if not self.start_stacks:  # normally the previous hand's final stacks
            self.start_stacks = [int(x) for x in (state.get("stacks") or [])]
        self.calibrator.new_hand()
        super().on_round_start(message)

    def on_phase_change(self, message):
        self.board = list((message.get("state") or {}).get("board") or [])

    def on_round_result(self, message):
        try:
            result = message.get("result") or {}
            self.tracker.update(result.get("action_history") or [])
            me = self.my_seat if self.my_seat is not None else -1
            self.observe_blinds(result.get("action_history") or [])
            self.memory.update(result, self.dealer, me, self.big_blind or 1, board=self.board)
            for entry in result.get("showdown") or []:
                cards = entry.get("hole_cards") or []
                if entry.get("seat") != me and len(cards) == 2:
                    a, b = C.parse(cards[0]), C.parse(cards[1])
                    self.calibrator.showdown(entry["seat"], int(C.COMBO_INDEX[a, b]))
            stacks = result.get("stacks") or []
            if self.my_seat is not None and 0 <= self.my_seat < len(stacks):
                self.stack_history.append((self.hand_number, int(stacks[self.my_seat]), self.big_blind))
        except Exception:  # noqa: BLE001
            self.stats["errors"] += 1
        if self.summary:
            try:  # between hands, so it costs no decision time; the log must never break play
                result = message.get("result") or {}
                rec = big_pot_record(result, self.my_seat if self.my_seat is not None else -1, self.hand_number,
                                     self.big_blind, self.dealer, self.start_stacks, self.hole,
                                     list(result.get("board") or self.board))
                if rec is not None:
                    self.big_pots.append(rec)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.start_stacks = [int(x) for x in ((message.get("result") or {}).get("stacks") or [])]
        except Exception:  # noqa: BLE001
            self.start_stacks = []

    def on_match_end(self, results):
        if not self.summary:
            return
        s = self.stats
        n = max(1, s["decisions"])
        print(f"match summary: {s['decisions']} decisions, {s['errors']} errors, "
              f"jam/fold table {s['pushfold']}, "
              f"solver eligible {s['solver_eligible']} used {s['solver_used']} "
              f"skipped (opponent unbalanced) {s['solver_skipped_unbalanced']} "
              f"changed {s['solver_changed']} failed {s['solver_failed']}, "
              f"all-ins checked {s['tournament_checked']} vetoed {s['tournament_vetoes']}, "
              f"raises played all in {s['commit_allin']}, folds overruled on price {s['price_calls']}, "
              f"4-bet reads with the prior {s['raise_prior']}, "
              f"heads-up policy {s['hu_policy']} (specialist {s['hu_specialist']}), "
              f"mean {s['total_ms'] / n:.1f} ms, max {s['max_ms']:.1f} ms", file=sys.stderr)
        try:
            lines = [result_line(results or {}, self.my_seat)]
            lines += opponent_lines(self.tracker, self.names, self.my_seat)
            lines.append(stack_line(self.stack_history))
            lines += big_pot_lines(self.big_pots)
            for line in lines:
                if line:
                    print(line, file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - the log must never break the exit
            print(f"match log error: {exc!r}", file=sys.stderr)

    # --------------------------------------------------------------- decide
    def decide(self, state):
        start = time.perf_counter()
        self.stats["decisions"] += 1
        try:
            action = self._decide(state, start)
        except Exception as exc:  # noqa: BLE001 - never lose a decision to a bug
            self.stats["errors"] += 1
            if self.verbose:
                print(f"decide error: {exc!r}", file=sys.stderr)
            action = safe_default(state)
        ms = (time.perf_counter() - start) * 1000
        self.stats["total_ms"] += ms
        self.stats["max_ms"] = max(self.stats["max_ms"], ms)
        return action

    def _reader(self, o, enc):
        """The range model's read of every opponent in the hand.

        Returns ({seat: range}, (pot share against them, concentration)), or None."""
        ranges, read = read_batch(self._range_now,
                                  [(o, enc, self.memory.tokens, self.calibrator)],
                                  self.policy.feature_rng(o, 1), adjust=self._prior if self.raise_prior else None,
                                  samples=self._samples_now)[0]
        return (ranges, read) if read is not None else None

    def _prior(self, o, seat, p):
        """The read of `seat` with the 4-bet prior blended in (nlhe.raise_prior)."""
        from nlhe.raise_prior import blend
        out, w = blend(o, seat, p, *self.tracker.fourbets(seat))
        if w > 0:
            self.stats["raise_prior"] += 1
        return out

    def _blinds(self, state):
        """The current hand's blinds.

        Chipzen escalates blinds during tournaments and longer matches, and a turn
        carries no blind field, so they are read from this hand's posted blinds. A
        short-stacked seat can post less than the full blind; blinds never fall, so a
        running maximum over the match ignores those short posts."""
        self.observe_blinds(state.action_history or [])
        bb = self.big_blind or big_blind_from_history(state.action_history or [], 1)
        sb = self.small_blind or max(1, bb // 2)
        return sb, bb

    def observe_blinds(self, history):
        for h in history:
            kind = h.get("action")
            if kind == "post_big_blind":
                self.big_blind = max(self.big_blind, int(h.get("amount", 0)))
            elif kind == "post_small_blind":
                self.small_blind = max(self.small_blind, int(h.get("amount", 0)))
            elif kind != "post_ante":
                break

    def _decide(self, state, start):
        sb, bb = self._blinds(state)
        o = observe(state, bb)
        if self.pushfold is not None:
            table = self.pushfold.decide(o, self.policy.rng, self.ante)
            if table is not None:
                self.stats["pushfold"] += 1
                probs = [0.0] * 6
                p = self.pushfold.last[2]
                probs[ALLIN if self.pushfold.last[0] == "jam" else CALL] = p
                probs[FOLD] = 1 - p
                self.last = {"probs": probs, "value_bb": None, "solver": None, "pushfold": self.pushfold.last}
                self.last_range = None
                return legal_action(state, *to_chipzen(o, table))
        if self.tendency_inputs:
            opponent = self.tracker.features(opponents_in_hand(o))
            seats = self.tracker.seat_rows([s for s in o.live if s != o.seat])
        else:
            opponent, seats = DEFAULT_OPPONENT.copy(), None
        policy, self._range_now, self._samples_now = self.policy, self.range_model, self.equity_samples
        if self.hu_policy is not None and len(o.live) == 2:
            policy, self._range_now = self.hu_policy, self.hu_range_model or self.range_model
            self._samples_now = self.hu_equity_samples
            self.stats["hu_policy"] += 1
            special = self._specialist(next(s for s in o.live if s != o.seat))
            policy.model = self.hu_model if special is None else special
            if special is not None:
                self.stats["hu_specialist"] += 1
        reader = self._reader if self._range_now is not None else None
        probs, value, enc, ranges = policy.evaluate(o, opponent, reader, seats=seats)
        choice = policy.choose(probs)
        committed = commit_raise(o, choice) if self.guards else choice
        if committed == ALLIN and not allin_allowed(o, policy.allin_rule, len(probs)):
            committed = choice  # the guards do not add an all-in the policy's action set leaves out
        if committed != choice:
            self.stats["commit_allin"] += 1
        name, amount = to_chipzen(o, committed)
        self.last = {"probs": probs, "value_bb": value, "solver": None, "choice": choice}
        self.last_range = ranges  # {opponent seat: predicted range}, for display
        opponent_range = None
        if ranges and len(o.active) == 2:
            opponent_range = ranges[[s for s in o.active if s != o.seat][0]]
        if committed == FOLD and self.guards:
            call, info = price_call(o, opponent_range, self.guard_rng)
            if info is not None:
                self.last["price"] = info
            if call is not None:
                self.stats["price_calls"] += 1
                name, amount = "call", 0
        exact = self.own_range is not None and self.river is not None and len(o.live) == 2
        if exact:
            key = (tuple(o.start_stacks), o.dealer, o.hole)
            self.own_range.reset(key)
            if self.opp_range is not None:
                try:
                    opp = next(s for s in o.live if s != o.seat)
                    self.opp_range.reset(key)
                    who = str(self.names.get(opp) or "").strip()
                    index = self.opp_range.model.bot_index(self.copy_keys.get(who, self.copy_keys.get("*")))
                    self.opp_range.update(o, opp, index, sb, self.ante, self.start_bb or bb, self.hand_number)
                except Exception as exc:  # noqa: BLE001 - the read stands in for this hand
                    self.stats["errors"] += 1
                    self.opp_range.key = None
                    if self.verbose:
                        print(f"opponent copy range failed: {exc!r}", file=sys.stderr)
        if self.river is not None and not exact and o.street in (1, 2) and len(o.active) == 2:
            try:  # score the betting now so the river decision has time to solve
                self.river.warm(o, self.tracker, sb, self.ante, deadline=start + WARM_BUDGET_S)
            except Exception:  # noqa: BLE001
                self.stats["errors"] += 1
        solved = None
        if self.river is not None and o.street == 3 and len(o.active) == 2 and (not exact or len(o.live) == 2):
            self.stats["solver_eligible"] += 1
            opp = [s for s in o.active if s != o.seat][0]
            offsets = tendency_bias(self.tracker.rates(opp), self.tracker.rates(o.seat), 3)
            if self.safe_gadget is None and max(abs(offsets[0]), abs(offsets[1])) > SOLVER_MAX_OFFSET:
                self.stats["solver_skipped_unbalanced"] += 1
            else:
                try:
                    own = None
                    if self.safe_gadget is not None:
                        deadline = None if self.river.fixed_iterations else start + DECISION_BUDGET_S * 0.5
                        self.own_range.flush(deadline)
                        solved = self._safe_river(o, sb, policy, opponent, seats, start)
                    elif exact:
                        deadline = None if self.river.fixed_iterations else start + DECISION_BUDGET_S * 0.5
                        self.own_range.flush(deadline)
                        own = self.own_range.weights(o.board, o.hole)
                        if self.opp_range is not None and self.opp_range.key is not None:
                            opponent_range = self.opp_range.weights(o.board, o.hole)
                    if self.safe_gadget is None:
                        solved = self.river.decide(o, self.tracker, sb, self.ante,
                                                   deadline=start + DECISION_BUDGET_S,
                                                   opponent_range=opponent_range, own=own,
                                                   fractions=self.river_fractions, exploit=self.river_exploit)
                except Exception as exc:  # noqa: BLE001
                    solved = None
                    if self.verbose:
                        print(f"river solver error: {exc!r}", file=sys.stderr)
                if solved is None:
                    self.stats["solver_failed"] += 1
                else:
                    self.stats["solver_used"] += 1
                    self.last["solver"] = self.river.last
                    if solved[0] != name or (name == "raise" and solved[1] != amount):
                        self.stats["solver_changed"] += 1
                    name, amount = solved
        action = legal_action(state, *self._tournament_review(o, name, amount, opponent_range))
        if exact:
            try:
                self._note_own_action(o, action, solved, policy, opponent, seats, start)
            except Exception as exc:  # noqa: BLE001 - the range stays wider; the decision stands
                self.stats["errors"] += 1
                if self.verbose:
                    print(f"own range update failed: {exc!r}", file=sys.stderr)
        return action

    def _safe_river(self, o, sb, policy, opponent, seats, start):
        """Our river action from a safe re-solve with the policy as blueprint (nlhe.safe_resolve)."""
        from nlhe.hand_probs import behavior, hand_probs
        from nlhe.policy import PRUNE
        from nlhe.ranges import replay_hand
        from nlhe.river import _sampled_share
        from nlhe.safe_resolve import SafeResolve
        opp = next(s for s in o.active if s != o.seat)
        memory = tuple(x.copy() for x in self.memory.tokens(opp))
        calib = self.calibrator.weights(opp).copy()
        fourbets = tuple(self.tracker.fourbets(opp)) if self.raise_prior else None
        rng, samples, range_model = self.own_range.rng, self.own_range.samples, self._range_now

        def probs(view, holes):
            return behavior(hand_probs(policy, view, holes, opponent, seats, range_model, memory, calib, fourbets,
                                       rng, samples), PRUNE)

        hand, _ = replay_hand(o, sb, self.ante)
        sr = SafeResolve(o, hand, self.own_range.weights(o.board, o.hole), probs, int(policy.model.n_actions))
        fixed = self.river.fixed_iterations
        limit = None if fixed else max(0.05, start + SAFE_BUDGET_S - time.perf_counter())
        out = sr.run(self.safe_gadget, iterations=SAFE_ITERATIONS, time_limit_s=limit)
        combo = C.COMBO_INDEX[o.hole[0], o.hole[1]]
        strategy = np.asarray(out["strategy"], dtype=float)
        p = np.where(strategy[:, combo] >= PRUNE, strategy[:, combo], 0.0)
        p = p / p.sum() if p.sum() > 0 else strategy[:, combo] / strategy[:, combo].sum()
        k = int(policy.rng.choice(len(p), p=p))
        kind, amount = out["actions"][k]
        m = out["margin"][out["covered"]]
        self.river.last = {"column": _sampled_share(strategy, k), "action": (kind, amount),
                           "iterations": out["iterations"], "seconds": sr.seconds["blueprint"] + out["seconds"],
                           "margin_min_bb": float(m.min() / o.bb) if len(m) else 0.0}
        return ("raise", int(amount)) if kind == "raise" else (kind, 0)

    def _load_copies(self, copies, folder):
        """The copy network and display-name index for the opponent's range (nlhe.opp_range)."""
        from nlhe.copy_model import CloneModel
        from nlhe.opp_range import CopyRange
        path = Path(copies) if copies else Path(folder) / "copies.npz"
        if not path.exists():
            print(f"opponent copies not found at {path}; the re-solve uses the read", file=sys.stderr)
            return
        names = path.with_suffix(".json")
        self.copy_keys = json.loads(names.read_text()) if names.exists() else {}
        self.opp_range = CopyRange(CloneModel(path, HERE / "models" / "tables.npz"
                                              if not (Path(folder) / "tables.npz").exists()
                                              else Path(folder) / "tables.npz"))

    def _note_own_action(self, o, action, solved, policy, opponent, seats, start):
        """Queue our range update for the action sent (nlhe.own_range); outside fixed-work evaluation it
        runs now, inside this decision's time budget."""
        from nlhe.own_range import sent_key
        sent = sent_key(action.action, action.amount)
        column = (self.river.last or {}).get("column") if solved is not None else None
        if column is not None and sent == sent_key(*solved):
            self.own_range.add_strategy(column)
        else:
            opp = next(s for s in o.live if s != o.seat)
            self.own_range.add_policy(policy, o, sent, opponent, seats, self._range_now,
                                      tuple(x.copy() for x in self.memory.tokens(opp)),
                                      self.calibrator.weights(opp).copy(),
                                      tuple(self.tracker.fourbets(opp)) if self.raise_prior else None)
        if not self.river.fixed_iterations:
            self.own_range.flush(start + OWN_RANGE_BUDGET_S)

    def _tournament_review(self, o, name, amount, opponent_range):
        """The action, or fold / check when committing the stack lowers the match-win chance."""
        heads_up = len(o.live) == 2
        model = self.tournament if heads_up else self.tournament_table
        if model is None:
            return name, amount
        from nlhe.tournament import review
        opps = opponents_in_hand(o)
        if len(opps) != 1:
            return name, amount
        opp = opps[0]
        # The table model was fitted on tendencies averaged over the live opponents.
        tendencies = self.tracker.features([opp] if heads_up else [s for s in o.live if s != o.seat])
        info = review(o, name, amount, model, tendencies, self.tracker.rates(opp),
                      opponent_range, self.policy.tables, self.tournament_rng, self.tournament_margin,
                      check_alternative=self.tournament_check)
        if info is None:
            return name, amount
        self.stats["tournament_checked"] += 1
        info["action"] = (name, amount)
        self.last["tournament"] = info
        if info["veto"]:
            self.stats["tournament_vetoes"] += 1
            return ("check", 0) if "check" in o.valid else ("fold", 0)
        return name, amount


def main():
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run_bot(url, TransformerBot(), token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
