# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How well each range method predicts the opponent's actual cards in play.

The bot plays heads-up hands against an opponent. At each of its flop, turn and river
decisions, the opponent's range is estimated three ways: the range model (match
memory included), the Bayes estimate over the policy (`ranges.RangeEstimator`), and a
uniform guess over unblocked combos. Each is mixed 5% with uniform, and the score is
the log-probability it gives the opponent's actual combo (higher is better; reported
as cross-entropy in nats, lower is better).

    python sim/range_quality.py --opponents rival,station,maniac,self --hands 300
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bot import TransformerBot  # noqa: E402
from field.styles import make  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe.obs import observe  # noqa: E402
import time  # noqa: E402

from nlhe.ranges import QueryRangeEstimator, RangeEstimator  # noqa: E402
from sim.harness import Seat, _match_start, play_hand  # noqa: E402
from nlhe.engine import Hand  # noqa: E402

CURRENT = {}


QUERY_MODEL = {}


class Scoring(TransformerBot):
    def __init__(self, **kw):
        super().__init__(solver=False, summary=False, **kw)
        self.bayes = RangeEstimator(self.policy)
        self.query_ranges = None
        if QUERY_MODEL.get("model") is not None:
            self.query_ranges = QueryRangeEstimator(self.policy, QUERY_MODEL["model"])
        self.rows = []
        self.timing = {"bayes": [], "query": []}

    def decide(self, state):
        o = observe(state, self.big_blind or 10)
        hand = CURRENT["hand"]
        if o.street >= 1 and len(o.active) == 2 and self.range_model is not None:
            opp = [s for s in o.active if s != o.seat][0]
            truth = C.COMBO_INDEX[hand.hole[opp][0], hand.hole[opp][1]]
            _, _, enc, ranges = self.policy.evaluate(o, self.tracker.features([opp]), self._reader)
            model_range = ranges[opp]
            self.bayes.reset((CURRENT["key"], o.seat, "b"))
            t = time.perf_counter()
            bayes = self.bayes.ranges(o, self.tracker, self.small_blind or 5, 0, [opp])[opp]
            self.timing["bayes"].append(time.perf_counter() - t)
            live = ~C.blocked_mask(list(o.hole) + list(o.board))
            uniform = live / live.sum()
            bayes = 0.95 * bayes / bayes.sum() + 0.05 * uniform
            query_ce = float("nan")
            if self.query_ranges is not None:
                self.query_ranges.reset((CURRENT["key"], o.seat, "q"))
                t = time.perf_counter()
                q = self.query_ranges.ranges(o, self.tracker, self.small_blind or 5, 0, [opp])[opp]
                self.timing["query"].append(time.perf_counter() - t)
                q = 0.95 * q / q.sum() + 0.05 * uniform
                query_ce = -np.log(q[truth])
            self.rows.append((o.street, len(self.memory.hands.get(opp, [])),
                              -np.log(model_range[truth]), -np.log(bayes[truth]),
                              -np.log(uniform[truth]), query_ce))
        return super().decide(state)


def run(opponent, hands, seed):
    hero = Scoring(seed=seed)
    run.last_hero = hero
    other = Scoring(seed=seed + 1) if opponent == "self" else make(opponent, seed + 1)
    seats = [Seat(hero, seed), Seat(other, seed + 7)]
    _match_start(seats, {"variant": "nlhe", "starting_stack": 1000, "small_blind": 5,
                         "big_blind": 10, "ante": 0}, 5000)
    rng = np.random.default_rng(seed)
    for h in range(hands):
        hand = Hand([1000, 1000], h % 2, 5, 10, 0, rng.permutation(52), h + 1)
        CURRENT["hand"], CURRENT["key"] = hand, (seed, h)
        play_hand(hand, seats)
    return np.array(hero.rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", default="rival,station,maniac,self")
    ap.add_argument("--hands", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--query", default=None, help="hand-query model .npz to score as well")
    args = ap.parse_args()
    if args.query:
        from nlhe.query_model import QueryModel
        QUERY_MODEL["model"] = QueryModel(args.query)
    for name in args.opponents.split(","):
        r = run(name, args.hands, args.seed)
        if not len(r):
            print(f"{name}: no scored decisions")
            continue
        tm = run.last_hero.timing
        timing = (f" | Bayes ranges {1000 * np.mean(tm['bayes']):.0f} ms" +
                  (f", hand-query ranges {1000 * np.mean(tm['query']):.0f} ms" if tm["query"] else ""))
        print(f"{name:>8}: {len(r)} decisions | cross-entropy (nats, lower is better): "
              f"range model {r[:, 2].mean():.3f}  Bayes {r[:, 3].mean():.3f}  "
              f"hand-query Bayes {np.nanmean(r[:, 5]):.3f}  uniform {r[:, 4].mean():.3f}"
              + timing, flush=True)


if __name__ == "__main__":
    main()
