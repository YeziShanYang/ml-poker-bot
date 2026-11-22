"""How well each range method predicts the opponent's actual cards in play.

The bot plays heads-up hands against an opponent. At each of its flop, turn and river
decisions, the opponent's range is estimated three ways: the range model (match
memory included), the Bayes estimate over the policy (`ranges.RangeEstimator`), and a
uniform guess over unblocked combos. Each is mixed 5% with uniform, and the score is
the log-probability it gives the opponent's actual combo (higher is better; reported
as cross-entropy in nats, lower is better).

    python holdem/sim/range_quality.py --opponents rival,station,maniac,self --hands 300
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
from nlhe.ranges import RangeEstimator  # noqa: E402
from sim.harness import Seat, _match_start, play_hand  # noqa: E402
from nlhe.engine import Hand  # noqa: E402

CURRENT = {}


class Scoring(TransformerBot):
    def __init__(self, **kw):
        super().__init__(solver=False, summary=False, **kw)
        self.bayes = RangeEstimator(self.policy)
        self.rows = []

    def decide(self, state):
        o = observe(state, self.big_blind or 10)
        hand = CURRENT["hand"]
        if o.street >= 1 and len(o.active) == 2 and self.range_model is not None:
            opp = [s for s in o.active if s != o.seat][0]
            truth = C.COMBO_INDEX[hand.hole[opp][0], hand.hole[opp][1]]
            _, _, enc, ranges = self.policy.evaluate(o, self.tracker.features([opp]), self._reader)
            model_range = ranges[opp]
            self.bayes.reset((CURRENT["key"], o.seat))
            bayes = self.bayes.ranges(o, self.tracker, self.small_blind or 5, 0, [opp])[opp]
            live = ~C.blocked_mask(list(o.hole) + list(o.board))
            uniform = live / live.sum()
            bayes = 0.95 * bayes / bayes.sum() + 0.05 * uniform
            self.rows.append((o.street, len(self.memory.hands.get(opp, [])),
                              -np.log(model_range[truth]), -np.log(bayes[truth]),
                              -np.log(uniform[truth])))
        return super().decide(state)


def run(opponent, hands, seed):
    hero = Scoring(seed=seed)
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
    args = ap.parse_args()
    for name in args.opponents.split(","):
        r = run(name, args.hands, args.seed)
        if not len(r):
            print(f"{name}: no scored decisions")
            continue
        late = r[:, 1] >= 8
        print(f"{name:>8}: {len(r)} decisions | cross-entropy (nats, lower is better): "
              f"range model {r[:, 2].mean():.3f}  Bayes {r[:, 3].mean():.3f}  "
              f"uniform {r[:, 4].mean():.3f} | after 8+ hands of memory: model "
              f"{r[late, 2].mean() if late.any() else float('nan'):.3f} Bayes "
              f"{r[late, 3].mean() if late.any() else float('nan'):.3f}", flush=True)


if __name__ == "__main__":
    main()
