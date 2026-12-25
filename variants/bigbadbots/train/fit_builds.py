# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Fits what a build is worth from the rounds ``builds`` played.

    python train/fit_builds.py builds.txt

Logistic regression of the round result on the difference of the two builds'
ratings. A rating is linear and quadratic in the capped attributes, linear in
the part effects, plus a number per body (its special). A sixth of the rounds
are held out. Prints the held-out log loss of simpler ratings too, and the
tables ``b3/gearup.py`` holds. Needs numpy.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.rules import BODIES as BODY_TABLE  # noqa: E402
from sim.rules import PARTS as PART_TABLE  # noqa: E402

BODIES = ("anvil", "bastion", "brawler", "golem", "kite", "mantis", "scrapper", "viper", "warden", "wisp")
PARTS = ("anchor", "long_legs", "piston", "spring", "sprinter", "tread", "balanced", "blade", "hammer", "long_arm",
         "shield_arm", "whip", "capacitor", "juggernaut", "overclock", "plated", "reactor", "regenerator", "fury",
         "reflex", "sensor", "stabilizer", "tactical", "targeting")
ATTRS = ("health", "power", "speed", "reach", "guard", "stamina")
EFFECTS = ("recovery", "regen_mult", "block_chip")
CENTRE = 50.0


def features(gear: str) -> list[float]:
    body, _, parts = gear.partition(":")
    name = BODIES[int(body)]
    stats, effects = dict(BODY_TABLE[name][1]), dict.fromkeys(EFFECTS, 0.0)
    for p in parts.split(","):
        if p:
            _, bonus, extra = PART_TABLE[PARTS[int(p)]]
            for k, v in bonus.items():
                stats[k] += v
            for k, v in extra.items():
                effects[k] += v
    a = [(min(100, max(0, stats[k])) - CENTRE) / 10 for k in ATTRS]
    return [*a, *(v * v / 10 for v in a), *(effects[k] for k in EFFECTS), *(float(b == name) for b in BODIES)]


def main() -> None:
    rows = [line.split() for line in open(sys.argv[1])]
    cache: dict[str, list[float]] = {}
    side = [np.array([cache.setdefault(r[i], features(r[i])) for r in rows]) for i in (0, 1)]
    X, y = side[0] - side[1], np.array([float(r[2]) for r in rows])
    held = np.arange(len(y)) % 6 == 0

    def fit(cols):
        w = np.zeros(X.shape[1])
        A, t = X[~held][:, cols], y[~held]
        for _ in range(15):
            p = 1 / (1 + np.exp(-A @ w[cols]))
            H = (A * (p * (1 - p))[:, None]).T @ A + np.eye(len(cols))
            w[cols] += np.linalg.solve(H, A.T @ (t - p) - w[cols])
        p = np.clip(1 / (1 + np.exp(-X[held] @ w)), 1e-6, 1 - 1e-6)
        t = y[held]
        return w, float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())

    line, square, extra, body = np.arange(6), np.arange(6, 12), np.arange(12, 15), np.arange(15, 25)
    for label, cols in (("bodies", [body]), ("attributes", [line, extra]), ("attributes, bodies", [line, extra, body])):
        print(f"{label}: held-out log loss {fit(np.concatenate(cols))[1]:.4f}")
    w, loss = fit(np.arange(25))
    print(f"attributes and squares, bodies: {loss:.4f}  ({len(y)} rounds)")
    print("ATTRIBUTE_LOGODDS =", {k: round(float(w[i]) / 10, 4) for i, k in enumerate(ATTRS)})
    print("ATTRIBUTE_CURVE =", {k: round(float(w[6 + i]) / 1000, 6) for i, k in enumerate(ATTRS)})
    print("EFFECT_RATING =", {k: round(float(w[12 + i]), 3) for i, k in enumerate(EFFECTS)})
    special = w[body] - w[body].mean()
    print("SPECIAL_LOGODDS =", {BODY_TABLE[b][3]: round(float(special[i]), 2) for i, b in enumerate(BODIES)})


if __name__ == "__main__":
    main()
