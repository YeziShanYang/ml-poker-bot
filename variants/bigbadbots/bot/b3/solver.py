# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Zero-sum matrix games, solved by regret matching+ with linear averaging.

A neutral fight tick (both fighters free) is a one-shot simultaneous game: the
row player is this bot, the column player the opponent, and ``payoff[i][j]`` is
the row player's value. Regret matching+ is CFR+ on a single decision node; its
weighted average strategy converges to a Nash equilibrium of the matrix. At
10x10 a few hundred iterations take a few milliseconds of pure Python.
"""

from __future__ import annotations


def solve(payoff: list[list[float]], iterations: int = 200) -> tuple[list[float], list[float], float]:
    """Approximate Nash strategies (row, column) and the row player's value."""
    n = len(payoff)
    m = len(payoff[0]) if n else 0
    if n == 0 or m == 0:
        return [], [], 0.0
    reg_r = [0.0] * n
    reg_c = [0.0] * m
    avg_r = [0.0] * n
    avg_c = [0.0] * m
    cols = [[payoff[i][j] for i in range(n)] for j in range(m)]
    for t in range(1, iterations + 1):
        sr = _normalise(reg_r)
        sc = _normalise(reg_c)
        # Row values against the column strategy, column values against the row.
        u_r = [sum(row[j] * sc[j] for j in range(m)) for row in payoff]
        u_c = [-sum(col[i] * sr[i] for i in range(n)) for col in cols]
        v_r = sum(u_r[i] * sr[i] for i in range(n))
        v_c = sum(u_c[j] * sc[j] for j in range(m))
        for i in range(n):
            r = reg_r[i] + u_r[i] - v_r
            reg_r[i] = r if r > 0.0 else 0.0
            avg_r[i] += t * sr[i]
        for j in range(m):
            r = reg_c[j] + u_c[j] - v_c
            reg_c[j] = r if r > 0.0 else 0.0
            avg_c[j] += t * sc[j]
    sr = _normalise(avg_r)
    sc = _normalise(avg_c)
    value = sum(sr[i] * payoff[i][j] * sc[j] for i in range(n) for j in range(m))
    return sr, sc, value


def best_response(payoff: list[list[float]], col_strategy: list[float]) -> list[float]:
    """The row player's expected value of each row against a column mix."""
    return [sum(row[j] * col_strategy[j] for j in range(len(col_strategy))) for row in payoff]


def exploitability(payoff: list[list[float]], sr: list[float], sc: list[float]) -> float:
    """How far (sr, sc) is from equilibrium: best-response gain summed over both sides."""
    n, m = len(payoff), len(payoff[0])
    row_best = max(sum(payoff[i][j] * sc[j] for j in range(m)) for i in range(n))
    col_best = min(sum(payoff[i][j] * sr[i] for i in range(n)) for j in range(m))
    return row_best - col_best


def _normalise(weights: list[float]) -> list[float]:
    total = sum(weights)
    if total <= 0.0:
        return [1.0 / len(weights)] * len(weights)
    return [w / total for w in weights]
