# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Analyse recorded heads-up matches: one match, a series, an opponent or a tournament.

    python -I analysis/analyze.py match      <replays> --id <match id>
    python -I analysis/analyze.py series     <replays> --bot MyBot --vs TheirBot
    python -I analysis/analyze.py opponent   <replays> --bot TheirBot [--me MyBot]
    python -I analysis/analyze.py tournament <replays> [--type tournament] [--since 2026-12-22]

`<replays>` is any mix of browser downloads, replay folders and single replays (analysis/replays.py). Every report has
the result, the luck in it (analysis/match_luck.py) and what is left without it. Match, series and opponent reports add
where the chips were won and lost, how both sides play and the hands that decided it. `--field <replays>` compares
playing styles with an average of other bots' matches. `--out report.md` writes the report instead of printing it.

A bot is named by its display name, or by the start of its id. Replays are untrusted: run with `python -I`. Reports name
real opponents: keep them out of the repository.
"""

import argparse
import sys
from collections import defaultdict
from math import erf, sqrt
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(HOLDEM / "bot"), str(HOLDEM)) if p not in sys.path]

from analysis import match_luck as ml  # noqa: E402
from analysis import replays  # noqa: E402
from nlhe import cards as C  # noqa: E402
from nlhe import evaluator as E  # noqa: E402

STREETS = ("preflop", "flop", "turn", "river")
SHORT = 20  # big blinds: at or under this, preflop play is mostly shove or fold
BIG = 0.9  # a big bet, as a share of the pot
# label -> what is counted; a stat is a share unless its name is in MEANS
STATS = (
    ("Before the flop, over %d big blinds" % SHORT, (
        ("open", "Button raises first in"), ("limp", "Button limps"), ("open_size", "Size of that raise, big blinds"),
        ("bb_fold", "Big blind folds to a raise"), ("bb_3bet", "Big blind re-raises"), ("bb_iso", "Big blind raises a limp"),
        ("btn_fold_3bet", "Button folds to a re-raise"))),
    ("Before the flop, %d big blinds or less" % SHORT, (
        ("s_shove", "Button goes all in first in"), ("s_fold", "Button folds first in"), ("s_call", "Big blind calls an all-in"))),
    ("After the flop", (
        ("cbet", "Bets the flop after raising before it"), ("bet_flop", "Bets the flop when checked to or first"),
        ("bet_turn", "Bets the turn"), ("bet_river", "Bets the river"), ("size", "Bet size, share of the pot"),
        ("big", "Share of bets that are big (%.1f pot or more)" % BIG), ("fold_flop", "Folds to a flop bet"),
        ("fold_turn", "Folds to a turn bet"), ("fold_river", "Folds to a river bet"), ("raise_bet", "Raises a bet"),
        ("bluff", "River bets with a hand below the middle"), ("showdown", "Sees the showdown after a flop"),
        ("won_showdown", "Wins the showdown"))),
)
MEANS = {"open_size", "size"}


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def count(n, what="match", many="matches"):
    return f"{n} {what if n == 1 else many}"


def cards(cs):
    return " ".join(C.name(int(c)) for c in cs)


def is_bot(m, s, bot):
    return m["names"][s].lower() == bot.lower() or (len(bot) >= 6 and m["bots"][s].startswith(bot.lower()))


def side(m, bot):
    """Seat of `bot` in match `m`, or None."""
    return next((s for s in (0, 1) if is_bot(m, s, bot)), None)


def luck_of(m, s):
    """Luck of seat `s` in match wins, or None if the recording does not allow it."""
    return None if m["x"] is None else float(ml.lucks([m])[0]) * (1 if s == 0 else -1)


# -------------------------------------------------------------------------------------------------- hands


def hands_of(m, s):
    """Every hand of a match from seat `s`, results and luck as a share of all chips (= match wins)."""
    out, w = [], np.array(ml.WEIGHTS)
    chips = sum(m["records"][0]["start"]) if m["records"] else 1
    for r, t in zip(m["records"], m["terms"] or [None] * len(m["records"])):
        won = (r["end"][s] - r["start"][s]) / chips
        h = {"r": r, "won": won, "button": r["dealer"] == s, "depth": min(r["start"]) / r["bb"], "share": r["start"][s] / chips,
             "hole": 0.0, "board": 0.0, "allin": 0.0}
        if t is not None:
            k = (1 if r["dealer"] == s else -1) / chips
            h.update(hole=k * float(t[0][:ml.N_HOLE] @ w[:ml.N_HOLE]), board=k * float(t[0][ml.N_HOLE:] @ w[ml.N_HOLE:]), allin=k * t[1])
        h["luck"] = h["hole"] + h["board"] + h["allin"]
        out.append(h)
    return out


def steps(r):
    """The decisions of a hand: seat, action, street, chips to call, pot before, chips added, raises so far on the street."""
    bet, put, phase, raises, start = [0, 0], [0, 0], "preflop", 0, r["start"]
    for e in r["history"]:
        if e["phase"] != phase:
            put, bet, phase, raises = [put[0] + bet[0], put[1] + bet[1]], [0, 0], e["phase"], 0
        s, a, n = int(e["seat"]), e["action"], int(e["amount"])
        before = bet[s]
        if a == "raise":
            to = n
        elif a in ("check", "fold"):
            to = before
        else:
            to = before + n
        if not a.startswith("post"):
            yield {"seat": s, "action": a, "street": phase, "owed": min(max(bet) - before, start[s] - put[s] - before),
                   "pot": sum(put) + sum(bet), "added": to - before, "to": to, "raises": raises,
                   "allin": a in ("raise", "call") and put[s] + to >= start[s]}
        if a == "raise":
            raises += 1
        bet[s] = to


def line(r, names):
    """A hand in one line of text."""
    parts, street, pot = [], None, None
    short = [n if len(n) < 15 else n[:14] + "…" for n in names]
    for e in steps(r):
        if e["street"] != street:
            street, pot = e["street"], e["pot"]
            shown = {"preflop": "", "flop": cards(r["full_board"][:3]), "turn": cards(r["full_board"][3:4]), "river": cards(r["full_board"][4:5])}[street]
            parts.append(f"**{street}** {shown} (pot {pot}):".replace("  ", " "))
        a, tail = e["action"], " all in" if e["allin"] else ""
        what = {"check": "checks", "fold": "folds", "call": f"calls {e['added']}"}.get(a) or (f"bets {e['added']}" if not e["owed"] and street != "preflop" else f"raises to {e['to']}")
        parts.append(f"{short[e['seat']]} {what}{tail};")
    last = r["history"][-1]
    if last["action"] != "fold" and last["phase"] != "river":
        parts.append(f"board {cards(r['full_board'])}")
    return " ".join(parts).rstrip(";")


# -------------------------------------------------------------------------------------------------- style


def style(m, s, c):
    """Add the counts of seat `s` in match `m` to `c`: {stat: [sum, number, sum of squares]}."""
    def add(k, x):
        c[k] += (x, 1, x * x)
    for r in m["records"]:
        button, deep = r["dealer"] == s, min(r["start"]) / r["bb"] > SHORT
        raiser, first, shoved, saw = None, True, False, any(e["phase"] == "flop" for e in r["history"])
        limped, bet_on = False, set()
        for e in steps(r):
            a, st, mine = e["action"], e["street"], e["seat"] == s
            if st == "preflop":
                if mine and button and first and deep:
                    add("open", a == "raise")
                    add("limp", a == "call")
                    if a == "raise":
                        add("open_size", e["to"] / r["bb"])
                elif mine and button and first:
                    add("s_shove", a == "raise" and (e["allin"] or e["to"] >= min(r["start"])))
                    add("s_fold", a == "fold")
                elif mine and not button and e["raises"] == 1:
                    if deep:
                        add("bb_fold", a == "fold")
                        add("bb_3bet", a == "raise")
                    elif shoved:
                        add("s_call", a == "call")
                elif mine and not button and e["raises"] == 0 and limped and deep:
                    add("bb_iso", a == "raise")
                elif mine and button and e["raises"] == 2 and deep:
                    add("btn_fold_3bet", a == "fold")
                limped = limped or (first and a == "call")
                shoved = a == "raise" and (e["allin"] or e["to"] >= min(r["start"]))
                first = False
                raiser = e["seat"] if a == "raise" else raiser
                continue
            if not mine:
                bet_on.add(st) if a == "raise" else None
                continue
            if e["owed"] == 0:
                add("bet_" + st, a == "raise")
                if st == "flop" and raiser == s:
                    add("cbet", a == "raise")
            else:
                if e["raises"] == 1:
                    add("fold_" + st, a == "fold")
                    add("raise_bet", a == "raise")
            if a == "raise" and e["owed"] == 0:
                rel = e["added"] / e["pot"]
                add("size", min(rel, 3))
                add("big", rel >= BIG)
                if st == "river":
                    add("bluff", below_middle(r, s))
        if saw and r["history"]:
            shown = r["history"][-1]["action"] != "fold"
            add("showdown", shown)
            if shown and r["end"][s] != r["start"][s]:
                add("won_showdown", r["end"][s] > r["start"][s])
    return c


def below_middle(r, s):
    """Does seat `s` beat fewer than half of the hands possible on the full board?"""
    hole = {int(k): v for k, v in r["hole"].items()}[s]
    board = [int(x) for x in r["full_board"]]
    values = E.combo_values(board)
    mine = E.evaluate_one([int(x) for x in hole] + board)
    values = values[values >= 0]
    return ((values < mine).mean() + 0.5 * (values == mine).mean()) < 0.5


def styles(pairs):
    """Counts of each match for (match, seat) pairs: {stat: array of [sum, number, sum of squares], a row a match}."""
    rows = [style(m, s, defaultdict(lambda: np.zeros(3))) for m, s in pairs if m["records"]]
    return {k: np.array([r[k] for r in rows]) for _, group in STATS for k, _ in group} if rows else {}


def share(rows):
    """(value, 95% half width, number of spots) of a stat; spots of one match count as related to each other."""
    n = rows[:, 1].sum() if len(rows) else 0
    if not n:
        return None
    v = rows[:, 0].sum() / n
    spread = max(rows[:, 2].sum() / n - v * v, 1 / (n + 4))  # a few spots that all agree still leave doubt
    between = ((rows[:, 0] - v * rows[:, 1]) ** 2).sum() / n ** 2 * len(rows) / max(1, len(rows) - 1)
    return v, 1.96 * sqrt(max(spread / n, between if len(rows) >= 5 else 0)), int(n)


def style_table(columns, least=5):
    """Markdown table of the stats of each column (name -> `styles`); bold where the first two clearly differ."""
    names = list(columns)
    out = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for title, group in STATS:
        rows = []
        for k, label in group:
            got = [share(columns[n][k]) if columns[n] else None for n in names]
            if not got[0] or got[0][2] < least:
                continue
            show = lambda q: "" if q is None else (f"{q[0]:.2f} ± {q[1]:.2f}" if k in MEANS else f"{pct(q[0])} ± {100 * q[1]:.0f}") + f" ({q[2]})"  # noqa: E731
            cells = [show(q) for q in got]
            if len(got) > 1 and got[1] and got[1][2] >= least:
                z = abs(got[0][0] - got[1][0]) / max(1e-9, sqrt(got[0][1] ** 2 + got[1][1] ** 2) / 1.96)
                if z > 3:  # some 25 stats are looked at, so two standard errors would be too easy
                    cells[0] = f"**{cells[0]}**"
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
        out += [f"| *{title}* |" + " |" * len(names)] + rows if rows else []
    return out


# -------------------------------------------------------------------------------------------------- reports


def splits(pairs):
    """Where seat `s` gained without luck, by position and depth. Both are fixed before the cards are dealt."""
    cells = defaultdict(list)
    for m, s in pairs:
        if m["x"] is None:
            continue
        per = defaultdict(float)
        for h in hands_of(m, s):
            depth = "%d big blinds or less" % SHORT if h["depth"] <= SHORT else "over 50" if h["depth"] > 50 else "%d to 50" % SHORT
            for key in (("Button" if h["button"] else "Big blind", depth), ("All hands", depth), ("Button" if h["button"] else "Big blind", "any depth")):
                per[key] += h["won"] - h["luck"]
                per[key, "n"] += 1
        cells[None].append(per)
    rows = cells[None]
    if not rows:
        return []
    out = ["| Position | Stacks | Hands | Match wins gained, luck removed |", "|---|---|---|---|"]
    for key in sorted({k for per in rows for k in per if k[1] != "n"}, key=lambda k: (k[1] != "any depth", k)):
        v = np.array([per.get(key, 0.0) for per in rows])
        n = int(sum(per.get((key, "n"), 0) for per in rows))
        half = f" ± {1.96 * sqrt((v ** 2).sum() - v.sum() ** 2 / len(v) if len(v) > 1 else 0):.2f}" if len(v) >= 5 else ""
        out.append(f"| {key[0]} | {key[1]} | {n} | {v.sum():+.2f}{half} |")
    return out


def key_hands(pairs, most, luckiest):
    """The hands with the largest gain or loss for seat `s` without luck, and of the others those with the most luck."""
    hands = sorted(((h, m, s) for m, s in pairs for h in hands_of(m, s)), key=lambda q: -abs(q[0]["won"] - q[0]["luck"]))
    return [describe(*q) for q in hands[:most]], [describe(*q) for q in sorted(hands[most:], key=lambda q: -abs(q[0]["luck"]))[:luckiest]]


def describe(h, m, s):
    """One hand as a line of a report."""
    r = h["r"]
    hole = {int(k): v for k, v in r["hole"].items()}
    return (f"- **{h['won']:+.2f} wins, luck {h['luck']:+.2f}** ({m['date'][:10]}, match {m['id'][:8]}, hand {r['n']}, {h['depth']:.0f} big blinds, "
            f"blinds {r['bb'] // 2}/{r['bb']}): {m['names'][s]} {cards(hole[s])}, {m['names'][1 - s]} {cards(hole[1 - s])}. {line(r, m['names'])}.")


def summary(pairs):
    """Score of seat `s` over matches: played, won, luck and the rate without luck with its 95% half width."""
    won = [m["won"] if s == 0 else 1 - m["won"] for m, s in pairs]
    known = [(w, luck_of(m, s)) for w, (m, s) in zip(won, pairs) if m["x"] is not None]
    q = {"n": len(won), "won": int(sum(won)), "known": len(known)}
    if known:
        w, k = np.array(known).T
        q.update(luck=k.sum(), usual=sqrt(len(k)) * ml.LUCK, rate=(w - k).mean(), half=1.96 * sqrt(ml.NOISE / len(k)))
    return q


def guess(pairs):
    """(true rate, low, high, chance it is over half) for seat `s` against one opponent, given how far bots usually differ."""
    score = np.array([(m["won"] if s == 0 else 1 - m["won"]) - luck_of(m, s) for m, s in pairs if m["x"] is not None])
    zero = np.zeros(len(score), int)
    r, cov = ml.rate(zero, zero + 1, score, 2, noise=ml.NOISE)
    gap, sd = r[0] - r[1], sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return *(float(ml.sigmoid(gap + z * sd)) for z in (0, -1.96, 1.96)), 0.5 * (1 + erf(gap / sd / sqrt(2)))


def score_lines(name, other, q):
    out = [f"- **Result:** {name} won {q['won']} of {q['n']} ({pct(q['won'] / q['n'])}) against {other}."]
    if not q["known"]:
        return out + ["- No luck estimate: the recordings lack both players' cards."]
    kind = "lucky" if q["luck"] > 0 else "unlucky"
    out.append(f"- **Luck:** {q['luck']:+.1f} match wins for {name} ({kind}; the usual size over {count(q['known'])} is ± {q['usual']:.1f}).")
    out.append(f"- **Without luck:** {pct(q['rate'])} ± {100 * q['half']:.0f} points.")
    if q["known"] < q["n"]:
        out.append(f"- Not in the luck: {count(q['n'] - q['known'])} with an incomplete recording.")
    return out


def match_table(pairs):
    out = ["| Date | Match | Opponent | Result | Hands | Luck | of it: hole cards | board | all-ins | Without luck |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in pairs:
        w = m["won"] if s == 0 else 1 - m["won"]
        row = f"| {m['date'][:16].replace('T', ' ')} | {m['id'][:8]} | {m['names'][1 - s]} | {'won' if w else 'lost'} | {m['hands']} | "
        if m["x"] is None:
            out.append(row + f"unknown: {m['why']} | | | | |")
            continue
        h = hands_of(m, s)
        a, b, c = (sum(q[k] for q in h) for k in ("hole", "board", "allin"))
        out.append(row + f"{a + b + c:+.2f} | {a:+.2f} | {b:+.2f} | {c:+.2f} | {w - a - b - c:.2f} |")
    return out


def details(pairs, names, field, most):
    """The parts that match, series and opponent reports share."""
    columns = {names[0]: styles(pairs), names[1]: styles([(m, 1 - s) for m, s in pairs])}
    if field:
        columns["Other bots"] = styles([(m, s) for m in field for s in (0, 1)])
    out = ["", "## Where the chips went", "", f"For {names[0]}, in match wins, with luck removed. The parts add up to its gain over an even score."]
    out += ["", *splits(pairs)]
    out += ["", "## How they play", "", "Share ± 95% range (number of spots). Bold: the first two columns differ by over three standard errors.", "", *style_table(columns)]
    play, luck = key_hands(pairs, most, max(3, most // 2))
    out += ["", "## Hands that decided it", "", f"Largest gains and losses of {names[0]} that luck does not explain:", "", *play]
    return out + ["", "Largest strokes of luck in the other hands:", "", *luck]


def match_report(m, bot=None, field=(), most=8):
    s = side(m, bot) if bot else 0 if m["won"] else 1
    if s is None:
        raise SystemExit(f"{bot} did not play match {m['id']}: {', '.join(m['names'])}")
    pairs = [(m, s)]
    out = [f"# {m['names'][s]} against {m['names'][1 - s]}, {m['date'][:16].replace('T', ' ')}", "", *match_table(pairs), "", "## Course of the match", ""]
    hands = hands_of(m, s)
    if hands:
        out += [f"Chips of {m['names'][s]}, share of all, and its luck so far:", "", "| Hand | Blinds | Chips | Luck so far |", "|---|---|---|---|"]
        so_far = np.cumsum([h["luck"] for h in hands])
        for i in sorted({*range(0, len(hands), max(1, len(hands) // 12)), len(hands) - 1}):
            h = hands[i]
            out.append(f"| {h['r']['n']} | {h['r']['bb'] // 2}/{h['r']['bb']} | {pct(h['share'])} | {so_far[i - 1] if i else 0:+.2f} |")
    return out + (details(pairs, (m["names"][s], m["names"][1 - s]), field, most) if hands else [])


def series_report(matches, bot, vs, field=(), most=10):
    pairs = [(m, side(m, bot)) for m in matches if side(m, bot) is not None and is_bot(m, 1 - side(m, bot), vs)]
    if not pairs:
        raise SystemExit(f"no matches of {bot} against {vs}")
    name, other = pairs[-1][0]["names"][pairs[-1][1]], pairs[-1][0]["names"][1 - pairs[-1][1]]
    q = summary(pairs)
    out = [f"# {name} against {other}: {count(q['n'])}, {pairs[0][0]['date'][:10]} to {pairs[-1][0]['date'][:10]}", "", *score_lines(name, other, q)]
    if q["known"]:
        rate, low, high, better = guess(pairs)
        sure = "over 99%" if better > 0.99 else "under 1%" if better < 0.01 else pct(better)
        out.append(f"- **Best guess of the true rate:** {pct(rate)} ({100 * low:.0f} to {100 * high:.0f}), pulled toward even because most bots are close. "
                   f"Chance that {name} is the better of the two: {sure}.")
        if low < 0.5 < high and q["known"] >= 5 and abs(rate - 0.5) > 0.02:
            out.append(f"- Not settled. A true rate of {pct(rate)} takes about {int(np.ceil(1.96 ** 2 * ml.NOISE / (rate - 0.5) ** 2))} matches to show.")
    return out + ["", "## Match by match", "", *match_table(pairs)] + details(pairs, (name, other), field, most)


def opponent_report(matches, bot, me=None, field=(), most=10):
    pairs = [(m, side(m, bot)) for m in matches if side(m, bot) is not None]
    if not pairs:
        raise SystemExit(f"no matches of {bot}")
    name = pairs[-1][0]["names"][pairs[-1][1]]
    out = [f"# {name}: {count(len(pairs))}, {pairs[0][0]['date'][:10]} to {pairs[-1][0]['date'][:10]}", "", *score_lines(name, "all opponents", summary(pairs))]
    known = [m for m in matches if m["x"] is not None]
    if known and any(side(m, bot) is not None for m in known):
        row = next(r for r in ml.table(known, ml.lucks(known)) if r["bot"] == next(m["bots"][s] for m, s in reversed(pairs) if m["x"] is not None))
        out.append(f"- **Strength:** beats an average bot of these files {pct(row['strength'])} of the time ({pct(row['low'])} to {pct(row['high'])}), counting whom it played.")
    ours = [(m, 1 - s) for m, s in pairs if me and is_bot(m, 1 - s, me)]
    if ours:
        out += ["", f"## {me} against it", "", *score_lines(me, name, summary(ours)), "", *match_table(ours)]
    return out + details(pairs, (name, "Its opponents"), field, most)


def tournament_report(matches, least=1, bot=None):
    known = [m for m in matches if m["x"] is not None]
    if not known:
        raise SystemExit("no complete matches")
    luck = ml.lucks(known)
    rows = ml.table(known, luck)
    out = [f"# Luck and strength: {len(known)} matches, {known[0]['date'][:10]} to {known[-1]['date'][:10]}", "",
           "Luck is in match wins. *Without luck* is what the same play earns with average cards. *Strength* also counts the opponents: the chance to beat "
           "an average bot of these matches, with its 95% range.", ""]
    if len(known) < len(matches):
        out += [f"Left out: {count(len(matches) - len(known))} with an incomplete recording.", ""]
    out += ["| Bot | Matches | Won | Luck | Without luck | Strength |", "|---|---|---|---|---|---|"]
    out += [f"| {q['name']} | {q['matches']} | {q['wins']} ({pct(q['won'])}) | {q['luck']:+.1f} (usual ± {q['luck_sd']:.1f}) | "
            f"{pct(q['adjusted'])} ± {100 * q['half']:.0f} | {pct(q['strength'])} ({100 * q['low']:.0f} to {100 * q['high']:.0f}) |" for q in rows if q["matches"] >= least]
    pairs = [(m, side(m, bot)) for m in matches if bot and side(m, bot) is not None]
    return out + (["", f"## {bot}, match by match", "", *match_table(pairs)] if pairs else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", choices=("match", "series", "opponent", "tournament"))
    ap.add_argument("replays", nargs="+")
    ap.add_argument("--id", help="match: the match id or its start")
    ap.add_argument("--bot", help="series, match: your bot; opponent: the bot to study; tournament: list its matches")
    ap.add_argument("--vs", help="series: the opponent")
    ap.add_argument("--me", help="opponent: also show this bot's matches against it")
    ap.add_argument("--field", nargs="+", default=[], help="other replays, for the average playing style")
    ap.add_argument("--type", help="only this kind of match, such as tournament or challenge")
    ap.add_argument("--since", default="", help="only matches from this time on (2026-12-22 or 2026-12-22T15:00)")
    ap.add_argument("--until", default="9", help="only matches before this time")
    ap.add_argument("--least", type=int, default=1, help="tournament: fewest matches to be listed")
    ap.add_argument("--hands", type=int, default=10, help="how many deciding hands to show")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    need = {"series": ("bot", "vs"), "opponent": ("bot",)}.get(args.report, ())
    if any(getattr(args, k) is None for k in need):
        ap.error(f"{args.report} needs --" + " and --".join(need))
    wanted = [b.lower() for b in ((args.bot, args.vs) if args.report == "series" else ()) if b]

    def keep(v):
        names = [str(p[2]).lower() for p in v["players"]] + [str(p[1]) for p in v["players"]]
        return (not args.type or v.get("match_type") == args.type) and all(any(n == b or (len(b) >= 6 and n.startswith(b)) for n in names) for b in wanted)
    matches = replays.load(args.replays, args.since, args.until, keep, workers=args.workers)
    if args.report == "match" and args.id:
        matches = [m for m in matches if m["id"].startswith(args.id)]
    if not matches:
        ap.error("no matches found")
    field = replays.load(args.field, most=600, workers=args.workers) if args.field else []
    if args.report == "match":
        if len(matches) > 1:
            ap.error(f"{len(matches)} matches: choose one with --id")
        out = match_report(matches[0], args.bot, field, args.hands)
    elif args.report == "series":
        out = series_report(matches, args.bot, args.vs, field, args.hands)
    elif args.report == "opponent":
        out = opponent_report(matches, args.bot, args.me, field, args.hands)
    else:
        out = tournament_report(matches, args.least, args.bot)
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print(f"{len(matches)} matches: {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
