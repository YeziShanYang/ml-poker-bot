# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""How heads-up freezeouts are lost, and how often the bot risks its whole stack on a flip.

Plays duplicate freezeout pairs (as `sim/matches.py`) against each opponent with
per-hand records, and reports:

- the win rate, raw and luck-adjusted;
- how each lost match ended: the hand that busted the bot, by its equity when the
  chips went in (heads-up all-ins before the river: behind below 40%, a flip from
  40% to 60%, ahead above 60%), whether the bot chose it (moved in or called) or
  was forced (blinds), and busts with no all-in before the river;
- stack-risking all-ins the bot chose (it moved in or called with its whole stack
  at stake) per match, by equity;
- the win rate in matches where the bot chose at least one flip against matches
  where it chose none (descriptive only: flips happen in some matches more than
  others);
- per effective-stack bucket (the smaller stack at the start of the hand, in big
  blinds: below 10, 10-20, 20-40, 40 and up), the hands played, the bot's net chips,
  the shoves and all-in calls it made (as the all-in veto classifies them,
  `nlhe.tournament.commit_kind`), and the veto's checks and vetoes. Saved per match
  under "depth"; descriptive only, since different bots reach different depths.

Equity is against the opponent's actual cards, not the range the bot faced.

Opponents are field bots by name (`field.styles.make`), or training opponents built the way
the PPO rollouts build them (`sim/training_opponents.py`): `policy:<path>`,
`tilted:<path>`, `pop:<archetype>`, `agent:<module>` and `train:<style or SDK bot>`, each
optionally labelled (`v2=policy:runs/v2/policy_0150.npz`). Pool policies read ranges with
`--pool-range-model`. With `--opponent-stats`, each match also records the opponent's style
(`opponent_style`: VPIP, preflop raises, postflop aggression, shoves, bet sizes and the
strength behind its bets of a pot or more), reported in a table with the match length.

The bot under test is the transformer bot unless `--hero` names a field bot instead
(`--hero x:cfr_bot`). Blinds stay at 5/10 unless `--levels chipzen`, which raises them
every 20 hands as Chipzen freezeouts do (`sim.harness.CHIPZEN_LEVELS`). `--names` gives
opponents a display name at match start (a JSON file {opponent entry: name}), so a bot
with heads-up specialists (`models/hu/specialists/index.json`) plays the listed ones.

    python sim/match_risk.py --pairs 200 --out risk.json
    python sim/match_risk.py --load risk.json
    python sim/match_risk.py --compare new.json base.json   # paired by seed
    python sim/match_risk.py --opponents v2=policy:v2.npz,pop:reg,agent:cfr_bot --opponent-stats
    python sim/match_risk.py --hero x:cfr_bot --opponents x:cfr_bot100 --levels chipzen --pairs 300
"""

import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STARTING_STACK = 1000
BLINDS = ("post_small_blind", "post_big_blind", "post_ante")
DEFAULT_PAIRS = {"rival": 400, "sdk_tag": 200, "tag": 200, "lag": 200, "nit": 200, "maniac": 200,
                 "station": 200, "pushfold": 200, "sdk_call": 100, "sdk_random": 100}
EXTRA_PAIRS = {"phh": 200}  # opponents run only when named (phh: training/phh_bot.py, $PHH_MODEL)
# The range model the heads-up runs give pool policies (v6 and hu_fresh: ppo.py --range-model).
POOL_RANGE_MODEL = HOLDEM / "training" / "runs" / "v6_hu_s616" / "range.npz"
BIG_BET = 1.0  # an opponent bet or raise counts as big when it adds at least this many times the pot


def equity_bin(eq):
    return "behind" if eq < 0.4 else ("flip" if eq <= 0.6 else "ahead")


def hero_role(history, hero):
    """How the bot's chips went in: 'moved in', 'called', 'blind' or 'other'."""
    mine = [e for e in history if e["seat"] == hero]
    if not mine:
        return "other"
    last = mine[-1]["action"]
    return {"raise": "moved in", "call": "called"}.get(last, "blind" if last in BLINDS else "other")


OVERBET = 4.0  # an all-in counts as an overbet when it adds at least this many times the pot before it


def raise_sizes(history, hero, start):
    """[(chips added, pot before, all in?)] for each raise the hero made in one hand."""
    pot, bets, phase, paid, out = 0, {}, None, 0, []
    for e in history:
        if e.get("phase") != phase:
            phase, bets = e.get("phase"), {}
        seat, kind, amount = e["seat"], e["action"], int(e.get("amount") or 0)
        if kind == "raise":
            added = amount - bets.get(seat, 0)
            bets[seat] = amount
        elif kind in ("call",) or kind in BLINDS:
            added = amount
            bets[seat] = bets.get(seat, 0) + amount
        else:
            added = 0
        if seat == hero:
            paid += added
            if kind == "raise":
                out.append((added, pot, paid >= start))
        pot += added
    return out


DEPTH_BUCKETS = ((10, "<10"), (20, "10-20"), (40, "20-40"), (float("inf"), ">40"))  # (upper bound, label)


def depth_bucket(bb):
    """The bucket label for an effective stack of `bb` big blinds (lower bounds inclusive)."""
    return next(label for top, label in DEPTH_BUCKETS if bb < top)


def commits(history, hero, start):
    """(shoves, all-in calls) the hero made in one heads-up hand, as `nlhe.tournament.commit_kind`
    classifies them: a raise to at least the effective stack left on this street, or a call that
    puts the hero all in or matches an opponent who is already all in."""
    opp = 1 - hero
    paid, bets, phase, shoves, calls = [0, 0], {}, None, 0, 0
    for e in history:
        if e.get("phase") != phase:
            phase, bets = e.get("phase"), {}
        seat, kind, amount = e["seat"], e["action"], int(e.get("amount") or 0)
        if seat == hero and kind == "raise":
            total_me = bets.get(hero, 0) + start[hero] - paid[hero]
            total_opp = bets.get(opp, 0) + start[opp] - paid[opp]
            shoves += amount >= min(total_me, total_opp)
        if kind == "raise":
            added = amount - bets.get(seat, 0)
            bets[seat] = amount
        elif kind == "call" or kind in BLINDS:
            added = amount
            bets[seat] = bets.get(seat, 0) + amount
        else:
            added = 0
        paid[seat] += added
        if seat == hero and kind == "call":
            calls += paid[hero] >= start[hero] or paid[opp] >= start[opp]
    return shoves, calls


def track_veto_counts(bot):
    """Records the bot's all-in-veto counters (checks, vetoes) at the start of each hand.

    Wraps the bot's `on_round_start` on this instance only and reads its `stats`; it changes
    nothing the bot does. Returns the list the snapshots are appended to (it stays empty for a
    bot without those counters)."""
    marks = []
    hook = getattr(bot, "on_round_start", None)
    if not isinstance(getattr(bot, "stats", None), dict) or hook is None:
        return marks

    def on_round_start(message):
        marks.append(veto_counts(bot))
        return hook(message)

    bot.on_round_start = on_round_start
    return marks


def veto_counts(bot):
    stats = getattr(bot, "stats", None) or {}
    return stats.get("tournament_checked", 0), stats.get("tournament_vetoes", 0)


def depth_summary(m, hero, marks=None, final=None):
    """Per effective-stack bucket for the hero: hands, net chips, shoves and all-in calls it made,
    and all-in-veto checks and vetoes; plus the bucket of the hand that busted it.

    `marks` holds the veto counters at the start of each hand and `final` those after the match
    (`track_veto_counts`); without them, or if they do not line up with the hands, checks and
    vetoes are None."""
    opp = 1 - hero
    records = m["hand_records"]
    counts = list(marks) + [tuple(final)] if marks is not None and final is not None else None
    if counts is not None and len(counts) != len(records) + 1:
        counts = None
    buckets = {label: {"hands": 0, "net": 0, "shoves": 0, "allin_calls": 0,
                       "checked": None if counts is None else 0, "vetoes": None if counts is None else 0}
               for _, label in DEPTH_BUCKETS}
    for i, r in enumerate(records):
        b = buckets[depth_bucket(min(r["start"][hero], r["start"][opp]) / r["bb"])]
        b["hands"] += 1
        b["net"] += r["end"][hero] - r["start"][hero]
        shoves, calls = commits(r["history"], hero, r["start"])
        b["shoves"] += shoves
        b["allin_calls"] += calls
        if counts is not None:
            b["checked"] += counts[i + 1][0] - counts[i][0]
            b["vetoes"] += counts[i + 1][1] - counts[i][1]
    stacks = m["stacks"]
    bust = None
    if records and stacks[hero] < stacks[opp]:  # lost, as `match_summary` classifies the bust
        last = records[-1]
        bust = depth_bucket(min(last["start"][hero], last["start"][opp]) / last["bb"])
    return {"buckets": buckets, "bust": bust}


def match_summary(m, hero):
    """Won/lost, luck, and the bot's stack-risking all-ins from one recorded match."""
    opp = 1 - hero
    stacks = m["stacks"]
    won = float(stacks[hero] > stacks[opp]) + 0.5 * (stacks[0] == stacks[1])
    events = []
    for r in m["hand_records"]:
        info = r["allin"]
        if not info or hero not in (info["a"], info["b"]):
            continue
        eq = info["eq"] if info["a"] == hero else 1 - info["eq"]
        events.append({"n": r["n"], "eq": eq, "street": info["street"], "role": hero_role(r["history"], hero),
                       "at_risk": info["m"] >= r["start"][hero], "opp_at_risk": info["m"] >= r["start"][opp],
                       "bb": r["start"][hero] / r["bb"]})
    bust = None
    if won == 0:
        last = m["hand_records"][-1]
        ev = [e for e in events if e["n"] == last["n"] and e["at_risk"]]
        if ev:
            bust = {"kind": equity_bin(ev[0]["eq"]), "role": ev[0]["role"], "eq": ev[0]["eq"], "street": ev[0]["street"]}
        else:
            bust = {"kind": "no all-in before the river", "role": hero_role(last["history"], hero)}
    sizes = [x for r in m["hand_records"] for x in raise_sizes(r["history"], hero, r["start"][hero])]
    allins = [x for x in sizes if x[2]]
    sizing = {"raises": len(sizes), "allins": len(allins),
              "overbet_allins": sum(1 for a, pot, _ in allins if a >= OVERBET * max(1, pot)),
              "overbet_raises": sum(1 for a, pot, _ in sizes if a >= OVERBET * max(1, pot))}
    return {"won": won, "luck": m["luck"][hero], "hands": m["hands"], "events": events, "bust": bust,
            "sizing": sizing}


STREET_CARDS = {"flop": 3, "turn": 4, "river": 5}
STYLE_KEYS = ("hands", "vpip", "pfr", "post_actions", "post_aggr", "shoves", "allin_calls", "post_bets",
              "post_allin", "post_bet_pot", "big_bets", "big_eq", "big_pct", "big_sd", "big_sd_eq")


def strength_percentile(hole, board):
    """Share of the combos left (not sharing a card with `hole` or the board) that `hole` beats on
    `board` as the cards stand, ties counting half: made-hand strength, draws count for nothing."""
    from nlhe import cards as C
    from nlhe import evaluator as E
    values = E.combo_values(board)
    live = (values >= 0) & ~C.blocked_mask(list(hole))
    v = E.evaluate_one(list(hole) + list(board))
    return float((values[live] < v).mean() + 0.5 * (values[live] == v).mean())


def opponent_style(m, seat):
    """Counts and sums for `seat`'s style over one recorded heads-up match (`STYLE_KEYS`).

    vpip / pfr: hands with a voluntary preflop call or raise / a preflop raise. post_actions /
    post_aggr: its postflop actions / the bets and raises among them. shoves / allin_calls: as
    `commits` classifies them. post_bets / post_allin: postflop bets and raises / those that put
    it all in; post_bet_pot: the sum, over the ones that did not, of chips added over the pot
    before it. big_bets: postflop bets and raises adding at least BIG_BET times the pot (all-ins
    included), with the sums of its equity against the other player's actual cards on that
    street (exact over the runouts), big_eq, and of its made-hand percentile
    (`strength_percentile`), big_pct; big_sd / big_sd_eq: the big bets in hands that reached a
    showdown, and their equity."""
    from sim.luck import heads_up_equity
    other = 1 - seat
    out = dict.fromkeys(STYLE_KEYS, 0)
    for k in ("post_bet_pot", "big_eq", "big_pct", "big_sd_eq"):
        out[k] = 0.0
    for r in m["hand_records"]:
        history = r["history"]
        out["hands"] += 1
        pre = [e for e in history if e["seat"] == seat and e.get("phase") == "preflop"]
        out["vpip"] += any(e["action"] in ("call", "raise") for e in pre)
        out["pfr"] += any(e["action"] == "raise" for e in pre)
        shoves, calls = commits(history, seat, r["start"])
        out["shoves"] += shoves
        out["allin_calls"] += calls
        showdown = not any(e["action"] == "fold" for e in history)
        pot, bets, phase, paid = 0, {}, None, 0
        for e in history:
            if e.get("phase") != phase:
                phase, bets = e.get("phase"), {}
            s, kind, amount = e["seat"], e["action"], int(e.get("amount") or 0)
            if kind == "raise":
                added = amount - bets.get(s, 0)
                bets[s] = amount
            elif kind == "call" or kind in BLINDS:
                added = amount
                bets[s] = bets.get(s, 0) + amount
            else:
                added = 0
            if s == seat:
                paid += added
            if s == seat and phase in STREET_CARDS:
                out["post_actions"] += 1
                if kind == "raise":
                    out["post_aggr"] += 1
                    out["post_bets"] += 1
                    if paid >= r["start"][seat]:
                        out["post_allin"] += 1
                    else:
                        out["post_bet_pot"] += added / max(1, pot)
                    if added >= BIG_BET * max(1, pot) and "full_board" in r:
                        board = r["full_board"][:STREET_CARDS[phase]]
                        hole, theirs = r["hole"][seat], r["hole"][other]
                        eq = heads_up_equity(hole, theirs, board, None)  # exact after the flop
                        out["big_bets"] += 1
                        out["big_eq"] += eq
                        out["big_pct"] += strength_percentile(hole, board)
                        if showdown:
                            out["big_sd"] += 1
                            out["big_sd_eq"] += eq
            pot += added
    return out


def style_rates(styles):
    """Rates from summed `opponent_style` counts (None where nothing was counted)."""
    t = {k: sum(s.get(k, 0) for s in styles) for k in STYLE_KEYS}
    ratio = lambda a, b: (t[a] / t[b]) if t[b] else None  # noqa: E731
    per100 = lambda a: (100 * t[a] / t["hands"]) if t["hands"] else None  # noqa: E731
    sized = t["post_bets"] - t["post_allin"]
    return {"hands": t["hands"], "vpip": ratio("vpip", "hands"), "pfr": ratio("pfr", "hands"),
            "post_aggr": ratio("post_aggr", "post_actions"), "shoves_100": per100("shoves"),
            "allin_calls_100": per100("allin_calls"), "bet_pot": (t["post_bet_pot"] / sized) if sized else None,
            "post_allin_share": ratio("post_allin", "post_bets"),
            "big_bets_100": per100("big_bets"), "big_eq": ratio("big_eq", "big_bets"),
            "big_pct": ratio("big_pct", "big_bets"), "big_sd": t["big_sd"], "big_sd_eq": ratio("big_sd_eq", "big_sd")}


def run_pair(job):
    hero, opponent, seed = job[:3]
    levels = job[3] if len(job) > 3 else "fixed"
    from sim.evaluate import _bot_factory
    from sim.harness import CHIPZEN_LEVEL_HANDS, CHIPZEN_LEVELS, play_match
    blinds = {"escalate_every": CHIPZEN_LEVEL_HANDS, "levels": CHIPZEN_LEVELS} if levels == "chipzen" else {}
    make_hero = _bot_factory(hero, seed)
    if opponent["kind"] == "train":
        from sim.training_opponents import factory
        make_opp = factory(opponent, seed + 1)
    else:
        make_opp = _bot_factory(opponent, seed + 1)
    out = []
    for hero_seat in (0, 1):
        hero_bot = make_hero()
        if hero.get("copy_known") and opponent["name"].startswith("clone:") and getattr(hero_bot, "opp_range", None):
            hero_bot.copy_keys = {"*": opponent["name"][len("clone:"):]}
        marks = track_veto_counts(hero_bot)
        bots = [hero_bot, make_opp()] if hero_seat == 0 else [make_opp(), hero_bot]
        names = None
        if opponent.get("display_name"):
            names = ["", ""]
            names[1 - hero_seat] = opponent["display_name"]
        m = play_match(bots, seed=seed, starting_stack=STARTING_STACK, max_hands=1000, first_dealer=0, record=True,
                       names=names, **blinds)
        out.append(match_summary(m, hero_seat))
        out[-1]["decision_errors"] = [int(m["errors"][hero_seat]), int(m["errors"][1 - hero_seat])]  # [bot, opponent]
        out[-1]["depth"] = depth_summary(m, hero_seat, marks, veto_counts(hero_bot))
        if opponent.get("stats"):
            out[-1]["opp_style"] = opponent_style(m, 1 - hero_seat)
            out[-1]["opp_errors"] = m["errors"][1 - hero_seat]
        stats = getattr(hero_bot, "stats", {})
        out[-1]["bot_stats"] = {k: stats.get(k, 0) for k in ("decisions", "errors", "tournament_checked", "tournament_vetoes",
                                                              "commit_allin", "price_calls", "raise_prior",
                                                              "solver_eligible", "solver_used",
                                                              "solver_skipped_unbalanced", "solver_changed",
                                                              "hu_specialist")}
        out[-1]["max_ms"] = float(max(m["decide_ms"][hero_seat] or [0.0]))
    return opponent["name"], out


def _interval(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def report(results):
    by_opp = defaultdict(list)
    for name, pair in results:
        by_opp[name].append(pair)
    print(f"{'opponent':<11}{'pairs':>6}{'won':>14}{'luck-adj.':>14}  lost matches, by the hand that busted the bot")
    rows = []
    for name, pairs in by_opp.items():
        games = [g for p in pairs for g in p]
        raw = [(a["won"] + b["won"]) / 2 for a, b in pairs]
        adj = [((a["won"] - a["luck"] / (2 * STARTING_STACK)) + (b["won"] - b["luck"] / (2 * STARTING_STACK))) / 2
               for a, b in pairs]
        (w, wh), (aj, ah) = _interval(raw), _interval(adj)
        lost = [g["bust"] for g in games if g["bust"]]
        kinds = defaultdict(int)
        for b in lost:
            chose = b["role"] in ("moved in", "called")
            label = b["kind"] if b["kind"].startswith("no") else f"{b['kind']}{'' if chose else ' (forced)'}"
            kinds[label] += 1
        detail = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]))
        print(f"{name:<11}{len(pairs):>6}{100 * w:>8.1f}±{100 * wh:4.1f}%{100 * aj:>8.1f}±{100 * ah:4.1f}%  "
              f"{len(lost)} of {len(games)}: {detail}")
        checked = sum(g.get("bot_stats", {}).get("tournament_checked", 0) for g in games)
        if checked:
            vetoes = sum(g["bot_stats"]["tournament_vetoes"] for g in games)
            print(f"{'':<11}all-in checks {checked}, vetoed {vetoes} ({100 * vetoes / checked:.0f}%; "
                  f"{100 * vetoes / len(games):.1f} per 100 matches); max decision "
                  f"{max(g.get('max_ms', 0) for g in games):.0f} ms")
        commits = sum(g.get("bot_stats", {}).get("commit_allin", 0) for g in games)
        prices = sum(g.get("bot_stats", {}).get("price_calls", 0) for g in games)
        if commits or prices:
            print(f"{'':<11}raises played all in {100 * commits / len(games):.1f}, folds overruled on price "
                  f"{100 * prices / len(games):.1f} per 100 matches")
        sz = [g["sizing"] for g in games if "sizing" in g]
        if sz:
            allins, over = sum(x["allins"] for x in sz), sum(x["overbet_allins"] for x in sz)
            hands = sum(g["hands"] for g in games)
            print(f"{'':<11}all-ins {allins} ({100 * allins / max(1, hands):.1f} per 100 hands), of them at least "
                  f"{OVERBET:g}x the pot {over} ({100 * over / max(1, allins):.0f}%)")
        rows.append((name, games))
    print(f"\n{'opponent':<11}{'stack-risking all-ins the bot chose, per 100 matches':<56}{'won with a chosen flip / without':>34}")
    for name, games in rows:
        chosen = [e for g in games for e in g["events"] if e["at_risk"] and e["role"] in ("moved in", "called")]
        bins = defaultdict(int)
        for e in chosen:
            bins[equity_bin(e["eq"])] += 1
        with_flip = [g["won"] for g in games
                     if any(e["at_risk"] and e["role"] in ("moved in", "called") and equity_bin(e["eq"]) == "flip"
                            for e in g["events"])]
        without = [g["won"] for g in games if not any(
            e["at_risk"] and e["role"] in ("moved in", "called") and equity_bin(e["eq"]) == "flip" for e in g["events"])]
        per100 = 100 / len(games)
        mean_eq = np.mean([e["eq"] for e in chosen]) if chosen else float("nan")
        print(f"{name:<11}{len(chosen) * per100:6.1f} (behind {bins['behind'] * per100:5.1f}, flip {bins['flip'] * per100:5.1f}, "
              f"ahead {bins['ahead'] * per100:5.1f}; mean equity {mean_eq:.2f})"
              f"{'':>3}{(100 * np.mean(with_flip)) if with_flip else float('nan'):5.1f}% ({len(with_flip)})"
              f" / {(100 * np.mean(without)) if without else float('nan'):5.1f}% ({len(without)})")
    depth_report(rows)
    style_report(rows)


def style_report(rows):
    """The opponent's style over the matches that recorded it (`--opponent-stats`)."""
    if not any(g.get("opp_style") for _, games in rows for g in games):
        return
    pct = lambda x: "   -" if x is None else f"{100 * x:4.0f}"  # noqa: E731
    num = lambda x, w=6, d=1: f"{'-':>{w}}" if x is None else f"{x:{w}.{d}f}"  # noqa: E731
    print(f"\nopponent style: VPIP, preflop raise and postflop aggression in %; shoves and all-in calls per 100 "
          f"hands; postflop bet/pot without all-ins, and the all-in share of postflop bets; big bets (adding at "
          f"least {BIG_BET:g}x the pot after the flop) per 100 hands, their mean equity against the bot's cards, "
          f"made-hand percentile, and equity in hands that reached a showdown")
    print(f"{'opponent':<11}{'hands/match':>12}{'VPIP':>6}{'PFR':>5}{'post agg':>9}{'shoves':>8}{'AI calls':>9}"
          f"{'bet/pot':>8}{'AI %':>6}{'big bets':>9}{'big eq':>7}{'big pct':>8}{'sd eq (n)':>13}{'errors':>7}")
    for name, games in rows:
        styles = [g["opp_style"] for g in games if g.get("opp_style")]
        if not styles:
            continue
        r = style_rates(styles)
        sd = "-" if r["big_sd_eq"] is None else f"{r['big_sd_eq']:.2f} ({r['big_sd']})"
        print(f"{name:<11}{np.mean([g['hands'] for g in games]):>12.1f}{pct(r['vpip']):>6}{pct(r['pfr']):>5}"
              f"{pct(r['post_aggr']):>9}{num(r['shoves_100'], 8)}{num(r['allin_calls_100'], 9)}"
              f"{num(r['bet_pot'], 8, 2)}{pct(r['post_allin_share']):>6}{num(r['big_bets_100'], 9)}"
              f"{num(r['big_eq'], 7, 2)}{num(r['big_pct'], 8, 2)}{sd:>13}"
              f"{sum(g.get('opp_errors', 0) for g in games):>7}")


def depth_totals(games):
    """Per-bucket sums over matches with a "depth" record, and lost matches by the bucket of the bust."""
    totals = {label: defaultdict(int) for _, label in DEPTH_BUCKETS}
    busts = defaultdict(int)
    for g in games:
        d = g.get("depth")
        if not d:
            continue
        for label, b in d["buckets"].items():
            for k, v in b.items():
                totals[label][k] += v or 0
        if d["bust"]:
            busts[d["bust"]] += 1
    return totals, busts


def depth_report(rows):
    if not any(g.get("depth") for _, games in rows for g in games):
        return
    print(f"\n{'opponent':<11}{'depth':<7}{'hands':>8}{'chips/100':>11}{'per 100 hands: shoves':>23}"
          f"{'all-in calls':>14}{'checks':>8}{'vetoes':>8}{'busts':>7}")
    for name, games in rows:
        totals, busts = depth_totals(games)
        all_hands = sum(t["hands"] for t in totals.values())
        for _, label in DEPTH_BUCKETS:
            t = totals[label]
            per = 100 / max(1, t["hands"])
            print(f"{name:<11}{label:<7}{100 * t['hands'] / max(1, all_hands):>7.1f}%{t['net'] * per:>11.1f}"
                  f"{t['shoves'] * per:>23.1f}{t['allin_calls'] * per:>14.1f}{t['checked'] * per:>8.1f}"
                  f"{t['vetoes'] * per:>8.1f}{busts[label]:>7}")


def _pair_values(pair):
    raw = (pair[0]["won"] + pair[1]["won"]) / 2
    adj = sum(g["won"] - g["luck"] / (2 * STARTING_STACK) for g in pair) / 2
    return raw, adj


def compare(path_a, path_b):
    """Per-opponent paired differences in match win rate (a - b), pairing duplicate pairs by seed."""
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    a, b = load(path_a), load(path_b)
    seeds_a, seeds_b = a.get("seeds"), b.get("seeds")
    if seeds_a is None or seeds_b is None:  # a file without seeds: pair by job order (same opponents and counts)
        keyed_a = {(name, i): pair for i, (name, pair) in enumerate(a["results"])}
        keyed_b = {(name, i): pair for i, (name, pair) in enumerate(b["results"])}
    else:
        keyed_a = {(name, sd): pair for (name, pair), sd in zip(a["results"], seeds_a)}
        keyed_b = {(name, sd): pair for (name, pair), sd in zip(b["results"], seeds_b)}
    common = [k for k in keyed_a if k in keyed_b]
    by_opp = defaultdict(list)
    for k in common:
        ra, aa = _pair_values(keyed_a[k])
        rb, ab = _pair_values(keyed_b[k])
        by_opp[k[0]].append((ra - rb, aa - ab))
    print(f"{'opponent':<11}{'pairs':>6}{'won (a - b)':>18}{'luck-adjusted':>18}")
    for name, d in by_opp.items():
        d = np.array(d)
        (m, h), (ma, ha) = _interval(d[:, 0]), _interval(d[:, 1])
        print(f"{name:<11}{len(d):>6}{100 * m:>+10.1f} ± {100 * h:4.1f}%{100 * ma:>+10.1f} ± {100 * ha:4.1f}%")


def opponent_spec(text, pool_range_model=POOL_RANGE_MODEL, tilt_extreme=None, stats=False):
    """The job spec for one `--opponents` entry. Field bot names keep the spec they always had;
    training kinds (`sim.training_opponents.parse`) carry the pool range model and tilt share."""
    from sim.training_opponents import TILT_EXTREME, parse
    parsed = parse(text)
    if parsed is None:
        spec = {"kind": "field", "name": text}
    else:
        label, kind, arg = parsed
        spec = {"kind": "train", "name": label, "spec": text.partition("=")[2] if "=" in text else text}
        if kind in ("policy", "tilted"):
            if not Path(arg).exists():
                raise SystemExit(f"missing policy file {arg}")
            if pool_range_model and not Path(pool_range_model).exists():
                raise SystemExit(f"missing pool range model {pool_range_model} (pass --pool-range-model none "
                                 "to play pool policies without range reads)")
            spec["range_model"] = str(pool_range_model) if pool_range_model else None
            if kind == "tilted":
                spec["tilt_extreme"] = TILT_EXTREME if tilt_extreme is None else tilt_extreme
    if stats:
        spec["stats"] = True
    return spec


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default=None)
    ap.add_argument("--opponents", default=",".join(DEFAULT_PAIRS))
    ap.add_argument("--pairs", type=int, default=None, help="pairs per opponent (default: DEFAULT_PAIRS)")
    ap.add_argument("--pairs-scale", type=float, default=1.0, help="multiplies the default pairs per opponent")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--no-solver", action="store_true", help="the bot under test plays the river with its policy")
    ap.add_argument("--river-ranges", choices=("exact", "estimate", "safe"), default="exact",
                    help="river re-solve ranges: our own by Bayes over our pipeline and the read (exact), or the "
                         "earlier RangeEstimator re-solve (estimate), or the safe re-solve against the policy (safe)")
    ap.add_argument("--safe-gadget", choices=("maxmargin", "resolve"), default="maxmargin",
                    help="the safe re-solve's gadget (nlhe.safe_resolve)")
    ap.add_argument("--river-opponent", choices=("read", "copy"), default="read",
                    help="the exact re-solve's opponent range: the range model's read, or Bayes over a copy network")
    ap.add_argument("--copies", default=None, help="copy network for --river-opponent copy")
    ap.add_argument("--copy-known", action="store_true",
                    help="against clone:<key> opponents, the bot's copy network plays <key>'s own vector "
                         "(else the population vector)")
    ap.add_argument("--query-ranges", default=str(HOLDEM / "bot" / "models" / "query.npz"),
                    help="hand-query model for the solver's own range; 'none' replays the policy instead")
    ap.add_argument("--tournament", type=float, default=0.0,
                    help="veto all-ins that lower the match-win chance by more than this (0: off)")
    ap.add_argument("--tournament-model", default=None, help="heads-up tournament model (default: the shipped one)")
    ap.add_argument("--tournament-table", default=None,
                    help="table model for the veto with 3+ players left (default: off)")
    ap.add_argument("--tournament-vs-fold", action="store_true",
                    help="the veto compares all-ins with folding even when checking is free (before 2026-12-02)")
    ap.add_argument("--guards", action="store_true",
                    help="decision-layer guards (nlhe.guards: commit to all-in, no folds at a clear price)")
    ap.add_argument("--raise-prior", action="store_true",
                    help="blend a tight prior into reads of deep preflop 4-bets (nlhe.raise_prior)")
    ap.add_argument("--equity-samples", type=int, default=0,
                    help="Monte Carlo deals for the equity features and read (0: training's 64)")
    ap.add_argument("--models", default=None, help="model directory for the bot under test (default: bot/models)")
    ap.add_argument("--default-tendencies", action="store_true",
                    help="diagnostic: the policy reads no-history opponent tendencies (the veto still tracks them)")
    ap.add_argument("--allin-rule", default=None,
                    help="the bot's all-in rule (nlhe.actions.allin_allowed): K,B, 'on' or 'off' "
                         "(default: whatever its policy files were trained with)")
    ap.add_argument("--pool-range-model", default=str(POOL_RANGE_MODEL),
                    help="range model for policy:/tilted: opponents, as training gives pool seats ('none': no reads)")
    ap.add_argument("--tilt-extreme", type=float, default=None,
                    help="share of extreme personalities for tilted: opponents (default: training's 0.25)")
    ap.add_argument("--opponent-stats", action="store_true",
                    help="also record and report the opponent's style (VPIP, aggression, shoves, big-bet strength)")
    ap.add_argument("--v7", default=None, help="the bot under test is a v7 model folder (v7.npz, preflop_pairs.npz)")
    ap.add_argument("--hero", default=None,
                    help="a field bot name to test instead of the transformer bot (e.g. x:cfr_bot)")
    ap.add_argument("--levels", choices=("fixed", "chipzen"), default="fixed",
                    help="blinds fixed at 5/10, or raised every 20 hands on Chipzen's levels")
    ap.add_argument("--names", default=None,
                    help="JSON file {opponent entry: display name}: the names opponents have at match start")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.load:
        results = [tuple(r) for r in json.loads(Path(args.load).read_text())["results"]]
    else:
        hero = {"kind": "transformer", "policy": args.policy, "solver": not args.no_solver, "fixed_work": True,
                "river_ranges": args.river_ranges, "river_opponent": args.river_opponent,
                "copies": args.copies, "copy_known": args.copy_known, "safe_gadget": args.safe_gadget,
                "query_ranges": None if args.query_ranges == "none" else args.query_ranges,
                "tournament": args.tournament or None,
                "tournament_model": args.tournament_model, "tournament_table": args.tournament_table,
                "tournament_check": not args.tournament_vs_fold,
                "guards": args.guards, "raise_prior": args.raise_prior,
                "equity_samples": args.equity_samples or None, "models": args.models,
                "tendency_inputs": not args.default_tendencies, "allin_rule": args.allin_rule}
        if args.hero:
            hero = {"kind": "field", "name": args.hero}
        if args.v7:
            hero = {"kind": "v7", "models": args.v7}
        jobs, specs = [], []
        pool_range = None if args.pool_range_model == "none" else args.pool_range_model
        display = json.loads(Path(args.names).read_text()) if args.names else {}
        for name in args.opponents.split(","):
            spec = opponent_spec(name, pool_range, args.tilt_extreme, args.opponent_stats)
            if display.get(name):
                spec["display_name"] = str(display[name])
            specs.append(spec)
            n = args.pairs or max(1, round(args.pairs_scale * {**DEFAULT_PAIRS, **EXTRA_PAIRS}.get(name, 200)))
            jobs += [(hero, spec, args.seed + 7919 * i, args.levels) for i in range(n)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            results = pool.map(run_pair, jobs, chunksize=1)
        if args.out:
            meta = {"policy": args.policy, "seed": args.seed, "solver": not args.no_solver,
                    "river_ranges": args.river_ranges, "river_opponent": args.river_opponent,
                    "copies": args.copies, "copy_known": args.copy_known, "safe_gadget": args.safe_gadget,
                    "tournament": args.tournament,
                    "tournament_model": args.tournament_model,
                    "tournament_table": args.tournament_table,
                    "tournament_vs_fold": args.tournament_vs_fold,
                    "guards": args.guards, "raise_prior": args.raise_prior,
                    "equity_samples": args.equity_samples,
                    "models": args.models,
                    "default_tendencies": args.default_tendencies, "allin_rule": args.allin_rule,
                    "hero": args.hero, "v7": args.v7, "levels": args.levels,
                    "names": {s["name"]: s["display_name"] for s in specs if s.get("display_name")}}
            if any(s["kind"] == "train" for s in specs) or args.opponent_stats:  # absent from older files
                meta["opponent_specs"] = specs
            Path(args.out).write_text(json.dumps({**meta, "results": results,
                                                  "seeds": [job[2] for job in jobs]}))
    report(results)


if __name__ == "__main__":
    main()
