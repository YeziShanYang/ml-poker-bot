# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""analysis/: luck is what the cards did and averages zero for any style of play, ratings recover strength, and the
reports count what happened."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

HOLDEM = Path(__file__).resolve().parents[1]
for _p in (HOLDEM / "bot", HOLDEM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nlhe import cards as C  # noqa: E402
from nlhe.engine import Hand  # noqa: E402
from analysis import analyze, replays  # noqa: E402
from analysis import match_luck as ml  # noqa: E402

W = np.array(ml.WEIGHTS)


def play(rng, choose, stacks=(1000, 1000), dealer=0, bb=20):
    """One finished hand as a record; `choose(hand, seat, rng)` gives (action, total)."""
    deck = [int(c) for c in rng.permutation(52)]
    h = Hand(list(stacks), dealer, bb // 2, bb, 0, deck, 1)
    while not h.done:
        s = h.actor
        action, total = choose(h, s, rng)
        assert h.act(s, action, total)
    return {"n": 1, "bb": bb, "dealer": dealer, "start": list(stacks), "end": list(h.stacks), "history": h.history,
            "hole": {str(s): [int(c) for c in h.hole[s]] for s in (0, 1)}, "full_board": [int(c) for c in h.full_board]}


def shove_or_check(p):
    def choose(h, s, rng):
        owed = max(h.bet) - h.bet[s]
        if owed:
            return ("call", 0) if rng.random() < 0.8 else ("fold", 0)
        return ("raise", h.bet[s] + h.stacks[s]) if h.stacks[1 - s] and rng.random() < p[s] else ("check", 0)
    return choose


def shove_first(h, s, rng):
    return ("call", 0) if max(h.bet) >= min(h.start_stacks) else ("raise", h.bet[s] + h.stacks[s])


def test_equity_is_exact_after_the_flop():
    a, b = ([C.parse(c) for c in x] for x in (("As", "Ad"), ("Ks", "Kd")))
    board = [C.parse(c) for c in ("2h", "7c", "9d", "Jh")]
    rng = np.random.default_rng(0)
    assert abs(ml.equity(a, b, board, rng) - 42 / 44) < 1e-9
    assert ml.equity(a, b, board + [C.parse("Kh")], rng) == 0.0
    assert abs(ml.equity(a, b, [], rng, 20000) - 0.82) < 0.02


def test_all_in_before_the_flop_leaves_only_the_expected_share():
    rng = np.random.default_rng(1)
    for stacks in ((1000, 1000), (400, 1600)):
        r = play(rng, shove_first, stacks)
        x, sure, result = ml.hand_terms(r, np.random.default_rng(2))
        eq = ml.equity(r["hole"]["0"], r["hole"]["1"], [], np.random.default_rng(3), 20000)
        assert abs((result - sure) - (2 * eq - 1) * min(stacks)) < 0.06 * 2 * min(stacks)
        assert not x[ml.N_HOLE:].any()


def test_luck_averages_zero_whoever_plays_and_removes_noise():
    rng = np.random.default_rng(4)
    luck, results = [], []
    for i in range(3000):
        r = play(rng, shove_or_check((0.6, 0.05)), dealer=i % 2)
        x, sure, result = ml.hand_terms(r, rng)
        side = 1 if r["dealer"] == 0 else -1
        luck.append(side * (x @ W + sure))
        results.append(side * result)
    luck, results = np.array(luck), np.array(results, dtype=float)
    assert abs(luck.mean()) < 3 * luck.std() / len(luck) ** 0.5
    assert (results - luck).var() < 0.7 * results.var()


def test_both_seats_see_opposite_luck():
    r = play(np.random.default_rng(5), shove_or_check((0.5, 0.5)))
    terms = lambda q: ml.total([q], [ml.hand_terms(q, np.random.default_rng(6))])  # noqa: E731
    x, sure, share = terms(r)
    swap = dict(r, dealer=1, start=r["start"][::-1], end=r["end"][::-1], hole={"0": r["hole"]["1"], "1": r["hole"]["0"]},
                history=[dict(e, seat=1 - e["seat"]) for e in r["history"]])
    x2, sure2, share2 = terms(swap)
    assert np.allclose(x, -x2) and abs(sure + sure2) < 1e-9 and abs(share + share2 - 1) < 1e-9


def test_chips_that_do_not_add_up_are_left_out():
    r = play(np.random.default_rng(7), shove_first)
    assert ml.hand_terms(dict(r, end=[r["end"][0] + 5, r["end"][1] - 5]), np.random.default_rng(0)) is None


def test_ratings_recover_strength_and_less_noise_is_closer():
    rng = np.random.default_rng(8)
    true = rng.normal(0, 0.5, 40)
    a, b = rng.integers(0, 40, 4000), rng.integers(0, 40, 4000)
    a, b = a[a != b], b[a != b]
    p = ml.sigmoid(true[a] - true[b])
    wins, _ = ml.rate(a, b, (rng.random(len(p)) < p).astype(float), 40)
    less, cov = ml.rate(a, b, p + rng.normal(0, 0.3, len(p)), 40, noise=0.09)
    err = lambda r: np.mean((r - r.mean() - true + true.mean()) ** 2)  # noqa: E731
    assert np.corrcoef(wins, true)[0, 1] > 0.9 and err(less) < err(wins)
    assert np.mean(np.abs(less - true) < 1.96 * np.sqrt(np.diag(cov))) > 0.8


# ------------------------------------------------------------------------------------- recorded matches


def freezeout(seed, names=("Alpha", "Beta"), shove=(0.3, 0.1)):
    """A whole match as Chipzen serves it, both players' cards shown; returns (match entry, replay)."""
    rng, stacks, hands, dealer = np.random.default_rng(seed), [10000, 10000], [], int(seed % 2)
    while min(stacks) > 0:
        bb = 100 * 2 ** min(5, len(hands) // 8)
        r = play(rng, shove_or_check(shove), stacks, dealer, bb)
        streets, bet = [], [0, 0]
        for e in r["history"]:
            if not streets or streets[-1]["street"] != e["phase"]:
                streets.append({"street": e["phase"], "actions": []})
                bet = [0, 0]
            s, a, n = e["seat"], e["action"], int(e["amount"])
            added = n - bet[s] if a == "raise" else n
            bet[s] += added
            streets[-1]["actions"].append({"seat": s, "action_type": a, "amount": added})
        fold = r["history"][-1]["action"] == "fold"
        seen = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[r["history"][-1]["phase"]] if fold else 5
        board = [C.name(c) for c in r["full_board"][:seen]]
        hands.append({"hand_number": len(hands) + 1, "hole_cards": {s: [C.name(c) for c in r["hole"][s]] for s in ("0", "1")},
                      "community_cards": board, "streets": streets, "blinds": {"small_blind": bb // 2, "big_blind": bb},
                      "starting_stacks": [{"seat": s, "starting_stack": stacks[s]} for s in (0, 1)],
                      "stacks_after": {str(s): r["end"][s] for s in (0, 1)}})
        stacks, dealer = r["end"], 1 - dealer
    net = [stacks[0] - 10000, stacks[1] - 10000]
    mid = f"{seed:08d}-0000-4000-8000-000000000000"
    match = {"id": mid, "match_type": "challenge", "completed_at": f"2026-01-{1 + seed % 28:02d}T00:00:00Z",
             "participants": [{"seat": s, "bot_id": f"{s}" * 8 + "-bot", "name": names[s]} for s in (0, 1)]}
    return match, {"metadata": {"players": [{"seat": s, "name": names[s]} for s in (0, 1)],
                                "final_result": [{"seat": s, "net_chips": net[s]} for s in (0, 1)]}, "hands": hands}


def download(path, matches):
    text = "\n".join([json.dumps({"made": "now"})] + [json.dumps({"id": m["id"], "match": m, "replay": r}) for m, r in matches])
    path.write_bytes(gzip.compress(text.encode()) if path.suffix == ".gz" else text.encode())
    return path


def test_downloads_folders_and_single_replays_read_the_same(tmp_path):
    made = [freezeout(i) for i in range(3)]
    packed = replays.load([download(tmp_path / "a.jsonl.gz", made)], workers=1)
    plain = replays.load([download(tmp_path / "a.jsonl", made)], workers=1)
    assert replays.unpack(tmp_path / "a.jsonl", tmp_path / "folder") == 3
    assert not list((tmp_path / "folder").glob("*.log.json"))
    folder = replays.load([tmp_path / "folder"], workers=1)
    (tmp_path / "one.json").write_text(json.dumps(made[0][1]))
    one = replays.load([tmp_path / "one.json"], workers=1)
    assert [m["id"] for m in packed] == [m["id"] for m in plain] == [m["id"] for m in folder] == [m["id"] for m, _ in made]
    for q, (m, r) in zip(packed, made):
        assert q["why"] is None and q["hands"] == len(r["hands"]) and q["won"] == (r["metadata"]["final_result"][0]["net_chips"] > 0)
    assert one[0]["id"] == "one" and one[0]["hands"] == packed[0]["hands"] and one[0]["names"] == ["Alpha", "Beta"]


def test_an_incomplete_match_counts_in_the_score_but_not_in_the_luck(tmp_path):
    made = [freezeout(i) for i in range(6)]
    made[2][1]["hands"] = made[2][1]["hands"][:-1]
    got = replays.load([download(tmp_path / "a.jsonl", made)], workers=1)
    assert [m["x"] is None for m in got] == [i == 2 for i in range(6)]
    q = analyze.summary([(m, 0) for m in got])
    assert q["n"] == 6 and q["known"] == 5 and q["won"] == sum(m["won"] for m in got)
    text = "\n".join(analyze.series_report(got, "alpha", "Beta"))
    assert f"won {q['won']} of 6" in text and "1 match with an incomplete recording" in text


def test_parts_of_a_match_add_up(tmp_path):
    m = replays.load([download(tmp_path / "a.jsonl", [freezeout(11)])], workers=1)[0]
    for s, won in ((0, m["won"]), (1, 1 - m["won"])):
        hands = analyze.hands_of(m, s)
        assert abs(sum(h["won"] for h in hands) - (won - 0.5)) < 1e-9
        assert abs(sum(h["luck"] for h in hands) - analyze.luck_of(m, s)) < 1e-9
        rows = [x.split("|") for x in analyze.splits([(m, s)])[2:]]
        total = sum(float(x[4]) for x in rows if x[1].strip() == "All hands")
        assert abs(total - (won - 0.5 - analyze.luck_of(m, s))) < 0.005 * len(rows)


def test_reports_name_the_players_and_count_every_match(tmp_path):
    names = ("Alpha", "Beta", "Gamma")
    made = [freezeout(i, (names[i % 3], names[(i + 1) % 3])) for i in range(9)]
    for i, (m, _) in enumerate(made):
        for p in m["participants"]:
            p["bot_id"] = p["name"].lower() + "-id"
    got = replays.load([download(tmp_path / "a.jsonl", made)], workers=1)
    rows = {r["name"]: r for r in ml.table(got, ml.lucks(got))}
    assert set(rows) == set(names) and sum(r["matches"] for r in rows.values()) == 18 and sum(r["wins"] for r in rows.values()) == 9
    assert abs(sum(r["luck"] for r in rows.values())) < 1e-9
    assert "| Alpha | 6 |" in "\n".join(analyze.tournament_report(got))
    text = "\n".join(analyze.opponent_report(got, "Beta", "Alpha", got))
    assert "# Beta: 6 matches" in text and "## Alpha against it" in text and "Other bots" in text
    assert "Course of the match" in "\n".join(analyze.match_report(got[0]))


def test_two_bots_with_one_name_stay_apart(tmp_path):
    made = [freezeout(i, ("Twin", "Beta")) for i in range(4)]
    for i, (m, _) in enumerate(made):
        m["participants"][0]["bot_id"] = f"{i % 2}aaa-id"
    got = replays.load([download(tmp_path / "a.jsonl", made)], workers=1)
    assert {r["name"] for r in ml.table(got, ml.lucks(got))} == {"Twin (0aaa)", "Twin (1aaa)", "Beta"}


def record(actions, stacks=(10000, 10000), bb=100, hole=("Ah Ad", "7c 2d"), board="Kh 9s 4c 3d 2s"):
    """A hand from (seat, action, amount) with seat 0 on the button; amounts as the engine takes them."""
    cards = [C.parse(c) for c in " ".join(hole).split()]
    board = [C.parse(c) for c in board.split()]
    rest = [c for c in range(52) if c not in cards + board]
    h = Hand(list(stacks), 0, bb // 2, bb, 0, cards + board + rest, 1)
    h.hole = {0: cards[:2], 1: cards[2:]} if isinstance(h.hole, dict) else [cards[:2], cards[2:]]
    for s, a, n in actions:
        assert h.actor == s and h.act(s, a, n)
    return {"n": 1, "bb": bb, "dealer": 0, "start": list(stacks), "end": list(h.stacks), "history": h.history,
            "hole": {"0": cards[:2], "1": cards[2:]}, "full_board": [int(c) for c in h.full_board]}


def test_style_counts_what_was_done():
    a = record([(0, "raise", 250), (1, "raise", 900), (0, "call", 0), (1, "raise", 900), (0, "call", 0),
                (1, "check", 0), (0, "raise", 1800), (1, "fold", 0)])
    b = record([(0, "call", 0), (1, "check", 0), (1, "check", 0), (0, "check", 0), (1, "check", 0), (0, "check", 0), (1, "raise", 300), (0, "call", 0)])
    c = record([(0, "raise", 1000), (1, "fold", 0)], stacks=(1000, 10000))
    m = {"records": [a, b, c]}
    button, blind = analyze.styles([(m, 0)]), analyze.styles([(m, 1)])
    got = lambda t, k: tuple(t[k][0][:2])  # noqa: E731
    assert got(button, "open") == (1, 2) and got(button, "limp") == (1, 2) and got(button, "open_size") == (2.5, 1)
    assert got(button, "s_shove") == (1, 1) and got(button, "btn_fold_3bet") == (0, 1)
    assert got(blind, "bb_3bet") == (1, 1) and got(blind, "bb_iso") == (0, 1) and got(blind, "s_call") == (0, 1)
    assert got(blind, "cbet") == (1, 1) and got(button, "fold_flop") == (0, 1) and got(blind, "fold_turn") == (1, 1)
    assert got(blind, "bet_river") == (1, 1) and got(blind, "bluff") == (1, 1) and got(button, "won_showdown") == (1, 1)
    value, half, n = analyze.share(button["open"])
    assert value == 0.5 and n == 2 and half > 0.5
    text = analyze.line(a, ("Alpha", "Beta"))
    assert "Alpha raises to 250; Beta raises to 900; Alpha calls 650" in text and "**turn** 3d (pot 3600): Beta checks; Alpha bets 1800; Beta folds" in text


def test_series_guess_is_cautious_with_few_matches(tmp_path):
    got = replays.load([download(tmp_path / "a.jsonl", [freezeout(i) for i in range(4)])], workers=1)
    pairs = [(m, 0) for m in got]
    rate, low, high, better = analyze.guess(pairs)
    raw = analyze.summary(pairs)["rate"]
    assert abs(rate - 0.5) < abs(raw - 0.5) and low < rate < high and (better > 0.5) == (rate > 0.5)
