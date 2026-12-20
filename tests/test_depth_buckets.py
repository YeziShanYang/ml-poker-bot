# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
"""Per effective-stack accounting in sim/match_risk.py: buckets, shoves and all-in calls, veto counts."""

from sim.match_risk import commits, depth_bucket, depth_summary, track_veto_counts


def h(seat, action, amount, phase="preflop"):
    return {"seat": seat, "action": action, "amount": amount, "phase": phase}


def test_depth_bucket_bounds():
    assert [depth_bucket(x) for x in (0.5, 9.99, 10, 19.9, 20, 39.9, 40, 300)] == \
        ["<10", "<10", "10-20", "10-20", "20-40", "20-40", ">40", ">40"]


def test_commits_follow_the_veto_classification():
    # seat 0 (500) shoves into seat 1 (1500), who calls: a shove for 0, an all-in call for 1
    hand = [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "raise", 500), h(1, "call", 490)]
    assert commits(hand, 0, [500, 1500]) == (1, 0)
    assert commits(hand, 1, [500, 1500]) == (0, 1)
    # seat 1 (500) re-raises all in over a small raise; seat 0 (1500) calls with chips behind
    hand = [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "raise", 30), h(1, "raise", 500),
            h(0, "call", 470)]
    assert commits(hand, 0, [1500, 500]) == (0, 1)
    assert commits(hand, 1, [1500, 500]) == (1, 0)
    # the covering seat bets exactly the short stack's remaining chips on the flop: a shove
    hand = [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "call", 5), h(1, "check", 0),
            h(1, "check", 0, "flop"), h(0, "raise", 290, "flop"), h(1, "fold", 0, "flop")]
    assert commits(hand, 0, [1000, 300]) == (1, 0)
    # a smaller bet and an ordinary call are neither
    hand = [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "call", 5), h(1, "check", 0),
            h(1, "raise", 100, "flop"), h(0, "call", 100, "flop")]
    assert commits(hand, 0, [1000, 300]) == (0, 0)
    assert commits(hand, 1, [1000, 300]) == (0, 0)


def test_depth_summary_buckets_net_and_veto_counts():
    records = [
        {"n": 1, "bb": 10, "start": [1000, 1000], "end": [1100, 900],
         "history": [h(0, "post_small_blind", 5), h(1, "post_big_blind", 10), h(0, "raise", 100), h(1, "call", 90),
                     h(1, "check", 0, "flop"), h(0, "raise", 100, "flop"), h(1, "fold", 0, "flop")]},
        {"n": 2, "bb": 100, "start": [1100, 900], "end": [200, 1800],  # 9 bb effective
         "history": [h(1, "post_small_blind", 50), h(0, "post_big_blind", 100), h(1, "raise", 900), h(0, "call", 800)]},
        {"n": 3, "bb": 100, "start": [200, 1800], "end": [0, 2000],
         "history": [h(0, "post_small_blind", 50), h(1, "post_big_blind", 100), h(0, "raise", 200), h(1, "call", 100)]},
    ]
    m = {"stacks": [0, 2000], "hand_records": records}
    d = depth_summary(m, 0, marks=[(0, 0), (1, 1), (3, 1)], final=(4, 1))
    b = d["buckets"]
    assert b[">40"] == {"hands": 1, "net": 100, "shoves": 0, "allin_calls": 0, "checked": 1, "vetoes": 1}
    assert b["<10"] == {"hands": 2, "net": -1100, "shoves": 1, "allin_calls": 1, "checked": 3, "vetoes": 0}
    assert b["10-20"]["hands"] == b["20-40"]["hands"] == 0
    assert d["bust"] == "<10"
    # the winner has no bust, and without veto snapshots (or misaligned ones) the veto counts are None
    d1 = depth_summary(m, 1)
    assert d1["bust"] is None and d1["buckets"]["<10"]["checked"] is None
    assert d1["buckets"]["<10"] == {"hands": 2, "net": 1100, "shoves": 1, "allin_calls": 1,
                                    "checked": None, "vetoes": None}
    assert depth_summary(m, 0, marks=[(0, 0)], final=(4, 1))["buckets"][">40"]["vetoes"] is None


def test_track_veto_counts_snapshots_before_each_hand():
    class Dummy:
        def __init__(self):
            self.stats = {"tournament_checked": 0, "tournament_vetoes": 0}
            self.seen = []

        def on_round_start(self, message):
            self.seen.append(message["round_number"])

    bot = Dummy()
    marks = track_veto_counts(bot)
    for n in (1, 2):
        getattr(bot, "on_round_start")({"round_number": n})  # as the harness calls hooks
        bot.stats["tournament_checked"] += 2
        bot.stats["tournament_vetoes"] += n - 1
    assert marks == [(0, 0), (2, 0)] and bot.seen == [1, 2]
    assert track_veto_counts(object()) == []
