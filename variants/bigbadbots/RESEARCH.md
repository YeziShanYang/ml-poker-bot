# Big Bad Bots: what the replays show and how v3 was built

Work of 25 December 2026, on rule set `bigbadbots-1.3` (engine 1.3.0), the newest one published.

## Data

`tools/fetch_replays.py` reads the match records the site serves without a login. Following
opponents from one of the bot's own matches reached 507 matches (1111 rounds) between about 75
bot names, 3 November to 24 December. The API is listed under `Disallow` in chipzen.ai's `robots.txt`, so
run the crawler sparingly; it waits 0.5 s between requests by default.

New practice matches can only be started from a logged-in account with an uploaded image: remote play
(`chipzen run-external`) does not take Big Bad Bots yet (SDK `DEV-MANUAL.md` section 10.9). So
v3 has been tested on recorded data and in the arena, not on the platform.

The engine still fits. Of the 1107 rounds `sim/fidelity.py` can replay, it reproduces 1083 (97.8%) on every row
and 1101 of the winners (99.5%).

## What wins

Records of the strongest bots with ten or more matches, and v2 (`YSFB`):

| bot | matches | rounds |
|---|---|---|
| Talos | 13-0 | 26 of 26 |
| ClipBot_Scrapper | 10-3 | 21 of 29 |
| UHbot_BBB | 9-3 | 18 of 25 |
| sawit-bot-v9 | 11-4 | 23 of 31 |
| ShadowBoxer | 72-27 | 153 of 214 |
| TheLibrarian | 84-35 | 177 of 262 |
| YSFB (v2) | 19-8 | 41 of 65 |

Talos and YSFB (v2) fight in opposite ways (share of free ticks, and counts per round; Talos over 26
rounds, YSFB over 65):

| | steps in | stands still | blocks | strikes that miss | HP dealt | HP taken |
|---|---|---|---|---|---|---|
| Talos | 68% | 18% | 0% | 4.1 | 189 | 54 |
| YSFB | 28% | 40% | 11% | 24.9 | 139 | 108 |

**Pressure.** Every strike in this game can be stepped out of while it winds up, unless there is a wall behind.
Walking forward costs nothing and takes that room away. v2 could not see this: its search stopped when an exchange
ended, at most 20 ticks ahead, and a hand-set number stood for everything after that.

**Speed.** Regressing recorded rounds on the two builds, with a skill term per bot, speed is worth 0.019 ± 0.004
log-odds a point over all 1097 decided rounds and 0.036 ± 0.010 between bots that win over 60%. No other attribute is
clearly above zero between strong bots. The faster fighter won 77% of 392 rounds with a gap of 35 or more. Fast bodies
win (viper 67% of 168 picks, wisp 60% of 218), slow ones lose (golem 33% of 165, anvil 30% of 53).

## The fight policy

A network with two hidden layers (192 and 128) reads 196 numbers and gives a probability for each of the ten inputs.
The inputs are what the server shows plus what one view leaves out: how long a hidden wind-up has lasted, what the opponent did on
its last three free ticks, and its habits over the match. It answers in about 0.05 ms, and the bot draws from the mix.

1. `bot/native/sim.h` is the fitted engine in C++. `tests/test_native.py` requires the same frames as `b3/engine.py`
   over 120 random rounds, and the same network inputs from the server's view as in training.
2. `train/imitate.cpp` fits the recorded bots' choices: one network on every bot, then one per bot. One match in eight
   is held out. Copies pick the recorded input's most likely class on held-out ticks 66% of the time for the
   all-bot network.
3. `train/ppo.cpp` starts from the all-bot network and plays matches on random builds: 45% against itself, 25%
   against earlier snapshots and 30% against copies, the ones it loses to more often. From a random start it
   learned not to fight (75% draws), so it starts from imitation and a draw costs both sides a little.
   Four in five matches are between builds rated within 2.5 log-odds of each other.

Training took about 14 + 3 + 30 + 28 minutes on four cores.

## Gear-up

`train/builds.cpp` plays the policy against itself on random builds and `train/fit_builds.py` fits a rating to
the results. On 56,000 rounds the rating's held-out log loss is 0.200 (coin 0.693, bodies alone 0.371). Speed is worth 0.22 log-odds
a point and reach 0.07; health, power and guard about 0.01. v2 had speed at 0.025, equal to reach and little more than power.
Fitted again on the later network, the numbers barely moved. The auction planner is unchanged and
now plans with this rating.

These values hold between two good fighters, which is where the build decides. The recorded rounds put speed
first too, but at a smaller size.

## Results

Full matches in the arena, gear-up included, on 60 seeds never used while building it, each played from both seats:

| v3 against | matches won | 95% interval |
|---|---|---|
| v2 (the uploaded bot's code) | 119 of 120 | 95.4 to 99.9 |
| the same policy with v2's gear-up | 64.6% of 120 | 55.7 to 72.6 |
| zoner, turtle, rusher (SDK starters) | 120 of 120 each | 96.9 to 100 |
| masher, blocker | 120 of 120 each | 96.9 to 100 |

Networks alone, on builds rated within 2.5 log-odds, 1600 matches each (standard error under 1 point):

| against the copy of | matches won | used in training |
|---|---|---|
| HUBot and its family | 99.6% | no |
| papercut | 100% | no |
| Not_so_Fast | 100% | no |
| Penumbra | 99.9% | no |
| YSFB | 99.9% | yes |
| Talos | 98.5% | yes |
| 0verthinker | 97.5% | yes |
| sawit-bot | 92.6% | yes |

The last training stage beat the one before it 55.2% to 44.8%, and that one beat its own predecessor 75.5% to 24.5%, so
more of the same training has little left to give. A player started from the final policy and trained for 34 million
decisions only to beat it won 56.6%, so there is some room to exploit it, but not much.

In the image at one CPU, without network and with a read-only disk, three full matches ran without an error or a decision over 250 ms.
The slowest answer was 76 ms (gear-up); the median fight answer was 0.05 ms.

## Version 4: bidding (26 December 2026)

v3's first two matches on the platform: it beat Entropy_V4-13 2-0 and lost to Talos 0-2. Replaying both through v3
gives the recorded input on every tick (1,513 of 1,513), so the uploaded bot runs as built.

**Why it lost to Talos.** The second lot was `spring` (speed +25). v3 bid 449 of its 696 credits, Talos bid all of its
660, and v3 ended with 695 unspent. The builds were then 22.0 against 23.7 by v3's own rating, about a 15% chance a
round between equal fighters. With `spring` they would have been about 29 against 17.

**The cause.** v3's model of the opponent's bids had one row for every part the opponent could use. Recorded bots bid far
more on parts that help them a lot. On half of 534 matches, which the new numbers never saw:

| What the part adds to the opponent's rating | v3 said our bid would win | It won | v4 says |
|---|---|---|---|
| 0 to 2 | 61.6% | 65.8% | 63.3% |
| 2 to 4 | 61.3% | 53.2% | 56.5% |
| over 4 | 61.8% | 45.6% | 45.6% |

**Changes.** The bid model has a row for each of these kinds of part, and the planner counts later parts as worth less to
the opponent (0.85 per lot), because its slots fill up.

| v4 against v3 | result |
|---|---|
| recorded gear-ups, matches not used for fitting | rated round chance +0.4 ± 0.7 points (552); against strong bots +1.3 ± 1.2 (151) |
| all recorded gear-ups | +0.7 ± 0.4 points (1068) |
| full matches in the arena, two sets of new seeds | 53.4% of 860 (50.0 to 56.7) |

The gain is small. Replaying the Talos auction, v4 bids 661 on `spring`, one more credit than Talos has, and wins it. That is
the match the change was made for, so it shows the leak is closed, not how often that will matter. A bidder that knew every bid in advance would reach 91% rated round chance where v3 has 82%.

Tried and left out: bidding for the chance of winning instead of the average rating (no difference), and valuing all later
lots at 70% (+3.4 ± 1.6 points against strong bots on the half used to choose it, +0.5 ± 1.5 on the other).

## Version 5: failures

v5 plays exactly as v4 when nothing goes wrong: the same bids in 552 recorded gear-ups and the same input on all 1,513 ticks of the
two platform matches. It changes what happens otherwise.

**On the platform so far.** The replays record how long each answer took. Over 1,513 ticks ours took 2 ms in the median and 31 ms at
most, of the 250 ms allowed, with no missed tick and no illegal answer. Engine 1.4.0, new on 26 December, changes nothing we use:
the fitted engine reproduces all 36 of its recorded rounds on every row.

**Found and fixed.** `tests/test_faults.py` sends damaged and unfamiliar messages; 14 of its first 25 cases fail on v4.

| Problem in v4 | Now |
|---|---|
| One value the policy did not know (a new special, a missing attribute) or one bad tick turned it off for the match, and v2's search played on | It plays on, treating a new special as used up; it is turned off after five failures in a row |
| The habit tracker and engine state ran unguarded before the policy: an error there meant `idle` on every tick | Each layer is guarded by itself, with a plain rule-based answer behind them all |
| No time limit on gear-up planning. At 5% of a core and a 1 s limit it missed the body choice, and the platform picks the first body | Planning stops at 40% of the limit, tries coarser steps, then a simple bid. Nothing missed at 3% of a core |
| A missing clock or config field left the match half set up | Every field has a default |
| Closing walls, which the protocol allows and rule set 1.3 does not use, would have been ignored | The policy sees the real room behind each fighter |
| A process joining mid-match kept empty tables | It sets up from the `reconnected` message |

**Looked at and fine.** The policy library runs the fault cases under the address and undefined-behaviour sanitizers without a report, and is
built for any x86-64 CPU. In 240 further arena matches there was no error line, illegal answer or exception. Opponents that stand
still, block, or act at random lose every match (28 each).

**In our own tools.** The arena loaded two versions of the bot as one when both had a `b3` package, so v4 first scored exactly 50.0% against
"v3" by playing itself. It now keeps them apart, and counts error lines in the log.

**Not covered.** A message the SDK itself cannot parse never reaches the bot, and the platform's default is played.

## Version 6: ways to lose

Work of 27 December 2026. The question: how could an opponent beat v5? `tools/weak_spots.py` runs its bidding on recorded and invented
auctions and fights out the builds it ends up with.

**What is not a problem.** Against copies of recorded bots it wins 99.6% of matches with the builds of 1,068 recorded auctions. Its body
is nearly the best of those offered (82.4% rated round chance; the best pick in hindsight gives 83.6%). Bidding all credits on the first
fast part, or always one credit more than we have, gains an equal fighter nothing. One that sees our bid before it answers gets to about even.

**What is.** Between equal fighters the build decides, and v5 fought badly in two ways that go together:

- *Sitting on a small deficit.* A player trained for 10 minutes only to beat it from the **worse** build won 39% of such matches
  (v5 in the same seat: 10%). 99% of the rounds v5 lost to it went to the clock, 11 HP behind on average, usually with the opponent
  against the wall.
- *That is how Talos plays now.* Since about 22 December it walks in whenever its opponent is free (5,847 of 5,847 ticks
  recorded on 25 and 26 December), steps back from wind-ups, takes a small lead and lets the time run. It won 12 of its 13 rounds that
  went to the clock. In both rounds v3 lost to it, v3 landed the first big hit (39 HP), was then walked into the corner by the
  faster body, and took 17 of 19 hits there. The old copy of Talos mixed both styles and took twice the damage the real one does.

**Training against it.** `ppo` now takes real pairs of builds (`--gears`) and can give its opponents the better one (`--behind`). Two
rounds of 25 minutes each, against every attacker so far, then a fresh attacker with the same recipe each time:

| fighter | a fresh attacker wins from the worse build |
|---|---|
| v5 | 39% |
| after one round | 34%: the first attacker fell to 2%, a new one found another way |
| after two rounds (v6) | 17% |

| matches won, builds as they come | v5 | v6 network |
|---|---|---|
| against v5's network | 66.1% | 75.5% |
| against the first attacker | 53.7% | 83.4% |
| against a player trained in Talos's new style | 62.7% | 75.7% |
| against the copy of the new Talos | 91.7% | 95.5% |
| against the attacker trained on v6 itself | 67.4% | 66.2% |

(66% is what two equal fighters score with these builds, which our bidding wins on average.)

**Looking ahead.** The network's second output scores a position, walls and time included. `native/look.h` uses it the way a chess engine
uses its evaluation: for each input it plays the next 12 ticks on, 24 times, in the fitted engine, and tilts the network's mix towards the inputs
that led to better positions. Both sides choose at once and wind-ups are hidden, so the answer stays a mix and hidden moves are drawn
from what the opponent would have started. It depends on the opponent model: assuming that everyone plays like us lost 15 to
20 points against copies of Talos. So it holds 15 opponents (`b3/foes.bin`: our fighters, the attackers, copies of recorded
bots) and weighs them by how well they explain the opponent's moves so far. Rounds won, with the real opponent always left out of the 15:

| opponent | gain over the v6 network alone |
|---|---|
| the attacker trained on it | +16 ± 4 |
| an older attacker | +13 ± 4 |
| itself | +6 ± 6 |
| the copy of the new Talos | +1 ± 2 (from 94%) |
| the copy of Penumbra | 0 (from 100%) |
| the player in Talos's new style | -4 ± 4, +4 ± 3 in a second run |

**Whole matches.** v6 beats v5 66.2% of 120 (57.4 to 74.1), gear-up included; v5's network is one of the 15, so this flatters the look-ahead a little.

**Time.** In the image at one CPU an answer takes 17 to 19 ms in the median and 33 ms at most, of 250. The look-ahead stops at 60 ms, and gives
way on a host that stalls: at 5% of a core no answer was late. Its simulator state is rebuilt from the server's view;
`train/look_check.cpp` compares it with the real one (5 differences in 119,593 ticks).

**Rust?** Asked and measured: the network, simulator and look-ahead are C++. The network takes 6.6 µs in C++ and 5.0 in Rust when built for any
CPU, and 3.5 in both when built for newer ones. The library now picks the faster build by itself.

## Version 7: a third round of training

Also 27 December 2026. v6 had not played on Chipzen yet. Same bidding and look-ahead, a new network and new opponent models.

- **Talos won all six rounds of the day's tournament**, in the style described above. The copy made from its 13 earlier rounds won 45% of these six, so it was far too
  weak. A new one, fitted to 19 rounds and starting from the player trained in that style, wins 94% of them (the real one 95% of the 19) and gives away 0.31 of a health bar (0.15).
- **Training**: 38 minutes on two cores, against the v6 attacker, all earlier ones and the new Talos.

| | v6 network | v7 network |
|---|---|---|
| a fresh attacker wins from the worse build | 17% | 11% (v7 itself from that seat: 7%) |
| won against v6's attacker, builds as they come | 66.2% | 73.1% |
| won against the new copy of Talos | 81.3% | 86.0% |
| won against v6's network | 66.8% | 68.4% |
| won against the older attackers | 73.6 to 83.4% | 73.5 to 86.5% |

What the fresh attacker still wins goes to the clock in 95% of cases, 9 HP ahead.

**Whole matches.** With look-ahead and gear-up on both sides v7 won 54.2% of 120 matches against v6 (45.3 to 62.8), which alone proves nothing. The two networks
over 18,000 matches, every pair of builds from both seats: 51.5% ± 0.4 for v7. The gain is in the matches against attackers and Talos, not head to head.

## After version 7: tuning the look-ahead (27 December 2026)

Nothing here is in the bot. Two tools are new: `train/gain.cpp` plays every input on to the end of the round at sampled decisions and says how many points of
winning chance a look-ahead setting adds to each, and `train/duel.cpp` plays whole rounds with two settings.

- **The look-ahead earns its time**: +0.26 ± 0.03 points a decision over 15,019 decisions, against ten opponents that were left out of its models.
- **A score trained on who won**, in place of the network's discounted one, predicts winners better (log loss 0.325 against 0.339) and
  changes nothing in the look-ahead (-0.02 ± 0.03).
- **More looks, or looking further than 12 ticks**: no gain seen. Looking only 8 ticks ahead is worse (-0.11 ± 0.06).
- **Trusting the look-ahead more** (`heat` 0.02 for 0.07) is unsettled. At single decisions it gains +0.50 against +0.26 and is no worse against any of the ten.
  In whole rounds, all with the opponent left out of the models:

| opponent | 0.02 less 0.07, rounds won |
|---|---|
| v7's attacker | +3.6 ± 4.6, and -2.3 ± 6.6 before |
| the player in Talos's style | +0.8 ± 2.7 |
| v6's attacker | +10.2 ± 3.8 |
| the copy of the new Talos | +1.4 ± 3.5 |
| the same bot with 0.07 | -1.6 ± 5.8 |

The rule set before the longer test was a pooled gain of two standard errors. It came to 1.8 to 2.0, depending on the weights, and 68 whole matches against v7 gave
47% (36 to 59). So v7 keeps 0.07. A duel with v7 itself among the models had given 61%: with the exact opponent in hand, trusting it more is bound to look good.

## Version 8: today's strong bots, and attackers again (28 December 2026)

**The first matches of v7** on the platform, both on 28 December: 2–1 against ClipBot_Scrapper, then 0–2 against bad16.

- No late answers (2 to 70 ms of 250), no violations, and the recorded inputs are what the bot chooses. The engine still fits: 31 new matches, HP wrong in 0.3% of rows.
- **The bad16 match was lost at the auction.** Its wisp has 70 speed and won the spring (+25) with 471 credits; we had 470 and bid 419. Of the four bodies we
  were offered none has more than 40 speed. Fighting at 40 against 95, v7 wins 0.3% of matches with that build; with a bastion, also on offer, it would be 9%.
- Talos lost 0–2 to TheNutCracker, its first loss in 23 matches here. sawit-bot-v12 won eight of nine rounds.

**The copies were too lively.** The real Talos steps back from 81% of wind-ups and our copy from 61%, because a fitted copy draws from a spread of inputs where the bot has
one. Doubling the copy's log-odds brings it to 69 to 72% and makes it harder to beat (v7: 79% of rounds against 86%). New copies of bad16, TheNutCracker,
sawit-bot-v12 and Blitz are sharpened the same way.

**Training**, 85 minutes in three stages, each started from the last:

1. Against the new copies. Better against them, worse against two attackers that had been left out.
2. All opponents. Better nearly everywhere, but a fresh attacker won 16.6% ± 1.9 from the worse build, against 11.1% ± 1.6 for one trained the same way against v7.
3. That attacker added, and the old sawit copy.

| matches won, 200 recorded pairs of builds, no look-ahead | v7 | v8 |
|---|---|---|
| sharpened Talos (a still sharper one, not trained on) | 79.0% (79.3%) | 83.2% (84.3%) |
| sharpened bad16 | 78.3% | 84.9% |
| TheNutCracker, Blitz | 86.0%, 87.4% | 89.5%, 89.3% |
| sawit-bot-v12, sawit-bot-v9 | 79.2%, 82.8% | 81.0%, 82.6% |
| v7's attacker, v6's attacker | 69.8%, 73.0% | 83.3%, 78.2% |
| v7 itself | 67.6% | 69.4% |
| all 15 opponents | | +3.0 ± 0.5 |
| a fresh attacker wins from the worse build | 11.1% | 7.7% and 8.2% (two, ± 1.4) |

With the look-ahead on, against four opponents not among its models: 91.0% of rounds against 87.5%, +3.5 ± 4.0 over 72 pairs of rounds.
Weak evidence: too few rounds, v8 was trained against three of the four, and the fourth is a sharper version of a copy it knows.
Whole matches against v7, bidding and look-ahead included: 60.2% of 44 (45.5 to 73.3).

**A new build rating did not help.** Over 75,000 rounds against the new copies the rating is three times too steep and values guard and power, next to speed, three to four times too low.
Held-out loss falls from 0.383 to 0.347 with one table for our builds and one for theirs. But bidding with these tables in 198 recorded gear-ups changed 89 builds and won
+0.3 ± 0.9 points of matches. The bidding is unchanged.

## 29 December 2026: no new version

**Matches.** 5–1 in challenges, one against Blitz and five against Blitz-v2, all still played by v7 (99.8–100% of its inputs are v7's choice, 86–98% v8's).
No violations; the engine replays all 52 rounds of the day's 25 new matches exactly. Our bot was not in that day's tournament. bad17 beat Talos 2–0 there.

- **The loss** was a slow body again: a mantis at speed 40 against a viper at 85, with only slow bodies on offer. We bid all 312 credits left for the spring;
  Blitz-v2 had 438 and bid 313. It often bids one more than we have left, so whoever holds more credits gets the part.

**Four things tried, none kept:**

- **Taking brawlers more often.** With each offered body forced in turn through 736 recorded gear-ups, the brawler wins 88% of matches, as much as a viper or a kite,
  and more than the mantis (76%) and the scrapper (64%) that v8 prefers. A correction to that effect gained 1.8 ± 0.4 points against copies of recorded bots on
  those gear-ups. On 462 from November, not used to set it, it gained 0.4 ± 0.3 against the copies and lost 0.8 ± 0.4 against our strongest networks and the sawit copy.
- **40 more minutes of training** with those builds added and v8's own attackers among the opponents: +0.1 ± 0.2 points over 15 opponents. This recipe has stopped paying.
- **Bidding to deny** at half or one and a half times the present weight: at most +0.3 ± 0.2. None at all, or picking bodies by a fixed order, is worse against strong networks
  (-1.3 ± 0.4, -0.6 ± 0.4).
- **`heat` 0.02 for 0.07**: +2.3 ± 1.8 rounds in 100 over 257 new pairs, against four opponents left out of the models. With the earlier rounds that is
  +2.6 ± 1.2, about 2.1 standard errors. The bar set beforehand was 2.5, so v8 keeps 0.07.

## 30 December 2026: version 8's first matches, no new version

**Matches.** 2–1, all in the tournament: 2–0 against lil-bbb, 2–0 against Entropy_V4-13, then 0–2 against TheNutCracker, which won the tournament.
The bot is a new upload, and 98 to 100% of its inputs are version 8's choice (30 to 86% version 7's). No violations and no missed ticks; the slowest reply took 84 ms.
The engine replays all 17 new matches exactly.

- **The loss** was viper against viper, speed 60 against 80. The first lot was the sprinter. Both had 660 credits; we bid 506, it bid 542. After that nothing
  worth much came up, and we ended with 474 credits unspent. Both rounds went the full 600 ticks with us near the wall 72% of the time.
- Our bid was the plan's best: 1.99 for 506 against 1.24 for all 660, because the plan expects later lots to be worth having. TheNutCracker bids
  about 80% of its credits on speed legs early, as Talos does; most bots bid 25 to 65%.

**Three things tried, none kept:**

- **Bids forecast by how late the lot is.** The bidder uses one table of bids for all six lots, but bots bid less on later ones. A table for each pair of lots, with strong
  bots counted three times, forecasts the bids of the other half of the matches better (0.1175 against 0.1230 squared error; strong bots 0.1088 against 0.1266).
  The builds it buys win no more: +0.4 ± 0.4 against copies and -0.3 ± 0.6 against strong networks on matches not used to set it, +0.0 ± 0.2 and +0.1 ± 0.3 on November's.
- **The brawler above the mantis and the scrapper**, and nothing else changed. Body choice is a fixed order, since a body's value does not depend on what else is on offer:
  wisp, viper, kite, mantis, scrapper, brawler, warden, golem, bastion, anvil. On December's gear-ups the change gains 16 to 42 points where it applies against copies and 4 to 9
  against strong networks. On November's 462, not used to choose it, it gains 0.6 ± 0.4 in all against copies and loses 0.6 ± 0.4 against strong networks: nothing.
- **`heat` 0.02 for 0.07**: +1.9 ± 1.4 rounds in 100 over 399 new pairs. With all earlier rounds that is +2.3 ± 0.9, or 2.49 standard errors against the bar of 2.5 set on
  29 December. One of today's runs had no spread at all, so the true error is a little larger. Version 8 keeps 0.07.

**The gear rating fits strong networks, not ladder bots.** Final builds of 198 gear-ups with every body forced: against our strongest networks the chance to win follows the
rating almost exactly for every body (brawler 44% for 35% is the worst miss). Against copies of ladder bots the rating counts for a third as much and the brawler wins 87% where the
rating says 60%. In 615 real matches, with each bot's strength fitted too, the same order shows, within wide errors: viper, brawler and kite do better than rated, golem, bastion and warden worse.

## 31 December 2026: poison the bot did not notice

One match on the platform: lost 1-2 to Velvet_Fist4 (tournament of 14:04). Talos won the tournament against happy-new-year, a new bot that beat bad17, Dex and Blitz-v2 2-0 each.

- **The loss.** All four bodies on offer were slow (golem, bastion, brawler, warden). The first lot was `reflex`, 15 speed. We bid 360 of 640 credits and Velvet_Fist4 all of its 470;
  471 would have been certain to win. Nothing else worth much came up and 639 credits stayed unspent. The rounds were close (one lost by 12 health), with us near the wall 43 to 65% of the time.
- No missed ticks, no violations, 45 ms at the slowest.

**Two faults found in the simulator, both fixed:**

- **Poison.** Venom costs 39 health over the 39 ticks after its hit, and the view does not show it, so the bot works out when it was hit. It only looked for a stunned target. A target in the
  middle of its own move is hit without being stunned: 35 of 96 hits in test fights went unnoticed, by the network and by the look-ahead, for our own viper as well. Now 324 of 332 are
  noticed and none is imagined. In match-ups with a viper the network alone wins 50.2% ± 0.1 of 53,000 rounds against itself without the fix. The look-ahead's forecasts now
  go wrong in 30 of 181,751 checked ticks, before in 220 of 179,680.
- **Movement in seat order.** Two recorded rounds, kite against viper, disagreed with the engine. The platform moves seat 0 first, so its dash covers the gap as it was before seat 1's step.
  With that rule 115 of 116 recorded dashes fit, and 1,362 of all 1,383 recorded rounds replay exactly. The look-ahead now knows which seat it has: the one that starts on the left is seat 0.

**Do we hold on to credits too long?** Two losses in two days came after a lost bid on speed and 474 and 639 credits unspent. Counting payments at 80, 60 and 30% of their size makes the
bot bid higher and leaves fewer credits (192 on average, then 164, 129 and 86). The builds win less: -0.3 ± 0.4, -0.9 ± 0.5 and -3.1 ± 0.6 matches in 100 against copies over the 808 gear-ups since
5 December. The plan's prices stay.

**Copies of the strong bots**, made from their recorded rounds: the bot (network alone) wins 90% of matches against Velvet_Fist4's (41 rounds), 92% against Talos's (66), 89% against
TheNutCracker's and 86% against happy-new-year's, which rests on only 8 rounds.

**Version 9** is version 8 with the two fixes; the network and its settings are the same. Its image passes the finished-package check and wins its test matches with 1 CPU
and with 0.05, without a late, missed or illegal input. `heat` 0.02 was not tried again: settling it takes about 1,500 more pairs, two hours of this machine.

## 1 January 2027: lost on a coin flip, no new version

Two matches, both by version 8. Beat Entropy_V4-13s 2-0. Lost the tournament's first match to HUBot_Bruiser: five rounds without a single hit, 0-0, and the platform's coin went
its way. Aspirante-v7 won the tournament: a coin flip against Velvet_Fist4 after 1-1 in rounds, then 2-0 against HUBot_Bruiser and 2-0 against Talos, every round on time.
No missed ticks, no violations, 91 ms at the slowest. SDK 0.11.0 is out; the bot passes its checks unchanged. 1,454 of 1,476 recorded rounds replay exactly.

**The deadlock.** Both had a viper, speed 75 against 72. Both walked into each other for 600 ticks. A fighter that fast sees a wind-up a tick later and steps out of reach, so all 14 of our attacks
missed and none was punished. In real fights since 5 December an attack begun at contact distance against a free, fast Talos, Velvet_Fist4, TheNutCracker, bad16 or us lands 0 to 5% of the time.
Three coin flips are on record, all between viper mirrors of strong bots. Of 1,162 recorded or planned match-ups, 105 (9%) leave at least a quarter of the rounds without a hit; viper mirrors 28% of rounds.

**It can be broken.** A network trained for 8 minutes only on such builds, with a draw as bad as a loss (`--draw -1`), against four copies, wins 65 to 99% of rounds with today's builds against copies it
never met, where version 8 draws 70 to 95%. Its main weapon is the high kick, begun in contact: slow, but long enough to hit an opponent that
has stepped back two steps and stopped. Most of our own strong networks do not fall for it (12 to 45%).

Three ways to use that, none good enough to ship:

- **Train the whole network on** (22 minutes, more deadlocks among the builds, draws at -0.6): +0.2 ± 0.3 matches in 100 against copies it never met, -0.6 ± 0.3 against our strong networks,
  and the deadlock itself stayed.
- **A second network for such builds**, trained 12 minutes more against our strong networks too. In builds it had not seen that tend to deadlock, draws fall from 19 to 7% of rounds. As whole matches: +0.8 ± 0.5.
- **The second network only after a round without a hit**, when a coin flip threatens. Coin flips fall from 9.0 to 2.6% of these matches. The first run gave +0.9 ± 0.4 and passed the bar set for it,
  but that error counted the same builds against eight opponents as separate. Again with new seeds, grouped by build: +1.1 ± 0.7 (copies +1.7 ± 0.9, our own networks +0.5 ± 0.7). Not proven, and it
  concerns about 15% of match-ups.

## 2 January 2027: the slower build again, no new version

Two matches in the tournament of 14:00 UTC, both by version 8 (the bot id has not changed). Beat Velvet_Fist4 2-0, with a kite at speed 70 against a brawler at 40. Lost to HUBot_Bruiser 0-2, with a
viper at 60 against a wisp at 85. TheNutCracker beat HUBot_Bruiser 2-1 in the final. No missed ticks, no violations, 72 ms at the slowest. All of the day's new rounds replay exactly
(1,478 of 1,500 on record; the 22 others are old). SDK 0.11.1 changes only bots hosted outside the platform.

- **The loss.** We were near the wall about 65% of the time and lost both rounds on time. We paid 210 for `targeting`, then bid all 450 left for `reflex`; HUBot_Bruiser bid 451.
  That is its habit, and that of Talos, TheNutCracker and our own bot: one more than the other side has left. 392 of our credits were never used.
- **The build decides.** In our 18 matches since 20 December (three versions of the bot) we won 6 of 6 with the better build by our rating, 2.5 of 3 with an even one and 3 of 9 with the worse one.
  Talos had the worse build in 8 of its 36 matches, we in 9 of 18.
- **Bad offers explain most of that.** Our bidder was put into every seat of 912 recorded gear-ups since 5 December, against the bids really made there. Its builds rate 4.7 better than its opponent's on average.
  In our own 18 seats it gets only +0.8, and the bot really got +0.1. In Talos's seats it gets +3.3, Talos itself +2.6. Two cautions: the rating is the one our bidder aims at,
  and recorded opponents do not answer its bids.

**`heat` 0.02 against 0.07, settled: it stays at 0.07.** The setting was ahead by 2.3 ± 0.9 rounds in 100. The rule, set before the new run: ship it if old and new pairs together reach 2.5 standard errors.
602 new pairs in 12 runs against six opponents gave +0.6 ± 1.2; together +1.7 ± 0.7, or 2.3 standard errors. If there is a gain it is small. Running it again until it passes would prove nothing.

## Limits

- v8 has played eight matches on the platform, 30 December to 2 January, and won four. v9 has played none yet. The copies are weaker than the bots they copy: the copy of v2 loses to v3 as the
  real v2 does, but the copies of Talos and sawit-bot rest on 26 and 33 rounds.
- The policy knows only rule set 1.3. Its damage, frames and reaches are built in. After a rule change, refit
  `b3/engine.py` and `bot/native/sim.h`, then train again.
- If the policy library cannot load, or fails, the bot plays v2's search for the rest of the match and logs `B3ERR`.

## What to try next

1. Review the new platform matches first, above all lost rounds with an even build and rounds that went to the clock.
   More training of the same kind no longer helps; most platform losses since v7 came from a much slower build (2 January: the offers were poor, the bidding was not clearly at fault).
   When every body on offer is slow, compare whole match-ups (a high-guard body did better against a fast one than the rating says).
2. Deadlocks (1 January): measure the second network after a round without a hit on more builds, at least 300 pairs, with the look-ahead on. It needs about +1 in 100 with an error under 0.4.
   Training it against Aspirante-v7 and HUBot_Bruiser once they have more rounds on record would make it count against real bots. Group the error by build.
3. Attack the bot with its look-ahead on, train against that attacker, attack again.
4. Copy Aspirante-v7, which won the tournament of 1 January (11 rounds on record). Train against the new copy of TheNutCracker (34 rounds, sharpened): v8 wins 82% of rounds against it over 200 gear-ups, and 90% against the older copy.
   Copy happy-new-year again when it has played more: today's copy rests on 8 rounds.
5. Credits left over: 392 and 639 unspent in two recent losses. See whether paying more for the one part that gives speed, when every body on offer is slow, wins whole matches.
6. Fit the gear rating to a mix of ladder copies and strong networks. Today's fits strong networks only, but moving one body by hand did not help.
7. Refit the bid model when a few hundred more matches are in, and check whether strong bots answer our bids.

## Running it again

From `variants/bigbadbots/`, with `g++`:

```sh
python tools/fetch_replays.py --out data/replays --seed-match <match id>
python train/export.py data/replays > rounds.txt
for x in imitate ppo versus builds; do g++ -O3 -march=native -std=c++17 -pthread -o $x train/$x.cpp; done
./imitate rounds.txt all.bin 6 0.001
./imitate rounds.txt talos.bin 12 0.0006 --init all.bin --bot Talos      # one per opponent
mkdir run && ./ppo run 30 --init all.bin --gamma 0.999 --dense 0.2 --foe talos.bin --foe ...
./versus 800 1 run/net.bin talos.bin ...                                 # win rates
./builds 40 1 run/net.bin > builds.txt && python train/fit_builds.py builds.txt   # needs numpy
cp run/net.bin bot/b3/fight.bin && bot/native/build.sh

# what a look-ahead setting is worth: single decisions, then whole rounds
for x in gain duel; do g++ -O3 -march=native -std=c++17 -pthread -o $x train/$x.cpp; done
./gain bot/b3/fight.bin gears.txt 300 10 1 "24,12,0.07;24,12,0.02" attack/net.bin -- foes/*.bin
./duel bot/b3/fight.bin gears.txt 1800 1 0.02 0.07 attack/net.bin foes/*.bin

# ways to lose: weak builds, then an attacker, how it wins, and training against it
for x in matchups losses; do g++ -O3 -march=native -std=c++17 -pthread -o $x train/$x.cpp; done
python tools/weak_spots.py --matchups ./matchups --foe equal=bot/b3/fight.bin --gears gears.txt
python train/pack_foes.py --unpack bot/b3/foes.bin foes      # the opponents so far
mkdir attack && ./ppo attack 10 --init foes/2.bin --ent 0.02 --foe-share 1 --behind 1 --gears gears.txt --foe bot/b3/fight.bin
./losses bot/b3/fight.bin attack/net.bin gears.txt 4000
./ppo run 25 --init bot/b3/fight.bin --gamma 0.9995 --dense 0.1 --foe-share 0.5 --gears gears.txt --foe attack/net.bin --foe foes/0.bin --foe ...
python train/pack_foes.py bot/b3/foes.bin run/net.bin attack/net.bin foes/*.bin
```

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](../../LICENSE).
