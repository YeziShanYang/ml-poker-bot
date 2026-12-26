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

1. `train/sim.h` is the fitted engine in C++. `tests/test_native.py` requires the same frames as `b3/engine.py`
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

## Limits

- Two matches have been played on the platform, both with v3. The copies are weaker than the bots they copy: the copy of v2 loses to v3 as the
  real v2 does, but the copies of Talos and sawit-bot rest on 26 and 33 rounds.
- The policy knows only rule set 1.3. Its damage, frames and reaches are built in. After a rule change, refit
  `b3/engine.py` and `train/sim.h`, then train again.
- If the policy library cannot load, or fails, the bot plays v2's search for the rest of the match and logs `B3ERR`.

## What to try next

1. Review the new platform matches first, above all lost rounds with an even build.
2. Fight practice from a worse build: most of the training was on builds within 2.5 log-odds of each other.
3. Refit the bid model when a few hundred more matches are in, and check whether strong bots answer our bids.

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
```

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](../../LICENSE).
