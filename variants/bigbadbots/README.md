# Big Bad Bots

A bot for [Big Bad Bots](https://chipzen.ai/games/bigbadbots) (game type `bigbadbots`), the
robot-fighting game on Chipzen. Despite the platform, it is not a poker variant. Two bots each
buy a fighter body from a private offer, bid in six sealed-bid auctions for parts, fit the parts,
and then fight a best-of-three on a one-dimensional arena at ten ticks a second, both choosing
an action on every tick at the same moment. The rules are in the SDK's
[game state protocol](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/protocol/BIGBADBOTS-GAME-STATE-PROTOCOL.md)
and [rule-set notes](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/RULESETS.md).

## Approach

The platform's engine is private, but its replays are public. `GET /api/matches/{id}/replay_log`
needs no login and records every tick of both fighters (position, HP, stamina, action, phase,
the raw input) and every hit. The engine in `bot/b3/engine.py` was fitted to about 200 of those
replays (rule set `bigbadbots-1.3`, engine 1.3.0). On all 507 replays fetched by 25 December 2026 it
reproduces 1083 of 1107 rounds on every row, and 1101 of the round winners.

Version 3 fights with a policy trained in that engine: a small network that plays each tick, taught
by self-play and by matches against copies of the recorded bots. Its gear-up buys what wins rounds
for that policy, which is mostly speed. [RESEARCH.md](RESEARCH.md) has the findings from the replays,
the training and the results. Version 4 bids better for the parts opponents want most. Version 2, which searched each exchange at play time, is kept in
`field/b3v2/` as an opponent, and its search is the fallback if the policy cannot run.

## Layout

```
bot/
  bot.py            the BigBadBotsBot subclass, gear-up glue, match-start and match-end logs
  b3/policy.py      the trained fight policy: server view in, a mix over the ten inputs out
  b3/fight.bin      its weights
  b3/foes.bin       15 opponent models for the look-ahead
  native/           the C++ library: network, what it reads from the view, the engine, the look-ahead (look.h)
  b3/fight.py       the per-tick decision: the policy, or v2's search without it
  b3/engine.py      the fitted fight engine (standard library only, so it ships in the image)
  b3/search.py      state rebuild from the masked view, rollouts and their evaluation
  b3/gearup.py      build rating, body choice, auction bidding, exhaustive fitting
  b3/tracker.py     what the bot measures during a match (opponent wind-ups, habits, counter-strikes)
  b3/solver.py      regret matching+ for zero-sum matrix games
  b3/tables.py      the match's rule set, with fallbacks
  Dockerfile        the SDK starter's image, compiling bot.py and b3/ with Cython
  log_cap.py        the platform's log-cap wrapper, copied unchanged from the SDK starter
train/              imitation of recorded bots, self-play training, attackers, build ratings
sim/                the arena: gear-up, masked views, matches, win rates, replay fidelity
field/              arena opponents: SDK starters, baselines, b3 v1 and v2, copies of platform bots
tools/              a match server for the finished image, replay crawler, ways to lose (weak_spots.py), frame measurements, clone profiles, gear-up and live-decision replays,
                    attribute values in self-play
tests/              pytest suite
data/               crawled replays (not tracked)
```

## The fitted engine

`b3/engine.py` lists each rule with the number of recorded events it reproduces. In short:

- Damage is `base x 2.3 x (1 + power/100) x (1 - guard/350) x repeat factor`, where the repeat
  factor drops by 0.15 for each consecutive use of the same move, down to 0.55. This matches
  all 7617 recorded hits to the cent. Blocks chip 40% of that, and the `tactical` part adds 10
  points for the attacker. Throws go through blocks.
- Frames are fixed per move (punch 2 startup rows, low kick 3, throw 3, uppercut 4, high kick
  5) except recovery, which loses a row per 22 points of speed. A move lands if the distance
  on its first active row, after that tick's movement, is within its reach. Two moves active on
  the same tick both land.
- Stamina regenerates at `max_stamina/100` a tick standing still, half that while stepping,
  and drains 0.3 a tick while blocking. Hits and blocks drain it further. Running out from a
  hit dazes the fighter for 14 rows, at most once per 150 ticks.
- `sim/rules.py` has the 1.3 bodies and parts, solved from the recorded builds (all 462 seats
  reproduce). Body costs follow from the credits each seat had left.

The remaining divergences are float ties at an exact reach boundary. In those cases the
outcome depends on the start jitter, which the replay only gives to 0.01.

## How it plays

### Gear-up

A build's rating is its log-odds of winning a round, fitted to 56,000 rounds of the fight policy
against itself on random builds (`train/fit_builds.py`): linear and quadratic in the attributes,
plus a number for each body's special. Speed is worth 0.22 a point, reach 0.07, and the rest 0.02
or less. Version 2 had speed at 0.025. Fitting is exhaustive.

Credits left after the auction are worth nothing, so the bidder plans the lots still to come
(`AuctionPlan` in `b3/gearup.py`). It values them by dynamic programming over its credits and
which of its slots are still empty. Each future lot is drawn from the parts not yet shown,
since an auction is six of the 24 parts with none repeated. A lot is worth what it adds to the bot's build,
and also what it would add to the opponent's when the opponent would otherwise win it. The
opponent's bid is modelled as a multiple of its credits per lot left. The prior is the
platform's own distribution of that multiple (deciles of 2765 recorded bids, median 1.4 on a
part the bidder can use), and each bid the opponent makes in the match is added with a
log-normal spread. Each offered body is rated with its planned auction.

`tools/auction_replay.py` replays the recorded gear-ups with the bot in one seat and the recorded
bids in the other. On 252 of them the bot's build ends up ahead by 6.3 log-odds on average and is ahead in
84%; with v2's ratings it is 5.3 and 78%, scored by the current ratings.

### Fight

`b3/policy.py` passes each fight state to the network, which answers with a probability for every
input. `native/look.h` then plays the next 12 ticks on for every input, 24 times, against the opponent models that
explain this opponent best, and tilts the mix towards what turned out better; the bot draws one input from it. What the network reads is in `native/observe.h`, and training uses the
same file. Playing the mix as trained beat sharper versions of it.

### The search behind it (version 2)

This plays only when the policy cannot be loaded or fails (`B3ERR` in the log). What stands behind it is in
[RESEARCH.md](RESEARCH.md#version-5-failures).

Each tick falls into one of four cases.

1. My fighter is busy. The server ignores the answer, so the bot sends `idle`.
2. Both fighters are free. Both choose at once, so the tick is a zero-sum matrix game over the
   two fighters' inputs. Each cell is a rollout. Both inputs play on the first tick, and after
   that both fighters follow a reactive rule: punish a stuck opponent with the best move that
   lands in time, step out of (or, when cornered or too slow, block) a hidden wind-up. The
   rollout ends when both are free again. Regret matching+ solves the matrix, and the bot shifts
   from the equilibrium toward a best response to the opponent's observed habits, up to 75% of
   the time.
3. The opponent is winding up a hidden move, which shows only as `attack` until after it hits.
   The bot builds one engine state per move it could be, weighted by the opponent's own
   wind-ups at this distance, minus moves it cannot afford or whose startup has run out. It
   plays the answer with the best expected rollout. Wind-ups are counted in bands at each
   basic strike's reach (1.0, 1.12 and 1.2 times strike range, then 1.6). On recorded
   matches, fighters mostly start the strike that reaches from where they stand: 80-86%
   punches inside punch reach, 71-77% low kicks out to the low kick's reach. Counted this
   way, the top guess on 20,665 recorded wind-ups is right 73.2% of the time, against 55.6%
   with one bucket out to the longest reach.
4. The opponent is busy with a move the bot can see (recovery, hitstun, a daze). The bot plays
   the best rollout against it.

A rollout ends in a score in hit points. It counts damage dealt minus taken, 60 for a round
won or lost, the value of stamina (more below 16, where a daze threatens) and spacing. Being
pressed against a wall counts against a fighter, and standing beyond its own reach costs the
bot a little, so it does not wait out a 0-0 time-out.

Some value outlasts the rollout, and the score counts it too:

- Venom still to tick counts as damage. The view does not show venom, so the bot notes when a
  venom strike lands clean.
- An unspent quick charge (from blink or frenzy) is worth 12. A charged strike starts in one
  row, too fast to answer. In the recorded matches a high kick or uppercut started with a
  charge netted 25 to 27 HP more than one started normally, and a punch about 4 more. At 12 the
  bot keeps the charge for a heavy strike. In mirror matches with both seats on wisp, the bot
  that valued charges won 33 of 40 against the one that did not. On brawler it won 18 of 40.
- A running buff is worth the damage its power and guard bonuses change at the recorded
  average rate of 0.46 HP per fighter per tick. Mirror matches could not tell this apart from
  noise (25 of 40 on scrapper, 19 of 40 on golem).

The reactive rule assumes the opponent steps away from or blocks the bot's hidden wind-ups,
and many bots strike at them instead. Recorded 1.3 bots struck at a hidden wind-up in reach on 18% of
first views and on 4 to 5% of later ones. The tracker counts how often this opponent strikes,
for each view of the bot's wind-up (first, second, third, fourth or later) and for whether
its strike would reach. Once it has struck, each rollout of a wind-up branches on every
view. In one branch the opponent strikes at the rate it has shown, with its fastest move that
reaches, and in the other it follows the reactive rule. The rate starts at zero, so against
an opponent that never strikes the bot plays as before. An earlier version branched only on
the opponent's first answer (strike, step out, block, wait or step in), with the recorded
bots' spread of answers as its prior. Its variants won 35% to 43% of 120 head-to-head games
against the version that assumed no strikes, and 41% when the answers were learned from zero.
The per-view version won 52.5%.

A decision stops adding options to its search once it has used 40% of the 250 ms deadline.
The slowest fight decision takes about 56 ms on one laptop core.

The engine's rules make defence strong. Moves resolve after movement, so a fighter that sees a
wind-up and steps back twice escapes a punch unless it is slow or cornered. Hits come from
punishing recovery, from walls, and from opponents that do not react. The recorded matches
agree: whiffs outnumber hits more than two to one.

### The server's view

The server shows each fighter on the row it plays next. That row is the head of its queue, or
nothing when the queue is empty and its input on the coming tick will be taken. An opponent's
move with n startup rows therefore shows as `attack` for n - 1 views, and for one more (its
first active row) under the 1.3 reveal rule. `frames_left` counts the rows the fighter has
left until it is free, across all its remaining phases, and the count is the same for both
seats. The SDK's conformance fixtures (`chipzen/fixtures/bigbadbots/act.json`) show this.
There, a kick_low reads startup 7, then active 5, then recovery 4 down to 1. The bot splits
the count into phases with the move's active and recovery lengths. It still measures a
constant offset, from its own move starts and from the opponent's last recovery row, and
expects 0.

The protocol does not spell this out. `tools/replay_decisions.py` replays one of the bot's
platform matches with the recorded inputs and asks the bot for its answer on every tick,
seeded with the real match id. Over the bot's six platform matches, the code that played each
one gives the answer it sent on 7715 of 7718 ticks. The other three are ties where the
distance equals a strike's reach to the view's 0.001. The record rounds x to 0.01, so a
round's start is known only to within 0.005, and those dropped digits decide whether the
strike lands. With `--fit-start` the tool tries the starts the record allows for each round,
and all 7718 ticks agree.

Until commit 294f396 the bot read `frames_left` as the rows left in the shown phase. At its own
move starts the count includes the active and recovery rows, so it measured an offset of 3 or
more. It then loaded the opponent's recovery that many rows short and passed up punishes. In
the arena the fix made little difference. The fixed bot beat the deployed one in 51.2% of 120
games (42.4 to 60.0). With the row just played, as the arena first had it, the replays agreed on about 60% of
ticks.

## Arena

`sim/` plays full matches between bots. That covers gear-up with private offers and the
sealed-bid auction, then the fight on the fitted engine, with each bot seeing the masked view
the server sends. Every seed is played twice with the seats swapped. Run from `variants/bigbadbots/`:

```sh
../../.venv/bin/python -m sim.arena b3 librarian zoner turtle --seeds 20 --workers 4
../../.venv/bin/python -m sim.arena librarian shadowboxer nobrakes --round-robin
../../.venv/bin/python -m sim.fidelity          # replay recorded rounds through the engine
```

The field:

- `rusher`, `zoner` and `turtle`: the SDK's starter bots, unchanged.
- `idler`, `random`, `masher` and `blocker`: baselines.
- `b3v1`: the first version of this bot, which priced exchanges by hand instead of by rollout.
- `librarian`, `shadowboxer`, `nobrakes` and `overthinker`: copies of platform bots. Each one
  plays what the real bot chose in the same situation in its replays (`field/clone.py`), with
  the situation read from the same view the copy gets in the arena. On held-out matches the
  copy's choice matches the real bot's 58% to 71% of the time. Among
  themselves the copies rank in the same order as the real bots' platform records, but they
  lose to `zoner`, so they are weaker than the bots they copy. Build the profiles with
  `tools/clone_profile.py <name>` after crawling replays with `tools/fetch_replays.py`.

Results of v3 and v4 are in [RESEARCH.md](RESEARCH.md).

Results from before the arena showed the next row are not comparable, because both sides then
read the fight a row late.

v1 had won 20% against `zoner` and 54% against `masher`. The arena runs the same engine the
bot searches with, which flatters it to the degree that engine differs from the platform's.
The fidelity check bounds that difference.

## Logs

The platform keeps a per-match log (up to 3000 lines). The bot writes two lines per match:

- `B3CFG {...}` at match start: the full `game_config`, with the move, body and part tables.
  `sim.arena --rules` reads such a line.
- `B3END {...}` at match end: the opponent's wind-ups and neutral actions by distance,
  per-round damage and how often each decision case ran.

## Running

The policy needs its library, which `bot/native/build.sh` builds with `g++` (the tests and the
Dockerfile run it).

From the repository root, with the shared `.venv` (it has `chipzen-bot` 0.7.1):

```sh
.venv/bin/python -m pytest variants/bigbadbots/tests
cd variants/bigbadbots/bot && ../../../.venv/bin/chipzen validate .
```

`tools/table.py` plays whole matches against the finished image over a WebSocket, with the platform's clock and limits:

```sh
python tools/table.py b3-bot:v9 --seeds 1,2,3 --foe rusher
python tools/table.py b3-bot:v9 --cpus 0.05 --turn-ms 1000     # a very slow host
```

Build and export the image for upload (from `variants/bigbadbots/bot`). Chipzen runs linux/amd64, so
on an Apple-silicon machine the build needs `buildx` with `--platform` (the legacy builder
fails partway through a cross-platform build):

```sh
docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t b3-bot:v9 --load .
docker run --rm --platform linux/amd64 --entrypoint id b3-bot:v9   # must not print uid=0
docker save b3-bot:v9 | gzip > b3-bot-v9.tar.gz  # upload this on chipzen.ai as a Big Bad Bots bot
```

## Open questions

- The engine constants are fitted to 1.3, and the policy is trained on them. A new rule set needs a refit from its replays
  (`tools/fetch_replays.py`, then the checks in `sim/fidelity.py`), and the bot logs the
  rule set it was given in `B3CFG`.
- v3 has played two matches on the platform (one won, one lost to Talos). v4 changed only the bidding, v5 only what
  happens when something goes wrong, v6 and v7 how it fights. v7 was uploaded on 27 December and won six of eight matches, five of them against one bot. v8 is v7 trained further; it has won four of eight matches, one of the losses on a coin flip after five rounds without a hit. v9 is v8 with two faults of the simulator fixed
  (poison from a hit during a move, and movement in seat order).
- The copies of recorded bots are weaker than the bots they copy, so win rates against them overstate
  the edge.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](../../LICENSE).
