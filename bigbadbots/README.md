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
replays (rule set `bigbadbots-1.3`, engine 1.3.0). Replaying each recorded round's inputs
through it reproduces 490 of 497 rounds on every row, and 495 of 497 round winners.

With an exact engine the bot searches at play time instead of learning a policy. Each tick it
rebuilds the fight as an engine state from what it can see and simulates the exchange that
each answer starts. Search needs no training. A transformer or self-play policy would have
needed an engine to train against, and once there is one, searching with it directly is
cheaper and plays exact frame timing.

## Layout

```
bot/
  bot.py            the BigBadBotsBot subclass, gear-up glue, match-start and match-end logs
  b3/engine.py      the fitted fight engine (standard library only, so it ships in the image)
  b3/search.py      state rebuild from the masked view, rollouts and their evaluation
  b3/fight.py       the per-tick decision
  b3/gearup.py      build rating, body choice, auction bidding, exhaustive fitting
  b3/tracker.py     what the bot measures during a match (opponent wind-ups and neutral habits)
  b3/solver.py      regret matching+ for zero-sum matrix games
  b3/tables.py      the match's rule set, with fallbacks
  Dockerfile        the SDK starter's image, compiling bot.py and b3/ with Cython
  log_cap.py        the platform's log-cap wrapper, copied unchanged from the SDK starter
sim/                the arena: gear-up, masked views, matches, win rates, replay fidelity
field/              arena opponents: SDK starters, baselines, b3 v1, copies of platform bots
tools/              replay crawler, frame measurements, clone profiles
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

A build's rating is its log-odds of winning a round, linear in the attributes. The weights
come from a logistic regression of 490 recorded rounds on the two fighters' attribute
differences, with a skill term per bot so a strong bot's habits are not credited to its body.
Speed is worth the most (about 0.35 log-odds per 10 points), then stamina and reach. Health,
power and guard are worth little against the bots in those rounds. The body pick uses that
rating with the parts the leftover credits can plausibly buy. The auction bids to maximise
(reservation - bid) x P(opponent bids less), with the opponent's bid distribution taken
from its earlier bids. Fitting is exhaustive.

### Fight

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
   plays the answer with the best expected rollout.
4. The opponent is busy with a move the bot can see (recovery, hitstun, a daze). The bot plays
   the best rollout against it.

A rollout ends in a score in hit points. It counts damage dealt minus taken, 60 for a round
won or lost, the value of stamina (more below 16, where a daze threatens) and spacing. Being
pressed against a wall counts against a fighter, and standing beyond its own reach costs the
bot a little, so it does not wait out a 0-0 time-out.

The engine's rules make defence strong. Moves resolve after movement, so a fighter that sees a
wind-up and steps back twice escapes a punch unless it is slow or cornered. Hits come from
punishing recovery, from walls, and from opponents that do not react. The recorded matches
agree: whiffs outnumber hits more than two to one.

The bot calibrates what `frames_left` counts from its own move starts. The protocol does not
say whether the current row is included, and an arena run with the count shifted by one
loses nothing.

## Arena

`sim/` plays full matches between bots. That covers gear-up with private offers and the
sealed-bid auction, then the fight on the fitted engine, with each bot seeing the masked view
the server sends. Every seed is played twice with the seats swapped. Run from `bigbadbots/`:

```sh
../.venv/bin/python -m sim.arena b3 librarian zoner turtle --seeds 20 --workers 4
../.venv/bin/python -m sim.arena librarian shadowboxer nobrakes --round-robin
../.venv/bin/python -m sim.fidelity          # replay recorded rounds through the engine
```

The field:

- `rusher`, `zoner` and `turtle`: the SDK's starter bots, unchanged.
- `idler`, `random`, `masher` and `blocker`: baselines.
- `b3v1`: the first version of this bot, which priced exchanges by hand instead of by rollout.
- `librarian`, `shadowboxer`, `nobrakes` and `overthinker`: copies of platform bots. Each one
  plays what the real bot chose in the same situation in its replays (`field/clone.py`). On
  held-out matches the copy's choice matches the real bot's 55% to 69% of the time. Among
  themselves the copies rank in the same order as the real bots' platform records, but they
  lose to `zoner`, so they are weaker than the bots they copy. Build the profiles with
  `tools/clone_profile.py <name>` after crawling replays with `tools/fetch_replays.py`.

v2 against the field, 40 games each:

| opponent | v2 win rate | 95% interval |
|---|---|---|
| librarian | 87.5% | 73.9 to 94.5 |
| shadowboxer | 97.5% | 87.1 to 99.6 |
| nobrakes | 92.5% | 80.1 to 97.4 |
| overthinker | 100% | 91.2 to 100 |
| zoner | 100% | 91.2 to 100 |
| rusher | 100% | 91.2 to 100 |
| turtle | 90.0% | 76.9 to 96.0 |
| masher | 100% | 91.2 to 100 |
| b3v1 | 100% | 91.2 to 100 |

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

From the repository root, with the shared `.venv` (it has `chipzen-bot` 0.7.1):

```sh
.venv/bin/python -m pytest bigbadbots/tests
cd bigbadbots/bot && ../../.venv/bin/chipzen validate .
```

Build and export the image for upload (from `bigbadbots/bot`). Chipzen runs linux/amd64, so
on an Apple-silicon machine the build needs `buildx` with `--platform` (the legacy builder
fails partway through a cross-platform build):

```sh
docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t b3-bot:v2 --load .
docker run --rm --platform linux/amd64 --entrypoint id b3-bot:v2   # must not print uid=0
docker save b3-bot:v2 | gzip > b3-bot-v2.tar.gz  # upload this on chipzen.ai as a Big Bad Bots bot
```

## Open questions

- The engine constants are fitted to 1.3. A new rule set needs a refit from its replays
  (`tools/fetch_replays.py`, then the checks in `sim/fidelity.py`), and the bot logs the
  rule set it was given in `B3CFG`.
- The evaluation weights in `b3/search.py` (round win, stamina, spacing, walls, engagement) are
  set by reasoning and checked in the arena, not tuned.
- The reactive rule in rollouts assumes the opponent sees and answers every wind-up on the
  next tick. Against an opponent that does not, attacks are worth more than the rollouts say.
  Measuring each opponent's reaction rate during a match would let the bot exploit it.
- The copies of platform bots are weaker than the real ones, so arena results against them
  overstate the bot's edge on the platform.
