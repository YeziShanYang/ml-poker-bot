# Big Bad Bots

A bot for [Big Bad Bots](https://chipzen.ai/games/bigbadbots) (game type `bigbadbots`), the
robot-fighting game on Chipzen. Despite the platform, it is not a poker variant. Two bots each
buy a fighter body from a private offer, bid in six sealed-bid auctions for parts, fit the parts,
and then fight a best-of-three on a one-dimensional arena at ten ticks a second, both choosing
an action on every tick at the same moment. The rules are in the SDK's
[game state protocol](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/protocol/BIGBADBOTS-GAME-STATE-PROTOCOL.md)
and [rule-set notes](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/RULESETS.md).

## Why no training

The game engine is private and runs only on the platform. There is no local simulator, and
the numbers that decide a fight (move frame data, damage, the fighter and combat formulas,
the body and part tables) are not published. A bot receives them in `match_start`, at the start
of each match. Self-play training, a transformer policy or offline CFR would each need a simulator to
play against, and one written from the public docs would get the combat formulas wrong. So the
bot reads the rule set at match start and does its game-theoretic work on each tick. Nothing
needs training. On the platform, uploads are the only way to test, at about 20 practice
matches a day.

## Layout

```
bot/
  bot.py          the BigBadBotsBot subclass, gear-up glue, match-start and match-end logs
  b3/tables.py    frame data and rule constants from the match's rule set, with fallbacks
  b3/gearup.py    build rating, body choice, auction bidding, exhaustive fitting
  b3/fight.py     the per-tick decision
  b3/tracker.py   what the bot measures during a match (timing, damage, opponent habits)
  b3/solver.py    regret matching+ for zero-sum matrix games
  Dockerfile      the SDK starter's image, compiling bot.py and b3/ with Cython
  log_cap.py      the platform's log-cap wrapper, copied unchanged from the SDK starter
tests/            pytest suite, on a synthetic full rule set and the SDK's recorded fixtures
```

## How it plays

### Gear-up

A build is scored as a sum of log factors, one per attribute's effect in a duel: hit points,
damage dealt, damage taken, stamina, speed and reach. A duel's outcome depends on products such
as my damage rate times my hit points against the opponent's, and a log turns those products
into sums. The hit-point and stamina slopes come from fighters in the SDK fixtures (max HP is
130 + 1.2 x health there). The other factor shapes are estimates until a real rule set shows
the formulas.

- Body. Each offered body is scored with its base stats plus the parts its leftover credits can
  plausibly fill.
- Auction. Each lot gets a reservation price: what it adds to my best fitting, plus half of
  what it would add to the opponent's (its body and parts are public), divided by the shadow
  price of a credit (what the remaining credits could buy in later lots). The bid maximises
  (reservation - bid) x P(opponent bids less) in this first-price auction. The opponent's bid
  distribution comes from its earlier bids, as multiples of its fair share of credits, with a
  prior. No bid exceeds the opponent's credits + 1, and the last lot either side can use gets
  every credit, since credits are worthless after the auction.
- Fitting. Exhaustive search over which parts of each slot type go in, with attribute caps.

### Fight

Each tick falls into one of four cases.

1. My fighter is busy (startup, recovery, hitstun, dazed). The server ignores the answer, so the
   bot sends `idle`.
2. The opponent is stuck in recovery, hitstun or a daze, or its revealed move has already hit.
   The bot uses the most damaging move that lands before the opponent is free, or walks in if a
   kick still lands in time.
3. The opponent is winding up a hidden move. Under the launch rule set a wind-up shows only as
   `attack` until after it hits. Its move is already chosen, so the bot builds a posterior
   over which move it is. The prior is the opponent's own wind-ups at this distance. A move
   whose startup has run out without a reveal is ruled out, as is one the opponent's stamina
   could not pay for. Each answer (block, step out, strike first, throw, special) is scored against
   every candidate by hit timing and range, and the bot plays the best expected answer.
4. Both fighters are free. Both choose at once, so the tick is a simultaneous zero-sum game over
   the ten actions. The payoff matrix is built from frame data, ranges, the strike/throw/block
   triangle, whiff punishment, stamina and spacing. Regret matching+ solves it for 120
   iterations. The bot then shifts from the equilibrium mix toward a best response to the
   opponent's observed neutral habits, by how much evidence it has, up to 75% of the time.

Values are in hit points. Near the end of a round, the time-out tiebreak (damage dealt, under
the launch rule set) changes how much damage dealt and damage taken are each worth.

The bot measures what it does not trust from the table. Startup lengths are counted from
observed phases, for each side. Damage per listed point is measured from HP drops, and chip
damage from blocked hits.

## Logs

The platform keeps a per-match log (up to 3000 lines). The bot writes two lines per match:

- `B3CFG {...}` at match start: the full `game_config`, including the move, body and part
  tables that are not published anywhere else.
- `B3END {...}` at match end: measured startup lengths, damage per listed point, chip ratio,
  the opponent's wind-ups and neutral actions by distance, per-round damage and how often each
  decision case ran.

The first uploaded matches matter for these lines. With a real `B3CFG`, the fallback numbers in
`b3/tables.py` and the rating factors in `b3/gearup.py` can be replaced with the real formulas.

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
docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t b3-bot:v1 --load .
docker run --rm --platform linux/amd64 --entrypoint id b3-bot:v1   # must not print uid=0
docker save b3-bot:v1 | gzip > b3-bot-v1.tar.gz  # upload this on chipzen.ai as a Big Bad Bots bot
```

## Open questions

- The fallback frame data and the rating factors are estimates. They decide play only when a
  rule-set key is missing, but the rating factors decide every gear-up until the real formulas
  are read from a `B3CFG` line.
- The payoff constants in `b3/fight.py` (spacing, whiff cost, punish rate, special reserve) are
  set by reasoning, not fitted. Replays (`GET /matches/{id}/replay_log`, which carries both seats'
  answers) are the data to fit them on.
- With enough replays, an engine model fitted to them would make real search possible: deeper
  lookahead than one exchange, or CFR over the wind-up read.
