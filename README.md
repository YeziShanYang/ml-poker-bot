# ML Poker Bot

## Layout

Bots for three different games. They share no code, and each folder has its own README and
tests.

| Folder | Game | Contents |
| --- | --- | --- |
| [`holdem/`](holdem/README.md) | Standard no-limit Texas hold'em, heads-up and 6-max freezeouts (Chipzen, Open Poker) | Transformer policy trained by self-play PPO, transformer range model, heads-up river solver, training pipeline, simulators and benchmarks |
| [`bigbadbots/`](bigbadbots/README.md) | Big Bad Bots, Chipzen's robot-fighting game: a sealed-bid auction for parts, then a simultaneous-move fight at ten ticks a second | Rule-set driven bot: auction bidding against an opponent bid model, wind-up reads, neutral ticks solved as matrix games by regret matching+ |
| [`no-limit-2026/`](no-limit-2026/README.md) | A three-card hold'em variant with a hidden discard, played as eight-player sit-and-gos at the No Limit 2026 tournament | The final bot, all 16 submitted versions, opponent models fitted from real hand histories, the tournament harness and test reports |

```
bigbadbots/
  bot/          Chipzen upload folder: bot.py, the b3 package, Dockerfile, log_cap.py
  tests/
holdem/
  bot/          Chipzen upload folder: bot.py, the nlhe package, models/, Dockerfile
  training/     PPO, range-model and data pipelines, cluster job scripts
  sim/          match, table, cash and benchmark simulators
  field/        rule-based opponents, including the held-out test bots
  openpoker/    Open Poker client
  tests/
  play.py       play heads-up against the bot in the terminal
no-limit-2026/
  bot/          final bot (c016, refactored)
  versions/     c001 to c016 as submitted
  training/     hand-history parsing and model fitting
  analysis/     hand-history profilers
  research/     event-time model experiments
  sim/          tournament harness, evaluation presets, latency tool
  field/        opponent bots
  reports/      per-version test reports and the leaderboard
  docs/         results and lessons
  tests/
```

## Running

`holdem/` commands run from the repository root with a Python 3.12 virtual environment
in `.venv` (see [`holdem/README.md`](holdem/README.md), Reproducing):

```sh
.venv/bin/python -m pytest holdem/tests
```

`no-limit-2026/` commands run from that folder and need the event SDK from the starter
kit (see [`no-limit-2026/README.md`](no-limit-2026/README.md), Setup):

```sh
cd no-limit-2026 && python -m pytest tests
```

`bigbadbots/` uses the same `.venv` (see [`bigbadbots/README.md`](bigbadbots/README.md), Running):

```sh
.venv/bin/python -m pytest bigbadbots/tests
```
