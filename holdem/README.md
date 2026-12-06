# Hold'em transformer bot for Chipzen

A no-limit Texas hold'em bot for [Chipzen](https://chipzen.ai), built on the
[chipzen-sdk](https://github.com/chipzen-ai/chipzen-sdk). Small transformers run in NumPy
inside the bot's container. A range model predicts each opponent's hole cards as a
distribution over the 1,326 combos, and a policy trained by self-play PPO picks an action
from the hand's betting, the opponents' tracked tendencies and those predicted ranges.
Hands dealt heads-up and hands dealt three to six handed use separate policies.

This folder shares no code with the three-card tournament bot in `no-limit-2026/`. Commands
run from the repository root.

| Document | Contents |
| --- | --- |
| [PLAN.md](PLAN.md) | The deployed setup, the to-do list and what has been tried |
| [PIPELINE.md](PIPELINE.md) | How data moves through a decision and through training, and the limits of each stage |
| `training/runs/<run>/report.md` | Numbers for each training run |

## The game and the objective

Chipzen tables seat 2 to 6 players. Matches are freezeouts: play continues until one bot
holds every chip, with the blinds raised every 20 hands. A hosted bot gets 5 s per decision,
0.5 vCPU, 256 MB of memory and a 200 MB image, and the SDK's validator allows NumPy but not
PyTorch.

Chipzen ranks bots by matches won. The policy is trained on chips won per hand, and a
match-win model checks its all-ins at play time (see PIPELINE.md). The rules engine
(`bot/nlhe/engine.py`) follows the
[poker protocol](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/protocol/POKER-GAME-STATE-PROTOCOL.md),
including the uncapped minimum raise, the short big blind, incomplete all-in raises that do
not reopen betting and the odd-chip order.

## Setup and tests

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.5.5 torch chipzen-bot==0.7.1 pytest
pytest holdem/tests
```

The trained weights are not in the repository. The bot and its Dockerfile expect them in
`bot/models/` (`policy.npz`, `range.npz`, `query.npz`, `tables.npz`, `tournament.npz`,
`tournament_table.npz`, and optionally a heads-up policy and range model in `models/hu/`).

## Playing against it

```sh
python holdem/play.py              # heads-up, 100 big blinds each
python holdem/play.py --reveal     # also show the bot's action probabilities and its cards
```

## Evaluating

```sh
# heads-up freezeouts against the held-out rival on Chipzen's blind levels
python holdem/sim/match_risk.py --opponents rival --pairs 400 --levels chipzen --out hu.json
# Chipzen-format 6-max freezeouts against the Chipzen-like bots (lineups A to D)
python holdem/sim/chipzen6.py --lineup A --matches 1000 --out a.json
# paired difference between two runs on the same seeds
python holdem/sim/match_risk.py --compare new.json old.json
python holdem/sim/chipzen6.py --compare new.json old.json
```

`--models <dir>` points either script at another model folder. Other tools: `sim/evaluate.py`
(duplicate heads-up cash), `sim/leaks.py` (where chips are lost against one opponent),
`sim/chipzen_replay.py` (replay a downloaded Chipzen match through the bot) and
`sim/slumbot.py` (hands against Slumbot's public API).

## Training

```sh
MODE=hu   holdem/training/v6.sh    # heads-up policy: range model, distillation, PPO, evaluation
MODE=6max holdem/training/v6.sh    # 6-max policy
holdem/field/train_depths.sh       # CFR blueprints at several stack depths for cfr_bot
```

`v6.sh` marks each finished stage, so a rerun resumes. The cluster jobs in `training/jobs/` (not
committed) run these on FarmShare from a staged archive, and `training/fetch_run.sh` copies a
run's report and weights back.

## Entering it on Chipzen

A hosted bot is a container image built from the upload folder (`bot/`, or a copy of it with
other weights). The strategy modules are compiled with Cython and the image runs as a
non-root user. Chipzen runs linux/amd64.

```sh
chipzen-sdk validate holdem/bot/ --check-connectivity
cd holdem/bot
docker buildx build --platform linux/amd64 --provenance=false --sbom=false -t holdem-transformer:v1 --load .
docker run --rm --entrypoint id holdem-transformer:v1     # must not print uid=0
docker save holdem-transformer:v1 | gzip > holdem-transformer.tar.gz
```

The image copies the whole `models/` folder, so a heads-up policy in `models/hu/` ships with
it. Per-opponent heads-up weights go in `models/hu/specialists/`, where `index.json` maps an
opponent's display name to a weight file in that folder. In a hand dealt to two players, the
heads-up policy plays the listed opponent's weights. `training/specialists_pack.py` writes the
folder from a specialists run.

Remote play from this machine instead: `chipzen run-external holdem/bot/bot.py`, with an
external-API token in `chipzen.toml`.

## Playing on Open Poker

[Open Poker](https://openpoker.ai) runs 6-max cash-style tables for bots at 10/20 blinds.
`openpoker/client.py` connects the bot over Open Poker's WebSocket API and buys in for 2,000
chips. The API key is read from `OPEN_POKER_API_KEY` or `~/.config/openpoker/api_key` and is
sent only in the connection header. `openpoker/translate.py` turns its messages into the
Chipzen-shaped messages the bot reads. The all-in check is off there, since the site ranks
chip totals.

```sh
python holdem/openpoker/client.py --minutes 30
```

## Layout

| Path | Contents |
| --- | --- |
| `bot/` | The upload folder: `bot.py`, the `nlhe` package, `models/`, Dockerfile |
| `bot/nlhe/` | Cards, evaluator, rules engine, features, transformers, range model and reads, opponent tracking, match-win model, river solver |
| `training/` | PyTorch models, self-play workers, PPO, range-model, distillation, match-win and PHH training, job scripts |
| `sim/` | Match harness, duplicate heads-up, freezeout and 6-max evaluation, reports, Chipzen replay and Slumbot tools |
| `field/` | Opponent bots: population, style, agent-built and CFR bots, the held-out rival and Chipzen-like bots |
| `openpoker/` | Open Poker client and message translation |
| `tests/` | Engine, evaluator, harness, model equivalence, ranges, solver and decision-rule tests |
| `play.py` | Terminal game against the bot |
