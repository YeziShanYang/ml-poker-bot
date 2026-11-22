# ML Poker Bot

## Introduction

<!-- Introduction: to be written by the owner -->

## Overview

`holdem/` holds a separate bot for standard no-limit Texas hold'em on
[Chipzen](https://chipzen.ai): a transformer policy trained by self-play PPO, a
transformer range model and a heads-up river solver. See
[`holdem/README.md`](holdem/README.md). The rest of this README covers the three-card
tournament bot.

A no-limit hold'em tournament bot for a three-card variant with a hidden discard and a public
reveal after the flop, built in one day for the No Limit 2026 poker-bot tournament (November 2026).
Each scored round played thousands of eight-player sit-and-go tables across about 127 entries.
The bot has **1 ms per decision** and keeps no state between decisions except a small memory blob.

It combines three things:

- **Opponent models learned from real tournament hand histories.** Three models fitted with
  NumPy and a hand-written Adam optimizer, each on whole-table train/held-out splits. One is a
  latent-variable fold/call/raise model that integrates out opponents' unseen hole cards.
- **Inference at decision time.** Each opponent shows one card, so only one card is unknown. The
  bot weights candidate hidden cards by how likely each makes that opponent's actions so far
  (importance sampling from the posterior), then picks the bet with the highest expected value.
  On the river it enumerates every possible hidden card exactly.
- **Tournament-aware evaluation.** Outcomes are scored in prize points (Malmuth-Harville ICM) with
  exact side pots, not chips. Preflop strength comes from Monte Carlo equity tables for all
  22,100 three-card starting hands.

| | |
| --- | --- |
| Training data | 742,692 all-in responses, 278,103 opens and 190,894 postflop decisions from real rounds |
| Best model gain | postflop response model: held-out log loss 0.691 vs 0.899 for class priors (−23%) |
| Decision latency | median 58 µs, p99.9 414 µs, max 429 µs over 6,479 decisions (limit 1,000 µs) |
| Simulated gain | the structural rebuild scored +6.2 to +7.1 points per table over the first validated bot (fair share 12.5) |
| Refactor check | `bot/` matches the submitted final bot on all 301,476 decisions in 3,000 simulated tables |

## The game

- Eight players, 2,000 chips each, blinds rising every 20 hands. Places pay 50/30/20 points; at
  a 250-hand cap, the remaining players split the rest by ICM.
- Everyone is dealt **three** hole cards. After the flop, each player still in simultaneously
  discards one card face down and exposes one of the two they keep. The exposed card stays public.
- From then on, every opponent's hand is one known card plus one unknown card. Most of the
  bot's edge comes from reasoning about that unknown card.

## How a decision flows

```
Agent.act(state, memory)                                        bot/agent.py
 ├─ memory.update        per-seat VPIP / PFR / aggression from events, Beta-prior shrinkage
 ├─ phase "select" ───── selection.choose        keep the best two cards, expose the least telling one
 ├─ preflop ──────────── preflop.decide          each step may replace the proposed action:
 │    baseline           range-vs-range opens, re-raises, ICM all-in calls (equity tables)
 │    opening            position-first open ranges, open-jams at 13–30 BB
 │    jam_planner        call / raise / all in by expected prize equity   ← call + open-fold models
 │    rejam              all in over one open at full tables, cap jams at 50 BB ← measured fold rates
 ├─ postflop ─────────── postflop.decide
 │    river guard        fold when the exposed card plus the board already beats us
 │    heads_up           c-bets, barrels and c-bet defense from measured field responses
 │      initiative       bet when a heads-up raised pot is checked to us
 │      value_engine     Monte Carlo over hidden cards, posterior-weighted  ← response model
 │      rules            tier-and-pot-odds baseline everywhere else
 │    river              exact enumeration of the hidden card, call only if it beats folding
 └─ actions.legalize     clamp to the legal action set; any exception checks or folds
```

| Module | What it does |
| --- | --- |
| `bot/pokerbot/learned.py` | Loads the fitted models and tables from `bot/models/` once, at import |
| `bot/pokerbot/payouts.py` | ICM prize equity (exact recursion and a fast closed form), bubble risk |
| `bot/pokerbot/memory.py` | Opponent tendencies carried between decisions in under 200 bytes |
| `bot/pokerbot/selection.py` | The discard-and-reveal choice |
| `bot/pokerbot/preflop/` | `strength` (table lookups), `responses` (fitted models), the four steps above |
| `bot/pokerbot/postflop/` | `features` (shared with training), `value_engine`, `river`, `heads_up`, `rules` |

## Machine learning

### Models

| Model (`bot/models/`) | Predicts | Data | Held-out log loss (vs constant) | Used by |
| --- | --- | --- | --- | --- |
| `jam_call_model.json` | P(an opponent continues facing a preflop all-in) | 594,350 train / 148,342 held-out decisions | 0.416 (0.446) | `jam_planner`, `rejam` |
| `open_fold_model.json` | P(everyone folds to our open) | 222,066 train / 56,037 held-out opens | 0.655 (0.693) | `jam_planner` |
| `response_model.json` | P(fold / call / raise) postflop, given the hidden card | 9,600 train / 2,400 held-out, sampled from 190,894 | 0.691 (0.899) | `value_engine`, `river` |
| `preflop_equity.json` | Percentile of all 22,100 starting hands, 25 × 25 bucket equity | Monte Carlo | n/a | `preflop` |

**Latent-card response model** (`training/fit_response_model.py`). A multinomial logistic
regression over {fold, call, raise} with 12 features of the player's two cards and the situation
(hand strength, draws, price, pot odds, depth, the bettor's exposed card). The hidden card is
usually never shown, so the likelihood of each decision averages over every card it could be:
log L = Σ log mean_h p(action | x_h). Its gradient weights each candidate card by its posterior
responsibility (the E-step of EM). Minibatch Adam with sign constraints keeps the model monotone:
more strength never makes a player fold more, and a higher price never makes them continue more.

**Calibrated fold-out** (`training/fit_open_fold_model.py`). Held-out predictions are binned in
tenths. Each bin stores the Wilson 95% lower bound of its observed fold rate, and the bot uses
min(model, bound), so an over-confident prediction cannot justify a raise.

**One feature function for training and inference.** `bot/pokerbot/postflop/features.py` is
imported by the training script and by the live bot, so the two cannot drift apart. At decision
time the bot uses it twice:

- `value_engine.py` samples hidden cards and runouts from 128 pre-shuffled decks. It weights
  each sample by the product of the model's likelihoods for the opponent's last three actions
  (importance sampling from the posterior), then values check, two bet sizes and all in against
  each caller subset, with exact side pots. It stops sampling after 0.35 ms.
- `river.py` enumerates every possible hidden card (at most 43). It weights each by P(this bet | card),
  mixes the result 85/15 with a uniform count to hedge model error, and calls only if the
  expected prize equity of calling beats folding.

### Reproducing the models

The raw hand histories are not included: each round is about 2.5 GB and names the other teams.
The aggregated counts for the jam-call model are included, and re-fitting them reproduces the
shipped weights exactly:

```sh
python training/fit_jam_call_model.py training/data/jam_call_counts.json.gz --out /tmp/jam.json
```

The other models were fitted on an earlier round's download. Re-running the same scripts on a
later round (250d256c) gives closely matching models:

| Model | Shipped (earlier round) | Re-fit on round 250d256c | Weight correlation |
| --- | --- | --- | --- |
| jam call | log loss 0.416 vs 0.446 | identical weights from the included counts | 1.000 |
| open fold | 0.655 vs 0.693 | 0.643 vs 0.687 | 0.987 |
| response | 0.691 vs 0.899 | 0.719 vs 0.907 | 0.990 |
| preflop equity | 1,755 hand classes | rebuilt with 1,000 runouts per class | Spearman 0.943 |

```sh
python training/compile_jam_calls.py DOWNLOAD.jsonl.gz --out counts.json.gz
python training/fit_jam_call_model.py counts.json.gz
python training/fit_open_fold_model.py DOWNLOAD.jsonl.gz
python training/fit_response_model.py DOWNLOAD.jsonl.gz --tables 2000
python training/build_preflop_tables.py --samples 1000 --workers 8
```

Each script writes to `bot/models/` unless given `--out`.

## Evaluation

- **Harness** (`sim/harness.py`): eight-seat sit-and-gos on the event SDK's engine, with the same
  seating, table seeds and scoring as the official runner (it matched `poker-agent play` exactly
  on every seat of a 40-table seed). Bots run in-process, and each gets private random streams
  per (table, seat). Two runs of the same bot on one seed differ by exactly 0, which makes
  **paired** comparisons possible: a candidate and its baseline play identical tables.
- **Fields** (`field/`, `sim/fields.json`): 16 opponent bots. They include rule bots in every
  style, side-prize hunters, stand-ins for broken bots, bots that make the variant's typical
  mistakes, and a strong rival written blind. Two presets mix styles in the shares measured in
  real round downloads.
- **Latency** (`sim/latency.py`): one bot timed in isolation over real table states, reporting the
  median, p99.9 and maximum.

Selected results (points per table, 100 per table, fair share 12.5):

| Experiment | Result |
| --- | --- |
| First variant-aware bot (c001) vs the starter template | +8.7 to +25.3 |
| Fitted opponent models, c005–c008a, vs baseline c002 | +0.9 to +3.0 across three fields |
| Phase swap: preflop from the strong rival | +3.0 (95% CI +1.8 to +4.2) |
| Phase swap: rival preflop + tight-aggressive postflop | +6.2 to +7.1 on realistic fields → c008 |
| League of later builds, 3,000 tables | c011 16.4 ± 0.4, c010 14.3, c008 13.3, c009 13.1 |

The real-field analysis behind c008–c016 (style correlations, c-bet and re-jam fold-out rates
against break-even thresholds) is in [`docs/RESULTS.md`](docs/RESULTS.md). Every version's
changes and measurements are in [`versions/README.md`](versions/README.md). General lessons
for this kind of competition are in [`docs/GAME_THEORY_LESSONS.md`](docs/GAME_THEORY_LESSONS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `bot/` | The final bot (c016, refactored). Zip this folder to submit. |
| `bot/models/` | Fitted models and equity tables, with their training metrics |
| `training/` | Hand-history parsing, model fitting (NumPy, Adam), equity-table generation |
| `analysis/` | Hand-history profilers: per-entry styles, chip sources, fold-out rates by spot |
| `sim/` | Paired tournament harness, evaluation presets, latency tool, phase-swap experiments |
| `field/` | Opponent bots used for testing |
| `versions/` | All 16 versions as submitted, c001 to c016, with a lineage table |
| `research/` | Event-time model experiments (shove and per-seat call models, river likelihoods) and their outputs |
| `reports/` | Per-version paired test reports and the leaderboard |
| `tests/` | Unit and scenario tests, and the decision-equivalence check against the submitted c016 |
| `holdem/` | The Chipzen hold'em bot, its training pipeline and evaluation tools ([README](holdem/README.md)) |

## Setup

Python 3.12. The event SDK (`poker_agent_sdk`, `poker_agent_protocol`, `poker_engine`) comes with
the No Limit 2026 starter kit and is not redistributed here; install it from a copy of the kit.

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e KIT/sdk/agent-protocol -e KIT/sdk/engine -e KIT/sdk/agent-sdk
```

## Usage

```sh
pytest tests                                    # scenario and unit tests
python tests/check_equivalence.py --tables 200  # bot/ vs the submitted c016, decision by decision

# 1,000 paired tables: the final bot against the first validated version
python sim/harness.py run --hero bot --field field/rival field/tag field/lag field/nit \
    field/calling_station field/maniac field/push_fold --tables 1000 --seed demo --out runs/bot.json
python sim/harness.py run --hero versions/c002_final_baseline --field field/rival field/tag field/lag \
    field/nit field/calling_station field/maniac field/push_fold --tables 1000 --seed demo --out runs/c002.json
python sim/harness.py compare runs/c002.json runs/bot.json

python sim/evaluate.py bot --fields real,real2   # presets from sim/fields.json, writes reports/
python sim/latency.py --hero bot --field field/rival field/tag field/lag field/nit --tables 60

poker-agent pack bot ml-poker-bot.zip && poker-agent check ml-poker-bot.zip
```
