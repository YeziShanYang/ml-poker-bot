# Broad structural decisions

Decisions that shape the bot and its training, the evidence behind each, and the list of
structural work. Per-run numbers are in each run's `report.md`. The plans these items come
from are in [REVIEW_AND_ROADMAP.md](REVIEW_AND_ROADMAP.md) and
[POST_V5_PRIORITIES.md](POST_V5_PRIORITIES.md).

## Decisions

### Separate heads-up and 6-max policies (2026-11-28)

The bot uses two policies: one for hands dealt heads-up, one for hands dealt three to six
handed. They train as separate jobs at the same time, each with opponents and table sizes
chosen for its format.

Routing goes by the number of players dealt in at the start of the hand. A six-handed hand
that reaches a heads-up flop stays with the 6-max policy, because its ranges and history
come from a six-handed hand. When a freezeout is down to two players, the heads-up policy
takes over from the next hand.

This replaces v5's single shared policy. Against v3, v5 won 49.8 ± 3.6 more first places
per 100 matches at Chipzen-like 6-max table A and 14.9 ± 3.8 more at table B. It also lost
6.9 ± 1.4 points of heads-up match wins and 49.9 ± 29.8 bb/100 in heads-up duplicate cash
against the rival.

The specialists share knowledge only through their starting weights. A specialist that
wins after seeing more hands of its format does not by itself show that the shared model
suffered from mixing formats.

### Starting points (2026-11-28)

The heads-up policy starts from v3 and the 6-max policy from v5's final weights. A sweep of
v5 checkpoints on v5's evaluation seeds found no earlier checkpoint that keeps both. By
iteration 50, v5 was already behind v3 heads-up (rival −10, tag −7, push/fold −10 points of
luck-adjusted match wins). Its first-place gain at Chipzen-like table A grew with training:
+25 points at iteration 50, +37 at 100 and +50 at the end (621).

### Keep PPO

Training longer, raising entropy and averaging weights have not reliably helped. Those
runs also had poor opponent coverage, range reads fit to other opponents and truncated
sessions, so nothing isolates PPO as the cause. Policy-gradient methods remain competitive
baselines in imperfect-information games
([arXiv 2502.08938](https://arxiv.org/abs/2502.08938)). CFR appears as a training
opponent (`field/cfr_bot.py`) and in the river solver, not as the learning method.

### Training and held-out opponents

Shipping decisions use only opponents a policy never trained with.

| Trains | Held out |
|---|---|
| Self-play and past checkpoints, some with extreme tilts | rival |
| Population bots (`field/population.py`, seven archetypes) | Chipzen-like bots (`sim/chipzen6.py`) |
| Agent-built bots: `ehs_bot`, `exploit_bot`, `sim_bot`, `cfr_bot` | PHH bot |
| Style and SDK bots (tag, lag, nit, station, maniac, pushfold, sdk_*), on some seats | Slumbot, live Chipzen |

`cfr_bot` joins training in v6. It is the only agent-built bot that plays even with v3
(+16 ± 77 bb/100 over 400 duplicate pairs), and it beat the rival by 96 ± 69.

The style and SDK bots return to training in v6 (20% of heads-up rule-bot seats, 15% at
6-max). v5 held them out, but v3 had trained against them, so v5's heads-up losses to them
partly measured v3's familiarity. In comparisons with v3 they measure retention. The rival
is the cleanest heads-up test, because neither policy trained against it.

### Sessions and rewards

Training tables persist across PPO iterations, and 60% of sessions are freezeouts on
Chipzen's blind schedule. Before v5, tables were rebuilt every iteration and 91% of
training decisions came from a session's first 20 hands, so the opponent statistics and
the read calibrator rarely had long histories to learn from. The reward is chips won per
hand, in the current big blind.

### Warm starts for new architectures

A model with a new architecture starts by distillation from the best existing policy for
its format: it learns to match that policy's action distribution and value on the
format's training states, then trains with PPO. Comparing a pretrained model with a
freshly initialized one would mix up architecture and initialization. New inputs to an
unchanged architecture keep the zero-initialized widening in
`training/model_torch.load_widened`.

## To do

- [ ] Width 128 with two layers, distilled from the v6 policy. Compare strength per
  training decision and per wall-clock hour. Try four layers only if width 128 helps.
- [ ] Heads-up river search as a separate branch. Correct its public/private range
  handling and own-range reconstruction, then show that it improves complete-hand
  results. The first check compares solved river values with the policy's value head.
- [ ] Turn search with learned continuation values, after river search works.
- [ ] Six-max search, after the 6-max policy and population work settle.
- [ ] Exploit bot leak: v5 beat it by about 1,100 bb/100, so it teaches little. v6 lowers
  its weight to 0.3; the leak itself is not fixed.
- [ ] Training and live reads differ. The live bot blends the 4-bet prior into reads and
  uses 8,000 equity deals. Training uses neither.
- [ ] Play the leading Chipzen bot (MCCFR with real-time search) and study the replays.

## Trial (v6)

Built and smoke-tested for the v6 heads-up and 6-max jobs (`training/v6.sh`), results
pending. Several changes go in together. If v6 loses, the next step is to test them one at
a time.

- [x] Separate heads-up and 6-max jobs. Heads-up sessions only, or 3-6 seat sessions that
  end at two players (`--end-at-heads-up`). The bot routes hands dealt heads-up to the
  heads-up policy (`TransformerBot(hu_models=...)` or `models/hu/`).
- [x] One token per opponent seat in the transformer (`--seat-tokens`), built from that
  seat's features by weights shared across seats. A seat-identity embedding goes on each
  opponent token and on that player's action tokens.
- [x] Each opponent token carries a summary of that opponent's predicted range
  (`features.seat_range_rows`): made-hand classes on this board (strength bands
  preflop), the shares ahead of and tied with our hand, the near-nut share and how
  concentrated the range is.
- [x] Candidate-action head (`--cand-head`). Each of the seven actions also gets a score
  from its real consequences (`features.candidate_rows`): chips added relative to the pot
  and to our stack, the price it offers, the resulting stack-to-pot ratio, whether it puts
  us all in, whether the nominal size was clamped, and how many opponents it covers.
- [x] Distillation into the new architecture before PPO (`training/distill.py`).
- [x] Range model retrained on each format's training tables
  (`train_range.py --format`), with a slice report for large bets, 3-bet pots, multiway
  pots, late-session hands and each opponent type. The job keeps it only if its test loss
  beats the shipped model's, and the policy then trains with it.
- [x] `cfr_bot` in training. Its blueprint must be synced to FarmShare
  (`holdem/field/cfr_data/`, kept out of git).
- [x] Hand shares that follow the configured weights (`--balance-hands`). In v5, persistent
  freezeout sessions against nits lasted longest, so nits got about 40% of heads-up
  population hands from a 26% seat weight.
- [x] Entropy target (`--entropy-target`: 0.5 heads-up, 0.28 at 6-max). In v5, entropy fell
  from 0.64 to 0.28 while results against the training opponents stopped improving after
  about 150 of 621 iterations.

## Completed

- [x] Seven actions, adding a 2x-pot raise (v4).
- [x] Range-tracking population with seven archetypes (v5).
- [x] Per-seat opponent features in the state vector (v5).
- [x] Persistent training sessions (v5).
- [x] Freezeouts on Chipzen's blind schedule in training (v5).
- [x] Tendency dropout and noise, and extreme tilts on pool policies (v5).
- [x] Agent-built bots `ehs_bot`, `exploit_bot`, `sim_bot` and `cfr_bot` (2026-11-27).
  The first three trained in v5.
