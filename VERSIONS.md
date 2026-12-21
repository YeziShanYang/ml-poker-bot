# Versions

Each policy version and Chipzen image: what changed, what it scored, and what led to the next
one. Experiments that did not become a version are in [RESULTS.md](RESULTS.md), and open work
is in [PLAN.md](PLAN.md). Run folders are under `training/runs/`, which is kept out of git.

Three numbering schemes overlap:

- Policy versions v3 to v7 name trained policies. Only v3 and v6 shipped under those names.
  The heads-up policy since image v6.2 is the copy-trained `hu_copies_s929` checkpoint, and the
  6-max policy since v6.4 is `format6`.
- Chipzen images v1 to v6.4 name the uploaded bots. Images v1, v2, and v3 all carry the v3
  policy and differ only in what runs after it.
- Run folders `v1` to `v5` came first. `v1`, `v2`, and `v3` are the three stages that trained
  the v3 policy. `v4` and `v5` are small side runs, unrelated to policy versions v4 and v5,
  whose runs are `v4_sizing` and `v5_s515`.

Job scripts for runs that are no longer repeated (`v4.sh`, `v5.sh`, `hu_fresh.sh`,
`hu_cover.sh`, `league.sh`, `refine.sh`, and their report scripts) were removed on 2026-12-21.
`git log --diff-filter=D --name-only` lists them, and `git show <commit>^:<path>` prints one.

## Current models

Image v6.4, built 2026-12-14, is the one on Chipzen.

| Part | Version | Run and file | Weights |
| --- | --- | --- | --- |
| 6-max policy | `format6`, iteration 90 | `format6/run/policy/policy_0090.npz` | 149,963 |
| 6-max range model | v6 | `v6_6max_s616/range.npz` | 170,845 |
| Heads-up policy | `hu_copies_s929`, iteration 250 | `hu_copies_s929/policy/policy_0250.npz` | 149,963 |
| Heads-up range model | v6 | `v6_hu_s616/range.npz` | 170,845 |
| Heads-up specialists | 61 opponents | `chipzen_v64/bot/models/hu/specialists/` | 149,963 each |
| Match-win models | 2026-11-25 refit | `tournament_v2/` | 145 and 163 |

The policies' weight counts include the value head and the training-only privileged critic.
About 141,000 weights are used at play. The image's `models/` folder holds 9.9 million weights
in all, 9.1 million of them in the specialists. Each image's weights are in its build folder,
`training/runs/chipzen_v6*/bot/models/`. `bot/models/` holds the v3 policy and range model,
the baseline the evaluation scripts compare against.

## Policy versions

### v3 (2026-11-22)

The first shipped policy, trained on a laptop in three stages (run folders `v1`, `v2`, `v3`).

- Pre-LayerNorm transformer encoder: width 64, 2 layers, 4 heads, feed-forward width 128. A
  state token, 7 card tokens, and the hand's action tokens. Six actions: fold, check or call,
  raise ⅓, ¾, or 1¼ pot, and all-in. 94,663 weights.
- Stages `v1` and `v2`: PPO from random weights for 155 iterations (about 15 million
  decisions) against itself, its snapshots, and style rule bots, with rule-bot sessions cut
  from 25% to 10% at iteration 75. Iteration 95 beat iteration 45 by +82 ± 56 bb/100, and
  iteration 150 against 95 was +2 ± 60, so training stopped.
- Stage `v3`: 60 more iterations with three inputs from the new range transformer, opponents
  given a personality per session, and an exploiter of iteration 150 in the opponent pool.
- Range transformer: 52 card scores and 169 starting-hand-class scores combined into the 1,326
  combos, after a free per-combo output memorized its training sessions. 170,845 weights.
- Results: even with iteration 150 head to head (−25 ± 56 bb/100) and with the old exploiter
  (+5 ± 94). A fresh exploiter beat it by +125 ± 60 bb/100, about half the +236 ± 92 that
  iteration 150 conceded. In images v1, v2, and v3, which changed only the rules after the
  policy (see [Chipzen images](#chipzen-images)).
- v3's live 6-max losses came from limping, then shoving many times the pot against tight
  players. The style bots it trained against call whenever their equity against random hands
  beats the price, and pay off a huge shove.

### v4, the sizing run (2026-11-25), not shipped

`training/v4.sh`, run `v4_sizing`, 22 hours of PPO on FarmShare from v3.

- A 2×-pot raise, making seven actions.
- 60% of sessions at deep stacks, 40 to 250 big blinds around 100.
- The PHH bot, built from human hand histories, in 35% of the rule-bot seats.
- Range model retrained with real hands at 25% of the loss.
- Privileged critic and 8 table features. 104,906 weights.
- 1,433 iterations, 184 million decisions.
- Results against v3: pooled heads-up +2.1 ± 1.2 points over 11 opponents, but −3.7 ± 3.8
  against the held-out rival, −177 ± 42 bb/100 in rival cash, and −5.3 ± 3.7 and −6.9 ± 3.5
  at the Chipzen-like 6-max lineups A and B. It learned to overbet the PHH bot, which almost
  never folds to big bets, and lost to every opponent it had not trained against.
- Since v4, only held-out opponents decide what ships. The 2×-pot raise stayed in the action set.

### v5, one policy for both formats (2026-11-27), not shipped

`training/v5.sh`, run `v5_s515`, 12 hours of PPO from v3 widened to seven actions.

- Rule-bot seats became a population of bots that track ranges and read bet sizes, in seven
  archetypes. Bots built on other methods (effective hand strength, simulation, and a frequency
  exploiter) took 30% of those seats. Style and SDK bots were held out.
- One row of inputs per opponent seat instead of table averages, with the statistics dropped
  or perturbed 20% of the time. Holding the statistics at their defaults had made v3 much
  better at tight 6-max tables (lineup A first place from 28.3% to 61.8%).
- Persistent tables, with 60% freezeouts on Chipzen's blind schedule.
- Half the sessions multiway, and one policy for both formats.
- 120,266 weights. 621 iterations, 80 million decisions.
- Results against v3: lineup A 78.1% first place against 28.3% (+49.8 ± 3.6), lineup B +14.9
  ± 3.8, but heads-up −6.9 ± 1.4 pooled and −10.0 against the rival. Entropy fell from 0.64 to
  0.28 late in training. Checkpoint 200 was about even with v3 heads-up and +52 ± 6 on lineup A.
- v6 split the formats into separate policies and held entropy at a target.

### v6, separate heads-up and 6-max policies (2026-11-28)

`training/v6.sh`, one 32-core FarmShare job per format: runs `v6_hu_s616` and `v6_6max_s616`.

- One token per opponent seat (28 numbers and 12 range features), and a candidate-action head
  that scores each action from its 8 chip-effect numbers. 259 state numbers. 149,963 weights.
- Each format's range model retrained on its own tables, kept only if its validation loss beat
  the shipped one: 6.847 against 6.920 heads-up, 6.820 against 6.917 at 6-max.
- Distillation of the starting policy on 2 million decisions (99.3% to 99.7% top-action
  agreement), then 11 hours of PPO with the entropy held near a target and each opponent
  type's share of hands balanced. `cfr_bot` joined the training opponents.
- Heads-up started from v3, since no v5 checkpoint beat it heads-up. 6-max started from v5
  checkpoint 200.
- 6-max: 387 iterations, 49.8 million decisions. Against v5 checkpoint 200: lineup A +3.7 ±
  3.4, B +9.2 ± 3.9, six seats +7.6 ± 2.8. Against v3: A +50.4 ± 3.7, B +17.9 ± 3.8. Shipped
  in images v6 to v6.3.
- Heads-up: 942 iterations, 121.3 million decisions. Against v3: −0.6 ± 1.3 pooled and −1.3 ±
  3.7 against the rival. A follow-up on identical decks measured each step against v3 in
  rival freezeouts: the new range model alone +2.7 ± 2.4 points, the distilled student +2.9 ±
  2.6, the final policy +3.6 ± 4.1. The range model accounts for most of the gain, and the 11
  hours of PPO changed nothing measurable. Built into image v6.1.
- The heads-up runs that followed (RESULTS.md) changed the opponent mix, the reward, and the
  starting weights, and none beat v3. Training against copies of real bots came next.

### Copy-trained heads-up policy (2026-12-03)

`training/hu_copies.sh`, run `hu_copies_s929`, 8.5 hours on 32 cores.

- Copies of recorded Chipzen bots, behavior-cloned from replays that show every hole card, in
  about a quarter of sessions. Half the usable copies were held out.
- Started from the v6 heads-up distilled student, before v6's PPO.
- CFR opponents with blueprints for each stack depth, Chipzen's blind levels, the 4-bet prior,
  and 2,000 equity deals in training as in play. No `exploit_bot` and no style bots. Rewards
  in the match's starting big blind, with returns carried across hands.
- Iteration 250 of 289 selected, after 32.2 million decisions. Against v6 heads-up on the 12
  held-out copies: 66.6% match wins against 64.7% (+1.9 ± 0.9, higher on 9 of 12). Even
  against the rival, the PHH bot, and `cfr_bot`. Later confirmation seeds put it +2.5 ± 1.0
  above v6.
- The heads-up policy of images v6.2 to v6.4, at 2,000 equity deals.

### Heads-up specialists (2026-12-04 to 12-14)

One policy per opponent, fine-tuned from `hu_copies_s929` iteration 250 against that bot's copy.
The bot looks up the opponent's display name in `models/hu/specialists/index.json` and falls
back to the base policy.

- Fixed-copy test (`hu_specialists_s939`): 150 iterations against a single copy each, under
  three hours, took three opponents from 56% to 66%, 66% to 96%, and 76% to 99% match wins.
- First set (2026-12-06, runs `hu_spec_top_s951` and `hu_spec_rest_s953`): against the copies they
  trained on, about +13 points for the strongest bots and +20 for the rest. A transfer check
  (`hu_spec_check_s952`, trained on a copy fitted on half a bot's matches, scored on a copy
  fitted on the other half) kept about 70% of the gain. 51 specialists went into image v6.3,
  leaving out four whose transfer check showed no gain.
- Second set (2026-12-13, run `hu_spec_gold_s961`): 19 specialists against copies refitted on
  4,334 newer matches, 6.0 million decisions in 10.7 hours. The transfer check
  (`hu_spec_gold_check_s962`) kept 54% of the gain, and three specialists fell below the base
  policy after an early peak. Image v6.4 has 61 specialists: v6.3's 51 with five replaced, and
  ten added. Some use an earlier checkpoint where the transfer check peaked early.

### v7, one network per format (2026-12-04), abandoned

`training/hu_v7.sh` and `training/sixmax_v7.sh`, runs `hu_v7_s1031` and `sm_v7_s1061`.

- Trained on the real objective: winning the match heads-up, and advancing with chips carried
  at 6-max, with per-hand rewards from potential-based shaping.
- A public trunk, initialized from the opponent model (see RESULTS.md), feeds a policy trunk
  that sees our cards and gets our equity against each predicted range, computed the same way
  in training and play. The tracker statistics, calibrator, 4-bet prior, and rules after the
  policy were removed.
- Policy trunk width 128 with 3 layers, public trunk width 64 with 2 layers. 830,329 weights.
- Heads-up: distilled from `hu_copies_s929` iteration 250 (90.2% top-action agreement), then
  315 PPO iterations over 23 hours, 30.4 million decisions. The selected checkpoint ended 1.8 ±
  1.1 points below iteration 250 on the held-out copies, and behind v6 against the rival (−4.3 ±
  3.7), the PHH bot (−8.6 ± 4.8), and `cfr_bot` (−5.1 ± 5.0). The critic's error rose
  through training.
- 6-max: 50 PPO iterations before the 8.65-hour time limit. Even with v6 in simulated
  tournaments, behind at the Chipzen-like lineups (A −13.5 ± 7.4, D −7.0 ± 7.4).
- Both runs trained mostly against self-play and their own snapshots, and the 6-max field had no
  tight bots or calling stations. The heads-up policy did not learn to exploit even the copies
  it trained against, while the specialists gained 10 to 30 points against theirs.

### format6, 6-max for the daily event (2026-12-08)

`training/format6.sh`, run `format6`, 9 hours.

- A fine-tune of the v6 6-max policy with the same trainer and network. Only the tables and
  the reward change, so training starts at the deployed strength.
- Tables follow the event's format: first-round tables that stop at three players with chips
  carried, rising blinds, and a final played to one. 3,157 table starts recorded from the event
  replica (`sim/chipzen_event.py`). Copies fitted on half of each bot's matches, plus five
  copies fine-tuned by reinforcement learning, fill 80% of sessions, past versions 15%, and
  self-play 5%.
- 271 iterations, 27.2 million decisions. Iteration 90 selected, after 9.0 million.
- Against v6 6-max in 600 paired replica events with the held-out copies: +8.7 ± 4.8 points of
  event wins (31.8% against 23.2%), and +7.0 ± 4.5 on fresh seeds. Lineups A +4.0 ± 4.9, B
  +17.0 ± 6.0, C +0.7 ± 5.1, D +9.0 ± 5.1. It plays more hands, raises more, and limps less.
- A second round from iteration 90 on the newer field (`format6b`, 2026-12-14) found no gain.
- The 6-max policy of image v6.4.

## Chipzen images

| Image | Built | 6-max policy | Heads-up policy | After the policy |
| --- | --- | --- | --- | --- |
| v1 | 2026-11-23 | v3 | v3 | River solver on |
| v2 | 2026-11-24 | v3 | v3 | River solver off, heads-up all-in check on |
| v3 | 2026-11-25 | v3 | v3 | Refit all-in check, table all-in check, guards, 4-bet prior, 8,000 equity deals |
| v6 | 2026-11-29 | v6 | v3 | Guards off |
| v6.1 | 2026-12-02 | v6 | v6 | All-in check compares with checking when checking is free |
| v6.2 | 2026-12-04 | v6 | `hu_copies_s929` at 2,000 equity deals | Same |
| v6.3 | 2026-12-06 | v6 | v6.2 plus 51 specialists | Same |
| v6.4 | 2026-12-14 | `format6` | v6.2 plus 61 specialists | Same |

- v1 to v2: with the river solver off and the heads-up all-in check on, heads-up freezeouts
  against the rival rose +4.3 ± 3.9 points, to 56%. The solver had lost 36 ± 24 bb/100 to the
  policy playing alone.
- v2 to v3: +2.7 ± 1.2 points heads-up over 2,000 pairs, and six-seat first place from 45.2%
  to 50.9%. That six-seat test rewards the limp-and-shove leak, so it overstates v3.
- v3 to v6: guards off, measured on v3 first (lineup A +2.3 ± 1.4, B +3.6 ± 2.3, heads-up
  even).
- v6 to v6.1: the free-check fix gained +1.1 ± 0.6 points of 6-max first place, pooled over
  four lineups.
- v6.4 runs v6.3's code unchanged.
- In-image timing, v6.1 under emulation at 0.5 CPU and 256 MB: 24.6 ms per decision on
  average, 172 ms at most.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](LICENSE).
