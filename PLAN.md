# Plan

What the bot runs now, what is left to try, and what has been tried. How data moves through
the bot and its training is in [PIPELINE.md](PIPELINE.md). Per-run numbers are in each run's
`training/runs/<run>/report.md`, and the longer write-ups of earlier runs are in git history
(this file was `BROAD_STRUCTURAL_DECISIONS.md` up to commit 7b5afc0, and the README carried
the run histories until then).

## Current setup

- 6-max policy: v6, trained on tables of three to six players.
- Heads-up policy: the copy-trained checkpoint (`hu_copies_s929`, iteration 250) at 2,000
  equity deals, used for every hand dealt heads-up. From v6.3, a per-opponent specialist's
  weights replace it when the opponent's name is in `models/hu/specialists/index.json`.
- Range models: one per format, retrained in v6.
- After the policy: the all-in check against a match-win model, which compares an all-in
  with checking when checking is free and with folding otherwise. The guards, the
  push/fold table and the river solver are off.
- Chipzen image: v6.2; v6.3 (v6.2 plus the specialists) is built.
- CFR opponent: `cfr_bot`, with blueprints at 7, 10, 15, 25, 40, 60 and 100 big blinds.

## Standing decisions

- Separate heads-up and 6-max policies, chosen by the number of players dealt into the hand.
- A new architecture starts by distillation from the best existing policy for its format.
- PPO is the learning method. CFR supplies opponents.
- Behavior changes go through training (action set, opponents, reward, inputs) rather than
  new rules that override the policy.
- Only opponents held out of training decide what ships: the rival, the Chipzen-like bots,
  the PHH bot, Slumbot and live Chipzen.
- Architecture changes are made a few at a time on principle. Benchmarks catch clear
  regressions; they do not decide each change, and small differences are not chased.

## To do

Ordered by expected effect on the deployed bot.

Search, heads-up first. The per-opponent specialists found little to exploit in the strongest
bots, so results against them depend on how well the bot plays in general. Search at decision
time, in the style of DeepStack, computes its strategy from the networks' ranges and values, and
its results are distilled back into the policy at the end:

- [x] River re-solve done right. At the river the showdown value is exact, so the search needs
  only the two ranges: ours from our own policy's action probabilities for every hand, the
  opponent's from the range model. First find out why the earlier re-solve lost to the policy
  (run it with exact ranges in self-play, where both strategies are known), then fix the
  ranges, add protection against a wrong opponent range, and test on complete matches against
  held-out opponents. This decides whether the steps below go ahead.
  Diagnosis (2026-12-06, `sim/river_diag.py`): valued exactly at each river decision, the
  re-solve beats the policy when it knows the opponent's true range, and loses with the range
  model's read, which is far from the true range. Our own range and the bet sizes make no
  measurable difference. In complete matches against the strongest current bots, with the
  opponent's range taken from a copy fitted on other matches of the same bot, the re-solve was
  even with the policy (about +1.5 points, within noise); with the read it lost about 4.5
  points. Not shipped. In self-play, where the true range follows from the history, the policy
  loses about 1.5 big blinds per river decision to the exact-range re-solve, mostly calling and
  folding badly against bets, so the river is a learnable weakness of the policy.
  A safe re-solve (Maxmargin, or the CFR-D gadget, with the policy as blueprint;
  `nlhe/safe_resolve.py`) needs no opponent range. It never did worse than the policy against a
  best response, and improved the worst case by about 3 big blinds per opponent hand. Against
  the true opponent it lost 0.2 to 0.5 big blinds per river decision, both in self-play and
  against held-out copies. It also took up to 8 s per decision on the Mac. Off.
- [ ] Exact river values in training. In training both players' hands and strategies are
  known, so each of our river decisions can be valued exactly against the opponent's true range
  and strategy. Train on those values instead of sampled outcomes, which teaches the policy the
  re-solve's river play without searching at decision time.
- [ ] A river value network that predicts every hand's value at the start of a river from the
  pot, the board and both ranges, trained on river spots solved by the river solver. Checked
  against solved spots it did not train on.
- [ ] Turn search with that network at the river-card leaves, within Chipzen's budget (5 s per
  decision on half a CPU, NumPy only).
- [ ] A flop network and flop search, if the turn pays off. Preflop stays with the policy.
- [ ] Distill the searched strategies into the policy.
- [ ] Six-max search, later.

v7, a redesign built alongside the current architecture, one model per format, each trained
separately:

- [ ] Train on the real objective. Heads-up: winning the match. 6-max tournaments: tables play
  down to the players who advance (usually 3), chips carry over, and the final table pays only
  the winner, so the reward for a first-round table is the fitted value of advancing with the
  chips carried. Rewards per hand come from potential-based shaping with a fitted estimate of
  the final payoff, which leaves the best policy unchanged. Players left, the advance count,
  every stack and the blind level are inputs. The all-in check after the policy goes.
- [ ] One network that reads opponents and acts. A public part with no access to our cards
  (the opponent model: per-hand encoder, equal-weight opponent state, range over all 1,326
  combos) feeds a policy part that sees our cards. The policy gets our equity against each
  predicted range, computed the same way in training and play. Predicting the opponent's cards
  stays a training target on simulated and recorded hands. The tracker statistics, calibrator,
  4-bet prior, match memory and rules after the policy go.
- [ ] Width 128. Each format starts from its opponent model and a distillation of its best
  current policy, then PPO on the real objective.
- [x] First heads-up v7 run (2026-12-05, run `hu_v7_s1031`, 315 PPO iterations over 23 hours).
  Distillation matched the copy-trained policy, and PPO then wandered around that level with
  no trend. The selected checkpoint ended about 2 points below the copy-trained policy on the
  held-out copies and behind it against the rival and the PHH bot. It did no better against
  the training copies either: the shared policy did not learn to exploit even the opponents
  it trained against. The critic's error rose through training. Not shipped.
- [x] Specialists trained against single fixed copies, as a measure of how much those copies
  can be exploited (2026-12-04, run `hu_specialists_s939`). Starting from the copy-trained
  heads-up policy and training only against one held-out copy for under three hours, two
  specialists went from about 66% and 76% match wins to about 96% and 99%; against the hardest
  copy the specialist went from 56% to 66%. Most copies leave a large margin to a policy that
  knows whom it faces, which the shared policy does not capture.
- [x] Per-opponent heads-up specialists for the current season's bots (2026-12-06, runs
  `hu_spec_top_s951`, `hu_spec_check_s952`, `hu_spec_rest_s953`). One specialist per bot,
  trained against a copy fitted on all of that bot's recorded matches; the bot picks it by the
  opponent's name. Against those copies the specialists gained about 13 points over the
  copy-trained policy for the strongest bots and about 20 for the rest. A transfer check
  (trained against a copy fitted on half of a bot's matches, scored against a copy fitted on
  the other half) kept about 70% of the gain and never fell below the starting policy; for the
  two strongest bots the gain was small even against the training copy. Packed into image
  v6.3, leaving out the specialists whose transfer check showed no gain.
- [ ] A training field that looks like the real one. The first v7 runs trained mostly against
  self-play and their own snapshots. The heads-up run kept improving against those while its
  match wins against the copies and the style bots slipped. The 6-max run, after only 50 PPO
  iterations, was even with v6 in simulated tournaments but well behind it at tables of tight
  bots and calling stations, which its field never contained. Copies of real bots should be
  most of the field, with self-play and strong opponents kept as a minority for robustness.
  6-max needs copies fitted from the recorded 6-max tables, and its rollouts need to be faster.
- [ ] Known opponents. The bot sees each opponent's name at the start of a match, and the
  recorded matches hold thousands of hands for many bots. Start a known bot's opponent state
  from its own recorded hands (the same equal-weight average, extended across matches), and
  train with copies whose states start the same way, so the policy learns to exploit an
  opponent it knows. Unknown bots start from an empty state as now.

Reads and opponent modeling

- [ ] Opponent model redesign, replacing the tracker, the match memory, the calibrator and the
  4-bet prior:
  - After each hand, a small network encodes each opponent's play in it (actions, sizes,
    position, and their cards only if shown) into a vector. An opponent's state is the average
    of those vectors over every hand so far, each hand weighted equally, plus the hand count.
  - The range transformer reads the current hand and that state and outputs a probability for
    each of the 1,326 combos, with no factored head. An early free per-combo head memorized
    its training sessions on much less data, so it needs regularization.
  - For each of our candidate actions, it also predicts the opponent's response (fold, call or
    raise) for each combo they could hold. The range weighted by the call probability is the
    calling range, so "only stronger hands call" is explicit.
  - The policy gets, per action: the fold, call and raise probabilities and our equity against
    the calling range. It also gets our equity against the whole range (the value of checking
    down), each opponent's state, chips and bets, and the actions' chip effects. A learned
    summary of the full range is a later test.
  - The all-in check takes its fold probability and calling range from the same outputs.
  - Order: train the encoder and range transformer together on simulated sessions (labels: the
    opponent's real cards and their next actions), compare with the current reads on held-out
    opponents and as hands accumulate, test pairs of opponents with the same overall
    statistics and different behavior in particular spots, then distill and train the policy.
  - Realistic, varied training opponents decide whether the state learns real opponent
    modeling or only tells the training archetypes apart.
  - Phase 1, heads-up, offline (2026-12-02, `training/train_opponent.py`, run
    `opponent_v1`): a fully free combo head memorized again, so the combo head is a factored
    base plus a shared per-combo network. Against opponents from the training mix it reads
    better than the shipped model with its calibrator, mostly through the current-hand read.
    Against held-out opponents it is only even with the shipped model's raw reads, and the
    opponent state adds almost nothing there. The state reads nits within a few hands and
    stations and loose players within about ten, never reads `cfr_bot` or copies of the
    policy, and slightly hurts after a single hand. It fails the paired test: it recognizes
    the training archetypes rather than conditional behavior.
  - Phase 1b (2026-12-02, run `opponent_v2`): the model no longer sees our hole cards, which
    only remove blocked combos at the end. Each simulated opponent is asked how it would
    answer every one of our actions, most population bots draw each parameter independently,
    and recorded heads-up Chipzen matches with every hole card join the training data. Cards
    count as seen live only at a showdown the replay reaches; every known card is a label.
    Reads now beat the shipped model with its calibrator on held-out simulated opponents and
    on held-out real bots, most on the river and facing big bets. Most of that gain comes from
    the current-hand read; the opponent state adds a little more after about five hands, and
    its value for predicting replies grows past 50 hands. On held-out real bots the reply
    predictions trail a plain running count of each bot's replies, though they beat it on
    later matches of bots seen in training. Starting the state from a known bot's last 200
    hands helps early in a match; starting from all its hands, or from another version of the
    bot, hurts. It still fails the paired test: the averaged state does not pick up folding
    that depends on bet size.
  - Phase 1c (2026-12-03, run `opp1c`): an extra loss trains the state to predict each
    simulated opponent's own parameters, sessions run to 450 hands, and attention over past
    hands (no order information, so every hand is judged by the same rule) was compared with
    the average. The average stays: attention was slightly worse everywhere. The extra loss
    left reads and replies where they were. The state now tells the paired opponents apart
    better than the tracked statistics, but still predicts the same fold rate to large bets
    for both, and barely recovers how much an opponent reads bet size. At 20 to 50 hands an
    opponent faces only a few large bets, so even an ideal estimator could show only part of
    the observed gap; the gate asks more than the data allows at that point. On held-out real
    bots, reply predictions still trail a running count of each bot's replies, because the
    model stays close to the simulated population for bots unlike it.
  - Phase 1d (2026-12-03, run `opp1d`): copies of recorded bots played 30% or 60% of the
    simulated sessions, from a copy network that never saw the held-out real bots. The paired
    gate is now judged against an ideal estimator's large-bet fold gap at the same hand counts,
    and replies on held-out real bots must beat a running count of each bot's replies in every
    hands-seen bin. Reads improved slightly with more copies, and the state told the paired
    opponents apart better (accuracy about 0.9), but the predicted large-bet fold gap stayed
    near zero against an ideal estimate of about 0.09. Replies on held-out real bots still
    trail the running count in every bin, even in the first few hands, and the running count
    also matches the model on copies it trained against. The state carries the information;
    the reply prediction does not use it.
  - In the reply head the opponent state and our candidate action are added before one small
    layer, so an effect of the state that depends on bet size is hard to express. Heads-up
    matches last about 40 hands, so within a match most of a read must come from what bots in
    general do; per-opponent evidence is a few showdowns and a handful of big bets.
- [ ] Read check on real 6-max hands. The recorded top-bot set has about 300 6-max matches
  with every hole card, so the shipped 6-max reads can be scored exactly against the cards
  each player held, without a new download.

Training setup

- [ ] Corrected heads-up control run: depth-aware CFR opponents, Chipzen's blind levels in
  the evaluation, the same read inputs in training and play (equity deals and the 4-bet
  prior), and no `exploit_bot`. It is the baseline for testing new inputs.
- [x] Heads-up copies of recorded Chipzen bots (2026-12-02, `training/chipzen_clone.py`,
  `field/clone_bot.py`). The recorded top-bot matches show every hole card, so one network
  with a vector per bot learns each bot's action from its cards and the situation. On each
  bot's latest matches the copies predict decisions far better than the bot's frequency
  table, more data still helps, and most of these bots play close to fixed rules. About
  half the copies match every style statistic of the real bot. v6 heads-up beats all ten of
  the best copies, and the copies keep part of the bots' relative strength.
- [x] Copies in heads-up training, combined with the corrected control run (2026-12-03, run
  `hu_copies_s929`): copies at about a quarter of sessions, depth-aware CFR bots, Chipzen's
  levels, the 4-bet prior and 2,000 equity deals in training, no `exploit_bot`, half the
  usable copies held out. The selected checkpoint (the last one saved, at iteration 250 of 289,
  stopped by time) beat v6 by about 2 points of match wins on average against the held-out
  copies, gaining on 9 of 12, and was even with v6 against the rival, the PHH bot and
  `cfr_bot`. It improved the held-out-copy mean without a detected rival/PHH regression,
  though the reference intervals remain wide. Training-copy gains were similar, which does
  not establish a shared-policy ceiling. Fixed-opponent specialists and identity-conditioned
  controls should test how much additional exploitation is achievable.
- [x] Ship the `hu_copies_s929` checkpoint as the heads-up policy at 2,000 equity deals (image
  v6.2, 2026-12-05). The v7 run's confirmation seeds put it about 2.5 points above v6 on the
  held-out copies.
- [ ] Continue `hu_copies_s929` from its last checkpoint; the selected checkpoint was the last.
- [x] Six-max copies strong enough to train against. Copies of the daily 6-max event's field
  (`field/clone6_bot.py`, fitted on 360 recorded tables plus the same bots' heads-up
  decisions) match the real bots' action frequencies but win fewer showdowns. In the event
  replica (`sim/chipzen_event.py`) the strongest real bot's copy wins far less often than the
  real bot, and v6 wins far more often than its live record. Adding in-match opponent
  statistics and equity against a likely range as copy inputs improved the fit a little but
  not the strength: the copies still win far fewer showdowns than the real bots. The replica
  is fit for paired comparisons only. Cloning copies how often a bot acts, not its edge.
  Fine-tuning the strongest copies with reinforcement learning while a KL penalty keeps them
  close to the cloned policy (`training/copy_rl.py`): the first run charged the KL as a
  reward per decision, which pays a copy to bust out early, and every penalty turned the
  copies into shove bots. With the KL as a per-decision term of the loss (run `copy_rl2`) the
  five strongest copies kept their style and gained on every replica measure, closing about a
  third to half of the gap to the real records before training levelled off; the KL cost
  mattered little. Against this field v6.3 does slightly worse in the replica and the
  strongest bot's copy finishes above it, still short of the real records.
- [x] Six-max trained for the daily event's format: first-round tables that stop at three with
  chips carried, rising blinds, a final to one (`training/tourney.py`), with the copies,
  including the fine-tuned five, in the seats alongside self-play. Built as a fine-tune of the
  deployed 6-max policy with the trainer it came from (`training/ppo.py --event6-pool`): only
  the tables and the reward change, so training starts at the deployed strength; the v7
  network would start from a lossy distillation and trained far more slowly. Tables are
  starts recorded from the event replica (`training/event6.py`) with the learner in a random
  entrant's place; copies take the other seats, past versions or the learner a fifth of the
  sessions; final tables play to one, the deployed heads-up policy taking over at two players.
  Carried chips are valued by one edge fitted on the replica: the objective's own edge, scaled
  by the chips in play, valued any carried stack far above its chance of winning the event.
  Training uses copies fitted on half of each bot's recorded matches; checkpoints are judged in
  the replica on the other half's copies, then on the training field.
  Run `format6` (about 270 updates): every scored checkpoint won more replica events than the
  deployed policy against the held-out copies. The one picked, about a third of the way in,
  also won more on the training field and on fresh deals, by about seven points of event wins,
  and did as well or better on the four fixed 6-max lineups. It plays more hands, raises more
  and limps less. Later checkpoints were no better than it.
- [ ] Ship the format-trained 6-max policy and compare its live event results with v6.3's.
- [ ] All-in rule retest. Training with the all-in offered only near the largest regular size
  or at short stacks halved all-ins without hurting results, but the run it was tested in lost
  to v3 for other reasons. Retest inside a run that does not degrade.
- [ ] Width 128 against 64 with two layers, after the control run.

Stronger opponents

- [ ] A larger CFR abstraction: an overbet size, a small size and more card buckets. More
  training on the current abstraction no longer helps.
- [ ] A CFR blueprint near 30 big blinds. Hands at 20 and 30 big blinds share the 25 bb tree.
- [ ] Play Chipzen's leading bot and study the replays.

## Tried

Each line says what was tried and what came of it.

### Training opponents

- Style bots that call whenever their equity against random hands beats the price. They
  taught the policy to limp, then shove for many times the pot against tight players, because
  a tight style bot pays off huge shoves. v3's live 6-max losses came from this. v5 replaced
  them with a population of bots that track ranges and read bet sizes, in seven archetypes.
- A bot built from human hand histories (the PHH bot) as a training opponent (v4). It almost
  never folded to big bets, because folded hands are rarely shown in the data. The policy
  learned to overbet it and lost to every held-out opponent. It is an evaluation opponent only.
- Bots built on other methods: effective hand strength, simulation, a frequency exploiter and
  CFR. Only `cfr_bot` tests the policy. The policy beats the exploiter by over 1,000 bb/100,
  which teaches it little.
- Self-play against a pool of past policies, some given exaggerated styles. Until 2026-11-30
  pool seats played below their real strength because they lacked the per-seat inputs. Fixed.
- Broader heads-up coverage: less self-play, styled CFR opponents, and fading the bots the
  policy beats easily. The policy got worse as it trained and learned to over-shove short
  stacks, probably because the CFR bots then played every stack depth as if it were 100 big
  blinds. Depth blueprints fixed those bots. The run has not been repeated.
- An exploiter league, alternating exploiters trained against the policy with policy training
  against every exploiter so far. Exploiter margins swung from round to round, and continuing
  the best round did not help.

### Sessions, reward and objective

- Training tables used to be rebuilt every iteration, so almost every decision came from a
  match's first 20 hands. Persistent tables and freezeouts on Chipzen's blind schedule (v5)
  fixed that.
- Reward counted in the match's starting big blind instead of the current one: no better.
  Carrying returns across hands to the end of the match recovered what that lost, and the next
  heads-up run keeps it. Neither beat v3.
- All-in luck removed from rewards and evaluation: the expected result of the runout replaces
  the dealt one. In use.
- A value head that sees the opponents' cards, used only in training. Learning was steadier
  and results were mixed.
- A match-win model after the policy that stops all-ins which lower the chance of winning the
  match. It helps freezeouts. On 2026-12-02 it was corrected to compare with checking when
  checking is free, for a small gain at 6-max.

### Training method

- PPO stops improving after about 100 to 150 iterations. Longer runs, more entropy and
  averaged weights did not reliably help. v5's entropy collapsed late in training and its
  heads-up play got worse. v6 holds entropy at a target.
- Warm start against random initialization: the fresh run reached v3's level in about 1.5
  hours and stayed there. The starting weights are not what limits heads-up strength.
- Distillation into a new architecture keeps play nearly identical.
- One shared policy for both formats (v5) fixed the 6-max leak and lost heads-up strength.
  v6 trains separate policies.
- Early checkpoints that led on one set of seeds usually fell back on another. Small
  differences need pooled seed sets.

### Inputs and architecture

- Opponent statistics averaged over the table blurred a nit and a maniac together. v5 gives the
  policy one row per opponent seat, and v6 one token per seat.
- Holding the opponent statistics at their defaults made v3 much better at tight 6-max tables,
  which showed they were being misused. v5 trains with them sometimes hidden or perturbed.
- v6 added a summary of each opponent's predicted range and, for each action, a description of
  what it would do in chips (the candidate-action head).
- A 2x-pot raise joined the action set in v4, making seven actions.
- The hand-query network encodes the public state once and scores every possible hand against
  it. It reproduces the policy and makes range estimation fast. Deciding with it gained nothing.
- Width 64 and two layers throughout (about 150,000 weights in v6). Larger models are untested.

### Reads

- The range model scores cards and hand classes rather than each combo, because a free
  per-combo version memorized its training sessions.
- Match memory (each opponent's last 24 hands) adds almost nothing to the reads.
- A calibrator flattens an opponent's reads toward uniform when their showdowns contradict
  them. Before it, reads were worse than a uniform guess against stations and maniacs.
- Real hands in range training (v4) improved the reads of real 4-bets.
- A tighter prior is blended into the read of a deep preflop 4-bet. Kept.
- Range models retrained on each format's own tables (v6) account for most of v6's heads-up
  gain over v3.
- Reads by Bayes over our own policy beat the range model against copies of the policy and
  lose to it against opponents neither has seen.
- The live bot estimates equity from 8,000 deals instead of training's 64. Slightly better,
  but training and play now see different inputs.

### Rules after the policy

- Guards that turn big raises into all-ins and overrule folds at a good price. They patched
  v3 at first and later cost results at 6-max. Off.
- A push/fold chart at short stacks did not help. Off.
- A river CFR re-solve lost to the policy playing alone. Off. Its range reconstruction and
  lack of subgame safety were never fixed.

### CFR opponents

- `cfr_bot` plays a 100 bb blueprint (128 card buckets per street, three raise sizes) with
  river search, at about v3's strength.
- Blueprints at 7 to 60 big blinds fixed its short-stack calling and made it stronger on
  Chipzen's blind levels. Nine more hours on the 100 bb blueprint changed nothing.

### Evaluation

- Results against training opponents do not predict held-out results. v4 looked healthy in
  training and lost every held-out test.
- Comparisons on the style bots favor v3, which trained against them. The rival is the
  cleanest heads-up test.
- Fixed blinds hide short-stack play. Chipzen's blind levels are now the main heads-up test.
- Three- and four-seat lineups showed v6 is not weaker short-handed against the held-out bots.
- Slumbot plays 200 big blind cash hands, a depth outside most training. v3 lost to it.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](LICENSE).
