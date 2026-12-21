# Results

What has been tested and what came of it, by topic. Each version's own results are in
[VERSIONS.md](VERSIONS.md), and open work is in [PLAN.md](PLAN.md). Differences are paired, with
95% intervals. Points are percentage points of match wins heads-up and of first places at 6-max.
Per-run numbers are in `training/runs/<run>/report.md`.

## Training opponents

- Style bots that call whenever their equity against random hands beats the price. They taught
  the policy to limp, then shove for many times the pot against tight players, because a tight
  style bot pays off huge shoves. v3's live 6-max losses came from this. v5 replaced them with a
  population of bots that track ranges and read bet sizes, in seven archetypes.
- A bot built from human hand histories (the PHH bot) as a training opponent (v4). It almost
  never folded to big bets, because folded hands are rarely shown in the data. The policy
  learned to overbet it and lost to every held-out opponent. It is an evaluation opponent only.
- Bots built on other methods: effective hand strength, simulation, a frequency exploiter, and
  CFR. Only `cfr_bot` tests the policy. The policy beats the exploiter by over 1,000 bb/100,
  which teaches it little.
- Self-play against a pool of past policies, some given exaggerated styles. Until 2026-11-30
  pool seats played below their real strength because they lacked the per-seat inputs. Fixed.
- Broader heads-up coverage (runs `hu_cover_s828` and `hu_coverrule_s828`): less self-play,
  styled CFR opponents, and fading the bots the policy beats easily. The policy got worse as it
  trained (−8.0 ± 3.9 against the rival relative to v3 at iteration 300) and learned to
  over-shove short stacks, probably because the CFR bots then played every stack depth as if it
  were 100 big blinds. Depth blueprints fixed those bots. The run has not been repeated.
- An exploiter league (run `league`), alternating exploiters trained against the policy with
  policy training against every exploiter so far. Exploiter margins over five rounds were −50,
  +21, −73, +114, and −3 bb/100, and continuing the best round for 853 iterations (run `refine`)
  raised training results but not evaluated ones.

### Copies of recorded Chipzen bots

- Heads-up copies (`training/chipzen_clone.py`, `field/clone_bot.py`). Because the recorded
  top-bot matches show every hole card, one network with a vector per bot learns each bot's
  action from its cards and the situation. On each bot's latest matches the copies predict decisions far
  better than the bot's frequency table, more data still helps, and most of these bots play close
  to fixed rules. About half the copies match every style statistic of the real bot. v6 heads-up
  beat all ten of the best copies, 56% to 79%, and the copies keep part of the bots' relative
  strength.
- Training against them produced the deployed heads-up policy (`hu_copies_s929`, in
  VERSIONS.md). Its held-out-copy and training-copy gains were similar, which by itself does not
  show a ceiling for a shared policy.
- Specialists measure how exploitable each copy is. Trained against one fixed copy, specialists
  gained 10 to 30 points, far more than the shared policy. Most copies leave a large margin to a
  policy that knows whom it faces. Against the two strongest bots the gain was small even
  against the training copy.
- Six-max copies (`field/clone6_bot.py`, fitted on 360 recorded tables plus the same bots'
  heads-up decisions) match the real bots' action frequencies but win fewer showdowns. In the
  event replica (`sim/chipzen_event.py`) the strongest bot's copy wins far less often than the
  real bot, and v6 wins far more often than its live record. Adding in-match opponent statistics
  and equity against a likely range as copy inputs improved the fit a little but not the
  strength. The replica is fit for paired comparisons only. The copies reproduce how often each
  bot takes each action but not how much it wins.
- Fine-tuning the strongest 6-max copies by reinforcement learning, with a KL penalty to keep
  them close to the cloned policy (`training/copy_rl.py`). The first run (`copy_rl`) charged the
  KL as a reward per decision, which pays a copy to bust out early, and every penalty turned the
  copies into shove bots. With the KL as a per-decision term of the loss (`copy_rl2`) the five
  strongest copies kept their style and gained on every replica measure, closing about a third
  to half of the gap to the real records before training leveled off. The size of the KL cost
  mattered little. Against this field v6.3 did slightly worse in the replica, and the strongest
  bot's copy finished above it, still short of its real record.

## Sessions, reward, and objective

- Training tables used to be rebuilt every iteration, so almost every decision came from a
  match's first 20 hands. Persistent tables and freezeouts on Chipzen's blind schedule (v5)
  fixed that.
- Reward counted in the match's starting big blind instead of the current one (run
  `hu_basebb_s727`): −5.6 ± 3.9 against the rival relative to v3. Carrying returns across hands
  to the end of the match (`hu_crosshand_s727`) recovered most of that (−1.3 ± 3.9), and the
  copy-trained run kept both. Neither beat v3.
- All-in luck removed from rewards and evaluation: the expected result of the runout replaces
  the dealt one. In use.
- A value head that sees the opponents' cards (the privileged critic), used only in training.
  In a 30-iteration A/B, learning was steadier and results were mixed. In use since v4.
- A match-win model after the policy that stops all-ins which lower the chance of winning the
  match. It helps freezeouts. On 2026-12-01 it was changed to compare an all-in with checking
  when checking is free, for +1.1 ± 0.6 points of 6-max first place. Turning it off never helped
  heads-up.
- The match objective with potential-based shaping (v7) did not beat chips per hand, though it
  changed several things at once.
- Training on the daily event's format (`format6`) gained about seven to nine points of event
  wins in the replica. It became the 6-max policy of v6.4.

## Training method

- PPO stops improving after about 100 to 150 iterations. Longer runs, more entropy, and averaged
  weights did not reliably help. v5's entropy collapsed late in training and its heads-up play
  got worse. v6 holds entropy at a target.
- Warm start against random initialization (runs `hu_warm_s727` and `hu_fresh_s727`, 300
  iterations each on a stronger mix, with `cfr_bot` in half the rule-bot seats and no exploit,
  style, or SDK bots). The warm arm started from the v6 heads-up distilled student. On
  confirmation seeds against v3:

  | Arm | Rival freezeouts (points) | PHH freezeouts (points) | Rival cash (bb/100) |
  | --- | --- | --- | --- |
  | Warm | −2.5 ± 3.6 | −5.1 ± 4.3 | −5.6 ± 25.5 |
  | Fresh | +2.5 ± 4.1 | −14.9 ± 4.8 | +3.0 ± 26.7 |

  The fresh run reached v3's level against the rival in about 1.5 hours and stayed there, while
  losing badly to the PHH bot. Neither beat v3. The starting weights are not what limits
  heads-up strength.
- Distillation into a new architecture keeps play nearly identical: 99.3% to 99.7% top-action
  agreement for v6, and +0.2 ± 1.9 rival freezeout points between the v6 student and its
  teacher. v7's larger network reached 90.2%.
- One shared policy for both formats (v5) fixed the 6-max leak and lost heads-up strength. v6
  trains separate policies.
- Early checkpoints that led on one set of seeds usually fell back on another. Small differences
  need pooled seed sets.

## Inputs and architecture

- Opponent statistics averaged over the table blurred a nit and a maniac together. v5 gives the
  policy one row per opponent seat, and v6 one token per seat.
- Holding the opponent statistics at their defaults made v3 much better at tight 6-max tables
  (lineup A first place from 28.3% to 61.8%), which showed they were being misused. v5 trains
  with them sometimes hidden or perturbed.
- v6 added a summary of each opponent's predicted range and, for each action, a description of
  what it would do in chips (the candidate-action head).
- A 2×-pot raise joined the action set in v4, making seven actions.
- The hand-query network encodes the public state once and scores every possible hand against
  it. It reproduces the policy and makes range estimation fast. Deciding with it (run folder
  `v4`) gained nothing.
- Width 64 and two layers for every shipped policy (149,963 weights since v6). v7's width-128,
  three-layer policy trunk came with a new objective and new inputs. Model size has not been
  tested on its own.

## Reads

- The range model scores cards and hand classes rather than each combo, because a free
  per-combo version memorized its training sessions.
- Match memory (each opponent's last 24 hands) adds almost nothing to the reads.
- A calibrator flattens an opponent's reads toward uniform when their showdowns contradict them.
  Before it, reads were worse than a uniform guess against stations and maniacs.
- Real hands in range training (v4) improved the reads of real 4-bets.
- A tighter prior is blended into the read of a deep preflop 4-bet. Kept.
- Range models retrained on each format's own tables (v6) account for most of v6's heads-up gain
  over v3: +2.7 ± 2.4 rival freezeout points from the range model alone.
- Reads by Bayes over our own policy beat the range model against copies of the policy and lose
  to it against opponents neither has seen.
- The live bot estimates equity from 8,000 deals instead of training's 64. Slightly better, but
  training and play then see different inputs. The copy-trained heads-up policy trains and plays
  at 2,000.

### Opponent model

A redesign meant to replace the tracker, the match memory, the calibrator, and the 4-bet prior.
After each hand a small network encodes each opponent's play in it into a vector, and the
opponent's state is the equal-weight average of those vectors so far, plus the hand count. The
range transformer reads the current hand and that state, and a reply head predicts each combo's
answer (fold, call, or raise) to each of our candidate actions. The gates: beat the current reads
on held-out opponents, and tell apart pairs of opponents with the same overall statistics and
different behavior in particular spots. None of the phases passed the paired gate. The v7 runs
used its trunk.

- Phase 1, heads-up, offline (2026-12-02, `training/train_opponent.py`, run `opponent_v1`). A
  fully free combo head memorized again, so the combo head became a factored base plus a shared
  per-combo network. Against opponents from the training mix it read better than the shipped
  model with its calibrator, mostly through the current-hand read. Against held-out opponents it
  was only even with the shipped model's raw reads, and the opponent state added almost nothing.
  The state read nits within a few hands and stations and loose players within about ten, never
  read `cfr_bot` or copies of the policy, and slightly hurt after a single hand. It recognized
  the training archetypes rather than conditional behavior.
- Phase 1b (2026-12-02, `opponent_v2`). The model no longer saw our hole cards, which only remove
  blocked combos at the end. Each simulated opponent was asked how it would answer every one of
  our actions, most population bots drew each parameter independently, and recorded heads-up
  Chipzen matches with every hole card joined the training data. Reads beat the shipped model
  with its calibrator on held-out simulated opponents and on held-out real bots, most on the
  river and facing big bets, mostly through the current-hand read. The state added a little after
  about five hands, and its value for predicting replies grew past 50 hands. On held-out real
  bots the reply predictions trailed a plain running count of each bot's replies. Starting the
  state from a known bot's last 200 hands helped early in a match. Starting from all its hands,
  or from another version of the bot, hurt.
- Phase 1c (2026-12-03, `opp1c`). An extra loss trained the state to predict each simulated
  opponent's own parameters, sessions ran to 450 hands, and attention over past hands was
  compared with the average. Attention was slightly worse everywhere, and the extra loss left
  reads and replies where they were. The state told the paired opponents apart better than the
  tracked statistics, but predicted the same fold rate to large bets for both. At 20 to 50 hands
  an opponent faces only a few large bets, and even an ideal estimator could show only part of
  the gap.
- Phase 1d (2026-12-03, `opp1d`). Copies of recorded bots played 30% or 60% of the simulated
  sessions. The paired gate was judged against an ideal estimator's large-bet fold gap at the
  same hand counts. Reads improved slightly with more copies, and the state told the paired
  opponents apart with accuracy about 0.9, but the predicted large-bet fold gap stayed near zero
  against an ideal of about 0.09. Replies on held-out real bots still trailed the running count
  in every bin.
- In the reply head the opponent state and our candidate action are added before one small
  layer, so an effect of the state that depends on bet size is hard to express. Heads-up matches
  last about 40 hands. Within a match, most of a read must come from what bots in general do.

## Search

- A river CFR re-solve (Discounted CFR over the 1,326 combos) lost 36 ± 24 bb/100 to the policy
  playing alone. Off since image v2.
- River re-solve diagnosis (2026-12-06, `sim/river_diag.py`). Valued exactly at each river
  decision, the re-solve beats the policy when it knows the opponent's true range, and loses with
  the range model's read, which is far from the true range. Our own range and the bet sizes make
  no measurable difference. In complete matches against the strongest current bots, with the
  opponent's range taken from a copy fitted on other matches of the same bot, the re-solve was
  even with the policy (+1.5 ± 2.5). With the read it lost 4.5 ± 2.4. In self-play the policy
  loses about 1.5 big blinds per river decision to the exact-range re-solve, mostly calling and
  folding badly against bets, so the river is a learnable weakness of the policy.
- A safe re-solve (Maxmargin or the CFR-D gadget with the policy as blueprint, in
  `nlhe/safe_resolve.py`) needs no opponent range. It never did worse than the policy against a
  best response, and improved the worst case by about 3 big blinds per opponent hand. Against
  the true opponent it lost 0.2 to 0.5 big blinds per river decision, and it took up to 8 s per
  decision on a Mac. Off.

## Rules after the policy

- Guards that turn big raises into all-ins and overrule folds at a good price. They patched v3
  at first and later cost results at 6-max (off: lineup A +2.3 ± 1.4, B +3.6 ± 2.3). Off since
  image v6.
- A push/fold chart at short stacks did not help. Off.

## CFR opponents

- `cfr_bot` plays a 100 bb blueprint (128 card buckets per street, three raise sizes) with river
  search, at about v3's strength.
- Blueprints at 7 to 60 big blinds fixed its short-stack calling and made it stronger on
  Chipzen's blind levels: the depth bot beat the 100 bb bot in 54.4 ± 1.9% of 1,000 pairs. Nine
  more hours on the 100 bb blueprint changed nothing.

## Evaluation

- Results against training opponents do not predict held-out results. v4 looked healthy in
  training and lost every held-out test.
- Comparisons on the style bots favor v3, which trained against them. The rival is the cleanest
  heads-up test.
- Fixed blinds hide short-stack play. Chipzen's blind levels are the main heads-up test.
- Three- and four-seat lineups showed v6 is not weaker short-handed against the held-out bots.
- Slumbot plays 200 big blind cash hands, a depth outside most training. v3 lost to it (−41 ±
  33 bb/100 over 15,000 hands).
- 400 to 600 paired matches measure match wins to about ±3 to 4 points, and each training arm is
  a single run, so a gap of a few points between arms needs more seeds.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](LICENSE).
