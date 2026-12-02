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

The heads-up policy starts from v3 and the 6-max policy from v5's checkpoint at iteration
200. A sweep of v5 checkpoints on v5's evaluation seeds (heads-up
freezeouts, 200 pairs against each opponent, luck-adjusted points of match wins; first
place at Chipzen-like table A over 300 matches):

| Iteration | Heads-up vs v3: rival, tag, nit, push/fold, lag | Table A vs v3 |
|---|---|---|
| 50 | −10, −7, −5, −10, −5 | +25 |
| 100 | −7, −10, −8, −10, −6 | +37 |
| 200 | −4, −1, +5, −1, −6 | +52 |
| 300 | −2, −1, +3, −5, −6 | +48 |
| 450 | +2, −4, −3, −7, −3 | +40 |
| 621 (final) | −10, −13, −16, −14, −10 | +50 (1,000 matches) |

Heads-up strength dipped early, recovered to about even with v3 by iteration 200, and fell
again over the last stretch while entropy dropped from about 0.45 to 0.28. The table A gain
was in place by iteration 200. No checkpoint beats v3 heads-up, so the heads-up policy keeps
v3 as its start. On the same first 300 seeds of each Chipzen-like table, checkpoint 200
gained 52 ± 6 first-place points over v3 at table A and 14 ± 7 at table B, against 47 ± 7
and 9 ± 7 for the final weights. On the mixed 6-seat table, whose bots v3 trained against,
it trailed v3 by 8 ± 5 points over 600 matches, close to the final weights' 9 ± 5 on the
same seeds. The 6-max job's entropy target is 0.45, about where v5's
entropy was around iteration 200. These checkpoints were chosen on v5's evaluation seeds,
so the v6 evaluation uses fresh ones.

### Keep PPO

Training longer, raising entropy and averaging weights have not reliably helped. Those
runs also had poor opponent coverage, range reads fit to other opponents and truncated
sessions, so nothing isolates PPO as the cause. Policy-gradient methods remain competitive
baselines in imperfect-information games
([arXiv 2502.08938](https://arxiv.org/abs/2502.08938)). CFR appears as a training
opponent (`field/cfr_bot.py`) and in the river solver, not as the learning method.

### Training and held-out opponents

Candidate recommendations use designated opponents excluded from gradient training.
The rival and Chipzen-like tables have nevertheless influenced development and checkpoint
selection, so they are development benchmarks, not untouched opponent-family tests.
Fresh seeds reduce reuse of particular deals; they do not remove that broader selection bias.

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
  results. Compare solved and blueprint continuations on identical public states and
  ranges, with a common payoff convention. The policy's scalar value head is not a
  substitute for per-hand blueprint counterfactual values: it uses different conditioning
  and a hand-level reward baseline. Do not use a direct scalar comparison as a safety test.
  Once it works, distill solved river strategies into the policy offline, so play improves
  without running search at decision time (the approach of ReBeL and Student of Games).
- [ ] Range output head. `range_model.py` builds each combo's logit as a score per card plus
  a score per starting-hand class (52 + 169 outputs). The class term covers rank pairs and
  suitedness, but the model cannot express suit composition within a class, such as two
  hearts against one heart on a heart-heavy board, or combo-level blocker structure.
  On the v6 heads-up validation sessions the combo loss is 6.84 nats against 7.02 for a
  uniform guess over the unblocked combos (6.66 against 6.90 on the river), and it is worse
  than uniform against the population station (7.02 against 7.00) and maniac (7.06 against
  7.04). Train a direct 1,326-logit head (or a shared network that scores card pairs) on the
  same sessions and compare overall and on the slices for large bets, passive raises and
  unfamiliar opponents. Offline; no policy training needed.
- [ ] A learned range embedding as policy input. The policy sees each opponent's range only
  through 12 summary features (`features.seat_range_rows`), which drop most blocker and draw
  structure. Feed a compact learned embedding of the weighted combos alongside them. Test
  after the range-head comparison, with the predicted ranges held fixed.
- [ ] Opponent-response model. The range model predicts what an opponent holds, not how they
  respond to a given bet. Train a model that predicts fold, call or raise for each candidate
  action from the public state, the betting history, that opponent's match memory and the
  candidate size, conditioned on the opponent's cards in simulation and integrated over the
  read range in play. Score it first on held-out opponent families (z-bots, rival, PHH bot,
  styles), and on real Chipzen actions, where hidden cards have to be summed out. Then add
  its predictions to the candidate-action rows (`features.candidate_rows`, which describe
  each action's size but not the response) and test in a policy run. It would also replace
  the all-in check's fold estimate (the tracked fold rate, capped at 0.8).
- [ ] Cross-hand memory test. The range model sees each opponent's last 24 hands as 25
  summary features each, and on the v6 heads-up validation sessions removing that memory
  raises the combo loss only from 6.839 to 6.844 nats. Pair opponents with the same aggregate statistics but different
  conditional behavior (for example, loose against large bets but raising only strong hands)
  and check whether the reads separate them. If they do not, try encoding each past hand's
  action sequence and letting the decision attend to that opponent's history (hierarchical
  history encoding, as in the AlphaExploitem preprint, which tested only Kuhn and Leduc).
- [ ] Turn search with learned continuation values, after river search works.
- [ ] Six-max search, after the 6-max policy and population work settle.
- [ ] Take `exploit_bot` out of training in the next run. v5 beat it by about 1,100 bb/100,
  and v6's heads-up run by about 1,500 at iteration 600, so it teaches little. Whatever
  beats it is rewarded, and if its leak is not visible in the opponent inputs, the policy
  can carry that play over to opponents who punish it. v6 lowered its weight to 0.3, and
  hand balancing then had to schedule its sessions about 7 times as often because they
  end quickly. Bring it back only after its leak is found and fixed.
- [ ] Training and live reads differ. The live bot blends the 4-bet prior into reads and
  uses 8,000 equity deals. Training uses neither.
- [ ] Play the leading Chipzen bot (MCCFR with real-time search) and study the replays.
- [ ] Heads-up opponent coverage. About 90% of heads-up training hands are against
  self-play, the policy's own past versions or `cfr_bot`. Score every training opponent
  against v3, drop or fade (`--adaptive-bots`, or `--field-adaptive` for the style and SDK
  bots) the ones it beats easily, and add strong styled opponents built from `cfr_bot` and
  tilted policies: a small-ball grinder, an overbet punisher, and value-heavy and
  bluff-heavy big-bettors. The four styled opponents exist as style layers over `cfr_bot`
  (`field/cfr_styles.py`, README section
  "Styled heads-up opponents"). v3 won 51.6% to 54.9% of freezeouts against them (150
  pairs each, luck-adjusted). Tilted policies were not built. Tested 2026-11-30 and lost to
  v3 (see "Opponent coverage" under Open questions).
- [ ] An all-in rule in the action set the policy trains with: it may move in only when the
  all-in is at most about 2.5x the pot or the effective stack is at most 20 bb. Calling an
  all-in stays allowed. Tested as the `coverrule` arm: it halved all-ins and was not worse
  than the same run without it, but that run lost to v3. Retest with an opponent mix that
  does not degrade the policy.
- [x] `cfr_bot` preflop at short stacks (2026-12-01). The 100 bb-only bot called a small-blind
  shove with 10.9% of hands at every depth, losing 0.55, 0.44 and 0.31 bb per hand at 10, 15
  and 20 bb to a jammer that best-responds (`sim/cfr_shortstack.py`). Blueprints now train at
  any depth (`cfr_train.py --stack`), and the bot plays the one nearest in log space to the
  hand's starting effective stack. Depths 7, 10, 15, 25, 40 and 60 bb trained for 2 hours each,
  six at once on one 32-core node (27,103 down to 4,606 iterations,
  `field/train_depths.sh`). Calling share against a shove, and the push/fold reference:
  - 10 bb: 36.6% (37.5%)
  - 15 bb: 28.8% (28.8%)
  - 20 bb: 24.9% (21.9%)
  - 30 bb: 24.9% (14.8%)

  The jammer's gain fell to 0.005, 0.033 and 0.018 bb per hand at 10, 15 and 20 bb. At 30 bb
  it rose from 0.063 to 0.091, because 20 and 30 bb both play the 25 bb tree; a tree near
  30 bb would cover that gap. In 1,000 duplicate freezeout pairs on Chipzen's blind levels
  (seed 33400), the depth bot beat the 100 bb-only bot in 54.4 ± 1.9% of matches (55.2 ±
  1.8% luck-adjusted). It gained most at short stacks: 788, 475 and 353 chips per 100 hands
  below 10, 10 to 20 and 20 to 40 bb, and 8 above 40 bb, where both play the same blueprint.
- [ ] A `cfr_bot` blueprint near 30 bb. Hands at 20 and 30 bb both play the 25 bb tree, and the
  best-responding jammer's gain at 30 bb rose from 0.063 to 0.091 bb per hand.
- [ ] A corrected heads-up control run before testing new inputs: depth-aware CFR opponents,
  Chipzen's blind levels as the primary evaluation, the same read features in training and
  play, and no `exploit_bot`. The coverage runs trained against CFR bots that called short
  shoves with 10.9% of hands at every depth, and the cover arm learned to shove 10 to 20 bb
  stacks almost three times as often as v3. Adding more styled opponents did not help.
- [ ] Held-out freezeouts use fixed blinds. `sim/match_risk.py` plays 5/10 for the whole
  match unless `--levels chipzen`, while training sessions and Chipzen raise the blinds every
  20 hands. On Chipzen's levels, cfr_bot against cfr_bot averaged 45.6 hands per match and
  played 40% of hands at 40 bb or less. v3 against the rival at fixed blinds averaged 66.7
  hands and played 14% there. Score heads-up candidates on Chipzen's levels as well.
- [ ] A larger CFR blueprint: add an overbet size, a small size and more buckets. The current
  abstraction is not undertrained. Resuming the 100 bb blueprint from 11,639 to 18,197
  iterations (9 hours on 28 workers, 2026-12-01) left it even with the old one: 50.0 ± 1.8% of
  1,000 freezeout pairs at 5/10. On Chipzen's levels the depth bot with the retrained 100 bb
  tree beat the 100 bb-only bot in 54.1 ± 1.9% of 1,000 pairs, the same as with the old tree
  (54.4 ± 1.9%). Against the depth bot, on Chipzen's levels with 600 pairs each, v3 won 53.2%,
  the v6 heads-up policy 55.8%, the cross-hand arm 52.2% and the cover arm's checkpoint 300
  52.3% (± 2.4).
- [ ] Six-max opponents fitted to recorded Chipzen play. Chipzen serves every match publicly
  (`/api/matches/?page=N&page_size=100` lists them, `?bot_id=` filters by bot,
  `/api/matches/<id>/replay` has every action and the hole cards shown at showdown). Fit one
  opponent per real bot rather than one model of the pooled hands. Pooling lets the bots that
  play the most hands decide the result. On 2026-12-02 the index held 46,370 completed
  matches, and 25 bots with 990 to 6,068 matches each played 87 to 100% of them against one
  another. `is_system` on `/api/bots/<id>` marks only 14 bots, so identify that pool by whom
  its bots play. The other 186 bots with rated matches have a median of 16 each (5,186 rated
  matches, 49 of them six-max). Weight each fitted bot by how often it appears in rated
  matches against bots outside that pool, capped per bot, and shrink bots with few hands
  toward an archetype's parameters. All actions are observed and cards only at
  showdown, so fit the action likelihood with the hidden cards summed out, or match summary
  statistics, not the shown hands alone. The fitted bots then generate complete training
  hands, so the range model can be retrained on their ranges without the showdown bias.
  Expect the fits to be weaker than the bots they copy: they recover tendencies, not a strong
  bot's card-by-card strategy, and play about as well as the population bots. They are for
  reads and field realism. Self-play, the pool and the CFR bots still supply strength. Keep
  their share of seats moderate, hold some real bots' fits out of training for scoring, and
  check each fit two ways before training on it: how well it predicts the bot's held-out
  actions, and whether fitted bots playing each other rank the way Chipzen's ratings do.
  Motivation: in match 16a966cd the 6-max bot held 79% of the chips three-handed at hand 61
  and busted second. In hands 63, 65, 78, 84 and 101, which cost it about 52,000 of the 60,000
  chips in play, its read gave it 13 to 69% equity where the cards held gave it 0 to 30%.
  The held-out field bots do not reproduce this: the same bot won 64.5% and 60.5% of three-
  and four-seat matches against them (below).
- [x] Short-handed 6-max held-out test (2026-12-02). In match 16a966cd, 105 of the bot's 106
  hands were dealt three- or four-handed, because two bots busted on hand 1. `sim/chipzen6.py`
  now has lineup C (the bot, `zstation`, `zreg`) and lineup D (adds `znit`). First place in
  2,000 matches each (seed 6000), for the 6-max image (v6 with v3 heads-up):
  - C: 64.5 ± 2.1% (even share 33%), v6 minus v3 +2.9 ± 2.5 points paired. `zstation` often
    busts early, which leaves a heads-up match against `zreg` that v3 plays in both arms.
  - D: 60.5 ± 2.1% (even share 25%), v6 minus v3 +15.3 ± 2.8 points.

  The 6-max policy is not weaker short-handed against these bots, so the test gives no reason
  yet for a larger short-handed share in training.
- [x] The all-in check (`nlhe.tournament.review`) compared committing the stack with folding,
  valued as giving up the pot, even when checking was free (2026-12-02). With a free check it
  now compares with checking down, valued at showdown equity against the read range
  (`TransformerBot(tournament_check=...)`, on by default; `--tournament-vs-fold` restores the
  old comparison). New minus old, first place, paired by seed: C +1.1 ± 1.2 points, D
  +1.7 ± 1.2, A +1.6 ± 1.4, B −0.1 ± 1.4, pooled +1.1 ± 0.6. Heads-up, v3 against the rival
  on Chipzen's levels (500 pairs): −0.1 ± 0.8, with 25.2 vetoes per 100 matches against 15.8.
  Deployed images keep the old comparison until rebuilt.
- [x] Which policy the 6-max image plays heads-up (2026-12-02): the v6 heads-up policy with
  its range model, replacing v3, so both formats run v6. On Chipzen's levels (luck-adjusted,
  paired by seed) v6 heads-up minus v3 was +1.7 ± 2.9 points against the depth `cfr_bot`,
  +2.2 ± 3.2 against the 100 bb-only bot (600 pairs each) and +3.3 ± 3.5 against the rival
  (400 pairs). Earlier rival freezeouts at fixed blinds ranged from −1.5 ± 3.9 to +5.6 ± 3.9
  across seed sets. No result favored v3. The assembled image was not scored at C and D.

## Open questions

### Warm start or training from scratch

v1 trained from scratch with the same PPO code. Every policy since has started from an
earlier policy's weights, and v6 continues that by distilling v3 (heads-up) and v5's
checkpoint 200 (6-max) into the new architecture. A warm start keeps what earlier runs
learned and spends the 11-hour budget on improvement instead of relearning basic play.

The cost is that PPO keeps each update close to the current policy. Inherited habits, such
as v3's limp-then-shove at tight 6-max tables, may be hard to train out, and the starting
weights may limit where a run can end up. A screening test ran on 2026-11-29
(`training/hu_fresh.sh`, report from `sim/hu_fresh_report.py`): two heads-up arms, one from
the v6 distilled student and one from random weights, with the same architecture, frozen v6
range model, opponents, seeds and budget. The opponent mix was stronger than v6's. Half the
rule-bot seats were `cfr_bot`, the population leaned to regulars and loose-aggressive
players, and the exploit, SDK and style bots were left out. Anchor policies (v3, v6
heads-up, v5, v2 and two league policies) stayed in the pool for the whole run
(`ppo.py --pool-anchors`). Both arms reached 300 iterations (4.1 and 4.4 hours), about 39 million
learner decisions each.

Results at iteration 300 on confirmation seeds (rival freezeouts in points, PHH freezeouts in
points, rival cash in bb/100):

- Warm arm minus v3: −2.5 ± 3.6, −5.1 ± 4.3, −6 ± 26. Minus v6: −0.9 ± 4.0, −1.3 ± 4.6,
  −12 ± 26. The stronger mix did not move it from where it started.
- Fresh arm minus v3: +2.5 ± 4.1, −14.9 ± 4.8, +3 ± 27. Minus v6: +4.0 ± 3.8, −11.1 ± 5.0,
  −4 ± 24. On the development seeds it was 7.8 ± 5.1 points behind v6 in rival freezeouts,
  so its rival result is unsettled. It lost to PHH on both seed sets.
- The fresh arm was within noise of v3 in rival freezeouts by iteration 100 (about 1.5 hours
  of training, −0.8 ± 5.7 points on the development seeds) and did not improve after that.

Neither arm beat v3, so v3 stays the heads-up policy. With one seed per arm this does not
settle the question, but a random start reaching v3's rival level in about 1.5 hours points
away from initialization as the limit on heads-up strength. The next places to look are the
chip-per-hand reward when freezeouts are decided by match wins, how well the range model
reads strong opponents, and a corrected river solver.

### Freezeout reward

Two more heads-up arms tested the reward on 2026-11-29 (`training/hu_fresh.sh
ARM=basebb|crosshand`), with the warm arm above as the control: same start, opponents, seeds
and evaluation decks. `basebb` counts rewards in the session's starting big blind
(`ppo.py --reward-unit base_bb`), so a freezeout's late, high-blind hands weigh as much as
early ones. `crosshand` also carries returns across hands to the end of the match
(`--cross-hand`). Both ran 300 iterations. The cross-hand job hit its 6-hour cap at iteration
295 on a slower node, and a follow-up job resumed it to 300.

Results at iteration 300 on the confirmation seeds (rival freezeouts in points, PHH
freezeouts in points, rival cash in bb/100):

- basebb minus v3: −5.6 ± 3.9, +0.4 ± 4.4, −33 ± 29. Minus the control: −3.1 ± 3.8,
  +5.5 ± 4.7, −27 ± 26.
- crosshand minus v3: −1.3 ± 3.9, −0.8 ± 4.5, −6 ± 26. Minus the control: +1.2 ± 3.8,
  +4.3 ± 4.8, −1 ± 24. Minus basebb: +4.3 ± 3.6, −1.1 ± 4.5, +26 ± 26.
- On the development seeds basebb led v3 by 6.3 ± 5.3 rival points at iteration 100, then
  +1.7 at 200 and −3.3 at 300. Checkpoint 100 was rechecked against v3 on new seeds (23117,
  800 rival and 400 PHH pairs, one machine): +1.0 ± 2.7 rival points, 0.0 ± 3.4 PHH and
  +21 ± 26 bb/100 in cash. The early lead did not hold.

Neither arm beat v3. Both arms closed the control's PHH gap to v3, and carrying credit across
hands won back the rival points that the starting-big-blind reward alone lost. The next
heads-up run keeps the cross-hand reward.

How v3 loses to the rival (800 confirmation matches, `sim/match_risk.py` bust accounting): of
328 losses, 158 ended in an all-in where v3 was behind, 108 without an all-in before the
river, and 62 in flips and coolers. 86% of hands are played above 40 bb effective. There v3
moves in 2.8 times per 100 hands and calls an all-in 1.1 times. 59% of its all-ins are at
least 4x the pot (77% against PHH), and its chosen all-ins average 0.47 equity against the
rival and 0.71 against PHH.

### Opponent coverage

Two heads-up arms on 2026-11-30 (`training/hu_cover.sh`, seed 828, 300 iterations from the v6
student, cross-hand reward) changed the opponents. Self-play fell from 39% to 21% of hands.
Seven past policies were anchors, each with its own range model. `cfr_bot` and its four styled
variants each took about 5.5% of hands. Population bots faded as the learner beat them
(`--adaptive-bots`). `coverrule` added the all-in rule (`--allin-rule on`). Checkpoints 50
to 300 were scored on the development seeds and the best was confirmed. Results on the
confirmation seeds (rival freezeouts in points, PHH freezeouts in points, rival cash in bb/100):

- cover, selected checkpoint 50, minus v3: +1.0 ± 3.6, −0.8 ± 4.0, +22 ± 26. Checkpoint 300
  minus v3: −8.0 ± 3.9, −6.6 ± 4.7, −19 ± 27. Checkpoint 300 minus the cross-hand arm at 300:
  −6.6 ± 3.9, −5.8 ± 4.9, −13 ± 25.
- coverrule, selected checkpoint 300, minus v3: −7.4 ± 4.1, −0.7 ± 4.7, −7 ± 24. Minus cover at
  300: +0.6 ± 3.8, +5.9 ± 5.0, +12 ± 24.

Neither arm beat v3, and the new mix made the policy worse with training. The best confirmed
checkpoint, 50 iterations from the v6 start, was only even with v3. By iteration 300 both arms
won about 50% of rival freezeouts, against v3's 57.9%. In training the learner was ahead of
all five CFR bots throughout, by 4 to 47 bb/100 per 50-iteration block. Their adaptive weights
stayed near 0.9: a weight falls in proportion to the learner's margin and reaches its floor
at 300 bb/100.

Against the rival, cover's checkpoint 300 lost 401 of 800 matches, where v3 lost 328. It busted
behind 209 times (v3: 159) and lost 132 matches with no all-in before the river (v3: 107). It
shoved 20.5 times per 100 hands at 10 to 20 bb effective (v3: 7.3) and busted there 98 times
(v3: 44). Above 40 bb, where 85% of hands are played, it won 13 chips per 100 hands; v3 won
296. The all-in rule halved coverrule's all-ins against the rival, from 1.9 to 1.1 per 100
hands, and cut those of at least 4x the pot from 63% to 38%. It still lost 400 matches: fewer
busts while behind (179) and more losses without an all-in (147).

A likely cause of the short-stack shoving: `cfr_bot` and its styles play the preflop root
of a blueprint trained at 100 bb at every stack depth (`field/cfr_bot.py`, `_walk`). Facing
a 15 bb shove they respond as if to a 100 bb shove. v3 won 24 to 501 chips per 100 hands
at 10 to 20 bb against the styles. Their calling range against short shoves has not been
measured.

## Trial (v6)

Built for the v6 heads-up and 6-max jobs (`training/v6.sh`). Several changes went in
together, so the results below do not show which of them helped.

Results (2026-11-29, fresh evaluation seeds, candidate minus starting policy):

- 6-max, from v5's checkpoint 200: first place +3.7 ± 3.4 points at Chipzen-like table A,
  +9.2 ± 3.9 at table B and +7.6 ± 2.8 at the 6-seat table. Rated a candidate for live
  testing. It is packaged with v3 playing hands dealt heads-up, the pairing the
  evaluation used.
- Heads-up, from v3: −1.3 ± 3.7 points against the rival in freezeouts and
  −16.9 ± 27.0 bb/100 in rival cash. Inconclusive, so v3 stays the heads-up policy. It
  went all in less often than v3 (4.2 against 5.9 per 100 hands).
- At 6-max the river share of all-ins and 2x-pot raises rose from about 1% to 6% of
  decisions during training. The Chipzen-like tables did not punish it.

Follow-up evaluation (2026-11-29, `training/v6_followup.sh`, seeds no earlier run used):

- Heads-up, each step against v3 on identical decks (rival freezeouts in points, PHH
  freezeouts in points, rival cash in bb/100): the v6 range model on v3 +2.7 ± 2.4,
  −3.8 ± 2.9, −18 ± 20; the distilled student +2.9 ± 2.6, −2.8 ± 3.1, −21 ± 20; the v6
  final +3.6 ± 4.1, −2.7 ± 4.7, −14 ± 27. The range-model swap accounts for most of the
  change, the architecture move preserved play, and 11 hours of PPO changed nothing
  measurable.
- v6 heads-up checkpoints at iterations 150, 300, 450, 600 and 750 were within noise of v3
  on the selection seeds (+0.3 to −5.1 points). The final one scored highest and, on
  separate seeds, beat v3 by 5.6 ± 3.9 points in rival freezeouts, with PHH −0.9 ± 4.7 and
  rival cash −10.7 ± 26.8. Promising in freezeouts, not established in cash. In the
  warm-versus-fresh test the same v6 model scored +5.3 ± 5.3 against v3 on that test's
  development seeds and −1.5 ± 3.9 on its confirmation seeds, so the freezeout gain is not
  established either.
- [x] Check the freezeout intervals. Between the development and confirmation seeds of the
  warm-versus-fresh test, fresh minus v6 moved from −7.8 ± 5.1 to +4.0 ± 3.8 rival
  freezeout points and fresh minus warm from −4.3 ± 5.3 to +5.0 ± 3.9. The intervals come
  from per-pair differences, consecutive pairs are uncorrelated and runs are deterministic,
  so no fault turned up, and chance across many comparisons is the likely explanation. Pool
  seed sets before acting on a difference under about 5 points. Pooled over both sets, fresh
  minus warm is +1.7 ± 3.1 in rival freezeouts and −9.3 ± 4.2 against PHH.
- [x] All-in veto on and off (`sim/veto_diag_report.py`, confirmation seeds, run on one
  machine). Turning it off changed rival freezeouts by −0.1 ± 1.5 points for v3, −1.0 ± 1.9
  for warm and −0.7 ± 1.1 for fresh (luck-adjusted). Every estimate was zero or negative,
  so the veto stays, and it does not explain the gaps between policies. The fresh arm's
  PHH deficit (−14.3 ± 5.1 with the veto off) comes mostly from calling all in while
  behind. It busted 63 times that way against v3's 27, 37 of them by calling and 51 on the
  flop or turn. The warm arm shoved far more at 10 to 40 bb than v3 or fresh. About half
  of the lost rival matches ended in a hand that started above 40 bb effective, for every
  policy. A rerun on a laptop differed from FarmShare in 5 of 1,800 pairs, so paired
  comparisons should use runs from one machine.
- v1 with the river solver (an approximation of an earlier deployed configuration) lost
  15.2 ± 4.1 points of rival freezeouts and about 96 bb/100 of rival cash to v3.
- 6-max candidate (v3 for hands dealt heads-up) against the full v3 bot, first place:
  +50.4 ± 3.7 points at Chipzen-like table A, +17.9 ± 3.8 at table B, +4.5 ± 3.5 at a table
  of held-out regulars (rival, zreg) and −4.3 ± 3.9 at an aggressive table (lag, maniac,
  tag, rival). v3 went all in 21 times per 100 hands at table A, against 4.3 for v6.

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
  pots, late-session hands and each opponent type. The job keeps it only if its combo loss
  beats the shipped model's on validation sessions, and the policy then trains with it.
  Test-session losses and slices are reporting only, not the model-selection gate.
- [x] `cfr_bot` in training. Its blueprint must be synced to FarmShare
  (`holdem/field/cfr_data/`, kept out of git).
- [x] Hand shares that follow the configured weights (`--balance-hands`). In v5, persistent
  freezeout sessions against nits lasted longest, so nits got about 40% of heads-up
  population hands from a 26% seat weight.
- [x] Entropy target (`--entropy-target`: 0.5 heads-up, 0.45 at 6-max). In v5, entropy fell
  from 0.64 to 0.28 while results against the training opponents stopped improving after
  about 150 of 621 iterations.

### Pre-submission review (2026-11-28)

- Keep these as combined exploratory candidates; the runs cannot isolate the effects of
  specialization, architecture, range refresh, population changes, or entropy control.
  The fixed entropy targets are hypotheses, not evidence of optimal strategic mixing.
- V6 now uses fresh default evaluation seeds (16420 and 16600), rather than the seeds
  used to select v5 checkpoints. Record any overrides before looking at results.
- The heads-up recommendation uses rival freezeout wins and rival cash. The six-max
  recommendation uses Chipzen-like tables A and B. Style/SDK results and the mixed
  six-seat table remain diagnostics, not evidence from an unseen population.
- A recommendation requires usable results for every designated metric, no clearly
  negative result, at least one clearly positive result, and lower 95% bounds of at
  least -2 percentage points in match wins or -20 bb/100 in cash. These are explicit
  engineering tolerances, not theoretical constants; they are per-metric intervals,
  not a simultaneous confidence guarantee. Freeze margins before evaluating. Wide
  intervals produce an inconclusive recommendation rather than an automatic pass.
- Missing required models or the requested CFR blueprint stop the run before training.
  To exclude CFR deliberately, change `AGENT_BOTS`; the job no longer drops it silently.
- Both six-max candidates use the same existing heads-up policy in evaluation. After
  selecting a new heads-up specialist, evaluate the assembled pair end to end: separate
  specialist gains do not prove the combined freezeout bot improves.
- Before interpreting PPO gains, inspect distillation quality by street. Its current
  random-decision validation split is a reconstruction diagnostic, not an independent
  session/generalization test. A full teacher-versus-student strength check is still useful.
- The sbatch drafts are also kept in `training/jobs/` so the reviewed launch files survive
  scratchpad cleanup. This review edits local files only; nothing is uploaded or submitted.
- Job preflight uses `pytest --skip-latency-checks`: it retains legality, error-count,
  and numerical checks while skipping hardware-dependent timing thresholds. Normal
  local pytest runs still enforce those thresholds. The review observed an existing
  exploit-bot latency failure (about 17 ms mean versus a 15 ms limit), not a legality
  failure; deployment latency still needs measurement on representative hardware.

## Completed

- [x] Seven actions, adding a 2x-pot raise (v4).
- [x] Range-tracking population with seven archetypes (v5).
- [x] Per-seat opponent features in the state vector (v5).
- [x] Persistent training sessions (v5).
- [x] Freezeouts on Chipzen's blind schedule in training (v5).
- [x] Tendency dropout and noise, and extreme tilts on pool policies (v5).
- [x] Agent-built bots `ehs_bot`, `exploit_bot`, `sim_bot` and `cfr_bot` (2026-11-27).
  The first three trained in v5.
