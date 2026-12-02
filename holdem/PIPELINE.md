# Data pipeline

How data moves through the bot when it plays, how each model is trained, where each stage is
limited, and where the proposed changes in [PLAN.md](PLAN.md) attach. Sizes are those of the
v6.1 image.

```
TRAINING                                              PLAY (one decision)

opponent bots ─┐                                      Chipzen game state
past policies ─┼─► simulated sessions                    │
cfr_bot ───────┘   (all cards known)                  1 observe
                     │                                2 opponent statistics
                     ├─► range rows ─► range model ───► 3 match memory
                     │                                4 range read
                     ├─► PPO rollouts ─► policy ──┐   5 equity against the reads
                     │                            │   6 features
                     └─► freezeout results        └──► 7 policy
                           └─► match-win model ──────► 8 all-in check
                                                      9 action to Chipzen
CFR trainer ─► blueprints ─► cfr_bot
human hand histories ─► PHH predictor ─► PHH bot (evaluation only)
Chipzen replays ─► analysis and the z-bots' settings (no training yet)
```

## Playing a decision

`TransformerBot.decide` in `bot/bot.py`. Steps 4, 7 and 8 use trained models.

1. Observe. The Chipzen SDK's `GameState` is rebuilt into bets, contributions, positions and
   the hand's action history (`nlhe/obs.py`).
2. Opponent statistics (`nlhe/opponents.py`). Counts over the whole match, including hands we
   folded: preflop entry, raises, re-raises, postflop aggression and folds to bets. Output: 6
   numbers averaged over the opponents in the hand, and 8 per opponent seat (five rates and
   three sample-size confidences).
3. Match memory (`nlhe/memory.py`). Each opponent's last 24 hands, 25 numbers per hand:
   entry and raising, aggression and folds per street, the largest bet relative to the pot,
   and hand strength when the cards were shown.
4. Range read (`models/range.npz`, a transformer of about 170,000 weights,
   `nlhe/range_model.py`). Input: the hand's tokens, flags on the opponent's own actions, 8
   facts about the opponent now (position, stack, bet, share of the pot, betting lead) and
   their memory tokens. Output: 52 card scores and 169 hand-class scores, added into a
   probability for each of the 1,326 combos. Combos that use our cards or the board are
   removed (`nlhe/reads.py`), a tighter prior is blended in after a deep preflop 4-bet
   (`nlhe/raise_prior.py`), and a per-opponent calibrator flattens reads that their showdowns
   have contradicted (`nlhe/calibration.py`). It runs once per opponent in the hand. Hands
   dealt heads-up use `models/hu/range.npz`.
5. Equity. Our share of the pot against all the reads together, exact heads-up on the river
   and otherwise from 8,000 sampled deals.
6. Features (`nlhe/features.py`). Up to 45 tokens: one state token, 7 card slots, up to 32
   action tokens and 5 opponent-seat tokens. An action token has 27 numbers: who acted, the
   street, the action, its size against the pot and in big blinds, the stack left and an
   all-in flag. The state vector has 259 numbers:
   - 55 about the spot: street, pot, price, stacks, stack-to-pot ratio, position, equity
     against random hands and against the reads, made-hand class, board texture and the 6
     averaged statistics
   - 8 about the table: players left to act, callers since the last raise, players all in,
     the shortest and deepest stacks
   - 16 per opponent seat (5 seats): whether they are in the hand or all in, their chips, bet
     and contribution, their position, and their 8 statistics
   - 12 per opponent seat: a summary of their read (made-hand classes, the shares ahead of and
     tied with our hand, the near-nut share, and how concentrated it is)
   - 8 per action (7 actions): the chips it adds against the pot and against our stack, the
     price it offers, the stack-to-pot ratio after a call, whether it is all in or clamped,
     and how many opponents it covers
7. Policy (`models/policy.npz`, or `models/hu/policy.npz` for hands dealt heads-up). A
   transformer of width 64 with 4 heads and 2 layers, about 150,000 weights. Output: a
   probability for each of 7 actions (fold, check or call, raise 0.33, 0.75 or 1.25 pot, raise
   2x pot, all in) and a value. Actions under 3% are dropped and one is sampled.
8. All-in check (`nlhe/tournament.py`, with `models/tournament.npz` heads-up and
   `models/tournament_table.npz` at three or more players). When the action puts a stack at
   risk against one opponent, it estimates the chance of winning the match after committing,
   and after checking (when checking is free) or folding. It replaces the all-in when the
   alternative is better by more than 2 percentage points.
9. Send. The action is mapped to a legal Chipzen action. Any error checks or folds.

Present in the code and off: the decision-layer guards, the push/fold table and the river
solver. The hand-query network (`models/query.npz`) loads but only the river solver uses it.

The container allows 5 s per decision, 0.5 vCPU, 256 MB of memory, a 200 MB image and NumPy
without PyTorch. In the v6.1 image under emulation a decision took 25 ms on average and 172 ms
at most.

## Training a policy

One job per format (`training/v6.sh`), 32 cores on FarmShare, about 14 hours.

1. Inputs: the starting policy, the current range model, a pool of past policies, the CFR
   blueprints, the preflop equity table and the match-win models.
2. Simulated play (`training/selfplay.py`). Workers play sessions in the same rules engine
   and through the same feature code as the bot, with every seat's cards recorded. The
   heads-up job's sessions are 30% self-play, 25% past policies and 45% rule-bot tables. The
   rule-bot seats are population bots in seven archetypes (`field/population.py`), with 35%
   of those seats given to bots built on other methods (`cfr_bot`, `ehs_bot`, `sim_bot`,
   `exploit_bot`) and 20% to the style and SDK bots. 60% of sessions are freezeouts on
   Chipzen's blind schedule, and tables carry over between iterations. The 6-max job seats
   three to six players (70% start six-handed) and ends a session when two are left.
3. Range data and range model (`training/train_range.py`). About 900,000 simulated
   decisions, one row per opponent per decision (1.8 million rows at 6-max), labeled with
   that opponent's real cards. The loss is the cross-entropy of the actual combo plus that of
   its made-hand class, over 8 epochs, with training, validation and test sessions kept apart.
   The new model replaces the old one only if its validation loss is lower.
4. Distillation (`training/distill.py`). 2 million decisions of the starting policy. The new
   architecture learns to match its action probabilities and value over 6 epochs.
5. PPO (`training/ppo.py`), 11 hours. About 130,000 learner decisions per iteration: about
   940 iterations heads-up (120 million decisions) and 390 at 6-max (50 million). The reward
   is chips won per hand in big blinds, with a heads-up all-in's runout replaced by its
   expected value. Advantages come from GAE with λ = 0.95. The entropy bonus adjusts to hold
   the policy's entropy near 0.5 heads-up and 0.45 at 6-max, and each opponent type's share
   of hands is steered toward its configured weight.
6. Evaluation against the starting policy on fixed seeds (see Evaluation).

Training differs from play in three places: equity inputs come from 64 deals instead of
8,000, the 4-bet prior is not blended into reads, and the all-in check is not applied.

### Other trained parts

- Match-win models (`training/build_tournament_data.py`, `training/train_tournament.py`),
  fitted on 20,400 duplicate heads-up freezeouts and 12,000 table freezeouts between the bot
  and the field. The chance of winning at chip share s is (1 − e^(−ks)) / (1 − e^(−k)), where
  k depends on the total chips in big blinds, the opponents' statistics and, at a table, the
  players left.
- CFR blueprints (`field/cfr_train.py`). Heads-up, 128 card buckets per street, 3 raise
  sizes per street, remembering only the pot size from earlier streets: 243,000 decision
  points at 100 big blinds, with separate trees at 7 to 60. `cfr_bot` plays the tree nearest
  the hand's starting stack, searches the river, and is both a training and an evaluation
  opponent.
- PHH predictor (`training/phh_data.py`, `training/train_predictor.py`). Human hand
  histories (HandHQ and Pluribus) train action and hole-card predictions, which drive the
  PHH bot.
- Hand-query network (`training/train_query.py`). The policy distilled into a form that
  scores all 1,326 hands in one pass.

Real data in use: the human hand histories, through the PHH bot (and range rows in v4).
Chipzen replays are analyzed with `sim/chipzen_replay.py` and set the z-bots' parameters.
No model trains on them yet.

## Evaluation

- Heads-up freezeouts (`sim/match_risk.py`): duplicate pairs with the same cards and the
  seats swapped, all-in luck removed, on fixed 5/10 blinds or Chipzen's levels
  (`--levels chipzen`).
- Heads-up cash (`sim/evaluate.py`): duplicate pairs, in bb/100.
- 6-max freezeouts (`sim/chipzen6.py`): Chipzen's format against the z-bots
  (`field/chipzen_field.py`), in lineups of three to six seats.
- Held out of all training: the rival (`field/rival/`), the z-bots, the PHH bot, Slumbot
  (`sim/slumbot.py`) and live Chipzen.
- Paired comparisons run on one machine. 400 to 600 pairs measure match wins to about ±3 to
  4 points, and each training arm is a single run.

## Constraints

- Opponents (training step 2). Every training opponent is simulated, and the policy and the
  range model learn those opponents' habits. Results against unseen opponents are the weak
  point: the v4 and coverage runs gained in training and lost on held-out tests.
- Range model (training step 3, play step 4). Its labels come only from simulated cards. Its
  output is limited to 221 card and class scores. Validation loss is only about 0.2 nats below
  a uniform guess, and slightly worse than uniform against the station and maniac bots. The
  match memory adds almost nothing.
- Policy inputs (play step 6). The read reaches the policy as an equity number and 12 summary
  numbers per opponent. No input says how an opponent answers a given bet size, so PPO has to
  learn that from the training opponents alone.
- Reward (training step 5). Chips per hand, while Chipzen ranks match wins. The all-in check
  corrects for this only at play time.
- Actions. Seven abstract actions.
- PPO budget. 11 hours on 32 cores per run. Improvement stops after 100 to 150 iterations.
  One run per arm makes effects of a few points hard to tell from noise.
- Training and play differ in the equity deals, the 4-bet prior and the all-in check.
- Container. 0.5 vCPU and NumPy only keep models small and make search at decision time costly.
- CFR opponents. Their abstraction holds them near v3's strength.
- Cluster. About two 32-core jobs at a time. Home directories are slow on compute nodes, so
  jobs run from staged archives in node-local storage.
- Real data. Chipzen replays show cards only at showdown, and there are about 50 rated 6-max
  matches.

## Where the proposals attach

- Range output head: training step 3 and play step 4. Trained and compared offline on the same
  rows. The policy needs retraining only if the new head wins.
- Opponent-response model: a new model beside the range read (play step 4), trained on the
  simulated rows of training step 3 with the opponent's next action after our bet as the label.
  Its predictions feed the per-action rows of play step 6, which needs distillation and PPO, and
  the all-in check's fold estimate in play step 8, which does not.
- Read check on real 6-max hands: scores play step 4 against real hands.
- Cross-hand memory: play step 3 and the range model's inputs, after a test with paired
  opponents.
- Range embedding: a new input in play step 6. Needs distillation and PPO.
- Corrected control run: training steps 2, 5 and 6, and the three training-play differences.
- Fitted Chipzen opponents: seats in training step 2, complete hands for training step 3, and
  held-out fits for evaluation.
- Larger CFR abstraction and a 30 bb tree: the CFR blueprints, which feed training step 2.
- River search with distillation: a new offline stage that solves river spots and distills the
  solutions into the policy as in training step 4. No cost at play time.
- Width 128: the policy architecture in training steps 4 and 5.
