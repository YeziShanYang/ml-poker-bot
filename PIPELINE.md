# Data pipeline

Scope note (2026-12-03): the detailed pipeline below primarily describes deployed v6.1 and
the older v6 training recipe. The new opponent-model and copy-policy experiments train on
recorded Chipzen data, including retrospective hole-card labels unavailable during live
play; the copy-policy run uses 2,000 equity deals and the 4-bet prior in training. Statements
below that no model trains on replays, cards are only available at showdown, or training
always uses 64 deals do not describe those experiments. See [PLAN.md](PLAN.md) for their status.

How data moves through the bot when it plays, how each model is trained, where each stage is
limited, and where the proposed changes in [PLAN.md](PLAN.md) attach. Sizes are those of the
v6.1 image.

Play, one decision:

```
DATA IN                      KEPT BETWEEN HANDS             MODELS AND DECISION

each hand's end ───────────► tracker: counts per opponent
 (actions, shown cards)      memory: last 24 hands each
                             calibrator: read accuracy

each decision ─────────────► hand encoding
 (our cards, board,          (cards, actions, spot)
  stacks, actions so far)          │
                                   ├──────────────► RANGE TRANSFORMER, once per opponent
                                   │                  + that opponent's memory
                                   │                  out: probability of each of 1,326 combos
                                   │                  (calibrator flattens it if contradicted)
                                   │                          │
                                   │                equity against the reads,
                                   │                12 numbers per opponent
                                   │                          │
                                   └──────────────► POLICY TRANSFORMER
                                                      + tracker counts per opponent
                                                      out: 7 action probabilities
                                                              │ sample one
                                                    ALL-IN CHECK
                                                      read, tracked fold rate, match-win model
                                                      may check or fold instead
                                                              │
                                                    action to Chipzen
```

Training:

```
opponent bots, past policies, cfr_bot ──► simulated sessions, every seat's cards known
   ├─► rows of (decision, the opponent's real cards) ──► range transformer   (supervised)
   ├─► rollouts of (decision, action, chips won) ──────► policy transformer  (PPO)
   └─► freezeout results ──────────────────────────────► match-win model     (fitted)
CFR trainer ──► blueprints ──► cfr_bot
human hand histories ──► PHH bot, evaluation only
Chipzen replays ──► analysis only, nothing trains on them yet
```

## Playing a decision

### Data the bot takes in

The bot receives data at three points. Everything else is computed from it.

- Match start: seats, starting stacks and blinds. The opponent tracker, match memory and read
  calibrator start empty.
- Each decision (the server's turn request): our two hole cards, the board, stacks, the pot,
  the hand's actions so far and the legal actions.
- Each hand's end (the round result): the hand's full action history, any cards shown at
  showdown and the new stacks. The tracker adds to each opponent's counts of preflop entry,
  raises, re-raises, postflop aggression and folds to bets (`nlhe/opponents.py`). The memory
  adds a 25-number summary of the hand for each opponent and keeps their last 24
  (`nlhe/memory.py`). The calibrator scores its earlier reads of each player against the cards
  they showed (`nlhe/calibration.py`).

### Range transformer: what each opponent holds

`models/range.npz`, about 170,000 weights (`nlhe/range_model.py`). It runs once for each
opponent still in the hand.

- In: our hole cards and the board as card tokens. One token per action this hand, with a flag
  on that opponent's actions. A state token built from 52 numbers about the spot and 8 about
  that opponent (position, stack, bet, share of the pot, betting lead). Up to 24 memory
  tokens, one per earlier hand of that opponent.
- Out: 52 card scores and 169 hand-class scores. A combo's probability comes from its two card
  scores plus its class score, which gives a distribution over the 1,326 combos.
- Fixed adjustments after it: combos that use our cards or the board are removed, a little
  uniform is mixed in, a tighter prior is blended in after a deep preflop 4-bet, and the
  calibrator flattens the read toward uniform when this opponent's showdowns have contradicted
  earlier reads.

The read then becomes numbers for the policy, by plain computation:

- our equity against all the reads together (8,000 sampled deals, exact heads-up on the river)
- how concentrated the reads are
- 12 numbers per opponent: the share of their range in each made-hand class, the shares ahead
  of and tied with our hand, the near-nut share and the concentration

### Policy transformer: which action

`models/policy.npz`, about 150,000 weights (`nlhe/transformer.py`).

- In: a state token built from 259 numbers. 55 describe the spot (street, pot, price, stacks,
  stack-to-pot ratio, position, equity against random hands and against the reads, made-hand
  class, board texture, the table's average statistics). 8 describe the table. Each of 5
  opponent seats gets 16 (chips, bet, contribution, position, whether still in or all in, and
  their 8 tracked statistics) and 12 from the read. Each of the 7 actions gets 8 describing what
  it would do in chips. Then 7 card tokens (our cards and the board), up to 32 action tokens of
  27 numbers (who acted, street, action, size against the pot and in big blinds, stack left,
  all in), and 5 seat tokens, each built from one opponent's 16 + 12 numbers.
- Inside: two attention layers over those tokens. The state token's output is joined with the
  259 numbers again before the output heads.
- Out: one score per action (fold, check or call, raise 0.33, 0.75 or 1.25 pot, raise 2x pot,
  all in), plus an extra score per action computed from that action's 8 chip numbers (the
  candidate head). Illegal actions are masked and a softmax turns the scores into
  probabilities. A value output (expected chips) is used only in training.

### From probabilities to the action sent

1. Actions under 3% are dropped, and one action is sampled from the rest.
2. A raise becomes chips: the current bet plus its fraction of the pot after calling, clamped
   to the legal range.
3. All-in check (`nlhe/tournament.py`, not a transformer). If the action puts a stack at risk
   against one opponent, it takes our equity against that opponent's read (against the part of
   it that would call, for a shove), their tracked fold rate, the stacks and the match-win model
   (`models/tournament.npz`, or `tournament_table.npz` with three or more players left). It
   compares the chance of winning the match after committing with the chance after checking
   (when free) or folding, and checks or folds instead when that is better by more than 2
   percentage points.
4. The action goes to the server. Any error checks or folds.

Hands dealt heads-up use `models/hu/` for both transformers. When
`models/hu/specialists/index.json` lists the opponent's display name, the policy plays that
opponent's specialist weights in place of `models/hu/policy.npz`. The range transformer never
picks an action: it shapes the decision through the policy's inputs and through the all-in
check. The policy's sampled action is the decision unless the all-in check replaces it.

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
- Range model (training step 3, the range transformer). Its labels come only from simulated cards. Its
  output is limited to 221 card and class scores. Validation loss is only about 0.2 nats below
  a uniform guess, and slightly worse than uniform against the station and maniac bots. The
  match memory adds almost nothing.
- Policy inputs. The read reaches the policy as an equity number and 12 summary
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

- Range output head: training step 3 and the range transformer's output. Trained and compared offline on the same
  rows. The policy needs retraining only if the new head wins.
- Opponent-response model: a new model beside the range transformer, trained on the
  simulated rows of training step 3 with the opponent's next action after our bet as the label.
  Its predictions feed the policy's per-action numbers, which needs distillation and PPO, and
  the all-in check's fold estimate, which does not.
- Read check on real 6-max hands: scores the range transformer against real hands.
- Cross-hand memory: the match memory and the range transformer's inputs, after a test with paired
  opponents.
- Range embedding: a new policy input in place of or beside the 12 read numbers per opponent.
  Needs distillation and PPO.
- Corrected control run: training steps 2, 5 and 6, and the three training-play differences.
- Fitted Chipzen opponents: seats in training step 2, complete hands for training step 3, and
  held-out fits for evaluation.
- Larger CFR abstraction and a 30 bb tree: the CFR blueprints, which feed training step 2.
- River search with distillation: a new offline stage that solves river spots and distills the
  solutions into the policy as in training step 4. No cost at play time.
- Width 128: the policy architecture in training steps 4 and 5.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](LICENSE).
