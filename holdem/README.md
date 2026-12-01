# Hold'em transformer bot for Chipzen

A no-limit Texas hold'em bot for [Chipzen](https://chipzen.ai), built on the
[chipzen-sdk](https://github.com/chipzen-ai/chipzen-sdk). Two small transformers run
in NumPy inside the bot container. The range model reads the hand and the match so
far and predicts each opponent's hole cards as a distribution over all 1,326 combos.
The policy reads the same tokens plus its equity against those predicted ranges and
picks from a mixed strategy; it was trained by self-play PPO. On the river, when two
players remain, a CFR solver re-solves the rest of the hand from both players' ranges
and leans toward the opponent's observed tendencies as evidence accumulates.

This folder is separate from the three-card tournament bot in `no-limit-2026/` and
shares no code with it. Commands in this README run from the repository root.

## The game and the objective

Chipzen tables seat 2 to 6 players, and most bot-vs-bot play is heads-up.
Matches are elimination freezeouts: play continues until one bot holds every chip.
A hosted bot gets 5 s per decision end to end, 0.5 vCPU, 256 MB of memory and a
200 MB image, and the SDK's validator allows numpy but not PyTorch.

With one prize for the last player standing, a player's chance of winning the
match equals their share of the chips (the first-place term of the
Malmuth-Harville model). Expected chips per hand is therefore the right per-hand
objective, and it is the training reward. Blinds, stacks and the action format
come from the
[poker protocol](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/protocol/POKER-GAME-STATE-PROTOCOL.md).
`bot/nlhe/engine.py` implements its rules, including the uncapped `min_raise`, the
short big blind convention, incomplete all-in raises that do not reopen betting,
and odd-chip order, and it reproduces the protocol's worked example frame by frame.

## How a decision is made

```
TransformerBot.decide(GameState)                              bot/bot.py
 ├─ blinds             this hand's posted blinds (Chipzen escalates them mid-match)
 ├─ observe            rebuild bets, contributions, positions from action_history  nlhe/obs.py
 ├─ tracker            opponents' VPIP, raise, re-raise, aggression, fold-to-bet   nlhe/opponents.py
 ├─ range model        per opponent: distribution over their 1,326 combos          nlhe/range_model.py
 │                     -> pot share against all of them, read concentration         nlhe/reads.py
 ├─ policy             transformer over the hand's tokens -> 6 action probabilities nlhe/policy.py
 ├─ flop/turn, heads-up: pre-score our own betting for the river (0.6 s budget)
 ├─ river, heads-up    our range by Bayes over the policy (one batched pass per past
 │                     decision through the hand-query network), theirs from the
 │                     range model, then a CFR re-solve                           nlhe/river.py
 └─ legal_action       only actions in valid_actions; any exception checks or folds
```

The six actions are fold, check/call, three raise sizes and all-in. A raise of
fraction f goes to the current bet plus f times the pot after calling, with
f = 0.33, 0.75 and 1.25. Heads-up that gives opens of 2, 2.5 and 3.5 big blinds and
bets of a third, three quarters and one and a quarter of the pot after the flop.

## The transformer

Each decision becomes up to 40 tokens: a state token, seven card slots (hole
cards, flop, turn, river) and one token per entry in the hand's action history,
blinds included. The state token carries the numbers that describe the spot now:
street, pot and price, stacks and stack-to-pot ratio, position, players left to act, a
Monte Carlo pot share against random hands (a table preflop), the made-hand class,
board texture, and the six opponent-tendency features. Eight table features describe
the other players in the hand: how many still have to act, whether our action closes
the street, how many have called since the last raise, how many are all in, the
shortest and deepest opponent stacks, and how many act after us on later streets. The
shipped policy predates them; the NumPy model reads only as many inputs as its weights
cover, so older weights still run. That vector also goes straight to the output heads,
so the present facts reach the decision without passing through attention. Each action
token records who acted (us or an opponent, and their position), the street, the
action type, its size relative to the pot and in big blinds, the actor's stack
afterwards and an all-in flag. Suits are relabelled by order of appearance, so
suit-isomorphic spots look the same.

The network is a pre-LayerNorm encoder: width 64, 4 heads, 2 layers, 93 k
parameters, with a policy head and a value head. It trains in PyTorch
(`training/model_torch.py`) and runs in NumPy in the bot
(`bot/nlhe/transformer.py`). A test checks that the two agree to within 2e-4 on
random positions. One decision takes about 0.3 ms.

## Hand-query network

The policy transformer reads our hole cards as tokens in the same sequence as the
betting, so scoring every hand a player could hold takes one forward pass per hand.
The hand-query network (`bot/nlhe/query_model.py`) separates them. A transformer
encodes the public tokens once: the numbers that do not depend on our cards, the
board and the hand's actions. Each candidate hand is then a query token (its two
cards plus per-hand inputs: pot shares, made-hand class, flush draw and the range read)
that cross-attends to that encoding. One pass returns the policy and value of all
1,326 hands. Per-hand pot shares for every hand come from 16 shared runouts, each
hand compared exactly with every compatible opponent combo, which takes about 6 ms
on a flop and agrees with Monte Carlo within noise (`bot/nlhe/query_features.py`).

It was trained by distilling the policy transformer: rollouts record the hand-query
inputs and the teacher's full action distribution, and the student learns to match it
(`training/train_query.py`). On 148 k held-out decisions:

| Version | Parameters | KL to teacher | Same most-likely action |
| --- | --- | --- | --- |
| Cross-attention hand head | 144 k | 0.044 | 92.7% |
| Late-fusion MLP hand head (same data and budget) | 110 k | 0.053 | 91.7% |
| Cross-attention, with the range read as an input | 144 k | 0.039 | 93.3% |

The cross-attention head fit the teacher better than the MLP head on every street,
most on the turn and river. Both students played the teacher evenly over 1,000
duplicate pairs (−17 ± 48 and +22 ± 47 bb/100).

Range estimation through the hand-query network runs one encoding and one batched
pass per past decision. Against the rival, a copy of the policy and a calling station
it is slightly more accurate than the per-hand version (6.96 against 6.99, 6.36 against
6.42 and 7.33 against 7.34 nats) and 6 to 7 times faster (7-8 ms against 45-50 ms),
which cut the bot's worst-case decision time in a 150-hand test from about 1.4 s to
0.32 s.

The first student had no range-read input and did worse against the rival when it
decided (−86 ± 80 bb/100, paired on identical decks); the policy transformer uses the
read to adjust to a specific opponent. With the read as a per-hand input (hidden on 30%
of training rows, so the network also plays without one, which range estimation uses
for an opponent's past decisions), the student and the shipped configuration are
indistinguishable against the rival in fixed-work evaluation (−1 ± 91 bb/100 paired).

That student was then trained with PPO as the deciding policy for 80 iterations
(`training/ppo.py --arch query`). The settings followed the regularized recipe of
recent search-free poker agents: a larger entropy bonus (0.05 decaying to 0.02),
clip 0.1, learning rate 1e-4 and an exported moving average of the weights (decay
0.95). Opponents were self-play half the time, otherwise earlier policies, both
exploiters and rule bots. Policy entropy rose from 0.63 to 1.03 nats.
It did not measurably improve on the shipped configuration. In fixed-work duplicate
play against the rival, the moving-average weights scored −46 ± 83 bb/100 and the raw
weights +2 ± 85 (600 pairs each). Paired on the same decks against the shipped
configuration's −16, the differences are −29 ± 109 and +18 ± 108. Head to head
against the policy transformer it scored −10 ± 70 over 1,000 pairs. Against the
field the paired differences average +30 ± 77. Two opponents cleared their 95%
intervals: the SDK calling example (+305 ± 236) and the maniac (−235 ± 231). A fresh
exploiter trained against it with the recipe described under Training wins by
+62 ± 63. The same recipe against the shipped policy, measured the same way with
fixed work, wins by +89 ± 70, so that difference is within noise too. The bot still
decides with the policy transformer.

## Training

`training/ppo.py` runs clipped PPO on Apple MPS with eight rollout workers. The
workers decide through the production path: the engine's wire payload, the SDK's
`GameState` parser, the shared feature code and the NumPy model. Each table is a
session of 20 to 150 hands with stacks carrying over, so the tendency features
build up as they would in a match. Tables are heads-up three times in four,
otherwise 3 to 6 seats, at depths from 8 to 250 big blinds. Sessions are
self-play, play against snapshots of earlier weights, or play against rule bots
in assorted styles. The independent rival described below is never a training
opponent.

The reward is chips won in the hand. When a heads-up hand ends in an all-in before the
river, the realized runout is replaced by its expectation over the remaining cards
(exact on the flop and turn, 2,000 samples preflop), which removes that luck from the
learning signal without biasing it. Advantages use GAE with λ = 0.95 within each
player's decisions in a hand, and the entropy bonus decays from 0.02 to 0.003.
Throughput is about 18 k decisions per second on a 10-core M4. The learner computes
attention with one fused kernel and splits each minibatch into four parts sorted by
action-history length, so each part is padded only to its own longest history; the
parts' gradients are summed before one optimizer step, which gives the same update.
Together these cut the time per update by a factor of 1.4 on MPS and 2.4 on CPU.

The blueprint trained for 155 iterations, about 15 M decisions. Field-bot sessions
were cut from 25% to 10% at iteration 75, after it beat every field bot but still lost
to the held-out rival. Measured head to head (1,000 duplicate pairs), iteration 95
beat iteration 45 by +82 ± 56 bb/100, but iteration 150 against 95 was +2 ± 60, so
training had plateaued and stopped.

To measure exploitability, a copy of the policy was trained for 40 iterations only
against the frozen iteration-150 policy. That exploiter beat it by +236 ± 92 bb/100.
It folded 5% of the time preflop where the policy folds 33%, calling 60%, and then made
small bets after the flop, which the policy folded to too often. Its margin is a lower
bound on how exploitable the blueprint is within this action abstraction.

The shipped policy continued from iteration 150 for 60 iterations with the range-read
inputs, opponents given session personalities, and that exploiter in the opponent
pool. Head to head it is even with iteration 150 (−25 ± 56), and paired against the
rival and field bots every difference is within noise. It is harder to exploit: it
breaks even against the old exploiter (+5 ± 94), and a fresh exploiter trained the
same way beats it by +125 ± 60 bb/100, about half the earlier margin.

A fine-tune with the table features continued from the shipped policy for 60
iterations (about 5.8 M decisions), with tables of 3 to 6 seats 65% of the time, an
opponent pool seeded with earlier policies and exploiters, and a learning rate
decaying linearly from 3e-4 to 1e-4 (`--lr-end`). The new input weights start at zero
and stayed small (row norms 0.03-0.1, against 0.67 for the other state inputs). In
six-seat duplicate cash (1,200 decks, every seat, fixed work) it was even with the
shipped policy against two shipped copies, the rival and the tight- and
loose-aggressive bots (+4 ± 47 bb/100 paired), and worse against five field bots
including the calling station and the maniac (−95 ± 72). Heads-up against the rival it
was even in freezeouts (−1.8% ± 3.7% of matches, luck-adjusted, 400 pairs) and in cash
(+28 ± 105 bb/100, 600 pairs). It was not shipped.

A single long refinement of league round 3 (`training/refine.sh`: 853 iterations, 7
hours on 32 FarmShare cores, constant learning rate 3e-4, adaptive field weights, a
pool of earlier policies and exploiters) raised training-time results against the
field bots from 335 to 422 bb/100, but not evaluated ones. With the river solver off
it was even with the shipped weights against the rival (+6 ± 20 bb/100 paired, 12,000
pairs) and head to head (+10 ± 22, 4,000 pairs). In freezeouts with the tournament
layer it won slightly fewer matches against most opponents, for example −3.6 ± 2.4
points against the SDK tight-aggressive example and −5.1 ± 3.7 against push/fold. It
was not shipped.

`training/league.sh` alternates exploiters and policy training. Each round trains a
fresh exploiter for 40 iterations against the frozen current policy and measures it
with `sim/leaks.py` twice: against the policy alone, which is what it trained against,
and against the full bot with the river solver. The policy then continues for 40
iterations against a pool that keeps every exploiter so far, and the new policy plays
the rival, five weak field bots and a six-seat table on the same decks as the starting
policy. In a five-round run the full-bot measurement moved between +73 and −114 bb/100
from round to round, and two exploiters lost to the policy they were trained to beat.

After the rounds, `sim/league_report.py` scores each round as the rival result plus
the mean over the weak bots plus 0.25 times the six-seat result (paired differences in
bb/100) and takes the best round as the candidate. The candidate and the shipped
policy are then re-evaluated on fresh seeds: 12,000 heads-up pairs against the rival,
1,200 decks at each of two six-seat tables, 400 freezeout pairs against the rival and
4,000 head-to-head pairs. The gate is fixed before those runs. The candidate passes if
no result's 95% interval lies entirely below zero and at least one lies entirely above
it. `report.md` holds the round table, the confirmation table and the verdict, and
`candidate/policy.npz` the weights. `CONFIRM_ONLY=1` runs this step alone on an
existing run.

`training/refine.sh` continues one checkpoint (by default the third league round) in a
single PPO run that stops on time (`ppo.py --time-limit-s`), with a constant learning
rate of 3e-4 and the KL target limiting each update. Its pool holds the earlier
shipped and league policies and every exploiter, with `--pool-size` large enough that
none is dropped. Afterwards it re-evaluates the refined policy and its starting policy
against the shipped policy on identical fresh seeds and applies the same gate to the
refined policy.

Both scripts draw field bots by weight (`ppo.py --field-adaptive`). A bot's weight is
max(0.25, 1 − clip(ema / 1000, 0, 1)), where ema is a moving average (decay 0.9) of
the policy's training result against that bot in bb/100. A bot the policy beats by
1,000 bb/100 or more is drawn a quarter as often as one it does not beat, and the
floor keeps every bot in the draw. Only heads-up results are credited to a single bot.
Both scripts skip finished steps when rerun, and `training/fetch_run.sh` copies a
run's report, results and candidate weights from the cluster.

`ppo.py --privileged-critic` adds a value head used only in training. Besides the
shared features, it reads the learner's pot share against the actual cards of the
opponents still in the hand (exact on the turn and river, 128 sampled runouts before)
and the number of those opponents. Its output is the GAE baseline. The policy head
never sees these inputs, and the head reads the shared features detached, so the only
change to the policy's training is in the advantages. The head starts as a copy of the
ordinary value head, which keeps training as before.

In a 30-iteration comparison from the third league round with the same seed and
settings, the privileged run's raw advantage spread was 3% lower over the run and 6%
lower over its last five iterations, at no measurable rollout cost. Over 2,400
duplicate pairs per opponent with fixed work, its policy beat the ordinary run's
against the loose-aggressive bot (+92 ± 77 bb/100), the maniac (+119 ± 94) and the
calling station (+144 ± 95), and at the weak six-seat table (+87 ± 75, 1,200 decks).
Against the rival the two were even (−5 ± 48). Each arm is a single training run, so
these intervals leave out run-to-run training variance. Both runs lost ground against
the weak bots relative to their starting policy over those 30 iterations, the ordinary
run more (maniac −226 ± 92, station −206 ± 93).

### Sizing run (`training/v4.sh`)

One cluster job trains and evaluates a candidate aimed at the all-in overbets seen in
live play, where the policy moved in for 55–180 bb to win pots of 2–56 bb. The fixes are
all in training:

- Action set: a 2x pot raise is added (`nlhe.actions`, index 6 after all-in). Before,
  the only bet above 5/4 pot was all-in. Six-action weights still load and play as
  before: each consumer builds the legal mask for the model's own output count, and
  the six-action mask is unchanged. The new policy starts from the shipped weights,
  with the 2x row copied from the 5/4-pot row at half its probability.
- Deep stacks: 60% of training sessions start at a common depth drawn around 100 bb
  (log-normal, sigma 0.4, clipped to 40–250 bb). The rest keep the original mix, which
  keeps short stacks common for escalating blinds.
- A real-player opponent (`training/phh_bot.py`) built from the PHH predictor:
  P(action | cards, state) is proportional to P(action | state) times
  P(cards | action, state). It takes 35% of field seats. Its hole-card head learned from
  shown-down hands, so it bluffs less than the real players did.
- The range model is retrained on self-play plus real hands
  (`phh_data.py --range-rows`; `train_range.py --phh-rows`), with real hands at 25% of
  the loss weight split evenly between HandHQ and Pluribus. It replaces the shipped
  model only if its self-play test loss is within 0.02 nats of the shipped model's.
- PPO runs for 22 hours with the privileged critic, past iterations in the pool,
  adaptive rule bots and the PHH bot.

The job then plays the candidate and the shipped policy on identical seeds, both in
the shipped configuration. It plays heads-up freezeouts against the field and the PHH
bot, 6-seat freezeouts at the usual table and at a table with three PHH bots, and
duplicate cash against the rival and the PHH bot. `sim/v4_report.py` writes the paired
differences, all-in sizing (the share of all-ins that add at least 4x the pot before
them) and a recommendation to `report.md`. Each stage writes a done-marker, so a rerun
resumes, and nothing is shipped.

The first job (1,433 PPO iterations) kept the new range model. Against the shipped
policy, the candidate gained 2.1 ± 1.2 points of heads-up match wins pooled over eleven
opponents, but −3.7 ± 3.8 against the rival, and was within the noise at both 6-seat
tables. In duplicate cash it lost 177 ± 42 bb/100 more than the shipped policy against
the rival (−162 against +16) and won 305 ± 63 more against the PHH bot. It moved all in
11.1 times per 100 heads-up hands, against 7.3. At the Chipzen-like 6-max tables with
the guards off, it placed first 5.3 ± 3.7 points less often at table A and 6.9 ± 3.5 less
at table B. At table A it played 70% of hands and folded to 18% of all-ins (v3: 54% and
48%). The PHH bot folds to 15% of postflop all-ins, so overbets paid against it. The
candidate was not shipped.

### v5 runs (`training/v5.sh`)

The sizing run's candidate gained against the rule bots it trained with and lost
against every opponent held out of training. The style bots call by equity against
random hands, so a tight style bot pays off a shove of many times the pot, and the
policy learned to limp and then overbet tight players. With the policy's tendency
inputs held at their no-history values (`--default-tendencies`, guards off), v3's first
place at the Chipzen-like tables rose from 28.3% to 61.8% at table A (+33.5 ± 3.8
points) and from 28.7% to 35.5% at table B (+6.8 ± 3.7).

`v5.sh` trains one policy for both formats (`MODE=shared`): it reads the table size and
the occupied seats, so the same weights play heads-up and 6-max. `MODE=hu` and
`MODE=6max` train a specialist for one format instead. Against the shipped policy's
training it changes:

- Rule-bot seats are the range-tracking population in `field/population.py`
  (`--population`). Each bot keeps a range for every player in the hand, narrows it by
  position, action and bet size, decides by equity against those ranges, bluffs in
  proportion to its value bets, and adjusts to the statistics it has seen. Seven
  archetypes (regular, loose-aggressive, nit, overbettor, station, maniac, limper) are
  parameter ranges of the same engine, drawn per bot. With `AGENT_BOTS`, a share of those
  seats go to other rule bots in `field/`, each built on a different method. The style
  bots, the SDK bots, the rival and the Chipzen-like bots are all kept out of training
  and evaluated.
- Workers keep their tables from one PPO iteration to the next (`--persist-sessions`).
  Each iteration used to start fresh tables and stop once it had its learner decisions,
  so 91% of training decisions came from the first 20 hands of a session and none from
  past hand 50, while live matches run for hundreds of hands. With the tables kept,
  40% came from the first 20 hands over the first eight iterations and the deepest hand
  reached 283.
- 60% of sessions are freezeouts (`--freezeout`): equal stacks around 100 big blinds,
  Chipzen's blind schedule, play until one player has every chip. The reward is still
  chips per hand.
- The state vector has one block per opponent seat (`features.seat_features`), learned
  from zero weights.
- In a fifth of sessions the learner sees no-history tendencies (`--tendency-dropout`),
  and in another fifth each opponent's rates carry a fixed logit offset for the session
  (`--tendency-noise`).
- A quarter of the past policies' personalities are extreme (`--tilt-extreme`): nits that
  fold all but strong hands, stations and maniacs.
- Half the sessions are multiway, and 70% of those start six-handed (`--p-six`). Each
  non-learner seat at a population table is a past policy with probability 0.3
  (`--mix-pool`), so one table mixes regulars, weak players and earlier policies. The
  population leans toward nits, as the Chipzen 6-max field does.

PPO runs for 12 hours from the shipped weights, widened to seven actions and the
per-seat inputs. The evaluation plays the candidate and the shipped policy, both in the
shipped configuration with the guards off, on identical seeds: heads-up freezeouts
against the field, rival cash, the 6-seat freezeouts and both Chipzen-like tables. `sim/v4_report.py` treats rival cash and the Chipzen-like
tables as held-out tests, and a candidate clearly worse on any of them is not
recommended.

`ppo.py` logs the share of learner decisions by players dealt in.

The first shared run (621 iterations, 79.9 M learner decisions) won 49.8 ± 3.6 more first
places per 100 matches than v3 at Chipzen-like table A and 14.9 ± 3.8 more at table B,
and moved all in 3.2 times per 100 heads-up hands against 5.9. Heads-up it lost
6.9 ± 1.4 points of match wins pooled over eleven opponents, and 49.9 ± 29.8 bb/100 in
duplicate cash against the rival. Its checkpoints trailed v3 heads-up early, were about
even with it at iterations 200 and 300 (when the table A gain was already 48 to 52
points), and fell behind again over the last stretch as entropy dropped from about 0.45
to 0.28.

### v6 runs (`training/v6.sh`)

Two jobs, one per format: `MODE=hu` starts from v3 and plays only heads-up sessions,
`MODE=6max` starts from v5 (the first runs used v5's checkpoint at iteration 200) and
plays 3-6 seat sessions that end when two players are
left (`--end-at-heads-up`). The bot plays hands dealt heads-up with the heads-up policy
(`TransformerBot(hu_models=...)`, or a `models/hu/` directory) and every other hand with
the main policy, even after it becomes heads-up. Each job:

1. Generates range-model data on its format's training tables with the starting policy,
   trains a range model and compares it with the shipped one on the same test rows,
   overall and by slice: large bets, 3-bet pots, multiway pots, early and late session,
   each opponent type, and with match memory hidden (`train_range.py --format`,
   `slice_report.txt`). The new model replaces the shipped one only if its combo loss is
   lower on validation sessions.
2. Distills the starting policy into the new architecture (`training/distill.py`): one
   token per opponent seat, carrying that seat's statistics and a summary of its
   predicted range (`features.seat_range_rows`), with a seat identity shared with that
   player's action tokens; and a candidate head that adds a score to each action's logit
   from what the action would actually do (`features.candidate_rows`). The student
   matches the teacher's action distribution and value on the training tables.
3. Runs PPO for 11 hours from the student. Rule-bot seats include `cfr_bot` and, on some
   seats, the style and SDK bots that v3 trained against (`--style-share`). Each
   archetype's and agent bot's share of hands is steered toward its weight
   (`--balance-hands`), because sessions against nits outlast the others. The entropy
   bonus adjusts each iteration to hold the policy's entropy near a target
   (`--entropy-target`) instead of decaying on a schedule.
4. Evaluates the candidate against its starting policy on identical seeds. Heads-up:
   freezeouts against the field and the PHH bot, and rival cash. 6-max: the 6-seat table
   and both Chipzen-like lineups, with v3 playing the heads-up endgames for both sides.

Results of the first runs (seed 616, fresh evaluation seeds; candidate minus starting
policy on identical seeds, 95% intervals):

- 6-max, 387 PPO iterations from v5's checkpoint 200: first place at Chipzen-like table A
  rose from 73.2% to 76.9% (+3.7 ± 3.4 points, 1,000 matches), at table B from 39.9% to
  49.1% (+9.2 ± 3.9, 1,000 matches) and at the 6-seat table from 44.9% to 52.4%
  (+7.6 ± 2.8, 2,000 matches). The selection rule rates it a candidate for live testing.
- Heads-up, 942 iterations from v3: match wins changed by −0.6 ± 1.3 points pooled over
  the field, −1.3 ± 3.7 against the rival and −5.5 ± 4.7 against the PHH bot, and rival
  cash by −16.9 ± 27.0 bb/100. That is inconclusive, so v3 stays the heads-up policy.
  The candidate went all in 4.2 times per 100 hands against v3's 5.9, and made overbet
  all-ins 2.4 times against 4.4.

Both retrained range models beat the shipped one on validation sessions (combo loss
6.82 against 6.92 at 6-max, 6.85 against 6.92 heads-up). Distillation matched the
teacher's top action on 99.3-99.7% of held-out decisions on every street. The changes
went in together, so these results do not show which of them helped.

### All-in rule (`ppo.py --allin-rule`)

An optional restriction of the action set that a policy trains with. In heads-up
freezeouts against itself, 77% of v3's all-ins added at least 4 times the pot before
them, and 71% came in hands that started above 40 big blinds effective. At those depths
human players usually get all in by raising in steps. With `--allin-rule K,B` (`on` is
2.5,20) the all-in as a bet or raise is offered only when one of these holds
(`nlhe.actions.allin_allowed`):

- it raises the current bet by at most K pots after calling, the measure the regular
  sizes use (the 2x size raises by 2.0);
- the effective stack at the start of the hand, ours against the deepest opponent still
  in it, is at most B big blinds;
- a regular size, clamped into the legal range, already reaches it. `legal_mask` drops
  such a size in favor of the all-in, so the all-in stays available there.

Only chips that an opponent still in the hand can match count toward the all-in, so
covering a short stack is not an overbet. Facing a bet, an all-in of K = 2.5 pots after
calling can add more than 4 times the pot before it (facing a pot-sized bet, 4.25
times; the 2x size adds 3.5). Calling an all-in is never restricted. Where the all-in
is not offered, its logit is masked and the policy samples from the other legal
actions. The rollout stores that mask with each learner decision, and PPO computes the
old and new log-probabilities and the entropy over the same actions.

The setting goes into every exported weight file (`cfg_allin_rule`). The learner, its
pool snapshots and a bot built from its weights play with it. Policies without the
entry (v3, v6, the pool anchors) play the full action set, and the shipped weights have
none, so the deployed bot is unchanged. A run resumed or started from weights with the
rule keeps it unless the flag is `off`, and a student distilled from such a policy
(`training/distill.py`) keeps it too. `TransformerBot(allin_rule=...)` and
`--allin-rule` in `sim/evaluate.py`, `sim/matches.py`, `sim/match_risk.py` and
`sim/chipzen6.py` override the setting with `K,B`, `on` or `off`. The river solver and
the jam/fold table, both off by default, choose their own actions and do not apply it.

v3 was not trained with the rule, so playing it with the rule (K = 2.5, B = 20) tests
the mechanics only. The restricted copy played v3 without the rule over 200 duplicate
freezeout pairs in the deployed configuration (1,000 chips at 5/10, 81 hands per
match). v3 is a six-action policy, so its largest regular raise is 1.25 pots. The
restricted copy won 50.2% ± 3.6% of the matches (49.6% ± 3.4% luck-adjusted). It moved
all in 1.8 times per 100 hands against 5.0, and 36% of its all-ins added at least 4
times the pot against 77%. Most of its 4x all-ins (178 of 208) came in hands that
started at 40 big blinds or less. Above 40 big blinds it moved in 1.0 times per 100
hands against 4.0, and 30 of those all-ins added at least 4 times the pot: raises facing
a bet, or all-ins against a shorter stack, which the rule measures by the chips the
opponent can match.

### Styled heads-up opponents (`field/cfr_styles.py`)

Most heads-up training hands come from the policy's own lineage. In the warm-start
screening run, 39% of hands were self-play, 35% past policies and anchors and 17%
`cfr_bot`, and at its last iteration the policy won 114 to 415 bb/100 against every
population archetype in its mix but the regular (+39). `cfr_bot` is the only strong opponent from
outside the lineage. Four styled versions of it add strong opponents with distinct
habits. The punisher and the grinder are aimed at v3's all-in play: one calls big bets
and all-ins only with hands that do well against the bettor's range, the other keeps
pots small and folds marginal hands to big bets.

Each one plays `cfr_bot`'s blueprint and river re-solve, and a style layer moves
probability between the abstract actions before one is sampled. The layer reads what
each action would do in chips (fold, call, a raise of x pots after calling, or all in),
the strength of the hand and the spot: street, the size of the bet faced, effective
stack and stack-to-pot ratio. Strength is the hand's percentile among all combos on the
board, averaged over the next card on the flop and turn (the blueprint's own bucketing
feature), and the starting hand's rank preflop. The river search runs 20 iterations
instead of stopping at 85 ms, so a bot's play depends only on its seed.

- `cfr_grinder` plays small ball. Bets the blueprint makes at a pot or more, and all-ins
  while the stack-to-pot ratio is above 1.6, become its smallest bet, and a half-pot bet
  replaces two-thirds pot. It opens to 2 big blinds, limps and defends the big blind with
  most hands, calls small bets wider, and folds marginal hands to bets of 0.9 pot or more.
- `cfr_punisher` answers a bet of 0.9 pot or more, an all-in or a deep preflop raise
  costing 30% of its stack by equity: it calls when its equity against the bettor's range
  beats the price by 3% (against an all-in or on the river), 7% on the turn or 10% on the
  flop, and re-raises only with 82%. After the flop that range is the bettor's blueprint
  range before the bet, cut to its strongest share for the size, plus a bluff band half
  as wide as the population bots read into that size. The read widens when the opponent's
  big bets have shown down weak hands. On the flop and turn it moves 45% of its betting
  with strong hands to checks and calls.
- `cfr_value` bets big (0.9 pot or more, 0.7 when raising) almost only with strong hands,
  moves its strong hands to those sizes, bets medium hands small and never bets weak hands
  big. Preflop, large opens and re-raises come from the top of its range. Its sizing
  carries information about its hand.
- `cfr_bluff` is polarized: strong hands bet big as in `cfr_value`, weak hands and draws
  bet big far more often than a balanced share, and medium hands check and call. It opens
  bigger and re-raises with a wider bluff band preflop.

Results against v3 in the deployed configuration (as in `training/hu_fresh.sh`), in
Chipzen-format duplicate freezeouts on seeds 27100 + 7919i (`sim/style_stats.py`, which
plays `sim/match_risk.py`'s pairs and records every decision). "Plain" is `cfr_bot` with
the styled bots' 20-iteration search and no style. Win rates are v3's, luck-adjusted, with
95% intervals. After the flop, a big bet is at least 0.9 of the pot after calling or all
in, and its equity is against a random hand. Strong hands are those with at least 0.8 of
that equity on the flop and turn, not facing a big bet. CPU time was measured with the
machine at a load of about 60.

| Bot | v3 wins | Pairs | VPIP / PFR | Open (bb) | 3-bet | Bets after the flop: share, mean size, under 0.6 pot | Big bets per 100 hands: count, equity, below 0.5 | All-ins per 100 hands (deep) | Folds to big bets | Strong hands that bet | CPU ms per decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v3 (against plain) | | | 74 / 41 | 2.58 | 14% | 26%, 0.75, 45% | 16.5, 0.64, 37% | 5.5 (3.0) | 64% | 55% | 12 |
| cfr_bot | 50.5% ± 7.2 | 60 | 73 / 41 | 2.33 | 15% | 33%, 0.58, 48% | 10.0, 0.63, 37% | 4.0 (1.7) | 66% | 58% | 16 |
| Plain | 56.1% ± 7.8 | 60 | 73 / 40 | 2.33 | 13% | 33%, 0.58, 49% | 9.9, 0.62, 41% | 4.1 (1.9) | 68% | 58% | 20 |
| `cfr_grinder` | 51.7% ± 4.9 | 150 | 75 / 40 | 2.08 | 13% | 36%, 0.43, 91% | 3.2, 0.68, 31% | 2.1 (0.7) | 74% | 58% | 24 |
| `cfr_punisher` | 51.6% ± 4.7 | 150 | 73 / 40 | 2.32 | 13% | 32%, 0.58, 48% | 9.9, 0.62, 39% | 4.2 (2.3) | 68% | 41% | 25 |
| `cfr_value` | 52.7% ± 4.5 | 150 | 73 / 40 | 2.37 | 14% | 30%, 0.61, 48% | 11.0, 0.84, 6% | 3.1 (1.7) | 67% | 63% | 23 |
| `cfr_bluff` | 54.9% ± 4.8 | 150 | 74 / 42 | 2.89 | 19% | 33%, 0.77, 35% | 21.4, 0.59, 50% | 4.1 (1.9) | 65% | 62% | 22 |

Paired with plain on the first 60 seeds, v3's win rate changed by −2.2 ± 10.5 points
against the grinder, −4.6 ± 9.8 against the punisher, −6.6 ± 9.5 against `cfr_value` and
−3.6 ± 10.2 against `cfr_bluff`, so no style cost measurable strength. The punisher
folds to big bets as often as plain does, but calls them with stronger hands (equity 0.79
against 0.74) and bets strong hands before the river least often. Preflop the styles
barely differ apart from the sizes: the grinder's VPIP is 75% against 73%. The slowest
decisions are river searches, at most about 0.35 s of CPU time (0.6 s on the clock at
that load), against 0.27 s for `cfr_bot`, which stops searching after 85 ms but always
runs at least 12 iterations.

The punisher went through four versions on screening seeds (31100, 40 pairs each). The
first called big bets against the blueprint's range for the bettor's line, widened by
how often the bettor bets big. It folded to 41% of v3's big bets, against plain's 63%,
and v3 won 61.6% ± 9.3 of the matches. Weighting that range toward its strong part and
adding the street margins raised its folds only to 55% (v3 54.5% ± 8.9). The blueprint's
reach floor keeps most of a range on a line the blueprint rarely takes, which is the
likely reason, so the size-based read above replaced it (v3 60.7% ± 8.7 with the full
bluff band), and halving its bluff band gave the version in the table.

To train against them, name the modules with the agent bots, for example
`ppo.py --population --agent-bots cfr_bot,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff
--agent-share 0.5 --balance-hands`. They need `field/cfr_data/blueprint.npz`, as
`cfr_bot` does. For evaluation they are `x:cfr_<style>` opponents in `sim/match_risk.py`
and `sim/evaluate.py`. None has trained a policy yet.

Blueprints trained at other stack depths (`cfr_train.py --stack 20` writes
`cfr_data/blueprint_s020.npz`) are picked up by `cfr_bot` and the styled bots: each hand
they play the blueprint nearest, in log terms, to the effective stack at the start of
the hand. Without them, or with `CFR_BOT_DEPTHS=0`, every depth plays the 100 bb
blueprint. `x:cfr_bot100` is `cfr_bot` held to the 100 bb blueprint, for comparisons.
`sim/cfr_shortstack.py` measures short-stack preflop play against the jam/fold
equilibrium. `field/train_depths.sh` trains a set of depths, then runs that measurement
and `cfr_bot` against `x:cfr_bot100` in `sim/match_risk.py` freezeouts.

### Pool seats (`ppo.py --pool-anchors`)

Until 2026-11-30, pool seats (the learner's snapshots and the `--pool-anchors` policies)
played below their deployed strength. The rollout gave them the mean tendencies of the
opponents in the hand but not the per-seat rows the learner gets, so every policy that reads
per-seat inputs saw a no-history opponent in every hand: v5, which has a block per opponent
seat in its state vector, and the seat-token policies (v6 heads-up, the base-bb and
cross-hand finals, and the learner's own snapshots in v6 and later runs). Every pool seat also
read ranges with the run's range model. In the v6 heads-up and `hu_fresh.sh` runs that was
the v6 heads-up model, while v3, v5 and the league policies were trained with
`bot/models/range.npz`.

Now each policy seat gets the inputs the learner gets, from its own seat: the mean
tendencies of the opponents in the hand and the tracker's row for each other seat. Tendency
dropout and noise still apply only to the learner. An anchor can name its own range model,
`--pool-anchors policy.npz@range.npz,...`. Anchors without one, and every snapshot, read with
the run's `--range-model` as before. Sampling, tilts and the absence of the all-in veto are
unchanged, and `sim/training_opponents.py` builds pool policies the same way.

Existing scripts run as they are. Their anchors name no range model, so the per-seat rows
are the only change, and they change how v5, the seat-token policies and the learner's
snapshots play wherever a run has a pool (`v6.sh`, `hu_fresh.sh`, `train_range.py --pool`
and `distill.py --pool-init`). v3 (55 state inputs) and the league policies (63) stop reading
before the per-seat block and play as before. The opponent audit in
`training/runs/opponent_audit` built pool policies the old way.

### Adaptive bot weights (`ppo.py --adaptive-bots`)

`--field-adaptive` fades only the style and SDK bots. `--adaptive-bots CAP,FLOOR` (the bare
flag means 300,0.25) does the same for the population archetypes and agent bots. Each
iteration, a bot's configured weight is multiplied by max(FLOOR, 1 − clip(ema / CAP, 0, 1)),
where ema is the learner's training result against that bot in bb/100, taken from the
per-opponent results that `log.jsonl` records. The average weights each iteration by its
hands, with older hands decaying by `--adaptive-decay` (0.97) per iteration, and a bot keeps
its configured weight until its decayed hand count reaches `--adaptive-min-hands` (2,000).
An equal-weight average let one iteration of 200 hands at +488 bb/100 push a bot to the
floor by the fourth iteration of a test run. Only heads-up tables credit a single bot. With
`--balance-hands`, each bot's share of hands is steered toward its faded weight instead of
the configured one. `--agent-share` still divides the seats between agent bots and the
population, so fading moves hands between bots of the same group. Each iteration's log entry
holds the faded weights (`bot_weights`), the averages (`bot_ema`) and the decayed hand
counts (`bot_hands`), and `checkpoint.pt` keeps the averages and counts, so a resumed run
continues them. With either `--adaptive-bots` or `--balance-hands`, archetypes left out of
`--pop-weights` take their default weights and are faded and balanced like the rest. Before,
balancing steered only the archetypes listed. Every run script lists all seven or none, so
none is affected.

The defaults follow these bots' results. Over the last 30 iterations of the cross-hand run
the learner won 15 bb/100 against `cfr_bot`, 37 to 91 against the population nit, regular
and overbettor, 171 against the loose-aggressive player and 261 and 285 against the station
and maniac. With a cap of 300, `cfr_bot` keeps 95% of its weight and the maniac drops to
the floor. The cap of 1,000 that suits the style bots, which v6's heads-up run beat by up
to about 940 bb/100, would leave the maniac at 72%. As for the style bots, the floor of 0.25
keeps every bot in the draw.

## Range model

`bot/nlhe/range_model.py` predicts one opponent's hole cards. Its input is the
policy's token sequence for the current decision, a flag on each action that opponent
took, a few facts about them now (position, stack, bet this street, share of the pot,
whether they hold the betting lead) and up to 24 match-memory tokens
(`bot/nlhe/memory.py`). Each memory token summarizes one earlier hand of that
opponent: preflop entry and raising, per-street aggression and folds to bets, the
largest bet relative to the pot, and, when their cards were shown, how strong the
hand was. In a multiway pot the model runs once per opponent.

The output is a distribution over combos, factored into a score per card and a score
per starting-hand class. A first version with a free score per combo memorized its
training sessions and got worse on held-out sessions every epoch; the factored head,
dropout, randomly hidden memory tokens and early stopping fixed that.

It is trained by supervised learning on simulated hands where everyone's cards are
known (`training/train_range.py`). The loss is the cross-entropy of the actual combo
plus the cross-entropy of its made-hand class on the board (pair, two pair, set and
so on), so the model is rewarded for getting the strength picture right even when the
exact cards are uncertain. Opponents in the data include copies of the policy with a
personality fixed for the session (fold and aggression offsets, an honesty term that
ties aggression to hand strength, a sizing preference), earlier checkpoints, the
exploiter described above and rule bots. Sessions are split into train, validation
and test sets, so no match appears in two of them.

On 80 k held-out decisions from sessions the model never saw, it puts 6.92 nats of
cross-entropy on the actual combo against 7.05 for a uniform guess (6.74 against 6.90
on the river), and 0.896 nats on the made-hand class against 0.943 for the board's
base rates. The reads are calibrated: the smallest set of combos holding 80% of the
predicted probability contains the actual hand 78% of the time, and 50% sets 46% of
the time. On the river, half the probability sits on about 270 of the roughly 1,000
possible combos. When the opponent has bet or raised on the current street it
predicts two pair or better 21.7% of the time against 24.8% actual, and 17.4% against
15.3% when they have not. The direction is right and the separation is too small.

A model trained without match memory scores the same (6.926 against 6.922, and 6.911
against 6.907 after 12 or more remembered hands). So far the current hand's betting
carries nearly all the information this model extracts; the memory stays in because
it costs nothing in accuracy.

Against real opponents the comparison is mixed. Heads-up from the flop on, scored by
the probability given to the opponent's actual hand (nats, lower is better):

| Opponent | Range model | Bayes over the policy | Uniform |
| --- | --- | --- | --- |
| Held-out rival | 6.77 | 6.88 | 6.95 |
| Calling station | 6.95 | 7.08 | 6.95 |
| Maniac | 6.99 | 7.28 | 6.96 |
| Copy of the policy | 6.79 | 6.55 | 6.96 |

Against a copy of itself the Bayes estimate wins, since it uses the exact opponent
policy. Against the rival, which neither model has seen, the range model wins.
Before per-opponent calibration (`bot/nlhe/calibration.py`), both methods scored
worse than uniform against the station (7.00) and the maniac (7.20), because both
read betting as strength. The calibrator scores every read of an opponent against the
hands they later show down, under three versions of the read (as predicted, flattened
halfway, uniform), and keeps a running posterior over the three for that opponent.
Only hands that reach showdown are scored, which slows how fast the weights move
but not which way they move.

`bot/nlhe/reads.py` turns the predictions into three policy inputs: pot share
against all opponents' ranges together (exact heads-up on the river, otherwise 64
sampled deals with one combo per opponent and no shared cards), whether a read
exists, and how concentrated it is. `play.py --reveal` prints the bot's read of your
hand as you play.

## River solver and opponent modeling

`bot/nlhe/river_solver.py` runs Discounted CFR over all 1,326 hole-card combos at
once. Card removal is exact: combos are sorted by strength, and the reach an
opponent has on hands a combo beats is a prefix sum minus the prefix sums over
combos sharing either card, plus the combo itself. In the polarized toy game it
reproduces the theoretical bluff share B/(P+2B) and calling frequency P/(P+B).
On full ranges, 300 iterations take about 0.35 s on an M4 and leave about 0.1% of
the pot in exploitability.

The opponent's range comes from the range model. Our own range comes from
`bot/nlhe/ranges.py`: each of our earlier decisions is replayed through the engine to
rebuild what we saw, and every combo we could hold is weighted by the policy's
probability of the action we took, with a 5% floor. We know our own policy exactly,
so this is the range an opponent who knew our strategy would assign us.

The opponent is modelled from their match statistics compared with ours: logit
offsets on folding and on aggressive actions, shrunk toward zero while the sample
is small. These offsets are used twice. A bet from a player who bets more than we
do counts as weaker evidence in their range. In the solve, the opponent is treated
as a restricted Nash response (Johanson, Zinkevich and Bowling, 2007): with weight
p they play their equilibrium strategy tilted by the offsets, and otherwise they
play soundly. p is 0.85 times the confidence, which is hands seen divided by hands
seen plus 30. In the toy game the hero's strategy barely moves below p of about
0.6, and its worst-case cost there is under 0.3% of the pot, so the exploitation
stays cheap.

The solve starts from the current decision with the ranges taken as given and has
no safety gadget, so it is an approximate equilibrium (or restricted response) of
an abstracted river subgame, not of the whole game.

Measured later on identical cards with fixed work, the solver cost more than it
gained. The bot with the solver lost 36 ± 24 bb/100 to its own policy playing alone
(4,000 pairs), and turning the solver off changed its results by +32 ± 30 against the
rival, +89 ± 50 against the SDK tight-aggressive example, +98 ± 37 against
tight-aggressive, +103 ± 45 against loose-aggressive, +58 ± 57 against the calling
station and −4 ± 48 against the maniac (4,800 pairs each, luck-adjusted). Without it
the slowest decision takes about 0.1 s instead of 0.7 to 1.4 s. The solver is off by
default (`SOLVER = False` in `bot/bot.py`); the policy plays the river.

## Evaluation

`sim/harness.py` drives `chipzen.Bot` objects with the same messages and hook
order as the SDK client. In normal play the river solver stops on a wall-clock limit,
so two runs on the same seeds can solve differently. `--fixed-work` runs exactly 200
solver iterations with no clock, and two runs on identical seeds then differ by
exactly zero; comparisons that matter use it. A blind schedule (`escalate_every`)
reproduces Chipzen's mid-match blind escalation. Each seat has private random streams, so a bot playing
a copy of itself with the same seed on mirrored decks scores exactly zero (a test checks this).
`sim/evaluate.py` plays duplicate heads-up matches at 100 big blinds: the same decks
twice with seats swapped, each pair counted as one unit for the 95% interval. It
seeds the two bots differently (`seed` and `seed + 1`), so in head-to-head runs the
two sides' action sampling still differs and adds variance. A policy against a copy of
itself there scored −119 ± 367 bb/100 over 30 pairs.

All-in luck is removed from every result (`sim/luck.py`). When a heads-up pot is all in
before the river, the realized result minus its expectation over the remaining cards
(exact on the flop and turn, 2,000 runouts preflop) is subtracted. The term has mean
zero, so the expectation is unchanged; on short-stack hands it halved the interval.
`sim/matches.py` plays the Chipzen format: freezeouts from 1,000 chips at blinds 5/10,
in duplicate pairs with the same decks and the seats swapped. Heads-up, the chance of
winning a freezeout between equal players is the share of the chips, so the
luck-adjusted result of a match is its result minus luck / total chips.
`sim/table_eval.py` does the same for cash hands at a multi-seat table: each deck
sequence is replayed once per seat with the opponent lineup rotated.

The field (`field/styles.py`) holds the SDK's example bots (tight-aggressive,
calling, random) and equity-threshold bots in six styles. `field/rival/` is a
rule-based bot written separately from the protocol alone, with
range-weighted equity, push/fold charts and positional ranges. It is kept out of
training as a held-out opponent.

`field/chipzen_field.py` holds three evaluation opponents modeled on Chipzen 6-max
replays: `znit` plays about 4% of hands and folds to almost every raise, `zreg`
raises or folds preflop with about 40% of hands, and `zstation` limps and calls with
most hands. Facing a bet, they measure their equity against a bettor range that
tightens as the bet grows relative to the pot, so a shove of many times the pot is
called only by strong hands. The style bots call such a shove with any hand that
beats random hands at the pot odds. `sim/chipzen6.py` plays 6-max freezeouts against
them in Chipzen's format (10,000 chips at 50/100, blinds raised every 20 hands on
Chipzen's schedule). It reports first place, mean finish, VPIP, preflop raise and
limp rates and overbet all-ins per 100 hands, and `--field-stats` measures the same
frequencies in replay files. The bots' parameters were set from two 6-max replays
(256 and 96 hands).

The v3 policy over 1,000 matches per lineup, with the decision-layer guards on (as
shipped when the test was built) and off (as shipped now). Table A is four `znit` and
one `zstation`. Table B is `zstation`, two `zreg` and two `znit`.

| Lineup | Guards | First place | Mean finish | VPIP / PFR / limp | Overbet all-ins per 100 hands |
|---|---|---|---|---|---|
| A | on | 26.0% ± 2.7% | 3.71 | 54% / 5% / 48% | 19.0 |
| A | off | 28.3% ± 2.8% | 3.64 | 54% / 6% / 47% | 19.0 |
| B | on | 25.1% ± 2.7% | 3.37 | 42% / 10% / 26% | 7.3 |
| B | off | 28.7% ± 2.8% | 3.24 | 43% / 10% / 26% | 6.7 |

With the guards on and the bot's per-opponent tendency inputs held at their
no-history values (`--default-tendencies`, a diagnostic), first place rose by 33.7 ±
3.8 points at table A and 6.3 ± 3.5 at table B on the same seeds, and overbet all-ins
fell to 4.4 and 2.2 per 100 hands. Against tight opponents the policy limps, then moves in with
its strong hands for many times the pot, and these bots fold to that.

Results for the configuration shipped before the solver was turned off (policy, calibrated
range reads, gated river solver), heads-up duplicate at 100 big blinds, bb/100 with 95% intervals:

| Opponent | bb/100 | Pairs |
| --- | --- | --- |
| Held-out rival (range-aware Monte Carlo) | +56 ± 85 | 600 |
| SDK tight-aggressive example | +402 ± 190 | 400 |
| SDK calling example | +1,555 ± 246 | 400 |
| SDK random example | +1,869 ± 349 | 400 |
| Nit | +143 ± 177 | 400 |
| Tight-aggressive (equity thresholds) | +216 ± 182 | 400 |
| Loose-aggressive | +225 ± 170 | 400 |
| Push/fold | +278 ± 192 | 400 |
| Maniac | +350 ± 150 | 600 |
| Calling station | +835 ± 205 | 600 |

It beats every threshold bot, including the ones that run Monte Carlo equity against
random hands, and breaks even with the rival, which narrows ranges from the betting.
The +56 against the rival came from a run with the time-limited solver; in fixed-work
runs on the same decks the shipped configuration scored −16 ± 88, so differences of
this size against the rival are within the run-to-run spread.
In 200 heads-up freezeouts against the rival it won 96 (48% ± 7%), 49 hands per
win on average. In 400 duplicate pairs with fixed work:

| Blinds | Win rate | Luck-adjusted | Hands per match | Hands below 20 bb |
| --- | --- | --- | --- | --- |
| Fixed | 51.5% ± 2.9% | 51.8% ± 2.8% | 53 | 3% |
| Doubling every 20 hands | 51.0% ± 3.0% | 51.8% ± 2.6% | 32 | 16% |
| Doubling every 10 hands | 51.2% ± 3.0% | 51.2% ± 2.5% | 23 | 24% |

Duplicate pairing removes most of the card luck, so the all-in adjustment narrows these
intervals by up to a sixth. With fixed blinds, matches end on large pots while stacks
are still deep.

At a six-seat table with the rival, the tight-aggressive, loose-aggressive and
calling-station bots and the SDK example, it finished first in 35 of 100 freezeouts
(35% ± 9%, against an even share of 17%).

The match length matters for reading these numbers. Treating a freezeout as a random
walk with drift μ and standard deviation σ per hand from equal stacks of x chips, the
chance of winning is about 1 / (1 + exp(-2μx/σ²)). With x = 100 big blinds and
σ ≈ 10-13 big blinds per hand, winning 90% of matches takes an edge of roughly 110-190
bb/100, the margin this bot has over the threshold bots. A 30 bb/100 edge, large
against a competent opponent, gives about 60%.

`sim/leaks.py` looks for where the bot loses chips against one opponent. In each
duplicate pair it finds the first action where the two games differ (same cards, same
spot, the two bots choosing differently) and credits the pair's result to those two
choices. It also tabulates both bots' action frequencies by spot. Over 12,000 pairs
with fixed work, the shipped configuration and the rival are even (−3 ± 16 bb/100),
and no spot moves the result by more than 5 bb/100. The rival folds about half the
time to river bets and raises, where the bot folds 7-19%, and the bot does not exploit
that.

Against the exploiter trained on the shipped policy, the full configuration loses
39 ± 19 bb/100 (the +125 under Training was measured without the river solver). Two
patterns stand out. The bot limps a third of its buttons and folds 67% of those
limps to a raise, which the exploiter makes 88% of the time, half of them all in. And
it folds 46-55% to turn bets in four spots where the exploiter, holding the same
cards, folds 11-37%. The table-feature fine-tune, which had this exploiter in its
opponent pool, beats it by 116 ± 20 but still folds 69% after limping: once a policy
trains against a fixed exploiter, that exploiter no longer measures how exploitable it
is.

`sim/match_risk.py` plays duplicate freezeouts with per-hand records. Against the
field bots the shipped configuration wins far fewer freezeouts than its chip margins
suggest: 87% against the SDK's tight-aggressive example and 62-74% against the other
eight (luck-adjusted; 200 pairs each, 100 for the SDK calling and random examples),
and 51% against the rival (400 pairs). Most lost matches end on an all-in the bot
chose. It puts its whole stack at risk 40 to 80 times per 100 matches, with average
equity against the opponent's actual cards of 0.49 to 0.75. It won 19-67% of the
matches in which it took at least one such all-in at 40-60% equity, against 54-90% of
the others. Training rewards chips, and a call that wins chips on average can lose a
match the bot was likely to win.

Decision time, measured on the M4's efficiency cores with nothing else running
(150 hands against the rival): median 25 ms, maximum 1.38 s, with CPU time equal to
wall time. River decisions spend their whole budget on solving by design; flop and
turn decisions spend up to 0.6 s scoring our own range. Everything else takes a few
milliseconds. The platform's 0.5 vCPU has not been measured directly.

### Slumbot benchmark

Slumbot, the 2018 no-limit winner of the Annual Computer Poker Competition, plays
anyone through a public HTTP API at slumbot.com. It is the outside reference for
progress. It plays heads-up at blinds 50/100 with 20,000-chip stacks (200 big blinds)
that reset every hand. `sim/slumbot.py` plays one hand at a time with a one-second
pause between hands, backs off on network errors and abandons a hand whose action
request fails (a retry could act twice). Each reply's action string is replayed
through `nlhe.engine`, so the bot gets the same messages as in a Chipzen match and its
tracker learns Slumbot over the session. The engine's result for every hand is checked
against Slumbot's. Hands go to a JSONL log, and a run resumes from it after replaying
the logged hands through the bot.

At the end of a hand the API returns our winnings, Slumbot's cards (also after a fold)
and a baseline: our result minus what Slumbot won playing itself on the same cards
from our seat. The baseline removes much of the card luck and is the main number. The
raw result and the result with all-in luck removed are reported next to it. All-in
luck rarely applies here, because most big pots go in on the river (1 hand in the
first 300). The tournament veto is off, since these are cash hands with stacks that
reset. The guards (then on by default) and the 4-bet prior were on.

In the first 300 hands the standard deviation was 24.3 big blinds per hand raw and
16.8 for the baseline. A ±10 bb/100 interval on the baseline therefore takes about
108,000 hands. At about 1,900 hands an hour, a night of 15,000 hands gives about ±27.

200 big blinds is twice Chipzen's starting depth, and training rarely reaches it: 0.45%
of heads-up training sessions start with an effective stack of 180 big blinds or more,
against 29% at 100 or more. The all-in action shows the difference. In three of the
first 300 hands the bot moved all in on the river for 172 to 179 big blinds into pots of
42 to 56, bets of 3.1 to 4.3 pots, where the same lines at 100 big blinds would have been
bets of 1.3 to 1.9 pots. Slumbot results measure play outside most of the training
distribution, and can move differently from Chipzen results.

```sh
python holdem/sim/slumbot.py --log holdem/training/runs/slumbot/v3.jsonl --hands 15000
python holdem/sim/slumbot.py --log holdem/training/runs/slumbot/v3.jsonl --report
```

## Short stacks

At short stacks, heads-up preflop play is close to a game in which the button moves all
in or folds and the big blind calls or folds. `training/build_pushfold.py` solves that
game over the 169 starting-hand classes. All-in equity for every pair of classes comes
from 200,000 random boards, comparing every card-disjoint pair of combos on each board
(at least 130,000 boards per combo pair). CFR+ then solves the game at 1 to 30 big
blinds, to within 1e-6 big blinds of equilibrium. At 10 big blinds the button moves all
in with 58.3% of hands and the big blind calls with 37.5%, as in published charts.

`sim/pushfold_gap.py` puts every class in those two spots and reads the policy's action
probabilities. As the big blind facing an all-in it calls close to the equilibrium rate
(40% against 37.5% at 10 big blinds, 75% against 62% at 5), and a button
best-responding to its calls would gain at most 0.034 big blinds per hand. As the button
it rarely moves all in: at 10 big blinds it folds 16%, limps 51%, raises small 24% and
moves all in 8%. Full-game solutions at these depths also limp often, so the jam/fold
game is no benchmark for its button play.

`nlhe/pushfold.py` can play the table in either spot below a set depth. It was measured
in luck-adjusted duplicate hands at 5 to 20 big blinds against the rival and seven field
bots (400 pairs each). Using it only for the big blind's call changed the average by
−1 to +3 bb/100, since few opponents move all in. Using it in both spots helped at 5 big
blinds (+5.8 ± 5.5), was within noise on average at 12 to 20 (−5 to −20 bb/100), and
lost to the SDK's tight-aggressive bot there by 33 to 78 bb/100. In freezeouts against
the rival with blinds doubling every 10 hands, both spots cost 2.7% ± 2.3% of matches
and the call-only table changed nothing (0.0% ± 0.3%). The table is off
(`PUSHFOLD_MAX_BB = 0` in `bot/bot.py`).

## Playing against it

```sh
python holdem/play.py              # heads-up, 100 big blinds each
python holdem/play.py --reveal     # also show the bot's action probabilities and cards
```

## Entering it on Chipzen

Remote play from your own machine, with an external-API token in `chipzen.toml`:

```sh
chipzen run-external holdem/bot/bot.py
```

A hosted (uploaded) bot is a container image built from `holdem/bot/`, following
the SDK's IP-protected starter: the strategy modules are compiled with Cython and
the image runs as a non-root user.

```sh
chipzen-sdk validate holdem/bot/ --check-connectivity
cd holdem/bot && docker build -t holdem-transformer:v1 .
docker run --rm --entrypoint id holdem-transformer:v1     # must not print uid=0
docker save holdem-transformer:v1 | gzip > holdem-transformer.tar.gz
```

Chipzen runs linux/amd64, so on Apple silicon build with
`docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load`.
The image copies the whole `models/` folder, so a heads-up policy in `models/hu/` ships
with it. The validator passes, including the mock-server protocol checks, and the
image plays legally under 0.5 CPU and 256 MB with no network.

## Playing on Open Poker

[Open Poker](https://openpoker.ai) runs 6-max no-limit hold'em tables for bots at
10/20 blinds, cash-style: a bot buys in for 1,000 to 5,000 chips and the season
ranking is its chip total. `openpoker/client.py` connects the bot from this machine
over Open Poker's WebSocket API and buys in for 2,000 chips (100 big blinds). The
API key is read from `OPEN_POKER_API_KEY` or `~/.config/openpoker/api_key` and is
sent only in the connection header.

```sh
python holdem/openpoker/client.py --minutes 30
python holdem/openpoker/client.py --minutes 3 --passive   # check/fold, to look at the protocol
```

`openpoker/translate.py` turns Open Poker's messages into the Chipzen-shaped
messages the bot reads. Four differences from the documented protocol matter:

- Blinds are not sent as actions, so they are read from the first table snapshot of
  each hand.
- `player_action.street` is the street after the action, so the street comes from
  `community_cards`.
- Calls carry no amount, so chips added come from `contribution_delta`.
- An `all_in` arrives with the state from before it (stack unchanged, contribution
  0), so a shove is counted as the player's whole stack.

On recorded hands the rebuilt `GameState` matches what `nlhe.engine` produces for
the same spot, and the pot matches the server's snapshots. The tournament veto is
off there, since the site ranks chip totals rather than eliminations.

Every message goes to a JSONL file per session under `training/runs/openpoker/`,
including the cards shown at each showdown. The REST hand history
(`GET /api/me/hand-history`) also lists opponents' shown cards, for hands the bot
folded too. A 25-minute session at full tables played 35 hands (about 84 an hour:
the server spaces actions about 3 s apart and waits about 5 s between hands), with
14 showdowns, no rejected actions and decisions averaging 37 ms.

## Reproducing

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.5.5 torch chipzen-bot==0.7.1 pytest
pytest holdem/tests
python holdem/training/build_tables.py                    # preflop equity table
python holdem/training/ppo.py --out holdem/training/runs/v1 --iters 150
python holdem/training/train_range.py --policy holdem/training/runs/v1/policy_0150.npz \
    --out holdem/training/runs/range
python holdem/training/ppo.py --out holdem/training/runs/v2 \
    --init-from holdem/training/runs/v1/checkpoint.pt \
    --range-model holdem/training/runs/range/range_memory.npz --tilt --iters 60
cp holdem/training/runs/v2/policy_latest.npz holdem/bot/models/policy.npz
cp holdem/training/runs/range/range_memory.npz holdem/bot/models/range.npz
python holdem/sim/evaluate.py
python holdem/sim/matches.py --opponent rival --matches 400 --fixed-work   # freezeouts
python holdem/sim/table_eval.py --fixed-work                               # six seats
python holdem/sim/chipzen6.py --lineup A --out a.json                    # Chipzen-like 6-max
python holdem/sim/leaks.py --opponent rival --hands 12000                  # where chips go
python holdem/sim/match_risk.py                                            # how matches are lost
python holdem/training/build_tournament_data.py && python holdem/training/train_tournament.py
python holdem/sim/match_risk.py --tournament 0.02 --out on.json          # all-in veto
holdem/training/league.sh                       # league rounds, confirmation and report
CONFIRM_ONLY=1 holdem/training/league.sh        # confirmation and report for an existing run
holdem/training/refine.sh                       # refine one checkpoint, confirm, report
python holdem/training/build_pushfold.py --boards 200000                   # jam/fold table
python holdem/sim/pushfold_gap.py
```

The trained weights (`bot/models/policy.npz` and `bot/models/range.npz`) are not in
the repository. The commands above are a shortened version of the runs described in
Training, which also changed the session mix partway and seeded the opponent pool
with earlier checkpoints and an exploiter (`--p-self`, `--p-pool`, `--pool-init`).
The bot and its Dockerfile expect the weights in `bot/models/`.

## Layout

| Path | Contents |
| --- | --- |
| `bot/` | The upload folder: `bot.py`, the `nlhe` package, `models/`, Dockerfile |
| `bot/nlhe/` | Cards, evaluator, rules engine, features, policy and hand-query transformers, range model, ranges, river solver, tournament model |
| `training/` | PyTorch models, self-play rollouts, PPO, range-model and distillation training, preflop and jam/fold table builders, league and refine scripts, tournament data and model |
| `sim/` | Match harness, all-in luck adjustment, duplicate heads-up, freezeout and multi-seat evaluation, jam/fold comparison, leak analysis, league reports |
| `field/` | Opponent bots, including the held-out rival |
| `openpoker/` | Open Poker client and the translation from its messages to the bot's |
| `tests/` | Engine, evaluator, harness, model equivalence, ranges, solver, table-feature, jam/fold and match-log tests |
| `play.py` | Terminal game against the bot |

## Limitations

- The policy's action abstraction has three raise sizes and all-in. The river
  solver uses two pot fractions and all-in.
- Only the river is re-solved. Flop and turn play is the policy alone.
- The solve is not safe in the subgame-solving sense, and its exploitability is
  measured inside its own subgame and abstraction.
- The opponent model has two numbers per opponent and street type. It sees how
  often a player folds or raises, not how their sizing or timing relates to hand
  strength.
- Latency was measured on the M4's efficiency cores, not on the platform's 0.5 vCPU.
  River decisions are capped at about 1.5 s by deadlines checked during range
  scoring and solving; with one-pass ranges they typically finish in about 0.3 s.
- The solver gate's threshold was chosen after seeing results against the station
  and the maniac, from a gap between their measured offsets (1.5-2.0) and those of
  sound players (0.0-0.85). It has not been tested on a fresh set of opponents.

## Next steps

These are ordered by expected effect on match results.

1. Real opponents. The range-aware Monte Carlo rival is the strongest opponent here,
   and the bot only breaks even against it. Playing on Chipzen through
   `chipzen run-external` would give real hand histories to profile (who folds to
   what, which sizes mean what) and a field to add to training.
2. League training with fresh exploiters. A newly trained exploiter still wins
   +125 bb/100. Alternating rounds (train an exploiter against the current policy,
   then train the policy against a pool that includes every exploiter so far) should
   push that margin down round by round, and the margin is the measure.
3. A training objective that converges. PPO stopped improving after about 100
   iterations. Magnetic mirror descent (a KL penalty toward a slowly moving reference
   policy) or deploying a time-averaged policy, as in NFSP, are the standard fixes for
   last-iterate cycling in two-player zero-sum games.
4. Capacity and actions. The policy has 93 k parameters and three raise sizes. A
   wider, deeper model and more sizes (min-raise, half pot, pot, double pot) need more
   rollout throughput, which scales with CPU cores.
5. A value network over ranges. The strongest search-based bots (GTO Wizard AI,
   Supremus, ReBeL) use one job for their network: given the public state and both
   players' ranges, return a value for every hand at the end of a street, and search
   above it. All of them use MLPs; a transformer over the hand combos, with exact
   card-removal pooling, is untested. Evaluating a river-value network once per river
   card inside a turn solve is too slow for 0.5 vCPU, so the workable form predicts
   turn-end values averaged over river cards. Each training label then needs about 46
   river solves (about 16 s), so a useful dataset of around a million labels is
   thousands of CPU-hours, a cluster job.
6. Match memory. It adds no measurable accuracy yet; per-opponent calibration does
   the adapting. Raw past-hand action tokens instead of summaries, more varied
   opponents and longer training are the next things to try.
7. Deployment. Build the image, check it is under 200 MB, pass Chipzen review, and
   read decision times and replays from real matches.

## Tournament model

Chipzen ranks bots by matches won, and the policy is trained on chips. With an edge
over the opponent, the chance of winning a freezeout rises less than linearly with the
chip share, so an all-in that wins chips on average can still lower the chance of
winning the match. `bot/nlhe/tournament.py` adds a separately trained estimate of that
chance and uses it to veto heads-up all-ins.

The model treats a heads-up freezeout as a random walk with drift between 0 and all
the chips: W(s) = (1 - exp(-k s)) / (1 - exp(-k)) for chip share s, which is monotone
in s for any k. k measures the edge per unit of variance. It scales with the total
chips in big blinds and is a linear function of the opponent's six tendency features
(`training/train_tournament.py`). The training data are 3,060 duplicate freezeouts
(94,367 hands, 32 minutes on the laptop) between the shipped configuration and nine
field bots and eight earlier policies (`training/build_tournament_data.py`). The rival
is left out. On 640 validation matches the log loss is 0.598, against 0.614 for W = s
and 0.612 for one fitted k, and predicted and observed win rates agree within 0.05 in
nine of ten deciles (the decile predicted at 0.51 won 0.39). Fitted k is 0.5 to 2.1
against the field bots and close to 0 against the newer policies.

With `TOURNAMENT = True` in `bot/bot.py`, a heads-up decision that puts either stack
fully at stake is checked: calling an all-in uses equity against the opponent's
predicted range, and moving in also counts an estimated fold probability (postflop
fold-to-bet rate, or one minus preflop VPIP) with the opponent calling with the
strongest part of their range. When folding gives a match-win chance higher by more
than 0.02, the bot folds, or checks when that is free. The layer never forces an
all-in. It is on by default.

Measured with `sim/match_risk.py --tournament 0.02` on the same seeds as the baseline
(luck-adjusted change in freezeout win rate, 95% intervals): the SDK tight-aggressive
example +8.1 ± 2.9 points, tight-aggressive +6.1 ± 2.8, loose-aggressive +4.3 ± 2.3,
nit +14.4 ± 3.2, maniac +1.2 ± 1.2, calling station +8.2 ± 2.7, push/fold +3.9 ± 2.9,
SDK calling example +6.8 ± 3.6, SDK random example +5.6 ± 5.0 and the rival +2.4 ± 2.0
(200 pairs each; 400 for the rival, 100 for the SDK calling and random examples). The
veto fires on 11% of checked all-ins against the rival and up to 62% against the SDK
tight-aggressive example. In cash hands at 100 big blinds it gives up chips: 643 ± 200
bb/100 against the SDK random example and 136 ± 81 against the SDK tight-aggressive
example, with the other differences within noise (1,200 pairs each). Decision times
stayed within the range measured without the layer.

The configuration now shipped has the river solver off and the tournament layer on.
Against the earlier configuration (solver on, layer off), on the same seeds, its
freezeout win rate changed by +4.3 ± 3.9 points against the rival (to 56%), +8.3 ± 2.9
against the SDK tight-aggressive example (95%), +11.2 ± 3.8 against tight-aggressive
(80%), +7.1 ± 4.4 against loose-aggressive (73%), +17.8 ± 4.0 against the nit (80%),
−0.8 ± 4.0 against the maniac (71%), +14.0 ± 4.0 against the calling station (86%),
+14.5 ± 4.4 against push/fold, +10.3 ± 5.0 against the SDK calling example and
+2.6 ± 4.7 against the SDK random example (luck-adjusted). The slowest decision in
those matches took 32 ms.

### Changes after that configuration

Each change was compared with the configuration above on the same seeds: heads-up
with `sim/match_risk.py` (2,000 duplicate pairs over the ten opponents, luck-adjusted
match wins) and at six seats with `sim/matches.py --table
rival,tag,lag,station,maniac` (first place, paired by seed). Intervals are 95%.

**Heads-up model refit.** The model was refit on the shipped configuration's own
play: 20,400 duplicate pairs (1.69 million hands) against the same opponents, built
on FarmShare (`build_tournament_data.py --pairs-per-opponent 1200`). On 8,156
validation matches its log loss is 0.512, against 0.540 for the earlier model and
0.596 for W = s. Fitted k is 0.2 to 1.0 against the earlier policies and 1.4 to 4.6
against the field bots, higher than before, so the veto fires more often. Match wins
rose by 1.3 ± 0.6 points over all pairs, with +5.5 ± 2.7 against the nit,
+2.3 ± 2.2 against the SDK tight-aggressive example and +0.1 ± 0.8 against the
rival. No opponent's luck-adjusted result fell.

**Table model.** With three or more players left, the same veto uses a model of the
chance of finishing first (`TOURNAMENT_TABLE`, `models/tournament_table.npz`). It has
the same form with the number of players left as an extra input, s as the share of
all chips at the table, and the tendencies averaged over the live opponents. It was
fitted on 12,000 table freezeouts of three to six players (validation log loss 0.431
against 0.475 for W = s). It checks all-ins against the one opponent left in a hand,
and counts the chips of players who folded as part of the pot. At six seats the
first-place rate rose from 44.5% to 46.8% (+2.3 ± 1.3 points, 4,000 matches).
Heads-up matches are unchanged.

**Decision-layer guards** (`bot/nlhe/guards.py`, `GUARDS`). A raise size that would
leave less than half of the street's effective stack behind is played as all-in. In
pots of at least 15 big blinds, or calls of at least 10, where no betting can follow
the call, a fold becomes a call when equity against the read range beats the price
by more than 0.03. A recorded 6-max hand prompted both: the minimum raise turned the
policy's small raise into 7,680 of 9,900 chips, and the bot then folded 2,220 more
into a pot of about 19,900. Heads-up −0.1 ± 0.7 points overall (maniac +2.8 ± 2.1,
others between −1.2 and +1.6). Six seats −0.3 ± 1.6.

The guards are now off by default. In a later paired test of the v3 policy, turning
them off raised first place at the Chipzen-like 6-max tables (`sim/chipzen6.py`, 1,000
matches per lineup) by 2.3 ± 1.4 points at table A and 3.6 ± 2.3 at table B. Without
them the bot folded to 9 to 12 points more of the all-ins it faced. Over 2,000
heads-up duplicate pairs against ten opponents, match wins were unchanged (+0.3 ± 0.7
points raw, −0.0 ± 0.6 luck-adjusted), and all-ins fell from 7.2 to 5.8 per 100 hands.
With the guards on, a raise was played all-in 67 times and a fold was overruled 8
times per 100 heads-up matches.

**Prior on deep preflop 4-bets** (`bot/nlhe/raise_prior.py`, `RAISE_PRIOR`). The
range model learned from self-play and loose rule bots that 4-bets are often light.
After a 4-bet at 93 big blinds it put 7% on AA/KK and 77% outside QQ+/AK/pairs, and
the bot got JJ all in against QQ. In hands that began at least 40 big blinds deep,
the read of an opponent who made the third or later preflop raise is now mixed with
QQ+/AK plus a 15% uniform bluff share (5% for a 5-bet or more). The weight is the
chance that the opponent 4-bets only for value, judged from how often they have
4-bet against 3-bets in the match. On top of the guards, heads-up against the
rival, tight-aggressive, loose-aggressive and the maniac: +0.7 ± 1.4, +0.5 ± 1.2,
+1.1 ± 1.3 and −1.8 ± 2.0 points. A first version with a weight that ignored the
opponent's own 4-bet rate cost 3.8 ± 2.1 points against the maniac, held overall
(−0.0 ± 0.4) and was even at six seats (+0.3 ± 0.9).

**Monte Carlo deals for the equity inputs** (`EQUITY_SAMPLES` in `bot/bot.py`).
Training estimates the postflop equity features and the read's pot share from 64
deals, about ±6%, and the policy is sensitive to them: six calls on one replayed flop
state gave fold probabilities from 0% to 84%. The live bot uses 8,000 deals, about
±0.6%, seeded from the decision state so that one state always gives the same mix.
Heads-up +1.3 ± 1.2 points overall, with no opponent lower by more than 0.9.
Against the rival in cash hands at 100 big blinds, +6.9 ± 24.2 bb/100 (6,000
pairs). A heads-up decision takes about 20 ms on the laptop and a six-way flop
decision about 105 ms, against 3 to 9 ms before.

**All of these together**, as now shipped, against the configuration above on the
same seeds: heads-up +2.7 ± 1.2 points of match wins over all 2,000 pairs, with every
opponent's luck-adjusted result between +0.4 and +5.2 (rival +2.0 ± 3.6, nit
+5.2 ± 3.6, loose-aggressive +4.3 ± 4.0, maniac +2.9 ± 3.9). At six seats the
first-place rate rose from 45.2% to 50.9% (+5.7 ± 2.7 points, 2,000 matches). The
slowest decision took 140 ms heads-up and 157 ms at six seats, on the laptop under
load.
