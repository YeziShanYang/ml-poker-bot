# Plan

Open work, ordered by expected effect on the deployed bot. The deployed models and how each
version came about are in [VERSIONS.md](VERSIONS.md), finished experiments are in
[RESULTS.md](RESULTS.md), and how data moves through the bot and its training is in
[PIPELINE.md](PIPELINE.md).

## Standing decisions

- Separate heads-up and 6-max policies, chosen by the number of players dealt into the hand.
- A new architecture starts by distillation from the best existing policy for its format.
- PPO is the learning method. CFR supplies opponents.
- Behavior changes go through training (action set, opponents, reward, inputs) rather than new
  rules that override the policy.
- Only opponents held out of training decide what ships: the rival, the Chipzen-like bots, the
  held-out copies, the PHH bot, Slumbot, and live Chipzen.
- Architecture changes are made a few at a time on principle. Benchmarks catch clear
  regressions. They do not decide each change, and small differences are not chased.

## To do

### Search, heads-up first

The per-opponent specialists found little to exploit in the strongest bots, so results against
them depend on how well the bot plays in general. Search at decision time, in the style of
DeepStack, computes its strategy from the networks' ranges and values, and its results are
distilled back into the policy at the end. The river diagnosis in RESULTS.md found that the
policy loses about 1.5 big blinds per river decision to a re-solve that knows the opponent's
true range, and that the range model's read is too far from the true range to re-solve against
at play time.

- [ ] Exact river values in training. In training both players' hands and strategies are known,
  so each of our river decisions can be valued exactly against the opponent's true range and
  strategy. Train on those values instead of sampled outcomes, which teaches the policy the
  re-solve's river play without searching at decision time.
- [ ] A river value network that predicts every hand's value at the start of a river from the
  pot, the board, and both ranges, trained on river spots solved by the river solver. Checked
  against solved spots it did not train on.
- [ ] Turn search with that network at the river-card leaves, within Chipzen's budget (5 s per
  decision on half a CPU, NumPy only).
- [ ] A flop network and flop search, if the turn pays off. Preflop stays with the policy.
- [ ] Distill the searched strategies into the policy.
- [ ] Six-max search, later.

### Opponents

- [ ] Known opponents. The bot sees each opponent's name at the start of a match, and the
  recorded matches hold thousands of hands for many bots. Start a known bot's opponent state
  from its own recorded hands (the same equal-weight average, extended across matches), and
  train with copies whose states start the same way, so the shared policy learns to exploit an
  opponent it knows. Unknown bots start from an empty state as now. The specialists do this
  for 61 bots with one policy each.
- [ ] Opponent model redesign (phases 1 to 1d in RESULTS.md). No phase passed the paired gate.
  In the last one the opponent state carried the information and the reply prediction did not
  use it.
- [ ] Read check on real 6-max hands. The recorded top-bot set has about 300 6-max matches with
  every hole card, so the shipped 6-max reads can be scored exactly against the cards each
  player held, without a new download.
- [ ] Retry v7 against a field like `format6`'s: copies in most seats, with self-play and strong
  opponents as a minority. Its 6-max rollouts (623 s per PPO iteration) need to be faster first.

### Training setup

- [ ] Compare v6.4's live 6-max event results with v6.3's.
- [ ] Continue `hu_copies_s929` from its resume checkpoint at iteration 289. Iteration 250, the
  deployed policy, was the last one evaluated.
- [ ] All-in rule retest. Training with the all-in offered only near the largest regular size or
  at short stacks halved all-ins without hurting results, but the run it was tested in
  (`hu_coverrule_s828`) lost to v3 for other reasons. Retest inside a run that does not degrade.
- [ ] Width 128 against 64 with two layers, on the current network and recipe.

### Stronger opponents

- [ ] A larger CFR abstraction: an overbet size, a small size, and more card buckets. More
  training on the current abstraction no longer helps.
- [ ] A CFR blueprint near 30 big blinds. Hands at 20 and 30 big blinds share the 25 bb tree.
- [ ] Play Chipzen's leading bot and study the replays.

---

Copyright © 2026 Jason Shi. All rights reserved. See [LICENSE](LICENSE).
