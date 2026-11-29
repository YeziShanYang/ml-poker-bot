# Hold'em transformer bot

> **This is not the latest version of the bot.** It is an early version, and its play
> does not reflect the strength of the current bot. Later versions and trained weights
> are not included.

A no-limit Texas hold'em bot for [Chipzen](https://chipzen.ai) freezeouts, heads-up and
at tables of up to six. A small transformer reads the hand as a sequence of tokens and
picks one of six actions. It is trained from random weights by self-play PPO.

## Decisions

`bot/bot.py` is the Chipzen entry point. For each decision it:

1. Rebuilds the state from the SDK's `GameState` (`nlhe/obs.py`).
2. Encodes the hand as tokens and runs the NumPy transformer (`nlhe/features.py`,
   `nlhe/transformer.py`), then samples from the action probabilities after dropping
   actions below 3%.
3. Turns the choice into a legal Chipzen action. Any exception falls back to check,
   else fold, and is counted.

The six actions are fold, check/call, raises of 33%, 75% and 125% of the pot after
calling, and all-in (`nlhe/actions.py`).

## Model

The input is one STATE token, seven card slots (two hole cards and the board) and up to
32 ACTION tokens, one per entry in the hand's action history. The STATE token holds the
current numbers (pot, price, stacks, position, equity against random hands, made-hand
class, board texture) and each opponent's tendencies over the match so far
(`nlhe/opponents.py`). The default model has width 64, two pre-LayerNorm encoder layers
and four heads. Policy and value heads read the STATE token's output together with the
raw numeric features.

The same network runs in PyTorch for training (`training/model_torch.py`) and in NumPy
at decision time, and the two agree to float32 rounding (`tests/test_model.py`).

`nlhe/ranges.py` estimates a player's hand range from the betting by Bayes' rule over the
policy's action probabilities. The bot does not call it; it is tested on its own.

## Training

`training/ppo.py` runs clipped PPO. Rollout workers play sessions of 20 to 150 hands with
stacks carrying over, through the same code path as the live bot. Sessions come in three
kinds: all seats the current policy, one
seat against past checkpoints, or one seat against rule-based bots in assorted styles
(`field/styles.py`). In heads-up all-ins before the river, the reward uses the expected
value over the remaining cards instead of the realized runout.

## Evaluation

`sim/harness.py` plays Chipzen `Bot` objects against each other with the SDK's own
message parsing and the server's legality rules. `sim/evaluate.py` runs duplicate
heads-up matches: each deck is played twice with the seats swapped, and results are
reported in big blinds per 100 hands with 95% intervals.

## Reproducing

From the repository root, with Python 3.12:

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.5.5 torch chipzen-bot==0.7.1 pytest
pytest holdem/tests
python holdem/training/build_tables.py          # preflop equity table (already in bot/models)
python holdem/training/ppo.py --out holdem/training/runs/v1 --iters 200
python holdem/sim/evaluate.py --policy holdem/training/runs/v1/policy_latest.npz
python holdem/play.py --policy holdem/training/runs/v1/policy_latest.npz   # play it yourself
```

To enter it on Chipzen, copy trained weights to `bot/models/policy.npz` and build the
image from `bot/` (see the comments in `bot/Dockerfile`). The image compiles the
strategy modules with Cython and runs as a non-root user.

## Layout

```
bot/          Chipzen upload folder: bot.py, the nlhe package, models/, Dockerfile
training/     PPO trainer, rollout workers, PyTorch model, preflop table builder
sim/          match harness and duplicate evaluation
field/        rule-based opponents
tests/
play.py       play heads-up against the bot in the terminal
```
