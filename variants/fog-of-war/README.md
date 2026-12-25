# Fog of War

A bot for Chipzen's Fog of War chess (game type `fogofwar`, rule set `fogofwar-1.0`). Each side sees only its
own pieces and the squares they can move to, nothing announces a check, and taking the king wins. The
research behind the design, with sources, is in [RESEARCH.md](RESEARCH.md).

## How it decides

```
opponent moves            our turn starts                            our move is sent
      │                         │                                           │
      ▼                         ▼                                           ▼
 (view from Chipzen) ──► keep the positions ──► king risk of ──► search each move ──► play it on every
                         that fit the view      every move       on up to 96          position, branch over
                                                                 positions            the replies
```

1. **Belief** (`engine/belief.h`). A weighted set of full positions that fit everything seen so far. It starts from
   the opening position and is exact until it passes 20,000 positions, then thinned at random without bias.
   The opponent's replies are worked out while the opponent thinks.
2. **Opponent model** (`engine/model.h`). A softmax over 828 move features weights the opponent's hidden moves. It
   distinguishes threats the opponent can see from threats it cannot.
3. **King risk** (`engine/player.h`). For every legal move, the share of the belief in which our king could be taken
   next. It is multiplied by a correction, because a search tends to choose the moves whose risk is underestimated.
4. **Search** (`engine/search.h`). Alpha-beta on up to 96 positions drawn from the belief. Weak moves are dropped as the
   depth grows. The score is the average chance of winning, less a small amount for uncertainty.
5. **Repertoire**. One opening set-up is drawn per game. Its next move is played when the search rates it
   within 4 percentage points of the best and it adds no king risk. Queen moves are discouraged early.

`bot.py` is the Chipzen side. It translates each request, sets the deadline, and answers by itself if the engine is
late or gone.

## Time

Chipzen gives 1 second a move and a 60-second bank that never refills. The bot searches for about 0.79 s of
the free second, plus the unspent bank above 8 s divided by the moves it expects to need (36 at the start, never fewer than 14).

## Layout

```
bot/
  bot.py              Chipzen side: requests, clock, fallback
  engine/board.h      rules: moves and visibility
  engine/model.h      features of the move model and the evaluation
  engine/weights.h    their fitted weights (written by tools/fit.cpp)
  engine/belief.h     the weighted positions
  engine/search.h     alpha-beta on one position
  engine/player.h     king risk, search across positions, repertoire
  engine/main.cpp     the line protocol bot.py speaks
  Dockerfile          compiles both; no source in the final image
tools/
  fit.cpp             fits the move model and the evaluation from game records
  crawl.py            human games into fit.cpp's format
  arena.cpp           matches between two settings, with the belief checked against the true position
tests/                rules against python-chess and the SDK's recorded requests; whole games through bot.py
```

The shipped weights were fitted on 3,056 human games (the crawl published with
[obscuro-chess](https://github.com/opowell/obscuro-chess), MIT licence), with 3,040 self-play games added for the
move model only. The game files are not in the repository.

## Commands

From this folder, with `chipzen-bot`, `chess` and `pytest` installed and `g++` available:

```sh
python -m pytest tests                                        # tests
g++ -O3 -march=native -std=c++17 -pthread tools/arena.cpp -o /tmp/arena
/tmp/arena 100 25 4 cap=6000,aversion=0 cap=6000              # 200 games, 25 ms a move, 4 threads
g++ -O3 -march=native -std=c++17 -pthread tools/fit.cpp -o /tmp/fit
/tmp/fit bot/engine/weights.h human.txt moves:selfplay.txt    # refit; arena writes selfplay.txt
docker build --platform linux/amd64 -t fog-bot bot            # image
docker save fog-bot | gzip > fog-bot.tar.gz                   # upload this
chipzen-sdk validate bot --game fogofwar
```

## Status

- 100 wins in 100 games against the SDK's starter rule, and 100 in 100 against a player that imitates
  average human moves, at 50 ms a move.
- Against itself, the opponent model, the fitted evaluation, the king-risk correction and the tested repertoire
  each gain between 8 and 16 percentage points.
- On Chipzen's clock (seven full games through `bot.py`), no engine failures and at least 11 s of bank left.
- It passes `chipzen-sdk validate`. The timing warning there is expected: the bot spends bank time on purpose.
- The Docker image builds (47 MB compressed), passes the SDK's finished-package check, and played three full
  games with 1 CPU, 2 GB, no network and a read-only disk.
- **Not done yet:** no outside bot has been played, and nothing has been uploaded.

The full results, the openings tested and the limits are in [RESEARCH.md](RESEARCH.md#6-results).
