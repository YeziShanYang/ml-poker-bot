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
2. **Opponent model** (`engine/model.h`). A softmax over 1,308 move features weights the opponent's hidden moves. It
   distinguishes threats the opponent can see from threats it cannot, knows what the opponent moved last,
   and searches the captures after each move, because players mostly avoid losing material. For the first 12 moves it is mixed with
   the recorded habits of ladder bots (`engine/habits.h`), most of which repeat one set-up.
3. **King risk** (`engine/player.h`). For every legal move, the share of the belief in which our king could be taken
   next. It is multiplied by a correction, because a search tends to choose the moves whose risk is underestimated.
4. **Search** (`engine/search.h`). Alpha-beta on up to 96 positions drawn from the belief. When a capture is rated, positions
   where an unseen piece defends the target count four times, because the belief finds too few of them. Weak moves are dropped as the
   depth grows. The score is the average chance of winning, less a small amount for uncertainty.
5. **Repertoire**. One opening set-up is drawn per game. Its next move is played when the search rates it
   within 2 percentage points of the best and it adds no king risk. Queen moves are discouraged early.

`bot.py` is the Chipzen side. It translates each request, sets the deadline, and answers by itself if the engine is
late or gone.

## Time

Chipzen gives 1 second a move and a 60-second bank that never refills. The bot searches for about 0.79 s of
the free second, plus the unspent bank above 8 s divided by the moves it expects to need (30 at the start, never fewer than 12).

## Layout

```
bot/
  bot.py              Chipzen side: requests, clock, fallback
  engine/board.h      rules: moves and visibility
  engine/model.h      features of the move model and the evaluation
  engine/weights.h    their fitted weights (written by tools/fit.cpp)
  engine/habits.h     ladder bots' opening habits, with habits_table.h (written by tools/habits.cpp)
  engine/belief.h     the weighted positions
  engine/search.h     alpha-beta on one position
  engine/player.h     king risk, search across positions, repertoire
  engine/main.cpp     the line protocol bot.py speaks
  Dockerfile          compiles both; no source in the final image
tools/
  fit.cpp             fits the move model and the evaluation from game records
  crawl.py            human games into fit.cpp's format
  habits.cpp          writes the habits table; scores the belief on real games
  review.cpp          replays a real game through the engine and marks the costly moves
  fetch_replays.py    Chipzen match records
  ladder.py           match records into fit.cpp's format
  load.h              reads weights and game files
  leaks.cpp           where games are lost: what each move gives away, sorted by cause
  settings.h          player settings and varied starts, shared by arena.cpp and leaks.cpp
  arena.cpp           matches between two settings, with the belief checked against the true position
tests/                rules against python-chess and the SDK's recorded requests; whole games through bot.py
```

The shipped weights were fitted on 3,056 human games (the crawl published with
[obscuro-chess](https://github.com/opowell/obscuro-chess), MIT licence) and ladder games, whose moves count
30 times: 185 for the move model, 47 for the evaluation, which is still the third version's. 4,500 self-play games were added for the
evaluation only (their second column is 0), and there the ladder games count 3 times: `ladder0.txt` below is `ladder.txt` with 0 in the second column. The game files are not in the repository.

## Commands

From this folder, with `chipzen-bot`, `chess` and `pytest` installed and `g++` available:

```sh
python -m pytest tests                                        # tests
g++ -O3 -march=native -std=c++17 -pthread tools/arena.cpp -o /tmp/arena
/tmp/arena 100 25 4 cap=6000,aversion=0 cap=6000              # 200 games, 25 ms a move, 4 threads
g++ -O3 -march=native -std=c++17 -pthread tools/fit.cpp -o /tmp/fit
/tmp/fit weights.h human.txt selfplay.txt times:3:ladder0.txt moves:times:30:ladder.txt  # refit both models
/tmp/fit weights.h moves:human.txt moves:times:30:ladder.txt eval:bot/engine/weights.h   # the move model only
g++ -O3 -march=native -std=c++17 -pthread tools/habits.cpp -o /tmp/habits
/tmp/habits write bot/engine/habits_table.h ladder.txt         # rebuild before scoring or playing
docker build --platform linux/amd64 -t fog-bot bot            # image
docker save fog-bot | gzip > fog-bot.tar.gz                   # upload this
chipzen-sdk validate bot --game fogofwar
```

## Status

- The first version played four tournament games on Chipzen as Fafnir-Haze: two wins against BaccaratMist, two losses to
  allonzobowl_FoW.
- The second scored about 60% against the first, and the third scores 64.1% ± 2.2 against the second (400 games from varied
  starts). Those matches are between this project's own versions.
- The third probably played two games on Chipzen on 26 December: a draw and a loss to NightLantern.
- The fourth version plays like the third and recovers better when its engine fails.
- The fifth version searches every turn deeper, knows the tie-break rule and has newer opening habits. The deeper search alone
  scores 61.3% ± 3.9 against the same bot without it (160 games), 57.5% ± 3.9 from varied starts. Uploaded on 27 December.
- The sixth version predicts the opponent's hidden moves better, from what it did last. It scores 53.2% ± 1.7 against the fifth's
  model over 840 games, 50.4% ± 2.2 from the usual start. It has not been built as an image or uploaded.
- On 28 December the fifth version won 2 and lost 2 on Chipzen. On that day's games the sixth version chose no better, and an
  evaluation fitted to an outside chess engine did not win in the fog (47% ± 3.5), so neither is in the image (RESEARCH.md).
- The seventh version is the sixth with its move model and opening habits refitted to 141 ladder games. It scores 54.7% ± 1.9 against the
  fifth's model over 680 games (57.8% ± 2.9 from varied starts, 52.2% ± 2.6 from the usual one), and predicts games newer than its fit
  better. On 29 December the fifth version won 2 and lost 2 on Chipzen.
- On 30 December the seventh version won 5, drew 1 and lost 1 on Chipzen. The model fitted again with that week's games follows ladder bots better,
  but scored 48.6% ± 2.2 over 520 games against the seventh version, so it is not in the bot (RESEARCH.md).
- The seventh version's image passes the finished-package check and played three full games on Chipzen's clock, one under the tie-break
  rules, with 1 CPU, 2 GB, no network and a read-only disk: no engine failures, at least 13 seconds left on every clock.
- On 31 December the seventh version won 2 and lost 2 on Chipzen.
- On 1 January 2027 the seventh version won 3 and lost 2 on Chipzen.
- On 2 January 2027 the seventh version won 6 and lost 3 on Chipzen and came second in the tournament of 11:00 UTC.
- **The eighth version** is the seventh with a better guess at the opponent's hidden moves: it searches the captures after each one. It scores 55.1% ± 2.0 against the
  seventh over 600 games and follows unseen ladder games better in 43 of 55. Its image passes the finished-package check and played four full games on Chipzen's clock, three with
  1 CPU (one under the tie-break rules) and one with 0.3, without engine failures and with at least 11.6 seconds left.
- The fifth version's image passes the SDK's finished-package check and played two full games on Chipzen's
  clock, one under the tie-break rules, with 1 CPU, 2 GB, no network and a read-only disk, without engine failures. It passes `chipzen-sdk validate`.

The full results, the openings tested and the limits are in [RESEARCH.md](RESEARCH.md#8-third-version).
