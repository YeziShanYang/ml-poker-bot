# Fog of War chess: research

Research for the Chipzen Fog of War bot, collected on 24 December 2026. The design it led to is in
[README.md](README.md). Each claim is marked where the difference matters:

- **measured here**: run on this machine, with the sample size
- **reported**: published by the linked source and not repeated here
- **anecdotal**: one player's or a forum's opinion

## Summary

1. **Strong open opening data exists, so no opening computation was needed.** The best source is
   10,000 self-play games of Obscuro, the first superhuman Fog of War AI. White should open 1.d4
   (66%) or 1.c4 (30%). Black should answer with ...Nc6, ...c6, ...e6 or ...Nf6, and avoid an
   early ...d5 without ...c6. Tests with this bot agree: d4 set-ups were best for White, and ...c6 with
   ...d5 and ...e6 best for Black.
2. **The opening is mostly about one tactic.** The a4–e8 and e1–a5 diagonals open as soon as the d-pawn
   or c-pawn moves, and an unseen queen on a4 or a5 then takes the king. In 3,135 human
   games, 9% ended within 16 plies with a queen taking the king on e8 or e1.
3. **No open-source engine plays this game the way Stockfish plays chess.** Lc0 and Stockfish need the
   full position. Fog of War bots use them only to score guessed positions. Obscuro's code has not been
   released. The open bots are Misty and a group of class projects from MIT.
4. **What wins, according to teams that measured it:** a belief over hidden positions weighted by a
   model of how opponents move, an evaluation fitted to Fog of War results, and very low
   king risk. More depth, more particles and bigger networks gave little.
5. **On Chipzen**: 1 second a move plus a 60-second bank that never refills, one CPU, 2 GB of memory, no
   network, and thinking on the opponent's time is allowed.

## 1. The game on Chipzen

Source: the SDK's [CHESS-BOTS.md](https://github.com/chipzen-ai/chipzen-sdk/blob/main/docs/CHESS-BOTS.md),
section 8, and its Python package (`chipzen-bot` 0.10.0). The game type is `fogofwar`, rule set
`fogofwar-1.0`.

| Rule | Detail | Consequence for the bot |
| --- | --- | --- |
| Winning | Taking the king. No check, mate or stalemate | Nothing announces a check, so king safety is a probability |
| Castling | Legal out of, through and into attack | It can walk into an unseen attacker |
| Draws | Threefold, 50 moves, no legal move, 300 plies | A lead has to be converted; there is no material draw |
| Tie-breaks | A split pair is decided by a third game, rule set `fogofwar-armageddon-1.0`: a draw is a win for Black, whose bank is 48 s | Seen in the records, not documented. As White, a repetition loses the match |
| Vision | Own pieces and every square they can move to | An unseen square in front of a pawn is occupied |
| Views | **One view a turn, before our move.** None after it | Less information than in Obscuro's version |
| Clock | 1,000 ms a move, then a 60,000 ms bank with no refill | About 0.85 s a move is free, network time included |
| Too slow | The game is lost | A fallback move is always ready |
| Opponent's time | The process keeps running | The belief update can run before our clock starts |
| Machine | 1 vCPU x86-64, 2 GB, no network, read-only image, 250 MB compressed | A small native engine fits easily |
| Languages | Python SDK only; child processes are allowed | A C++ engine behind a thin Python bot |

Other points that shaped the design:

- `state` never contains the opponent's moves or a FEN. The bot must keep its own belief.
- `side` is the colour; the seat number is not.
- `chipzen-sdk validate` rejects imports of `subprocess`, `ctypes` and `multiprocessing`. The
  supported way to run a native engine is `chipzen.chess_uci.UciEngine`.
- **Measured here:** on the SDK's 44 recorded requests, `visible` is exactly own squares, plus legal
  destinations, plus the pawn that can be taken en passant. The last part is not documented.
- Bracket matches are pairs with colours swapped, so both colours matter equally.

## 2. Openings

### Obscuro's self-play (best evidence)

Zhang and Sandholm, [*General search techniques without common knowledge for imperfect-information
games, and application to superhuman Fog of War chess*](https://arxiv.org/abs/2506.01242), report
10,000 self-play games at 5 seconds a move. White scored 57.5%.

| White's first move | Share | | Black's first move | Share |
| --- | --- | --- | --- | --- |
| **d4** | 66.4% | | **Nc6** | 32.5% |
| **c4** | 29.6% | | **c6** | 25.1% |
| e4 | 1.9% | | **e6** | 20.7% |
| Nc3 | 1.4% | | **Nf6** | 15.9% |
| c3 | 0.4% | | c5 | 4.8% |
| Nf3 | 0.2% | | d5 | 0.9% |

Their explanation is the a4–e8 diagonal. All ten of their games that ended within 12 plies were decided
by Qa4+ or Qa5+. Examples:

- 1.c4 d5 2.Qa4+ and Black does not know the king is attacked.
- 1.d4 c6 2.c4 d5 3.cxd5 Bf5 4.Qa4 cxd5, which opens the diagonal.
- 1.d4 c6 2.Nc3 d5 3.Qd3 Nf6 4.e4 dxe4 5.Nxe4 Qa5+ 6.Nxf6+, where White moves the blocking knight.

Mixing matters. After 1.c4 d5, White plays 2.Qa4 rarely and 2.Nc3 usually, because a predictable queen
move can be met. That mixture is worth almost a pawn.

### Human games (measured here)

This analysis covers 3,135 chess.com games from a crawl published with
[obscuro-chess](https://github.com/opowell/obscuro-chess) (MIT licence). The quartiles of player rating are
1329, 1666, 1975 and 2106. "Edge" is the score minus what the ratings predict. These are observations of human
choices, so they are noisy and do not prove that an opening causes the result.

| White | Edge | Games | | Black | Edge | Games |
| --- | --- | --- | --- | --- | --- | --- |
| d4 | +2.7% ± 1.3 | 618 | | c5 | +0.9% | 1,045 |
| e4 | −2.5% ± 1.1 | 721 | | c6 | +2.6% ± 2.3 | |
| c4 | −0.3% | 616 | | d5 | −2.5% | |
| Nf3 | +5.2% ± 2.9 | 145 | | Nc6 | −7.1% ± 2.7 | |
| Nf3 and g3 | +11.8% ± 4.7 | 61 | | Nf6 and g6 | +3.8% ± 3.8 | |
| c4 and Qa4 | −1.5% ± 1.9 | 260 | | d5 against 1.d4 | −6.8% ± 3.4 | |

- 1.d4 is good and 1.e4 is poor in both sources.
- ...c6 is good in both. ...d5 at once is poor in both.
- ...Nc6 is Obscuro's favourite and scores badly for humans. A likely reason is that it needs precise
  play afterwards, but this was not tested.
- **436 games (14%) were decided within 16 plies, and 289 of those ended with Qxe8 or Qxe1.** The most
  common were 1.c4 d5 2.Qa4 dxc4 3.Qxe8 (18 games) and 1.e4 c5 2.d4 Qa5 3.dxc5 Qxe1 (10 games).

### What strong bots play (reported)

- **Greek Gift**, first on the MIT ladder with 91%, always opened 1.d4 and developed with c4, Nc3, Bf4, e3, Bd3
  and O-O. As Black it used ...c6 with ...d5, or ...Nf6, ...g6, ...Bg7 and O-O. It castled in 93% of
  games and brought the queen out late (median ply 26). This comes from other teams' analyses of its
  games, in the repositories listed in section 4.
- **Preface** uses a Black "triangle": c6, d5, e6, Nd7, Nf6. It leaves out ...Bf5, which lost a piece in
  4 of 5 tested trap lines; the triangle lost none of 12. White plays the knight before an unsupported d-pawn.
- **Misty**'s book forbids an early ...Qh4 and plays Nc3 early against the ...Qa5 trap.
- **Crimson Fog** lost six games within 8 plies to 1.d4 e6 2.c3 d5 3.Qa4+. Multiplying the
  probability of unseen checks in the opponent's first 10 moves by 25 removed these losses (0 of 172 held-out
  positions, against 29 of 172).

### Community advice (anecdotal)

The chess.com pages refuse automated reading, so this comes from search excerpts only.

- There is [very little theory](https://www.chess.com/blog/Illingworth/fog-of-war-chess-grandmaster-strategy).
- A queen on a4 can see [up to 18 squares at once](https://www.chess.com/blog/SavageOppress/fog-of-war-how-to-dominate-in-this-incredible-variant),
  and Black should play ...c6 before ...d5.
- Knights are worth more than usual because the piece they attack
  [often cannot see them](https://www.chess.com/forum/view/chess-variants/fog-of-war-chess-tips-123632502).

### Set-ups tested with this bot (measured here)

Each set-up below played 70 games in its colour, from the starting position at 40 ms a move, against
the same bot without a repertoire. One standard error is about 6 points. The bot played both sides, and games
from one set-up repeat a few lines, so the true error is larger (section 8). This measures which set-ups suit this bot, not the truth about the opening.

| White | Score | | Black | Score |
| --- | --- | --- | --- | --- |
| **d4 c4 Nc3 Bf4** | 66% | | **Nf6 c6 e6 d5** | 60% |
| **d4 Nf3 Bf4** | 66% | | **c6 d5 e6 Nd7** | 56% |
| **c4 Nc3 g3** | 59% | | **e6 c6 Nf6 d5** | 56% |
| c4 e3 Nc3 Nf3 | 46% | | Nf6 g6 Bg7 | 49% |
| e4 Nc3 Nf3 | 46% | | Nc6 e6 Nf6 Be7 | 48% |
| Nf3 g3 Bg2 | 44% | | e6 Nf6 Be7 b6 | 42% |
| | | | e6 Nf6 Be7 | 41% |
| | | | c5 Nc6 e6 | 40% |

- This agrees with Obscuro for White: 1.d4 first, 1.c4 second.
- For Black, all three set-ups that play ...c6, ...d5 and ...e6 score 56% or more, and all five others score
  below 50%. That fits the a4–e8 explanation, Greek Gift's choice and Preface's triangle.
- Kingside fianchettoes, which looked good in human games, did not do well here.

Left alone, an early version of the bot opened 1.c4 and 2.Qa4 as White and ...c5 with ...Qa5 as Black, and
lost its queen to the unseen queen opposite. A small penalty on early queen moves was added.

### Repertoire chosen

The bot follows set-ups, not lines, because it cannot see the opponent's moves. It draws one per game, and
the search can overrule every move of it.

| Colour | Set-up | Drawn |
| --- | --- | --- |
| White | c4 Nc3 g3 Bg2 Nf3 O-O | 35% |
| White | d4 c4 Nc3 Bf4 e3 Nf3 Bd3 O-O | 35% |
| White | d4 Nf3 Bf4 e3 c4 Nc3 Bd3 O-O | 30% |
| Black | c6 d5 e6 Nd7 Nf6 Bd6 O-O | 40% |
| Black | Nf6 c6 e6 d5 Be7 O-O | 30% |
| Black | e6 c6 Nf6 d5 Be7 O-O | 30% |

The shares are nearly even on purpose: section 8 shows that the tests above cannot rank these set-ups.

A first repertoire, chosen from the literature alone, included ...Nf6–g6 and ...e6–Be7 and scored 42% against no
repertoire. These set-ups, in their first shares, scored **61.7% ± 2.9** over 300 new games.

## 3. Methods

### Obscuro (reported)

Obscuro beat the previous best AI 85.1% over 1,000 games, humans 97% over 100 games, and the top-rated human
16–4. It keeps the exact set of possible positions (17,264 on average). It samples up to 256 of them,
builds a game tree over both players' knowledge, solves it with a regret-minimising algorithm, and
scores leaves with Stockfish.

| Change to Obscuro | Full version's score against it |
| --- | --- |
| Without purification (mixes over more than 3 actions) | 70.2% |
| Without its subgame method (KLUSS) | 58.0% |
| Without one-sided tree growth | 53.3% |
| Doubling the thinking time | about 52–57% |

Replacing Stockfish with a material-and-visibility evaluation still beat the previous best AI, at 55%. The
evaluation matters less than the handling of hidden information.

### Endgames (reported)

[Gehnen and Stannat](https://arxiv.org/abs/2601.18813) prove that with only kings left on the other side, king and queen win by
force, king and two rooks win by force, and king and one rook do not. An extra queen is worth keeping.

## 4. Open-source engines

| Project | Licence | Method | Use here |
| --- | --- | --- | --- |
| [Stockfish](https://github.com/official-stockfish/Stockfish) | GPL-3.0 | Alpha-beta with NNUE | Reference only |
| [Lc0](https://github.com/LeelaChessZero/lc0) | GPL-3.0 | Neural tree search | Too slow on one CPU |
| [Misty](https://pypi.org/project/misty-chess/) | GPL-3.0 | Obscuro's design with Stockfish leaves | Reference only |
| [Preface](https://github.com/WilliamQiuzy/fog-of-war-chess-bot) | MIT | C++ belief, networks, alpha-beta on samples | Lessons; beat Misty 79–21 |
| [Crimson Fog](https://github.com/viktormar123/fog-of-war-chess-agent) | MIT | 128 weighted positions, CFR+, Stockfish leaves | Lessons |
| [Fogbreakers](https://github.com/miw677/fog-of-war) | none stated | Class ladder bot | Lessons |
| [eBotI](https://github.com/ernjg/fog-of-war-chess-bots) | none stated | Obscuro rebuild | Lessons |
| [Fogitos](https://github.com/joshcliu/fog-of-war) | none stated | Class ladder bot | Lessons |
| [obscuro-chess](https://github.com/opowell/obscuro-chess) | MIT | JavaScript rebuild | Human game crawl |

Stockfish and Lc0 were not used, for three reasons. They cannot represent hidden information. Two teams
found that a Stockfish adviser or target did not help on the ladder. GPL code does not
fit this repository's licence. **No code from any of these projects is in this folder.**

### Lessons from the MIT class ladder (reported)

Fifty-four teams played with 180+2 seconds and two cores. Their write-ups agree on these points:

- **A learned opponent model is the biggest gain.** In Crimson Fog, weighting all positions equally scored 22%
  against weighting them by a move model.
- **Fit the evaluation to Fog of War results.** This scored 72.8% over 151 games. Fitting to
  Stockfish made play worse.
- **The first piece won decides most games**: 62 of 64 when ahead first, 4 of 38 when behind first.
- **A search picks moves whose risk it has underestimated.** Chosen moves lost the king 2–3 times as often
  as the belief predicted, so risk needs a correction.
- **Did not help**: more depth or particles, bigger networks, hanging-piece penalties, full Obscuro-style search
  under short clocks (one team lost 0–10, 1–9 and 3–7 with it).
- **Self-play gains transfer poorly** to other opponents (slope about 0.21), and matches of 50–60 games
  cannot resolve differences under about 15%.
- Knowing the 3×3 area around the enemy king was worth 75.5% in an oracle test, as much as knowing
  the queen's area.

## 5. Decisions

| Question | Decision | Reason |
| --- | --- | --- |
| Architecture | C++ engine as a child process, thin Python bot | The SDK is Python only; the belief needs native speed |
| Hidden information | Weighted set of full positions, exact until a cap | Best-documented gain, and cheap |
| Opponent model | Softmax over move features, fitted to human games | Small, fast, no training hardware needed |
| Move choice | Alpha-beta on sampled positions, averaged | Best documented under short clocks |
| Evaluation | Linear, fitted to Fog of War results | Fitting to Stockfish hurt others |
| King safety | Risk counted over thousands of positions, with a correction | Handles the main way games are lost |
| Openings | Tested set-ups the search can overrule | The opponent's moves are hidden |

## 6. Results of the first version

All matches are the bot against itself with one setting changed, in colour-swapped pairs. "±" is one
standard error. From the third row on, each pair starts from its own balanced position after 8 plies.

| Change | Score of the changed bot | Games | Kept |
| --- | --- | --- | --- |
| Tested repertoire, against none | 61.7% ± 2.9 | 300 | yes |
| First repertoire removed (early version) | 57.7% ± 2.5 | 240 | replaced |
| Old evaluation, with noisy square values | 34.2% ± 3.3 | 200 | no |
| No opponent model (all moves equally likely) | 34.5% ± 3.1 | 200 | no |
| No king-risk correction | 42.0% ± 3.6 | 200 | no |
| Larger late king-risk correction (5 for 2.5) | 45.5% ± 3.1 | 200 | no |
| Smaller late king-risk correction (1.5 for 2.5) | 50.6% ± 3.6 | 180 | no |
| Early queen moves penalised | 55.0% ± 3.4 | 200 | yes |
| Extra cost for a hidden threat to the queen | 52.2% ± 3.3 | 200 | no |
| Evaluation refitted with 2,260 self-play games | 50.8% ± 3.6 | 180 | no |
| Move model refitted on more self-play | 57.2% ± 3.5 | 180 | no: the opponent there is the bot itself |

At 300 ms a move, a belief of 20,000 positions scored 45.0% ± 5.1 against 6,000 over 80 games, which settles
nothing. The bot uses 20,000 because it then never lost track of the game (0% of turns rebuilt from scratch,
against 0.34%).

The two largest gains, the opponent model and a well-regularised evaluation, are the two the MIT teams reported.
Risk aversion (0 to 0.25), 40 to 200 searched positions and 1,500 to 6,000 belief positions made no measurable
difference in an early version of the bot.

### Limits

- **No outside opponent was tested before the first upload.** The
  bot had only met itself and two weak players: the SDK's starter rule and one that imitates average human moves.
- Self-play gains transfer poorly, by the MIT teams' own measurements. Expect smaller real gains than the table shows.
- Most matches ran at 25–60 ms a move. Real games give about 1–2 seconds.
- About 3,000 self-play games went into the opponent model, so it knows this bot's habits better than a stranger's.
- Set-up scores rest on 70 games each. Only the split between the ...c6–d5–e6 group and the rest is clear.

## 7. Second version: what the first ladder matches showed

### The matches

On 25 December 2026 the first version, as Fafnir-Haze, beat BaccaratMist in both games and lost both to
allonzobowl_FoW. `tools/review.cpp` replays a game through the engine from one side. It found three mistakes
that decided the losses, none of them about time (about 25 s of bank was left):

| Game | Move | What went wrong |
| --- | --- | --- |
| Black | 7...Rh6 | Gave a rook for the bishop on f4. The belief gave the true position a weight of 0.0002 |
| Black | 20...Qxc4 | Gave the queen for a bishop, with a queen on c2 not seen |
| White | 31.Bxf5 | Gave the bishop for a pawn guarded by an unseen bishop on d7. True position: weight below 0.0001 |

Two causes, both measured on the 47 ladder games that could be found, this bot's four included:

- **The opponent model expected the wrong openings.** Several of the strongest bots develop the same way almost every
  game: 1.d4 d5 2.Bf4 Nf6 3.e3 Nc6 4.Nd2 Bd7 5.Bd3 e6 6.Ne2 Be7. The model, fitted to humans and to this bot
  itself, thought that unlikely.
- **The evaluation set rooks and queens too low** (an exchange at 0.33 against a pawn at 0.56). On the ladder games it
  predicted the winner worse than the plain starting values did.

### Changes

| Change | Before | After | Measured on |
| --- | --- | --- | --- |
| Recorded opening habits mixed into the move model | 10.79 | 8.34 | surprise at the hidden squares, ladder games, each left out in turn |
| ... and the model refitted on humans and ladder, without self-play | 8.34 | 7.70 | the same, three folds |
| True position still in the belief, moves 9–16 | 80% | 94% | habits alone, 6,000 positions kept |
| Evaluation averaged with its starting values | 50% | 60.0% ± 3.5 | 180 games at 25 ms, both sides opening like the ladder |
| c4 Nc3 g3 as White against the ladder's Black set-up | 74–76% | 87% | 100 games each; **not reliable, see section 8** |
| c6 d5 e6 Nd7 as Black against the ladder's White set-up | 48–54% | 67% | 100 games each; **not reliable, see section 8** |

- The habits (`engine/habits.h`) count which move followed each arrangement of a bot's own pieces in its first
  12 moves. Counts are mixed with the model, which weighs as much as three games. Surprise is −log probability,
  summed over the unseen squares.
- They also help against a bot whose games were all left out: 10.1 to 7.6 for allonzobowl_FoW, 10.7 to 8.4 for
  NightLantern, 11.1 to 5.0 for StrikerFog, 10.8 to 9.5 for BaccaratMist, 9.7 to 9.3 for PurpleHaze. MistOpportunity,
  which plays unlike the rest, went from 7.2 to 7.4.
- The bank is spent a little faster: the rest is divided by 30 moves less those played, and never fewer than 12.

### Against the first version

| Opponent | Score | Games |
| --- | --- | --- |
| First version, its own repertoire, 25 ms a move | 61.8% ± 3.5 | 200 |
| First version, opening like the ladder bots, 25 ms | 59.8% ± 3.3 | 200 |
| First version, its own repertoire, 150 ms | 60.8% ± 5.6 | 60 |

Replaying the two lost games with habits and weights learned without them, the new version avoids 7...Rh6,
31.Bxf5 and the last blunder 54.Kf3. It still plays 20...Qxc4 there, in a position it already rates at 21%.

### Limits

- Both the sparring partner and the engine are this project's own. Expect a smaller gain on the ladder.
- 47 games from about ten bots are few. The evaluation's weights were chosen by matches among four candidates.
- The repertoire's new shares rest on games in which the ladder's set-up was played by this engine. No ladder bot
  has been met with 1.c4.
- The habits go stale when opponents change. Run `tools/fetch_replays.py` and refit from time to time.

## 8. Third version

No new ladder games were available, so this round used the 47 already collected, more self-play, and matches in which
each pair of games starts from its own position, 8 human-like plies in. Without that, games repeat (below).

### Hidden defenders

The two losses had one theme: taking something that an unseen piece defended. `tools/habits.cpp score` now checks
this on every recorded game. For each capture that nothing visible could answer, it compares the chance the belief gave
to an unseen defender with how often there was one (one of three folds; the other two and self-play look the same):

| Belief's chance of an unseen defender | Captures: really there | Other moves: really there |
| --- | --- | --- |
| 6% | 39% | 9% |
| 18% | 47% | 22% |
| 38% | 58% | 44% |
| 68% | 92% | 71% |

The belief is close to right about empty squares and far too hopeful about pieces it could take. Players keep
their pieces defended, and the move model did not know how carefully. Changes:

| Change | Measured effect |
| --- | --- |
| Positions with an unseen defender count four times when a capture is rated | 54.5% ± 2.3 over 400 games, varied starts |
| Move model: free captures, recaptures, saving, guarding, threats, a stage for the opening | held-out ladder loss 2.505 to 2.453 nats |
| Move model: defending or abandoning its own pieces | 2.453 to 2.444 nats |
| Move scores multiplied by 1.35, uniform share 5% for 10%, habits trusted sooner | surprise at the hidden squares 8.31 to 7.67 with the changes above, strong bots only |
| Evaluation refitted with 4,500 self-play games, then halved as before | 57.5% ± 2.4 over 400 games, varied starts |

### Against the second version

| Conditions | Score | Games |
| --- | --- | --- |
| Varied starts, 25 ms a move | 64.1% ± 2.2 | 400 |
| Varied starts, 150 ms | 67.5% ± 5.1 | 80 |
| Both repertoires, 25 ms | 76.2% ± 3.0 | 200 |

On the two lost games it now avoids 7...Rh6, 20...Qxc4, 31.Bxf5 and 54.Kf3. Those games are in its training data, so this
shows the mistakes are fixed, not that others like them are.

### Compact set-ups

The idea: keep every piece defended behind a low pawn front, as in the Hippo, so that nothing can be lost.

- **Human games.** In 2,585 games, the number of a side's own pawns past its third rank after move 10 made no measurable
  difference to its result, allowing for ratings: −0.4% ± 0.9 with none, +0.5% ± 0.8 with one, −1.5% ± 1.1 with two. Nor did
  one or two undefended pieces.
- **Matches.** A full Hippo with both colours scored 47.2% against this bot's repertoire and 45.2% against no repertoire (200
  games each). Against the ladder's set-ups it scored 82% as White and 33% as Black.
- **As a rule for the whole game.** Taking 1 or 3 percentage points off for each undefended piece scored
  46.5% ± 2.9 and 43.7% ± 2.8. It was left out.

What helps is knowing when *their* piece is defended, more than keeping all of ours defended. The repertoire's Black set-ups
(c6, d5, e6, Nd7) are fairly compact already.

### Opening scores are weaker evidence than they looked

White cannot be worth 80%. White scored 49% in the human games, 50% in the ladder games, 58% ± 1.8 in self-play without a
repertoire and 48–50% from varied starts. The set-up tests gave 80% because their games are not independent: 248 games
with the ladder's White set-up had only three different first five moves. In a larger sample, White opening 1.c4 scored
66% ± 4.5 and 1.d4 64% ± 3.3 against the ladder's Black set-up, where the first test had said 87% and 75%. So:

- The set-up tables in sections 2 and 7 say little about which set-up is best, and their error bars are too small.
- The shares were evened out, which also makes the bot harder to prepare for.
- New settings are compared from varied starts (`arena`'s last argument).

### Tried and left out

| Idea | Result |
| --- | --- |
| Rating moves by the replies the model expects, half and half with the best reply | no gain, 52.8% where 64.0% was the reference |
| Other settings for risk aversion, score scale, late king risk, early queen moves | within noise when repeated |
| Four times the thinking time | 56.2% ± 4.6: speed is not the bottleneck |
| A small neural network on top of the evaluation (16 or 32 hidden units, 83,000 positions) | held-out loss 0.566 against 0.564 without it |
| Three times the self-play games for the evaluation | 50.1% ± 2.4: the linear form is used up |

### Limits

- All matches are between this project's own versions. The ladder will show smaller gains.
- The factor of four was read off the same 47 games it is meant to help with, though self-play shows the same gap.

### Ladder games of 26 December

Two games against NightLantern, a draw and a loss, and 32 games between other bots. The moves match this version better
than the second, so it was probably the one playing.

- **The draw** (White, threefold): a rook ending a pawn down. No large mistake.
- **The loss** (Black): 14...g5 gave a pawn (0.6 off by the review), then 20...exd5 missed 20.Nc4, which attacked the queen
  unseen. The belief gave an attack on the queen 3%. Everything after that was lost.
- **No fault in general:** over the 34 new games, where the belief gave an unseen attack on one of our pieces 5%, there was
  one 5–10% of the time. `tools/habits.cpp score` and `tools/review.cpp` now report this.
- **Captures are still too hopeful** on these new games: 24% where the belief says 6%, 43% where it says 18%. The factor of four
  stays.
- **Refit with the new games**, without the 1.35 sharpening: surprise at the hidden squares 8.78 against 8.89 with it (three
  folds, 79 games), but 51.5% ± 2.9 over 260 games against this version. Not a gain, so the bot is unchanged.

### Fourth version: recovery

The same play as the third version, with two faults fixed in `bot.py`. Neither has been seen on Chipzen.

- After four engine failures in one game, the third version left the engine alone and played near-random fallback moves to the end.
  Now a failed turn costs one move: the engine is restarted, rebuilds a belief from the view, and thinks for a shorter
  time after late replies.
- If the build for newer CPUs crashes, the plain build takes over instead of the same one being started again.

The tests freeze and crash the engine to check both. The engine ran 12 games under the address and undefined-behaviour sanitizers
without a report.

### Fifth version: where games are lost

Work of 27 December 2026. `tools/leaks.cpp` plays the bot against itself, judges every move on the true position, and sorts what was given away
by the opponent's best reply. Over 100 sides the fourth version gave most to quiet strong replies by unseen pieces (41 wins' worth of chances
per 100 games), pawns lost to unseen pieces (10), and the king taken by one (6, and the largest single mistake in 12 of 51 lost games). Replaying the
mistakes that left a piece to an attacker in plain view led to the first fault below.

**Turns ended after a one-move search.** After each depth the search drops moves that look clearly worse. With one left it stopped, at any depth.

| | Fourth version | Fifth |
| --- | --- | --- |
| Turns that ended at depth 1 to 3, 1,000 ms a move | 43%, after 3 to 14 ms | none |
| Mistakes of 15 points or more, the same 729 positions, 300 ms | 15 | 6 |
| Winning chance given away per 100 moves, the same positions | 1.18 | 0.84 (difference 0.34 ± 0.13) |

- Now at least four moves are searched on, with any that a deeper search could still lift. An opening move may cost 2 points instead of 4.
- With this change alone the bot beat itself without it by 57.5% ± 3.9 over 160 games from varied starts and by 61.3% ± 3.9 over 160 from the usual
  position, at 200 ms a move. The other changes below were not measured in these matches: both sides had them, or neither.
- It also explains why four times the time had brought so little (section 8).

**Draws in tie-breaks.** Four of the eight tie-breaks on record ended in a draw, which lost them for White. The bot did not know the rule. Now White avoids
repeating its set-up and the 50-move limit there, and Black heads for them. In 200 games under that rule it scored 49.0% ± 3.5 against
the same bot without the knowledge, since games between them are rarely drawn.

**Smaller faults.** The move counter for the 50-move rule was lost when the belief had to be rebuilt, and a check that nobody can answer counted for
something even when the move itself ended the game in a draw.

**Opening habits** now come from all 98 ladder games instead of 47. Learned from the first 81, they lowered the surprise at the hidden squares in the 17 new
games from 9.16 to 8.68.

**Danger to the king is underrated, and not solved.** On the ladder games, where the belief gives an unseen attack on our king 5%, there is one 11% of the time (16%: 26%; 35%: 53%).
In self-play, where the opponent hunts the king harder, moves 11 to 30 chosen at a believed risk of 1 to 3% lost it 10 times in 20. Counting that risk
15 times instead of 2.5 after move 10 scored 48.3% ± 4.1 over 150 games, so it was left out. The belief itself has to expect such moves.

### Sixth version: what the opponent just did

Later on 27 December 2026, before the fifth had played. The move model, which says how likely each hidden reply is, knew nothing of the opponent's own
previous move. Each position in the belief now remembers it. New features, all in `model.h`:

- the same piece moving again, or going back where it came from
- squares the piece gains or loses, lines opened to its own king, pawns kept next to it
- a check from a square our king's side does not see; an attacked piece left unguarded

Fitted without the bots being predicted (three groups of ladder bots, 98 games):

| | Fifth version's features | Sixth's |
| --- | --- | --- |
| Error at the hidden squares (nats) | 9.12 | 8.94 (better by 0.10 to 0.28, 95% range; better in 61 of 98 games) |
| An unseen attack on our king, where the belief says 15 to 16% | 31% | 25% |
| ... where it says 5% | 10% | 10% |

Against the fifth version's model, 200 ms a move:

| Start | Games | Score |
| --- | --- | --- |
| varied, 8 plies in | 320 | 57.7% ± 2.8 |
| the usual position | 520 | 50.4% ± 2.2 |
| all | 840 | 53.2% ± 1.7 |

So it sees better and plays a little better, but **from the usual position no gain is proven**. A position costs 4.5 µs instead of 2.3, on the opponent's time.

Tried and left out: the change in the evaluation as a feature (five times slower, no better at the hidden squares), exchanges, distance to the king, squares next to
the king, captures by stage. The sharpening (0.74 to 1.15 of today's), the random share (2 to 10%), the thinning power and the weight of the habits were tried again:
none was better than the present value.

The belief also takes pieces for loose that are guarded: of those it calls 10 to 25% guarded, 40% are, mostly by rooks and kings. The new features did not change that;
the factor on guarded captures in `player.h` corrects for it when a move is chosen.

### 28 December: the first matches of version 5, and an outside judge

Version 5 beat MistOpportunity 2–0 and lost 0–2 to PurpleHaze, which won all six of its games that day.

| Loss | Where it was lost | What the bot believed |
| --- | --- | --- |
| White, move 8 | Queen took a knight on d5 that a pawn on e6 guarded; queen for a knight | Square guarded in 92%, but mostly by the queen, which is an even trade; the pawn on e6 in about a fifth |
| Black, move 29 | Queen to b5 allowed queen takes g7, with a knight on h5 behind it | Queen on c3, where it had stood for nine moves: 0.4%. It had 5% on arrival |

Neither came from the clock, a fault, or a shallow search. Version 6 plays the same two moves.

**Version 6 stays unshipped.** In 28 games played after it was fitted, both versions chose at every turn of both sides (1,352 turns,
100 ms). They differed at 245. Judged on the true position, version 6 was 1.0 ± 0.7 wins behind over all of them.

**An outside judge.** Judged by our own search, our moves at PurpleHaze's 1,033 turns lose less than its own (0.031 of a win a turn against 0.045).
That flatters us: the judge shares our evaluation. Stockfish 16, run as a separate program for measuring only, finds no
difference (0.041 against 0.038, ± 0.003). It also splits the loss:

| Turns | PurpleHaze's move | Ours in the fog | Ours with the whole board in view |
| --- | --- | --- | --- |
| 1–8 | 0.030 | 0.037 | 0.035 |
| 9–15 | 0.028 | 0.038 | 0.033 |
| 16–25 | 0.052 | 0.058 | 0.018 |
| 26–40 | 0.040 | 0.032 | 0.010 |

Early on the loss is the evaluation's, later it is the fog's. But the early loss does not decide games:

- **An evaluation fitted to that judge does not win in the fog.** The same 421 features were refitted to its scores of 218,817 quiet
  positions from Fog of War games. With the whole board in view the loss in turns 1–15 fell from 0.034 to 0.027 (± 0.002). In the fog it
  scored 47% ± 3.5 (200 games from the normal start, halfway to the old weights), and a first variant 8.5 of 20. Two ladder teams reported the same.
  Nothing fitted to that judge is in the bot.
- **The correction for guarded captures is right.** Over 5,349 turns of strong bots' games, our chosen captures that the belief
  calls 5–40% guarded at our cost (16% on average) were so 43% of the time (122 captures). Odds of 4, as `player.h` has it, turn 16% into 43%.
- **Quiet landings need no such factor**, king moves aside: 8% believed, 9% true (273 moves the belief puts at 2–20%).
- Our estimate for the move we choose is 0.022 ± 0.003 too high. Quiet rook moves stand out (0.040 ± 0.009), for no reason found yet.

### Seventh version: refitted to the ladder (29 December 2026)

**The day's matches**, all played by version 5: 2–0 against HUBot_Phantom, 0–2 against Niebla-v4, which scored 9.5 of 10 in the games
collected that day. No late answers. Both losses came from what the bot believed, not from its search.

| Loss | Where it was lost | What the bot believed |
| --- | --- | --- |
| White, move 17 | Rook to c1, where a rook on c8 took it for nothing | The square guarded: 14%. It took Black for castled long; the king was on e8. The true position had 2% |
| Black, moves 19–27 | A knight and bishop given for less, then the king took a bishop on e6 that a knight on f4 guarded | The bishop guarded: 46%. A gamble in a lost position |

**What changed.** The move model and the opening habits now come from 141 ladder games instead of 98; in 11 of them one side is a house
bot of Chipzen's. The features are version 6's and the evaluation is untouched.

| Measured | Result |
| --- | --- |
| Error at the hidden squares, fitted up to 28 December, on the 24 later games | 8.17 against version 6's 8.52 nats (better by 0.05 to 0.71, 95% range; better in 20 of 24 games) |
| Against version 5's model, varied starts, 150 ms a move | 57.8% ± 2.9 over 300 games |
| ... the usual start | 52.2% ± 2.6 over 380 games |
| ... all | 54.7% ± 1.9 over 680 games |
| Its choices in 46 real games that neither version had seen, 2,953 turns, against version 5's | +1.6 ± 2.5 wins in all: level |

- For the last row the weights were fitted without the game being judged. In the 95 older games it came out 15.6 ± 4.1 wins behind, but version 5's
  habits were learned from exactly those games, so that says nothing about new ones.
- In all matches both sides used the new opening habits; the difference is the move model alone.
- The first 40 games from the usual start gave 28.7%. The next 340 gave 55%. Short runs mislead.

**The enemy king is at home more often than believed.** Where the belief gives an unseen king 10–30%, 30–60% or 60–90% to be still on its first square, it is
there 5 to 10 points more often (141 games, 282 sides). Two cures were tried in three folds and dropped:

- Features for a king or rook that gives up castling: no better at the hidden squares (-0.006, range -0.077 to +0.052), and worse at placing the king.
- A fifth of the random share for king moves: the hidden squares no better (+0.029, range -0.024 to +0.107).

### Does knowing the opponent help? (30 December 2026)

The habits table treats all opponents alike. The match's first message has a display name for each seat, so a bot could be recognised, if the site fills in real
names (the SDK's example says "Opponent"). Tested on the 141 games, learning only from games at least two hours older, with move-model weights fitted without the game.

| Moves 1–14, 139 games | Error at the hidden squares (nats) | Change |
| --- | --- | --- |
| No recorded openings | 8.88 | +0.73 (0.40 to 1.05) |
| Everyone's openings, as in the bot | 8.16 | |
| ... and this opponent's own, by name | 7.79 | -0.36 (-0.67 to -0.15) |
| ... and the opponent guessed from what has been seen | 8.06 | -0.09 (-0.18 to -0.02) |

- **Guessing who it is hardly works**: by move 14 the right bot among 13 gets 11%. Too little of its set-up is visible.
- **The better picture does not give better moves.** Both versions chose at every turn up to move 20 of 198 game sides, three times over (60 ms a move, 10,434 turns).
  They differed at 11%. By our own search on the true position, knowing the opponent is worth -0.002 wins per 100 turns (-0.062 to +0.060).
- It costs 0.1 ms a turn, on the opponent's time, so the clock is not the obstacle.
- Whole lines cannot be prepared: most bots open with the same move but rarely repeat five (PurpleHaze as White 2 of 19 games, NightLantern 4 of 14).

Not in the bot.

### 30 December 2026: version 7's first matches, no new version

**The day's matches**, played by a new upload whose moves fit version 7 (214 of 264 turns the same at 700 ms): 5 wins, 1 draw, 1 loss.
Three wins against DeepNash-FoW-v3 and two against HUBot_Phantom, then a loss and a draw against MagnusBlindsen-v3, which put it out of the tournament.
No late answers: the slowest took 3.5 s and the clock never fell below 14.7 s.

- **The loss** (Black, 40 moves). 13...Bf5 put the bishop where an unseen knight on g3 took it: guarded, the bot believed, 20%. The game was near level again
  when 38...Nxh4 opened the h-file and 39...Nf5 left the king on h7 facing an unseen rook on h2. The belief gave that a chance of 1 to 2%, and the
  true position 0.2% of its weight. From move 7 it had White castled short (80 to 90%); White castled long at move 11, and it only came round after move 24.
- **The draw** (White). A pawn up at move 17, it played 18.a4. That allowed 18...a6, which hit the knight that guarded its rook on c7, and the knight went for one pawn.
  Its own score had already dropped before that move, from 63% to 49%. A bishop for a pawn down at the end, it kept the position locked and drew by the 50-move rule.

**Why the belief moves the enemy king too often.** The move model does not know how far the game has gone. On the 141 ladder games, with weights fitted without
the game, it is right about castling up to move 10 (88 castlings short expected, 87 played) and then expects too much: 48 for 34 at moves 11 to 15, 27 for 7 after that.

**Three things tried, none kept.** The 83 other games are ladder games the fit of version 7 did not have, most of them from 29 and 30 December.

| Tried | Error at the hidden squares | In play |
| --- | --- | --- |
| Features for castling after move 10 and after move 15 | +0.015 ± 0.025 on the 141 games in three folds, +0.011 ± 0.050 on the 83 | not played |
| ... and for any piece leaving its first square that late | +0.077 ± 0.062 and +0.080 ± 0.077 | not played |
| Model and habits fitted again with the 83 games | -0.22 ± 0.10 on those of the 83 left out of the fit | 54.3% ± 2.9 over 300 games from varied starts, 41.6% ± 3.9 over 160 from the usual start: 49.9% in all |
| ... without any game against a house bot | -0.23 ± 0.11 on the 55 of the 83 without one, better in 35 | 47.5% ± 3.0 over 280 games, 49.8% ± 3.2 over 240: 48.6% in all |

- A bot that castles late is rare enough that putting it right changes little.
- In 28 of the 83 games one side is a house bot of Chipzen's, which plays nothing like the bots we meet; 18 are the first MagnusBlindsen's. Fitted with them the gain on the other games
  is -0.17 ± 0.12, without them -0.25 ± 0.14. `tools/ladder.py` now leaves out every game with a house bot.
- Both refits follow ladder bots better and neither beats version 7. The bar was two standard errors above 50% over 800 games; each run was stopped when that was out of
  reach. The opponent there is version 7 itself, not a ladder bot, so this does not show that a refit is worse on the ladder. Version 7 stays.

### Eighth version: the opponent does not give pieces away (31 December 2026)

**The day's matches**, played by version 7: 2 wins against foghorn (49 and 6 plies), then 2 losses to MagnusBlindsen-v3. No late answers, slowest 3.1 s, at least 13.0 s left.

- **The loss as Black** (43 moves). Slowly worse from move 15. 24...Qxa5 took a rook that an unseen rook on a1 guarded, and lost the queen; the bot had put that at 32%.
- **The loss as White.** 19.Nxc4 lost a knight for a pawn to an unseen knight on b6 (24%), and 33.Rxe7 took a bishop that an unseen king on f7 guarded (9%).

Over all 3,246 captures by other players in the ladder games, the chance the search uses (the belief's, with a guarded target counted four times) is close to the truth: 16% for 20% true, 47% for 44%,
76% for 62%. So the correction was not too weak; the belief behind it was too vague.

**The change.** The move model scored each hidden reply by features of one move. It now has one more input: how much the reply loses against the best one after captures are played
out on that board (`move_worth` in `belief.h`), from 0 to 3 in log-odds. The opponent cannot see our pieces, yet players mostly avoid moves that lose material and take what hangs.
The model was fitted again with it, on the same human games and 185 ladder games up to 30 December; the fitted weight is 1.6.

| Test on 55 ladder games newer than the fit | Without | With |
| --- | --- | --- |
| Loss at the move played, true board | 2.468 nats | 2.384 nats |
| Surprise at each new view, version 7 against 8 | 1.638 | 1.572 (-0.066 ± 0.014 a turn, better in 43 of 55) |
| Error at the hidden squares, version 7 against 8 | 9.73 | 9.54 (-0.19 ± 0.12, better in 39 of 55) |
| True position still in the belief, moves 17 to 24 | 73.8% | 79.3% |

- The same fit without the new input gains nothing over version 7 (+0.006 ± 0.011), so the gain is the input, not the newer games.
- **In play it scores 55.1% ± 2.0 against version 7** over 600 games at 100 ms a move: 54.8% ± 2.9 from varied starts, 55.3% ± 2.9 from the usual one. The bar, set before the match, was two
  standard errors over about 600 games and neither half behind. The opponent there is version 7, not a ladder bot.
- It now puts the guard behind the target of 24...Qxa5 at 52% and of 33.Rxe7 at 39%. Those are two moves it was chosen after, not proof.
- A search on what the mover can see, instead of the true board, predicts nothing extra. Searching one or two moves deep adds 0.02 to 0.03 nats and costs far more. Adding the search to the old weights
  without a new fit gains less.
- **Cost.** A capture search takes about 1 µs a move. It runs on the likeliest 6,000 of 20,000 positions, as good as all of them, and stops after 0.5 s. Working out the replies takes 0.16 s
  on average where it took 0.03 s. That is the opponent's time unless it answers at once.

### 1 January 2027: version 7's last matches, no new version

Won 3, lost 2, all by version 7: 2-0 against PurpleHaze, 1-2 against Velvet_Fog. No slow answers; at least 10 seconds left on every clock. Scores of the day among ladder bots:
MagnusBlindsen-v3 9 of 10, Niebla-v11 6.5 of 11, Velvet_Fog 4.5 of 7.

- **Loss as White** (34 moves). Level until 25.a8=Q, where the new queen was lost. Version 8 plays 25.Bb8 there, the best move.
- **Loss as Black** (74 moves). A closed, level position in which both sides shuffled for 30 moves. We left a free pawn on b2 all that time, thinking it guarded. Then the queen wandered off
  (72...Qb6) while White's queen stood on g5: Qxg7 and the king was taken. Version 8 plays 72...Nh7.
  Free pawns are no general fault: where the belief says 38% guarded, 52% are.
- **Version 8 follows ladder bots better on 49 newer games too:** views -0.058 ± 0.023 nats a turn against version 7, better in 34 of 49.
- **Fitted again** with the games up to 31 December: a further -0.040 ± 0.018 on those 49 games, -0.049 ± 0.021 with the opening habits refitted as well.
  Fitted on all 289 games it scored 49.6% ± 3.0 over 270 games against version 8 (51.0% from varied starts, 47.9% from the usual one), so it was stopped there and is not in the bot.
- SDK 0.11.0 is out; the bot passes its checks unchanged.

### 2 January 2027: second in the tournament, and a model too sure of itself

Won 6, lost 3, all by version 7 (the bot id has not changed): 2-0 against NightShiftFog2, 2-0 against DeepNash-FoW-v6, 2-1 against fog9 (the third game a 19-move draw that counted
for Black), then 0-2 in the final against MagnusBlindsen-v3. No late answers, slowest 2.9 s, at least 10.5 s left. Scores of the last day among ladder bots: PurpleHaze 9 of 11, MagnusBlindsen-v3 9 of 13,
fog9 6 of 10. There is a second tournament every day at about 23:00 UTC; the bot has never been in it.

- **Loss to fog9** (White, 29 moves): slightly worse by move 20. 25.Qxd4 took a rook for the queen; the unseen queen on d7 that guarded it was believed 18% likely.
- **Loss as Black** (52 moves): level until 27...Nd3. 30...Qxb2 then lost the queen for a rook: the rook behind the pawn on b1 had almost no weight in the belief. Version 8 would play it too.
- **Loss as White** (43 moves): 18.Nxe5 gave up the knight on b5, and from there it went slowly downhill. The belief gave the true position next to no weight by then. Version 8 would play it too.

**The move model is too sure after the opening.** `tools/fit.cpp` ends by multiplying all its weights by 1.35. That was chosen on 26 December, when the fit was made from human games only.
Ladder games have been in the fit since version 7, and the factor stayed. Loss at the move played, other bots' moves, with the whole model but the moves' worth scaled:

| Scale on version 8's weights | 0.60 | 0.68 | 0.74 (= 1/1.35) | 0.82 | 1 |
| --- | --- | --- | --- | --- | --- |
| Plies 1 to 8 | 2.217 | 2.171 | 2.144 | 2.115 | **2.078** |
| Plies 9 to 16, all pieces on | 2.274 | 2.244 | 2.229 | **2.220** | 2.233 |
| Later, all pieces on | 2.430 | **2.426** | 2.431 | 2.447 | 2.516 |
| Fewer pieces | 2.405 | **2.404** | 2.409 | 2.421 | 2.469 |

(143 games newer than the fit. The games it was fitted on prefer 0.74 too.)

- **In the belief** (`calm=0.74`: the scale from our ninth move, or once pieces are off): the surprise at each new view falls by 0.044 ± 0.019 nats a turn on 50 of the newer games and
  by 0.023 ± 0.010 on 50 others, the error at the hidden squares by 0.18 ± 0.12 and 0.19 ± 0.08. A scale of 0.62 is no better.
- **In the arena it does not win:** 47.7% ± 3.2 over 240 games against version 8 (44.2% from varied starts, 51.2% from the usual one). Stopped there, of 1,200 planned.
- **The arena is a poor judge of this.** Its opponent is this engine, and this engine's own recorded moves fit best at 0.85 to 1, other bots' at 0.70. The refits of 30 December and 1 January were
  judged the same way, so "follows the ladder better but plays no better" may have been the wrong verdict on them.
- **On the ladder games themselves** both settings chose a move at every turn, seeing what that player saw, and each choice was scored by a search of the true position: +4.3 ± 3.7 wins over 86 games
  (6,052 turns, 808 different choices), and the king left hanging 43 times against 52. The time limit cut this run off at 86 of 150 games. Good signs, no proof.

So it is in the code, switched off (`calm` is 1), and the bot is still version 8. SDK 0.11.1 changes nothing for it.

### What to try next

0. Settle `calm=0.74`: the same comparison on all 342 ladder games, twice. Then fit again with the 1.35 kept for the opening and the moves' worth only, and judge that the same way.
   Use the arena only to check that a change is not much worse.

1. The belief still underrates attacks on our king when it thinks them unlikely (5%: 9%). The move model could learn more from what the opponent knows: it has seen some of our pieces.
   In all five losses of 29 to 31 December a piece went to a square that something unseen could reach, on odds of 9 to 46%. See whether version 8 does it less often.
2. Review each new loss with `tools/review.cpp`. Refits with newer games follow the ladder better but play no better (30 December and 1 January): what the model is told helps, more games
   of the same do not. The last refit paid only with a new input, so look for the next one.
   One idea from an earlier loss: weigh what an unseen attack would cost, not only its chance, for the queen as for the king.
3. Collect far more self-play, then try a neural evaluation again. Judge it by games in the fog, not by how well it plays with the board in view.
4. Replace averaging over positions with a small game solver, as Crimson Fog did (67% against its own averaging bot).
