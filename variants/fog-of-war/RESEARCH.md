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
   early ...d5 without ...c6.
2. **The opening is mostly about one tactic.** The a4–e8 and e1–a5 diagonals open as soon as the d-pawn
   or c-pawn moves, and an unseen queen on a4 or a5 then takes the king. In 3,135 human
   games, 9% ended by a queen (or another piece) taking a king that had never moved, within 16 plies.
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

I analysed 3,135 chess.com games from a crawl published with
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

### Repertoire chosen

The bot follows set-ups, not lines, because it cannot see the opponent's moves. It draws one per game, and
the search can overrule every move of it.

| Colour | Set-up | Drawn | Why |
| --- | --- | --- | --- |
| White | d4 c4 Nc3 Bf4 e3 Nf3 Bd3 O-O | 50% | Obscuro's and Greek Gift's main choice |
| White | d4 Nf3 Bf4 e3 c4 | 25% | Same structure, different order |
| White | c4 Nc3 g3 Bg2 Nf3 O-O | 25% | Obscuro's second choice |
| Black | c6 d5 e6 Nd7 Nf6 Bd6 O-O | 50% | Closes a4–e8 before the d-pawn moves |
| Black | Nf6 g6 Bg7 O-O d6 c6 | 25% | Early castling, good in both data sources |
| Black | e6 Nf6 Be7 O-O d5 c6 | 25% | Obscuro's third choice |

...Nc6 is left out because of its human results, although Obscuro likes it.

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
| Openings | Set-ups the search can overrule | The opponent's moves are hidden |
