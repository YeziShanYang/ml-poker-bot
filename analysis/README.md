<!-- Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE. -->

# Match analysis

Reports on recorded Chipzen heads-up matches with the luck of the cards measured and taken out: one match, a series
against one bot, an opponent, or a tournament.

| File | What it does |
|---|---|
| [`download_matches.js`](download_matches.js) | Run in your own signed-in browser: saves a bot's matches with both players' cards, and your bot's logs |
| [`analyze.py`](analyze.py) | The reports |
| [`match_luck.py`](match_luck.py) | Luck in a hand and a match, and ratings from results without it |
| [`replays.py`](replays.py) | Reads downloads, replay folders and single replays |

    python -I analysis/analyze.py match      chipzen_matches.jsonl.gz --id 1a2b3c4d
    python -I analysis/analyze.py series     chipzen_matches.jsonl.gz --bot MyBot --vs TheirBot
    python -I analysis/analyze.py opponent   chipzen_matches.jsonl.gz --bot TheirBot --me MyBot
    python -I analysis/analyze.py tournament chipzen_matches.jsonl.gz --type tournament --since 2026-12-22

Claude Code finds the same steps as the skill `match-analysis` (`.claude/skills/match-analysis`).

## How luck is measured

Whatever the players do, the next card is dealt at random. So, given both hands, the average change in a player's chance
to win the pot at each deal is exactly zero, and so is the average advantage of the hole cards. A fixed multiple of these
changes can be subtracted from a result without favouring anyone:

- **hole cards:** each player's equity against a random hand and against the other's, weighted by stack depth;
- **flop, turn, river:** change in equity times the pot, weighted by street and by the stacks left over the pot;
- **all-ins:** weight 1, the exact luck of the cards still to come.

The 33 weights were fitted once, by least squares on recorded hands, and know nothing about who plays. Chips turn into
match wins as the share of all chips, so luck is counted in match wins: +0.4 means the cards gave that player 0.4 of a
win. This is a control variate in the manner of MIVAT (White and Bowling 2009) and AIVAT (Burch et al. 2018).

Ratings fit every bot's strength to the results without luck, counting whom it played and pulling bots with few matches
toward the average.

## Checks

Weights fitted on the earlier three quarters of 4,439 recorded matches, checked on the later quarter. The marks were set
beforehand.

| Question | Result |
|---|---|
| Is it fair? A bot's luck in half its matches must not foretell the other half | Passed: correlation +0.12 (−0.16 to 0.37) over 66 bots; without luck the score does repeat (0.64) |
| Is it useful? It should remove a third of the variance of a match result | Passed: 49.9% (45.9 to 53.7). All-in luck alone: 21.2% |
| Do ratings without luck predict later winners better than ratings from wins? | Not shown: log loss −0.0029 (−0.0100 to 0.0044); both name the winner in 57 to 58% of matches |
| Do the 95% ranges hold? (not a mark set beforehand) | 96% of 81 bots landed inside theirs |

So one match says about as much as two did, and 16 matches give a win rate to about ± 15 points instead of ± 24. It
measures how well a bot played, and is not shown to forecast better than counting wins.

## Limits

- Heads-up matches only, with both players' cards shown in every hand.
- A match counts in the luck only if its recorded hands lead to its result. Crashes, forfeits and recordings with hands
  missing count in the score alone.
- Not measured: luck in a player's own random choices, and in running into a hand that is only just better. The hands a
  report lists as unexplained by luck are therefore places to look, not proven mistakes.
- Playing styles are counts of what happened, with ranges that treat the hands of one match as related.
