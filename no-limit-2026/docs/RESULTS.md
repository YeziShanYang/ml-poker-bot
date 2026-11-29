# Results record

What was measured during the event, and how. Variant: no-limit hold'em sit-and-go, eight seats,
three hole cards, with a simultaneous discard and reveal after the flop. Scores are tournament
points per table (100 per table; fair share 12.5).

## Method

- **Harness** (`sim/harness.py`): the event SDK's engine, seating, table seeds and scoring, with bots called
  in-process. On a 40-table seed it matched `poker-agent play` exactly for every seat.
- **Pairing:** a candidate and its baseline play the same seeds and seats, and results are
  compared table by table. Each bot gets private random streams per table and seat. Two runs of
  one bot on one seed are identical (difference SD 0.0), as is a pass-through wrapper of a bot.
- **Latency** (`sim/latency.py`): one bot timed in a single process on the build machine, with no
  other simulations running. Reported as median, p99.9 and max over real table states.
- **Fields** (`sim/fields.json`): rule bots, side-prize hunters, stand-ins for broken bots, a
  strong rival, mirror copies of the champion, and two mixes (`real`, `real2`) whose style shares
  were fitted to the real round downloads.

## Phase decomposition of c002

Each row swaps one phase of c002 for a donor bot's (2,000 tables, diverse field):

| Swap | Points vs c002 |
| --- | --- |
| Preflop from `field/rival` | +3.0 (95% CI +1.8 to +4.2) |
| Preflop from `field/tag` | +1.2 (0.0 to +2.3) |
| Postflop from `field/tag` | +1.4 (+0.4 to +2.5) |
| Selection from any donor | within ±0.2 |
| Short-stack jam/fold graft | +0.1 (-0.6 to +0.8) |
| Rival preflop + tag postflop together | **+6.2 to +7.1** on realistic fields |

This combination became c008_aggressive_rebuild.

## Head-to-head league of late builds

3,000 tables, all four builds at the same tables with tag, rival, nit and c001; 0 failed decisions:

| Bot | Points | ± SE |
| --- | --- | --- |
| c011_initiative | 16.39 | 0.37 |
| c010_range_isolation | 14.26 | 0.37 |
| c008_aggressive_rebuild | 13.33 | 0.35 |
| c009_open_pressure | 13.14 | 0.35 |

## Real-field style profile

Every entry in the downloaded rounds (about 127 entries with 3,000+ hands each per round) was
profiled with `analysis/history_stats.py` and `analysis/history_deep.py`.

Across all entries, points correlated with opening more (+0.43), c-betting more (+0.40), folding to
opens (+0.36), and negatively with limping (-0.46) and calling opens (-0.31). The top entries raised
or folded preflop, opened 20-30% of hands, c-bet about 75% of flops as the preflop raiser, and won
at every blind level.

## Real-field response rates (round 250d256c, `analysis/history_spots.py`, `analysis/history_spots2.py`)

Fold-out means every opponent folded. Net results include hand-selection effects; fold-out rates
are the cleaner signal for the value of pressure.

- **Heads-up flop c-bets:** fold-out 0.45 at 0.4 pot, 0.60 at 0.55, 0.68 at 0.7, 0.73 at 0.9,
  0.78 at 1.2. A pure bluff needs 0.29 / 0.35 / 0.41 / 0.47 / 0.55, so the field over-folds at
  every size. Multiway, it is close to break-even.
- **Turn barrels after a called c-bet:** about break-even below pot size; profitable only as
  overbets (fold-out 0.64 above 1.1 pot).
- **Re-jams over a single open:** fold-out 0.74-0.78 at 15-50 BB, +1.5 to +2.8 bb per re-jam,
  falling about 8-10 points of fold-out per extra player still to act. Opener style mattered
  little. Callers were strong (the jammer won about 40% of called showdowns), and re-jams over
  50 BB lost.
- **Open-jams:** fold-out 0.80-0.85 at 12-60 BB, +0.5 to +1.0 bb, about the same as a 4 BB open.
- **Open size:** 4 BB opens earned about twice what 2.5 BB opens did in every position.
- **Defense against heads-up c-bets,** by the bettor's exposed card:
  - Against small bets with no exposed threat, calling beat folding (+1.1 vs -2.8 bb).
  - Against bigger bets when the exposed card paired the flop or was an overcard, calls lost
    9-15 bb.
