# Versions

Every version built during the event, in order, kept exactly as submitted (only comments were
edited). Each folder is a complete bot: `poker-agent pack versions/<name> <name>.zip`. Versions
from c008 on are several modules plus JSON tables loaded relative to `agent.py`, so upload the
zip, not `agent.py` alone. `bot/` is c016 refactored for readability, and it makes identical
decisions (`tests/check_equivalence.py`).

Results are paired comparisons on identical seeds and seats (`sim/evaluate.py`), in points per
table (100 per table; fair share 12.5). Full reports are in `reports/<name>/` and
`reports/LEADERBOARD.md`.

| Version | What changed | Measured result |
| --- | --- | --- |
| `c001_variant_baseline` | First variant-aware rules bot: pair selection on the flop, hand-strength betting | vs the starter template: +8.7 to +25.3 |
| `c002_final_baseline` | c001 with a selection fix and an import-time warm-up | equal to c001 (+0.3 ± 0.9), lower latency; the baseline for later tests |
| `c003_revealed_river` | Exact heads-up river equity against the exposed card | about +0.6 on synthetic fields, null on realistic ones |
| `c004_weight_tuning` | Sweep of flop and turn call margins (`half`, `control`, `double`) | double: +0.4 to +0.7 on fresh seeds; half: −1.6 |
| `c004b_icm_shovers` | Equity and ICM responses to repeat shovers, from a fitted next-hand shove model | not measured separately |
| `c005_continued_shoves` | Call and shove models refitted on newly downloaded rounds | +1.3 to +2.2 vs c002 |
| `c006_personalized` | Per-seat call model using each opponent's own history | +1.3 to +2.4 vs c002; better held-out prediction |
| `c007_current_cards` | River enumeration over current cards with known blockers | +0.9 to +2.5 vs c002 |
| `c008a_value_opens` | Fitted open-fold model on top of c007 | +2.0 to +3.0 vs c002 |
| `c008_aggressive_rebuild` | **Structural rebuild:** preflop from the strong rival bot, postflop from the tight-aggressive bot, c002's selection | the phase-swap probe it packages scored +6.2 to +7.1 vs c002 |
| `c009_open_pressure` | Open-jam vs normal open chosen by expected value at 13–30 BB | equal to c008 in the league |
| `c010_range_isolation` | Conditional-range isolation raises and re-raises | about +0.9 over c008 in the league |
| `c011_initiative` | Position-first raise-or-fold, 13–30 BB open-jams, initiative bets with the value engine | **best in the 3,000-table league:** 16.4 vs c010 14.3, c008 13.3, c009 13.1 |
| `c012_field_pressure` | Real-field findings: larger opens and c-bets, 15–50 BB re-jam planning, small c-bet defense | equal to c011 (+1.2 ± 0.7 and −0.5 ± 0.6) |
| `c013_table_pressure` | Full-table re-jam planner over single opens, conditional caller ranges, faster equity and payout code | correctness and runtime checks only |
| `c014_river_ranges` | Exact river holdings weighted by the response model, payout-aware calls with side pots | correctness and runtime checks only |
| `c015_position_defense` | Re-jam fold rates by players left to act, a 50 BB cap on jams, c-bet defense by the exposed card | correctness and runtime checks only |
| `c016_checked_pot_pressure` | 0.75-pot bets when a heads-up raised pot is checked to us | correctness and runtime checks only; the final release |

c013–c016 were built late in the event, after the last league run, and their gains over c011
were not measured in simulation. Isolated decision latency on the build machine (max, with no
other simulations running): c002 601 µs, c007 435 µs, c008 232 µs, c010 403 µs, c011 553 µs. None
exceeded 1 ms.
