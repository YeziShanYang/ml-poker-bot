# Leaderboard (newest first)

| Candidate | When (PT) | Fields | Tables | Diff vs baseline (points/table ± SE) | Failed | Max latency (isolated) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c012_field_pressure | 2026-11-06 21:25 | real, real2 | 1500 | real +1.18±0.68, real2 -0.47±0.64 vs c011_initiative | 0 | not measured | unclear (equal to c011) |
| c011_initiative (league) | 2026-11-06 20:55 | 8-seat league with c010, c009, c008 | 3000 | 16.39±0.37 pts; c010 14.26, c008 13.33, c009 13.14 | 0 | 553 us | best measured |
| c008a_value_opens | 2026-11-06 20:40 | real, real2, competent | 1000 | real +1.96±0.64, real2 +2.95±0.69, competent +2.54±0.67 vs c002_final_baseline | 0 | 452 us | better |
| c007_current_cards | 2026-11-06 20:30 | real, real2, competent | 1000 | real +1.96±0.62, real2 +2.46±0.69, competent +0.90±0.63 vs c002_final_baseline | 0 | 435 us | likely better |
| c006_personalized | 2026-11-06 20:40 | real, real2, competent | 1000 | real +2.35±0.64, real2 +1.40±0.67, competent +1.32±0.64 vs c002_final_baseline | 0 | not measured | better |
| c005_continued_shoves | 2026-11-06 20:40 | real, real2, competent | 1000 | real +2.23±0.60, real2 +1.60±0.66, competent +1.25±0.62 vs c002_final_baseline | 0 | not measured | better |
| c003_real | 2026-11-06 19:47 | real, real2 | 2000 | real +0.24±0.37, real2 -0.06±0.41 vs c002_final_baseline | 0 | see sim/latency.py | unclear |
| c004_double_confirm | 2026-11-06 19:45 | real, real2, competent | 2000 | real +0.35±0.39, real2 +0.66±0.40, competent +0.45±0.43 vs c002_final_baseline | 0 | see sim/latency.py | unclear |
| c004_double | 2026-11-06 19:30 | mixed, competent, mirror | 1500 | mixed +2.34±0.40, competent +1.03±0.48, mirror +1.89±0.36 vs c002_final_baseline | 0 | see sim/latency.py | better |
| c004_half | 2026-11-06 19:24 | mixed, competent, mirror | 1500 | mixed -1.68±0.35, competent -1.57±0.46, mirror -1.62±0.32 vs c002_final_baseline | 0 | see sim/latency.py | worse |
| c003_revealed_river | 2026-11-06 19:18 | mixed, competent, mirror | 1500 | mixed +0.58±0.27, competent +0.78±0.47, mirror +0.41±0.36 vs c002_final_baseline | 0 | see sim/latency.py | unclear |
| c004_control | 2026-11-06 19:12 | mixed, competent, mirror | 1500 | mixed +0.00±0.00, competent +0.44±0.43, mirror +0.00±0.00 vs c002_final_baseline | 0 | see sim/latency.py | unclear |
| c002_final_baseline | 2026-11-06 18:3x | D, E | 600, 600 | D +0.33±0.94, E +0.37±0.79 vs c001_variant_baseline | 0 | 601 us | unclear (equal within noise); promoted for cleaner latency |
| c001_variant_baseline | 2026-11-06 18:3x | A, B, D | 1000, 1000, 600 | A +25.30±0.81, B +8.65±0.83, D +9.23±1.01 vs template | 0 | 15154 us | better |
