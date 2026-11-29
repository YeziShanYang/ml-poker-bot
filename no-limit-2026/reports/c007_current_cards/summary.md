# c007_current_cards vs candidates/c002_final_baseline

**Verdict: likely better.** 2026-11-06 20:07. Paired: same seeds and seats for both bots; 1000 tables per field; payouts fixed; kit engine, 250-hand cap.

| Field | Opponents | Baseline pts | Candidate pts | Diff (95% CI) | Cand. 1st / last | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| real | tag, holdem_tag, rival, nit, c001_variant_baseline, lag, template | 10.45 | 12.408 | +1.96 (+0.73 to +3.18) | 114 / 185 | 0 |
| real2 | tag, rival, nit, c001_variant_baseline, calling_station, shover, CHAMP | 12.22 | 14.677 | +2.46 (+1.10 to +3.81) | 158 / 75 | 0 |
| competent | tag, push_fold, nit, rival, rival, CHAMP, fold_to_allin | 9.35 | 10.25 | +0.90 (-0.33 to +2.13) | 91 / 186 | 0 |

Points are per table (100 per table; fair share 12.5). Latency here is under parallel load and not a safety measurement; see the isolated latency section if present.
