# c005_continued_shoves vs candidates/c002_final_baseline

**Verdict: better.** 2026-11-06 20:24. Paired: same seeds and seats for both bots; 1000 tables per field; payouts fixed; kit engine, 250-hand cap.

| Field | Opponents | Baseline pts | Candidate pts | Diff (95% CI) | Cand. 1st / last | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| real | tag, holdem_tag, rival, nit, c001_variant_baseline, lag, template | 10.45 | 12.678 | +2.23 (+1.06 to +3.40) | 115 / 186 | 0 |
| real2 | tag, rival, nit, c001_variant_baseline, calling_station, shover, CHAMP | 12.22 | 13.82 | +1.60 (+0.30 to +2.90) | 136 / 92 | 0 |
| competent | tag, push_fold, nit, rival, rival, CHAMP, fold_to_allin | 9.35 | 10.6 | +1.25 (+0.03 to +2.47) | 102 / 186 | 0 |

Points are per table (100 per table; fair share 12.5). Latency here is under parallel load and not a safety measurement; see the isolated latency section if present.
