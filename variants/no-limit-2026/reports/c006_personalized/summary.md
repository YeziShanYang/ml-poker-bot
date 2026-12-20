# c006_personalized vs candidates/c002_final_baseline

**Verdict: better.** 2026-11-06 20:19. Paired: same seeds and seats for both bots; 1000 tables per field; payouts fixed; kit engine, 250-hand cap.

| Field | Opponents | Baseline pts | Candidate pts | Diff (95% CI) | Cand. 1st / last | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| real | tag, holdem_tag, rival, nit, c001_variant_baseline, lag, template | 10.45 | 12.798 | +2.35 (+1.10 to +3.60) | 117 / 189 | 0 |
| real2 | tag, rival, nit, c001_variant_baseline, calling_station, shover, CHAMP | 12.22 | 13.62 | +1.40 (+0.09 to +2.71) | 131 / 87 | 0 |
| competent | tag, push_fold, nit, rival, rival, CHAMP, fold_to_allin | 9.35 | 10.67 | +1.32 (+0.07 to +2.57) | 92 / 188 | 0 |

Points are per table (100 per table; fair share 12.5). Latency here is under parallel load and not a safety measurement; see the isolated latency section if present.
