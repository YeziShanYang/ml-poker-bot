# c002_final_baseline vs c001_variant_baseline

**Verdict: unclear (equal within noise); promoted for cleaner latency.** Paired runs: same seeds and seats for both bots; kit engine; 50/30/20; 250-hand cap.

| Field | Opponents | Tables | Baseline pts | Candidate pts | Diff (95% CI) | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| D | tag, calling_station, maniac, nit, shover, empty_bluffer, template | 600 | 19.717 | 20.05 | +0.33 (-1.51 to +2.18) | 0 |
| E | 2 c001, tag, station_max, push_fold, maniac, template | 600 | 13.583 | 13.95 | +0.37 (-1.19 to +1.92) | 0 |

**Isolated latency (build machine, no simulations running):** decisions 2505, median_us 93, p99_us 188, p999_us 441, max_us 601, over_1ms 0

In an 8-style league (seed league1, 2,000 tables) c002 scored 18.11 ±0.45, behind push_fold 19.95 and tag 19.57.
