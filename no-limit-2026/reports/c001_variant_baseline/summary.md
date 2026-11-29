# c001_variant_baseline vs template (root agent.py at the time)

**Verdict: better.** Paired runs: same seeds and seats for both bots; kit engine; 50/30/20; 250-hand cap.

| Field | Opponents | Tables | Baseline pts | Candidate pts | Diff (95% CI) | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| A | 2 template, 3 min_raiser, 2 check_or_fold | 1000 | 9.8 | 35.1 | +25.30 (+23.71 to +26.89) | 0 |
| B | 3 template, 2 c001, min_raiser, check_or_fold | 1000 | 9.46 | 18.11 | +8.65 (+7.02 to +10.28) | 0 |
| D | tag, calling_station, maniac, nit, shover, empty_bluffer, template | 600 | 10.483 | 19.717 | +9.23 (+7.26 to +11.21) | 0 |

**Isolated latency (build machine, no simulations running):** decisions 2993, median_us 92, p99_us 200, p999_us 737, max_us 15154, over_1ms 2

Where it gains: it plays at all, where the template check/folds. Two decisions over 1 ms (max 15 ms) spent time bank but caused no failures.
