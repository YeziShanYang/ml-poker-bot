# Research

Model experiments run during the event, kept as written. They fed versions c004b–c008a; the
models the final bot uses are fitted by the cleaned-up scripts in `training/`. Each script reads a
hand-history download given on the command line. Fitted outputs and their held-out metrics are in
`results/`.

| Script | Experiment | Held-out result | Used in |
| --- | --- | --- | --- |
| `fit_shove_model.py` | P(a player shoves next hand) from their shove history, logistic regression by Adam | log loss 0.128 vs 0.157 for a Beta prior | c004b, c005 |
| `fit_personal_call_model.py` | Call model plus each opponent's own continue rate so far | log loss 0.390 vs 0.401 for the pooled model | c006 |
| `fit_role_calls.py` | Jam-call model with price, the caller's role and live table statistics as features | written to its output file | exploratory, not shipped |
| `fit_river_actions.py` | River fold/call/raise likelihood from shown heads-up hands | log loss 0.565 vs 0.752 | c007, c008a |
| `equity_probe.py`, `build_equity_table.py` | Monte Carlo equity of strong three-card classes against top-25/50/100% ranges | `results/equity-table-metadata.json` | c004b–c007 |
| `decision_diagnostics.py` | Our own preflop entry groups and river calls that exposed cards proved were beaten | descriptive | c002 → c003 |
| `finish_stats.py` | Points and finishing places from table settlements | descriptive | round reviews |

`results/initiative-spots*.json` are the fold-out rates behind c016's checked-pot bets
(`analysis/initiative_spots.py`).
