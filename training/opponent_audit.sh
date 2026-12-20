#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up training-opponent audit: v3 with its deployment settings (as hu_fresh.sh evaluates it)
# against every opponent the heads-up runs train with, each built the way the rollouts build it
# (sim/training_opponents.py), in duplicate freezeout pairs (sim/match_risk.py --opponent-stats).
# One json and txt per opponent in OUT; a rerun skips opponents already done. Then
# sim/opponent_audit_report.py writes OUT/report.md.
#
# Seed 27100: match_risk plays seeds SEED + 7919 i, and 27100 differs from every earlier
# freezeout base seed (3100, 16420, 16600, 19250, 19850, 23117) by a non-multiple of 7919.
#
#   bash training/opponent_audit.sh
#   ONLY="cfr_bot pop_reg" bash training/opponent_audit.sh
set -euo pipefail
PY=${PY:-.venv/bin/python}
OUT=${OUT:-training/runs/opponent_audit}
SEED=${SEED:-27100}
PAIRS=${PAIRS:-200}
WORKERS=${WORKERS:-8}
ONLY=${ONLY:-}
RUNS=training/runs
MODELS=bot/models
CFG=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
     --tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples 8000)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OPPONENTS=(
    v3_pool=policy:$MODELS/policy.npz
    v6_hu=policy:$RUNS/v6_hu_s616/cand_models/policy.npz
    v5=policy:$RUNS/v5_s515/cand_models/policy.npz
    v2_0150=policy:$RUNS/v2/policy_0150.npz
    league_r3=policy:$RUNS/league/r3/policy/policy_latest.npz
    league_r5_exploiter=policy:$RUNS/league/r5/exploiter/policy_latest.npz
    crosshand_final=policy:$RUNS/hu_crosshand_s727/policy/policy_latest.npz
    basebb_0300=policy:$RUNS/hu_basebb_s727/policy/policy_0300.npz
    cfr_bot=agent:cfr_bot
    pop_reg=pop:reg pop_lag=pop:lag pop_overbettor=pop:overbettor pop_nit=pop:nit
    pop_station=pop:station pop_maniac=pop:maniac pop_limper=pop:limper
    ehs_bot=agent:ehs_bot sim_bot=agent:sim_bot exploit_bot=agent:exploit_bot
    sdk_tag=train:sdk_tag tag=train:tag lag=train:lag nit=train:nit maniac=train:maniac
    station=train:station pushfold=train:pushfold sdk_call=train:sdk_call sdk_random=train:sdk_random
    v3_pool_tilted=tilted:$MODELS/policy.npz
)
mkdir -p "$OUT"
for opp in "${OPPONENTS[@]}"; do
    label=${opp%%=*}
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $label "* ]]; then continue; fi
    [ -f "$OUT/$label.json" ] && continue
    if [[ $opp == *=policy:* || $opp == *=tilted:* ]] && [ ! -f "${opp#*:}" ]; then
        echo "[$(date '+%H:%M:%S')] skip $label: missing ${opp#*:}" | tee -a "$OUT/log.txt"
        continue
    fi
    start=$(date +%s)
    $PY sim/match_risk.py --opponents "$opp" --pairs "$PAIRS" "${CFG[@]}" --opponent-stats \
        --workers "$WORKERS" --seed "$SEED" --out "$OUT/$label.json.tmp" > "$OUT/$label.txt" 2>&1
    mv "$OUT/$label.json.tmp" "$OUT/$label.json"
    echo "[$(date '+%H:%M:%S')] $label done in $(( $(date +%s) - start ))s: $(sed -n 2p "$OUT/$label.txt")" \
        | tee -a "$OUT/log.txt"
done
$PY sim/opponent_audit_report.py "$OUT" > /dev/null
