#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# 6-max opponent model (v7's public trunk for the 6-max model; PLAN.md, the read check on
# real 6-max hands): one run that
#   1. turns the recorded card-revealed 6-max tables into real-data rows (chipzen_real.py --format 6max);
#   2. generates simulated tables of three to six players (the v6 6-max training mix) and a held-out set
#      (the rival and the Chipzen-like 6-max bots);
#   3. trains the opponent model (mean pooling, auxiliary loss on the population bots' parameters) in two
#      stages, simulated then simulated plus real, and evaluates it against the shipped 6-max range model
#      with its calibrator on test sessions, held-out opponents, held-out real bots and later matches of
#      known bots -> report.txt; exports opponent.npz.
# Every step skips work whose output exists, so a rerun resumes. Run from the repository root.
set -u
OUT=${OUT:-training/runs/opp6}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
DECISIONS=${DECISIONS:-500000}
HELDOUT=${HELDOUT:-60000}
SEED=${SEED:-6600}
REAL_SEED=${REAL_SEED:-6600}
REAL_HOLDOUT_BOTS=${REAL_HOLDOUT_BOTS:-6}
T0=${T0:-$(date +%s)}
DEADLINE_A=${DEADLINE_A:-$((T0 + 10800))}   # stage A starts no epoch it cannot finish by 3 h
DEADLINE_B=${DEADLINE_B:-$((T0 + 18000))}   # stage B by 5 h; evaluation follows
EPOCHS_A=${EPOCHS_A:-40}
EPOCHS_B=${EPOCHS_B:-16}
PASSES=${PASSES:-0.5}
PATIENCE=${PATIENCE:-3}
AUX=${AUX:-1.0}
THREADS=${THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
REAL_DIR=${REAL_DIR:-training/runs/chipzen_top_cards}
DEVICE=${DEVICE:-cpu}
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/progress.txt"; }
cat > "$OUT/notes.txt" <<EOF
6-max opponent model: seed $SEED, real-data split seed $REAL_SEED ($REAL_HOLDOUT_BOTS whole bots held out, and each
remaining bot's latest 20% of matches). Simulated decisions $DECISIONS (v6 6-max training mix: tables of three to six,
70% of six, sessions end at two players), held-out $HELDOUT (the rival and the Chipzen-like 6-max bots). Recorded
6-max tables with every hole card; two-player hands skipped. Mean pooling, auxiliary loss weight $AUX (population
bots' parameters; no counterfactual replies at 6-max). Epochs of $PASSES passes; stage A at most $EPOCHS_A epochs,
stage B at most $EPOCHS_B, patience $PATIENCE; $THREADS torch threads on $DEVICE.
EOF

# 1. recorded tables
if [ ! -s "$OUT/real.npz" ]; then
    log "parsing recorded 6-max tables"
    $PY -I training/chipzen_real.py "$REAL_DIR" "$OUT/real.npz" --workers "$WORKERS" --format 6max \
        ${REAL_MAX_MATCHES:+--max-matches "$REAL_MAX_MATCHES"} > "$OUT/real.log" 2>&1 \
        || { log "chipzen_real failed"; exit 1; }
fi
# 2. simulated tables
if [ ! -s "$OUT/data_train.npz" ] || [ ! -s "$OUT/data_heldout.npz" ]; then
    log "generating simulated 6-max data"
    $PY training/train_opponent.py --format 6max --out "$OUT" --decisions "$DECISIONS" \
        --heldout-decisions "$HELDOUT" --workers "$WORKERS" --chunks 1 --seed "$SEED" --generate-only \
        > "$OUT/gen.log" 2>&1 || { log "generation failed"; exit 1; }
fi
log "data ready: $(grep -h 'data:' "$OUT/gen.log" | tr '\n' ' ')"
# 3. train and evaluate
if [ ! -s "$OUT/report.txt" ]; then
    log "training"
    $PY training/train_opponent.py --format 6max --out "$OUT" --data "$OUT/data_train.npz" \
        --heldout-data "$OUT/data_heldout.npz" --real "$OUT/real.npz" --real-holdout-bots "$REAL_HOLDOUT_BOTS" \
        --pool mean --aux-weight "$AUX" --epochs "$EPOCHS_A" --stage-b-epochs "$EPOCHS_B" --passes "$PASSES" \
        --patience "$PATIENCE" --deadline-a "$DEADLINE_A" --deadline-b "$DEADLINE_B" --seed "$SEED" \
        --real-seed "$REAL_SEED" --reuse-stage-a --reuse-stage-b --torch-threads "$THREADS" --device "$DEVICE" \
        > "$OUT/train.log" 2>&1 || { log "training failed"; exit 1; }
fi
log "done: $(grep -h "rows with both players' cards known" "$OUT/report.txt" | tr -s ' ' | tr '\n' ' ')"
