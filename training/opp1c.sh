#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Opponent model phase 1c (PLAN.md, opponent model redesign): one run that
#   1. turns the recorded card-revealed Chipzen matches into real-data rows (chipzen_real.py);
#   2. generates simulated heads-up data in long sessions (150-450 hands, starting stacks restored
#      after a bust, 30% Chipzen freezeouts) with counterfactual replies, mixed population bots and
#      the depth CFR blueprints, plus a held-out set (rival and the styled CFR bots) and the
#      paired-opponent data;
#   3. trains two variants on the same data, each in two stages (simulated, then simulated plus
#      real), both with the auxiliary loss that predicts the opponent's parameters and fold rate
#      by bet size from the state:
#        M  mean of the earlier hands' vectors (as phase 1b)
#        T  attention over the earlier hands' vectors with a query from the current situation, no
#           order or recency, with per-head evidence and log(1 + n)
#   4. evaluates M, T, the phase 1b model and both stage-A models side by side
#      (opponent_compare.py) and writes report.txt with a summary.
# Every step skips work whose output exists, so a rerun resumes. Run from the repository root.
set -u
OUT=${OUT:-training/runs/opp1c}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
DECISIONS=${DECISIONS:-1000000}
HELDOUT=${HELDOUT:-60000}
PAIRS_DECISIONS=${PAIRS_DECISIONS:-20000}
SEED=${SEED:-4300}
REAL_SEED=${REAL_SEED:-4200}                # the real-data split phase 1b used, so all models hold out the same bots
T0=${T0:-$(date +%s)}
DEADLINE_A=${DEADLINE_A:-$((T0 + 15600))}   # stage A starts no epoch it cannot finish by 4 h 20 m
DEADLINE_B=${DEADLINE_B:-$((T0 + 27000))}   # stage B by 7 h 30 m; evaluation follows
EPOCHS_A=${EPOCHS_A:-40}
EPOCHS_B=${EPOCHS_B:-16}
PASSES=${PASSES:-0.5}                       # half a pass over the training rows per epoch
PATIENCE=${PATIENCE:-3}
AUX=${AUX:-1.0}
TRAIN_THREADS=${TRAIN_THREADS:-$(( CPUS / 4 > 0 ? CPUS / 4 : 1 ))}   # two trainings: half the CPUs
EVAL_THREADS=${EVAL_THREADS:-$(( CPUS / 5 > 0 ? CPUS / 5 : 1 ))}     # five evaluations at once
REAL_DIR=${REAL_DIR:-training/runs/chipzen_top_cards}
OLD_MODEL=${OLD_MODEL:-training/runs/opponent_v2/stage_b.pt}
DEVICE=${DEVICE:-cpu}
mkdir -p "$OUT/compare" "$OUT/M" "$OUT/T"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/progress.txt"; }
cat > "$OUT/notes.txt" <<EOF
seed $SEED, real-data split seed $REAL_SEED (the held-out bots of phase 1b); simulated decisions $DECISIONS (long sessions 150-450 hands, rebuy, 30% freezeouts, 24 tables
per worker), held-out $HELDOUT, paired data $PAIRS_DECISIONS per opponent.
auxiliary loss weight $AUX: mean squared error on a population bot's 19 parameters scaled to [0, 1] by their
range over all archetypes (rows of other bots masked), plus the fold rate to each of our five bet sizes from
the counterfactual replies over the opponent's whole session (groups with at least 3 replies per size).
epochs of $PASSES passes; stage A at most $EPOCHS_A epochs (deadline $(date -d @$DEADLINE_A '+%H:%M' 2>/dev/null || echo $DEADLINE_A)),
stage B at most $EPOCHS_B (deadline $(date -d @$DEADLINE_B '+%H:%M' 2>/dev/null || echo $DEADLINE_B)), patience $PATIENCE;
learning rate 3e-4, stage B half. Both variants train at once with $TRAIN_THREADS torch threads each on $DEVICE.
1b: the phase 1b model (mean pooling, no auxiliary loss), evaluated on the same rows.
EOF

# 1. recorded matches
if [ ! -s "$OUT/real.npz" ]; then
    log "parsing recorded matches"
    $PY -I training/chipzen_real.py "$REAL_DIR" "$OUT/real.npz" --workers "$WORKERS" \
        ${REAL_MAX_MATCHES:+--max-matches "$REAL_MAX_MATCHES"} > "$OUT/real.log" 2>&1 \
        || { log "chipzen_real failed"; exit 1; }
fi
# 2. simulated data
if [ ! -s "$OUT/data_train.npz" ] || [ ! -s "$OUT/data_heldout.npz" ]; then
    log "generating simulated data"
    $PY training/train_opponent.py --out "$OUT" --mix long --decisions "$DECISIONS" \
        --heldout-decisions "$HELDOUT" --workers "$WORKERS" --chunks 1 --seed "$SEED" --generate-only \
        > "$OUT/gen.log" 2>&1 || { log "generation failed"; exit 1; }
fi
if [ ! -s "$OUT/eval_sim.npz" ]; then
    $PY training/opponent_compare.py prepare --data "$OUT/data_train.npz" --out "$OUT/eval_sim.npz" \
        --seed "$SEED" >> "$OUT/gen.log" 2>&1 || { log "prepare failed"; exit 1; }
fi
log "data ready: $(tail -n 3 "$OUT/gen.log" | tr '\n' ' ')"

# 3. both variants train at once; the paired data and the baselines meanwhile
train() {  # name pool
    local name=$1 pool=$2
    [ -s "$OUT/$name/stage_b.pt" ] && return 0
    $PY training/train_opponent.py --out "$OUT/$name" --data "$OUT/data_train.npz" \
        --heldout-data "$OUT/data_heldout.npz" --real "$OUT/real.npz" --pool "$pool" --aux-weight "$AUX" \
        --epochs "$EPOCHS_A" --stage-b-epochs "$EPOCHS_B" --passes "$PASSES" --patience "$PATIENCE" \
        --deadline-a "$DEADLINE_A" --deadline-b "$DEADLINE_B" --seed "$SEED" --real-seed "$REAL_SEED" --train-only \
        --reuse-stage-a --reuse-stage-b --torch-threads "$TRAIN_THREADS" --device "$DEVICE" \
        > "$OUT/$name/train.log" 2>&1
}
train M mean & PID_M=$!
train T attn & PID_T=$!
(
    if [ ! -s "$OUT/pairs_data.npz" ]; then
        $PY training/opponent_compare.py pairs --out "$OUT/pairs_data.npz" --decisions "$PAIRS_DECISIONS" \
            > "$OUT/pairs.log" 2>&1
    fi
    if [ ! -s "$OUT/compare/baselines.npz" ]; then
        $PY training/opponent_compare.py baselines --sim "$OUT/eval_sim.npz" --heldout "$OUT/data_heldout.npz" \
            --real "$OUT/real.npz" --seed "$SEED" --real-seed "$REAL_SEED" --torch-threads 2 \
            --out "$OUT/compare/baselines.npz" \
            > "$OUT/compare/baselines.log" 2>&1
    fi
) & PID_B=$!
wait $PID_M; log "M trained (exit $?)"
wait $PID_T; log "T trained (exit $?)"
wait $PID_B; log "paired data and baselines (exit $?)"

# 4. evaluation
evaluate() {  # name weights pool aux(0/1) light(0/1)
    local name=$1 w=$2 pool=$3 aux=$4 light=$5
    [ -s "$OUT/compare/$name.json" ] && return 0
    [ -s "$w" ] || { log "no weights for $name ($w)"; return 0; }
    local flags=()
    [ "$aux" = 1 ] && flags+=(--aux)
    [ "$light" = 1 ] && flags+=(--light)
    $PY training/opponent_compare.py eval --name "$name" --weights "$w" --pool "$pool" \
        --sim "$OUT/eval_sim.npz" --heldout "$OUT/data_heldout.npz" --real "$OUT/real.npz" \
        --pairs "$OUT/pairs_data.npz" --baselines "$OUT/compare/baselines.npz" --seed "$SEED" --real-seed "$REAL_SEED" \
        --torch-threads "$EVAL_THREADS" --device "$DEVICE" --out "$OUT/compare/$name.json" \
        ${flags[@]+"${flags[@]}"} > "$OUT/compare/$name.log" 2>&1
}
log "evaluating"
evaluate M "$OUT/M/stage_b.pt" mean 1 0 &
evaluate T "$OUT/T/stage_b.pt" attn 1 0 &
evaluate 1b "$OLD_MODEL" mean 0 0 &
evaluate M_stageA "$OUT/M/stage_a.pt" mean 1 1 &
evaluate T_stageA "$OUT/T/stage_a.pt" attn 1 1 &
wait
log "writing the report"
$PY training/opponent_compare.py report --notes "$OUT/notes.txt" --out "$OUT/report.txt" \
    --inputs "$OUT/compare/M.json" "$OUT/compare/T.json" "$OUT/compare/1b.json" \
    "$OUT/compare/M_stageA.json" "$OUT/compare/T_stageA.json" > "$OUT/compare/report.log" 2>&1
log "done"
