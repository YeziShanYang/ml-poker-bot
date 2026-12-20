#!/usr/bin/env bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Train cfr_bot blueprints at several stack depths, then compare the bot that plays them
# (cfr_bot) with the bot that plays only the original 100 bb blueprint (cfr_bot100).
#
# Run from the repository root, for example inside a Slurm job:
#
#   DEPTHS="10 15 25 40 60" HOURS=3 WORKERS=5 PARALLEL=3 BATCH=4096 PAIRS=400 \
#   MAIN_HOURS=8 MAIN_WORKERS=12 MAIN_BATCH=8192 \
#   SCRATCH=/tmp/$USER/cfr OUT=runs/cfr_depths bash field/train_depths.sh
#
# Steps:
#   1. Build the card pool once (unless POOL already exists, with its .buckets.npz next to
#      it), so every depth uses the same buckets. The pool blueprint.npz was trained on keeps
#      the buckets identical to it, and is needed to resume its checkpoint (MAIN_CKPT).
#   2. Train each depth in DEPTHS (whole big blinds) for HOURS, or ITERS iterations, with
#      WORKERS worker processes and BATCH deals per worker per iteration, PARALLEL depths at
#      a time, writing $OUT/cfr_data/blueprint_s<bb>.npz. With MAIN_HOURS > 0 the 100 bb
#      blueprint trains at the same time (MAIN_WORKERS, MAIN_BATCH; resumed from MAIN_CKPT
#      if given) and is written to $OUT/cfr_data/blueprint.npz. Otherwise
#      field/cfr_data/blueprint.npz is copied there.
#   3. Measure short-stack preflop play (sim/cfr_shortstack.py) for cfr_bot100 and cfr_bot.
#   4. Play cfr_bot against cfr_bot100 in duplicate freezeouts (sim/match_risk.py, PAIRS
#      pairs from seed base SEED, blinds on Chipzen's levels unless LEVELS=fixed).
#
# cfr_bot reads $OUT/cfr_data. cfr_bot100 reads OLD_DATA (default field/cfr_data),
# so it stays the bot as it was before this run even when the 100 bb blueprint is
# retrained. Checkpoints go to $SCRATCH and are copied to $OUT/ckpt at the end.
# Every process count here is per job: worker processes plus one coordinating process
# per training, and H2H_WORKERS games at a time.

set -euo pipefail

PY=${PY:-.venv/bin/python}
DEPTHS=${DEPTHS-"15 25 40 60"}  # set to "" to train no depths (only the 100 bb blueprint)
HOURS=${HOURS:-1}
ITERS=${ITERS:-0}
WORKERS=${WORKERS:-4}
PARALLEL=${PARALLEL:-1}
BATCH=${BATCH:-2048}
BUCKETS=${BUCKETS:-128}
SAVE_EVERY=${SAVE_EVERY:-200}
SCRATCH=${SCRATCH:-${TMPDIR:-/tmp}/cfr_depths}
OUT=${OUT:-runs/cfr_depths}
POOL=${POOL:-$SCRATCH/pool.npz}
POOL_FLOPS=${POOL_FLOPS:-4000}
MAIN_HOURS=${MAIN_HOURS:-0}
MAIN_WORKERS=${MAIN_WORKERS:-$WORKERS}
MAIN_BATCH=${MAIN_BATCH:-$BATCH}
MAIN_CKPT=${MAIN_CKPT:-}
OLD_DATA=${OLD_DATA:-$PWD/field/cfr_data}
MEASURE_DEPTHS=${MEASURE_DEPTHS:-"10,15,20,30"}
PAIRS=${PAIRS:-200}
SEED=${SEED:-33400}
LEVELS=${LEVELS:-chipzen}
H2H_WORKERS=${H2H_WORKERS:-$WORKERS}

if [ ! -f field/cfr_train.py ]; then
    echo "run from the repository root" >&2
    exit 1
fi
if [ ! -f "$OLD_DATA/blueprint.npz" ]; then
    echo "missing $OLD_DATA/blueprint.npz (the 100 bb blueprint)" >&2
    exit 1
fi
# one thread per process: the trainer and match_risk already run one process per core
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

DATA="$OUT/cfr_data"
mkdir -p "$SCRATCH" "$DATA" "$OUT/ckpt"
echo "depths: $DEPTHS  hours: $HOURS  iters: $ITERS  workers: $WORKERS  batch: $BATCH  parallel: $PARALLEL"
echo "main: $MAIN_HOURS h, $MAIN_WORKERS workers, batch $MAIN_BATCH  resume: ${MAIN_CKPT:-no}"
echo "scratch: $SCRATCH  out: $OUT  pool: $POOL"

train() {  # train <stack> <budget flag> <budget> <workers> <batch> <out> <ckpt> <log> [extra args]
    local stack=$1 flag=$2 budget=$3 workers=$4 batch=$5 out=$6 ckpt=$7 log=$8
    shift 8
    "$PY" field/cfr_train.py --stack "$stack" "$flag" "$budget" --workers "$workers" --batch "$batch" \
        --buckets "$BUCKETS" --pool "$POOL" --ckpt "$ckpt" --out "$out" --save-every "$SAVE_EVERY" "$@" \
        > "$log" 2>&1
    echo "trained $stack bb: $(tail -n 1 "$log")"
}

# 1. card pool (and its buckets, next to it), built once before any parallel training
if [ ! -f "$POOL" ]; then
    echo "building the card pool ($POOL_FLOPS flops)"
    "$PY" field/cfr_train.py --hours 0 --workers 1 --buckets "$BUCKETS" --pool "$POOL" \
        --pool-flops "$POOL_FLOPS" --ckpt "$SCRATCH/pool_build_ckpt.npz" --out "$SCRATCH/pool_build_bp.npz" \
        > "$OUT/pool.log" 2>&1
fi

# 2. blueprints: the 100 bb one (if asked) runs alongside the depths
main_pid=""
if awk "BEGIN { exit !($MAIN_HOURS > 0) }"; then
    extra=()
    if [ -n "$MAIN_CKPT" ]; then
        cp "$MAIN_CKPT" "$SCRATCH/ckpt_main.npz"
        extra=(--resume)
    fi
    train 100 --hours "$MAIN_HOURS" "$MAIN_WORKERS" "$MAIN_BATCH" "$DATA/blueprint.npz" "$SCRATCH/ckpt_main.npz" \
        "$OUT/train_main.log" "${extra[@]+"${extra[@]}"}" &
    main_pid=$!
else
    cp "$OLD_DATA/blueprint.npz" "$DATA/blueprint.npz"
fi

flag=--hours
budget=$HOURS
if [ "$ITERS" -gt 0 ]; then flag=--iters; budget=$ITERS; fi
pids=()
for d in $DEPTHS; do
    tag=$(printf "s%03d" "$d")
    train "$d" "$flag" "$budget" "$WORKERS" "$BATCH" "$DATA/blueprint_$tag.npz" "$SCRATCH/ckpt_$tag.npz" \
        "$OUT/train_$tag.log" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$PARALLEL" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
done
for p in "${pids[@]+"${pids[@]}"}" $main_pid; do wait "$p"; done
cp "$SCRATCH"/ckpt_*.npz "$OUT/ckpt/" 2>/dev/null || true
cp "${POOL%.npz}.buckets.npz" "$OUT/ckpt/" 2>/dev/null || true

# 3. short-stack preflop play, old and new
export CFR_BOT_DATA="$DATA" CFR_BOT100_DATA="$OLD_DATA"
"$PY" sim/cfr_shortstack.py --bot cfr_bot100 --depths "$MEASURE_DEPTHS" \
    --out "$OUT/shortstack_old.json" > "$OUT/shortstack_old.log" 2>&1
"$PY" sim/cfr_shortstack.py --bot cfr_bot --depths "$MEASURE_DEPTHS" \
    --out "$OUT/shortstack_new.json" > "$OUT/shortstack_new.log" 2>&1
tail -n 6 "$OUT/shortstack_old.log" "$OUT/shortstack_new.log"

# 4. head to head
if [ "$PAIRS" -gt 0 ]; then
    "$PY" sim/match_risk.py --hero x:cfr_bot --opponents x:cfr_bot100 --levels "$LEVELS" \
        --pairs "$PAIRS" --seed "$SEED" --workers "$H2H_WORKERS" --out "$OUT/h2h.json" > "$OUT/h2h.log" 2>&1
    head -n 4 "$OUT/h2h.log"
fi
echo "done: $OUT"
