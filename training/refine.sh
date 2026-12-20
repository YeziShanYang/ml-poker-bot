#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Refine one policy: a single long PPO run from START_CKPT, stopped on time, then the
# final policy, the starting policy and the shipped policy are evaluated on fresh,
# identical seeds (see pipeline_lib.sh). sim/league_report.py writes OUT/report.md with
# final minus shipped, start minus shipped and final minus start, and applies the gate
# to final minus shipped. The final weights go to OUT/candidate/policy.npz.
#
# The opponent pool holds the bot's earlier policies and every exploiter trained so far,
# with a pool size large enough that none is dropped as snapshots are added. Field bots
# are drawn less often the more the policy beats them (ppo.py --field-adaptive); the
# floor keeps every bot in the draw.
#
# Run from the repository root; settings come from the environment (defaults below).
# A rerun with the same OUT resumes training from its checkpoint (with a fresh time
# limit) or, once training is done, resumes the confirmation.
set -euo pipefail

PY=${PY:-.venv/bin/python}
OUT=${OUT:-training/runs/refine}
WORKERS=${WORKERS:-8}
RUNS=training/runs
START_CKPT=${START_CKPT:-$RUNS/league/r3/policy/checkpoint.pt}
START_POLICY=${START_POLICY:-$RUNS/league/r3/policy/policy_latest.npz}
TIME_LIMIT_S=${TIME_LIMIT_S:-25000}   # training only; confirmation follows
MAX_ITERS=${MAX_ITERS:-100000}        # normally the time limit ends training first
SNAPSHOT=${SNAPSHOT:-10}
LR=${LR:-0.0003}
SAMPLES=${SAMPLES:-$((96000 / WORKERS))}             # 96 k decisions per iteration, as on 8 workers
TABLES=${TABLES:-$(( (160 * SAMPLES + 6000) / 12000 ))}  # sessions as long as on 8 workers
TORCH_THREADS=${TORCH_THREADS:-$WORKERS}
POOL_SIZE=${POOL_SIZE:-1000}
L=$RUNS/league
POOL=${POOL:-bot/models/policy.npz,$RUNS/v2/policy_0150.npz,$RUNS/v4/policy_latest.npz,$(
    for r in 1 2 3 4 5; do printf '%s,' "$L/r$r/policy/policy_latest.npz"; done
)$RUNS/exploit_v3_60/policy_latest.npz,$RUNS/exploit_v2_150/policy_latest.npz,$RUNS/exploit_v4/policy_latest.npz$(
    for r in 1 2 3 4 5; do printf ',%s' "$L/r$r/exploiter/policy_latest.npz"; done
)}

mkdir -p "$OUT"
source "$(dirname "$0")/pipeline_lib.sh"

for f in $START_CKPT $START_POLICY $(echo "$POOL" | tr ',' ' '); do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

if [ ! -f "$OUT/train.done" ]; then
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "resuming training from $OUT/policy/checkpoint.pt (time limit ${TIME_LIMIT_S}s)"
        init=(--resume "$OUT/policy/checkpoint.pt")   # the checkpoint carries the pool
    else
        log "refining $START_CKPT for up to ${TIME_LIMIT_S}s: workers $WORKERS, samples $SAMPLES, tables $TABLES, lr $LR, pool $(echo "$POOL" | tr ',' '\n' | wc -l | tr -d ' '), adaptive field weights"
        init=(--init-from "$START_CKPT" --pool-init "$POOL")
    fi
    $PY training/ppo.py --out "$OUT/policy" "${init[@]}" --iters $MAX_ITERS --time-limit-s $TIME_LIMIT_S \
        --snapshot $SNAPSHOT --workers $WORKERS --samples $SAMPLES --tables $TABLES \
        --lr $LR --entropy-start 0.005 --entropy-end 0.003 --p-self 0.4 --p-pool 0.4 --pool-size $POOL_SIZE \
        --range-model $RANGE --tilt --field-adaptive --torch-threads $TORCH_THREADS \
        >> "$OUT/policy.out" 2>&1
    touch "$OUT/train.done"
    log "training done: $(tail -n 2 "$OUT/policy.out" | head -n 1 | cut -c1-160)"
fi

mkdir -p "$OUT/candidate"
cp "$OUT/policy/policy_latest.npz" "$OUT/candidate/policy.npz"
reset_confirm "$(cksum < "$OUT/candidate/policy.npz" | cut -d' ' -f1)"
confirm_policy cand "$OUT/candidate/policy.npz" 1
confirm_policy start "$START_POLICY" 1
confirm_policy base "$SHIPPED_POLICY"
log "verdict: $($PY sim/league_report.py refine-report "$OUT") (see $OUT/report.md)"
