#!/bin/bash
# League training. Each round:
#   1. trains a fresh exploiter against the current policy (heads-up, policy frozen);
#   2. measures it against the current policy's full configuration (sim/leaks.py);
#   3. continues the policy against a pool holding every exploiter so far (the newest
#      listed three times, so it is drawn more often), earlier policies, self-play and
#      field bots;
#   4. evaluates the new policy against the rival and field bots (heads-up) and at a
#      six-seat table, paired on the same decks with the starting policy.
# Run from the repository root. Settings come from the environment (defaults below).
# A rerun with the same OUT skips finished steps, so a stopped job can be resubmitted.
# With TIME_BUDGET_S set, no round starts unless the previous round's duration still fits.
set -euo pipefail

PY=${PY:-.venv/bin/python}
OUT=${OUT:-holdem/training/runs/league}
ROUNDS=${ROUNDS:-6}
WORKERS=${WORKERS:-8}
POLICY_ITERS=${POLICY_ITERS:-40}
EXPLOIT_ITERS=${EXPLOIT_ITERS:-40}
SNAPSHOT=${SNAPSHOT:-5}
POLICY_SAMPLES=${POLICY_SAMPLES:-$((96000 / WORKERS))}    # 96 k decisions per iteration, as on 8 workers
EXPLOIT_SAMPLES=${EXPLOIT_SAMPLES:-$((72000 / WORKERS))}  # as the earlier exploiters (6 x 12 k)
# Tables per worker scale with its samples (160 per 12 k), so sessions last as many hands as on 8 workers.
POLICY_TABLES=${POLICY_TABLES:-$(( (160 * POLICY_SAMPLES + 6000) / 12000 ))}
EXPLOIT_TABLES=${EXPLOIT_TABLES:-$(( (160 * EXPLOIT_SAMPLES + 6000) / 12000 ))}
TIME_BUDGET_S=${TIME_BUDGET_S:-0}
EXPLOIT_PAIRS=${EXPLOIT_PAIRS:-12000}
FIELD_PAIRS=${FIELD_PAIRS:-4800}
TABLE_DECKS=${TABLE_DECKS:-1200}
CHUNKS=${CHUNKS:-24}
TORCH_THREADS=${TORCH_THREADS:-$WORKERS}
RUNS=holdem/training/runs
START_CKPT=${START_CKPT:-$RUNS/v3/checkpoint.pt}
START_POLICY=${START_POLICY:-holdem/bot/models/policy.npz}
BASE_POOL=${BASE_POOL:-holdem/bot/models/policy.npz,$RUNS/v2/policy_0150.npz,$RUNS/v4/policy_latest.npz}
EXPLOITERS=${EXPLOITERS:-$RUNS/exploit_v3_60/policy_latest.npz,$RUNS/exploit_v2_150/policy_latest.npz,$RUNS/exploit_v4/policy_latest.npz}
RANGE=holdem/bot/models/range.npz
QUERY=holdem/bot/models/query.npz
FIELD=rival,sdk_tag,tag,lag,maniac,station
TABLE=rival,tag,lag,station,maniac

# Rollout and evaluation workers use NumPy; one BLAS thread each. The learner sets its own.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$SUMMARY"; }

evaluate() {  # name policy
    local name=$1 policy=$2
    $PY holdem/sim/evaluate.py --fixed-work --policy "$policy" --query-ranges $QUERY --opponents $FIELD \
        --hands $FIELD_PAIRS --chunks $CHUNKS --workers $WORKERS --out "$OUT/eval_$name.json" \
        > "$OUT/eval_$name.txt" 2>&1
    $PY holdem/sim/table_eval.py --lineup $TABLE --hands $TABLE_DECKS --chunks $CHUNKS --workers $WORKERS \
        --fixed-work --policy "$policy" --out "$OUT/t6_$name.json" > "$OUT/t6_$name.txt" 2>&1
}

START_TS=$(date +%s)
last_round_s=0
log "league start: rounds $ROUNDS, workers $WORKERS, samples $POLICY_SAMPLES/$EXPLOIT_SAMPLES, tables $POLICY_TABLES/$EXPLOIT_TABLES, from $START_CKPT"
if [ ! -f "$OUT/start.done" ]; then
    evaluate start "$START_POLICY"
    log "start policy: $(tail -n 7 "$OUT/eval_start.txt" | tr '\n' ' ')"
    log "start policy, 6 seats: $(tail -n 1 "$OUT/t6_start.txt")"
    touch "$OUT/start.done"
fi

ckpt=$START_CKPT
policy=$START_POLICY
exploiters=$EXPLOITERS
for r in $(seq 1 "$ROUNDS"); do
    R="$OUT/r$r"
    if [ ! -f "$R/policy.done" ] && [ "$TIME_BUDGET_S" -gt 0 ] && [ "$last_round_s" -gt 0 ] \
            && [ $(( $(date +%s) - START_TS + last_round_s )) -gt "$TIME_BUDGET_S" ]; then
        log "stopping before round $r: the last round took ${last_round_s}s and the budget would run out"
        break
    fi
    round_start=$(date +%s)
    mkdir -p "$R"
    ex="$R/exploiter/policy_latest.npz"
    if [ ! -f "$R/exploiter.done" ]; then
        rm -rf "$R/exploiter"
        log "round $r: training exploiter against $policy"
        $PY holdem/training/ppo.py --out "$R/exploiter" --init-from "$ckpt" --frozen-opponents "$policy" \
            --iters $EXPLOIT_ITERS --snapshot $SNAPSHOT --workers $WORKERS --samples $EXPLOIT_SAMPLES --tables $EXPLOIT_TABLES \
            --lr 0.0002 --entropy-start 0.005 --entropy-end 0.002 --p-self 0 --p-pool 1 --p-heads-up 1 \
            --range-model $RANGE --torch-threads $TORCH_THREADS --seed $((100 + r)) > "$R/exploiter.out" 2>&1
        touch "$R/exploiter.done"
    fi
    if [ ! -f "$R/measure.done" ]; then
        $PY holdem/sim/leaks.py --policy "$policy" --opponent "$ex" --hands $EXPLOIT_PAIRS --workers $WORKERS \
            > "$R/leaks_exploiter.txt" 2>&1
        log "round $r: exploiter vs current policy (policy's view): $(head -n 1 "$R/leaks_exploiter.txt")"
        touch "$R/measure.done"
    fi
    exploiters="$exploiters,$ex"
    if [ ! -f "$R/policy.done" ]; then
        rm -rf "$R/policy"
        log "round $r: training policy against $(echo "$exploiters" | tr ',' '\n' | wc -l | tr -d ' ') exploiters"
        $PY holdem/training/ppo.py --out "$R/policy" --init-from "$ckpt" --iters $POLICY_ITERS \
            --snapshot $SNAPSHOT --workers $WORKERS --samples $POLICY_SAMPLES --tables $POLICY_TABLES \
            --lr 0.0003 --lr-end 0.0001 --entropy-start 0.005 --entropy-end 0.003 \
            --p-self 0.4 --p-pool 0.4 --pool-size 40 --range-model $RANGE --tilt \
            --pool-init "$BASE_POOL,$exploiters,$ex,$ex" --torch-threads $TORCH_THREADS --seed $((200 + r)) \
            > "$R/policy.out" 2>&1
        evaluate "r$r" "$R/policy/policy_latest.npz"
        log "round $r policy: $(tail -n 7 "$OUT/eval_r$r.txt" | tr '\n' ' ')"
        log "round $r policy, paired with start: $($PY holdem/sim/evaluate.py --compare "$OUT/eval_r$r.json" "$OUT/eval_start.json" | tr '\n' ' ')"
        log "round $r policy, 6 seats: $(tail -n 1 "$OUT/t6_r$r.txt") | paired with start: $($PY holdem/sim/table_eval.py --compare "$OUT/t6_r$r.json" "$OUT/t6_start.json")"
        touch "$R/policy.done"
        last_round_s=$(( $(date +%s) - round_start ))
    fi
    ckpt="$R/policy/checkpoint.pt"
    policy="$R/policy/policy_latest.npz"
done
log "league done"
