#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# League training with automatic selection, confirmation and a ship gate. Each round:
#   1. trains a fresh exploiter against the current policy (heads-up, policy frozen);
#   2. measures it against the policy alone, as it was trained, and against the full
#      configuration with the river solver (sim/leaks.py);
#   3. continues the policy against a pool holding every exploiter so far (the newest
#      listed three times, so it is drawn more often), earlier policies, self-play and
#      field bots, drawn less often the more the policy beats them (ppo.py
#      --field-adaptive; the floor keeps every bot in the draw);
#   4. evaluates the new policy against the rival and five weak field bots (heads-up)
#      and at a six-seat table, paired on the same decks with the starting policy.
# After the rounds, sim/league_report.py picks the candidate round, the candidate and
# the shipped policy are re-evaluated on fresh seeds (confirm/, see pipeline_lib.sh), the
# gate is applied and OUT/report.md is written; the candidate's weights go to
# OUT/candidate/policy.npz.
#
# Run from the repository root. Settings come from the environment (defaults below).
# A rerun with the same OUT skips finished steps, so a stopped job can be resubmitted.
# CONFIRM_ONLY=1 skips training and runs selection, confirmation and the report for an
# existing OUT. With TIME_BUDGET_S set, no round starts unless the previous round's
# duration still fits in TIME_BUDGET_S - CONFIRM_RESERVE_S.
set -euo pipefail

PY=${PY:-.venv/bin/python}
OUT=${OUT:-training/runs/league}
ROUNDS=${ROUNDS:-6}
WORKERS=${WORKERS:-8}
POLICY_ITERS=${POLICY_ITERS:-40}
EXPLOIT_ITERS=${EXPLOIT_ITERS:-40}
SNAPSHOT=${SNAPSHOT:-5}
LR=${LR:-0.0003}            # policy rounds; constant unless LR_END differs
LR_END=${LR_END:-$LR}
POLICY_SAMPLES=${POLICY_SAMPLES:-$((96000 / WORKERS))}    # 96 k decisions per iteration, as on 8 workers
EXPLOIT_SAMPLES=${EXPLOIT_SAMPLES:-$((72000 / WORKERS))}  # as the earlier exploiters (6 x 12 k)
# Tables per worker scale with its samples (160 per 12 k), so sessions last as many hands as on 8 workers.
POLICY_TABLES=${POLICY_TABLES:-$(( (160 * POLICY_SAMPLES + 6000) / 12000 ))}
EXPLOIT_TABLES=${EXPLOIT_TABLES:-$(( (160 * EXPLOIT_SAMPLES + 6000) / 12000 ))}
TIME_BUDGET_S=${TIME_BUDGET_S:-0}
CONFIRM=${CONFIRM:-1}
CONFIRM_ONLY=${CONFIRM_ONLY:-0}
CONFIRM_RESERVE_S=${CONFIRM_RESERVE_S:-0}
EXPLOIT_PAIRS=${EXPLOIT_PAIRS:-12000}
FIELD_PAIRS=${FIELD_PAIRS:-4800}
TABLE_DECKS=${TABLE_DECKS:-1200}
CHUNKS=${CHUNKS:-24}
TORCH_THREADS=${TORCH_THREADS:-$WORKERS}
RUNS=training/runs
START_CKPT=${START_CKPT:-$RUNS/v3/checkpoint.pt}
START_POLICY=${START_POLICY:-bot/models/policy.npz}
BASE_POOL=${BASE_POOL:-bot/models/policy.npz,$RUNS/v2/policy_0150.npz,$RUNS/v4/policy_latest.npz}
EXPLOITERS=${EXPLOITERS:-$RUNS/exploit_v3_60/policy_latest.npz,$RUNS/exploit_v2_150/policy_latest.npz,$RUNS/exploit_v4/policy_latest.npz}
FIELD=rival,sdk_tag,tag,lag,maniac,station
mkdir -p "$OUT"
source "$(dirname "$0")/pipeline_lib.sh"

evaluate() {  # name policy
    local name=$1 policy=$2
    $PY sim/evaluate.py --fixed-work --policy "$policy" --query-ranges $QUERY --opponents $FIELD \
        --hands $FIELD_PAIRS --chunks $CHUNKS --workers $WORKERS --out "$OUT/eval_$name.json" \
        > "$OUT/eval_$name.txt" 2>&1
    $PY sim/table_eval.py --lineup $WEAK_TABLE --hands $TABLE_DECKS --chunks $CHUNKS --workers $WORKERS \
        --fixed-work --policy "$policy" --out "$OUT/t6_$name.json" > "$OUT/t6_$name.txt" 2>&1
}

select_and_confirm() {
    local cand_round
    cand_round=$($PY sim/league_report.py select "$OUT")
    mkdir -p "$OUT/candidate"
    echo "$cand_round" > "$OUT/candidate/round.txt"
    cp "$OUT/r$cand_round/policy/policy_latest.npz" "$OUT/candidate/policy.npz"
    reset_confirm "$(cksum < "$OUT/candidate/policy.npz" | cut -d' ' -f1)"
    log "candidate: round $cand_round; confirming it and the shipped policy on fresh seeds"
    confirm_policy cand "$OUT/candidate/policy.npz" 1
    confirm_policy base "$SHIPPED_POLICY"
    log "verdict: $($PY sim/league_report.py report "$OUT") (see $OUT/report.md)"
}

if [ "$CONFIRM_ONLY" = 1 ]; then
    select_and_confirm
    exit 0
fi

START_TS=$(date +%s)
ROUND_BUDGET_S=$(( TIME_BUDGET_S > 0 ? TIME_BUDGET_S - CONFIRM_RESERVE_S : 0 ))
last_round_s=0
log "league start: rounds $ROUNDS, workers $WORKERS, samples $POLICY_SAMPLES/$EXPLOIT_SAMPLES, tables $POLICY_TABLES/$EXPLOIT_TABLES, lr $LR to $LR_END, adaptive field weights, from $START_CKPT"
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
    if [ ! -f "$R/policy.done" ] && [ "$ROUND_BUDGET_S" -gt 0 ] && [ "$last_round_s" -gt 0 ] \
            && [ $(( $(date +%s) - START_TS + last_round_s )) -gt "$ROUND_BUDGET_S" ]; then
        log "stopping before round $r: the last round took ${last_round_s}s and the budget would run out"
        break
    fi
    round_start=$(date +%s)
    mkdir -p "$R"
    ex="$R/exploiter/policy_latest.npz"
    if [ ! -f "$R/exploiter.done" ]; then
        rm -rf "$R/exploiter"
        log "round $r: training exploiter against $policy"
        $PY training/ppo.py --out "$R/exploiter" --init-from "$ckpt" --frozen-opponents "$policy" \
            --iters $EXPLOIT_ITERS --snapshot $SNAPSHOT --workers $WORKERS --samples $EXPLOIT_SAMPLES --tables $EXPLOIT_TABLES \
            --lr 0.0002 --entropy-start 0.005 --entropy-end 0.002 --p-self 0 --p-pool 1 --p-heads-up 1 \
            --range-model $RANGE --torch-threads $TORCH_THREADS --seed $((100 + r)) > "$R/exploiter.out" 2>&1
        touch "$R/exploiter.done"
    fi
    if [ ! -f "$R/measure.done" ]; then
        $PY sim/leaks.py --no-solver --policy "$policy" --opponent "$ex" --hands $EXPLOIT_PAIRS \
            --workers $WORKERS > "$R/leaks_exploiter_policy.txt" 2>&1
        $PY sim/leaks.py --policy "$policy" --opponent "$ex" --hands $EXPLOIT_PAIRS --workers $WORKERS \
            > "$R/leaks_exploiter.txt" 2>&1
        log "round $r: exploiter vs current policy alone (policy's view): $(head -n 1 "$R/leaks_exploiter_policy.txt")"
        log "round $r: exploiter vs full configuration (policy's view): $(head -n 1 "$R/leaks_exploiter.txt")"
        touch "$R/measure.done"
    fi
    exploiters="$exploiters,$ex"
    if [ ! -f "$R/policy.done" ]; then
        rm -rf "$R/policy"
        log "round $r: training policy against $(echo "$exploiters" | tr ',' '\n' | wc -l | tr -d ' ') exploiters"
        $PY training/ppo.py --out "$R/policy" --init-from "$ckpt" --iters $POLICY_ITERS \
            --snapshot $SNAPSHOT --workers $WORKERS --samples $POLICY_SAMPLES --tables $POLICY_TABLES \
            --lr $LR --lr-end $LR_END --entropy-start 0.005 --entropy-end 0.003 \
            --p-self 0.4 --p-pool 0.4 --pool-size 40 --range-model $RANGE --tilt --field-adaptive \
            --pool-init "$BASE_POOL,$exploiters,$ex,$ex" --torch-threads $TORCH_THREADS --seed $((200 + r)) \
            > "$R/policy.out" 2>&1
        evaluate "r$r" "$R/policy/policy_latest.npz"
        log "round $r policy: $(tail -n 7 "$OUT/eval_r$r.txt" | tr '\n' ' ')"
        log "round $r policy, paired with start: $($PY sim/evaluate.py --compare "$OUT/eval_r$r.json" "$OUT/eval_start.json" | tr '\n' ' ')"
        log "round $r policy, 6 seats: $(tail -n 1 "$OUT/t6_r$r.txt") | paired with start: $($PY sim/table_eval.py --compare "$OUT/t6_r$r.json" "$OUT/t6_start.json")"
        touch "$R/policy.done"
        last_round_s=$(( $(date +%s) - round_start ))
    fi
    ckpt="$R/policy/checkpoint.pt"
    policy="$R/policy/policy_latest.npz"
done
log "league done"
if [ "$CONFIRM" = 1 ]; then
    select_and_confirm
fi
