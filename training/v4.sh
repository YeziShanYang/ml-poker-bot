#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# One run that trains and evaluates a candidate with the 2x pot size, deep stacks and a
# real-player opponent, against the shipped policy. Each stage writes OUT/<stage>.done,
# so a rerun (or a requeued job) resumes where it stopped. Nothing is shipped; the
# candidate's models are in OUT/cand_models and the verdict in OUT/report.md.
#
#   0. predictor: the weighted PHH predictor (train_predictor.py), unless it exists
#   1. phh_bot:   export it for NumPy play and measure its frequencies (phh_bot.py)
#   2. phh_range: range-model rows from real hands (phh_data.py --range-rows)
#   3. range:     range model on self-play plus real hands (train_range.py); kept only if
#                 its self-play test loss is within RANGE_MARGIN of the shipped model's
#   4. policy:    PPO from the shipped weights with seven actions, the privileged critic,
#                 deep-stack sessions, past iterations, adaptive rule bots and the PHH bot
#   5. cand:      the candidate's model directory
#   6. eval:      heads-up and 6-seat freezeouts, rival and PHH-bot cash, both policies
#                 in the shipped configuration on identical seeds
#   7. report:    OUT/report.md (sim/v4_report.py)
#
#   OUT=training/runs/v4_sizing bash training/v4.sh
set -euo pipefail
OUT=${OUT:-training/runs/v4_sizing}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}  # FarmShare CPUs are hyperthreads
RUNS=training/runs
MODELS=bot/models
ZIP=${ZIP:-$HOME/poker/data/poker-hand-histories.zip}
SHARDS=${SHARDS:-$RUNS/phh/shards}
PREDICTOR=${PREDICTOR:-$RUNS/phh/predictor_w}
PRED_EPOCHS=${PRED_EPOCHS:-6}
STATS_HANDS=${STATS_HANDS:-3000}
KEEP_RANGE=${KEEP_RANGE:-0.05}
RANGE_LIMIT_FILES=${RANGE_LIMIT_FILES:-0}
RANGE_DECISIONS=${RANGE_DECISIONS:-900000}
RANGE_EPOCHS=${RANGE_EPOCHS:-6}
RANGE_MARGIN=${RANGE_MARGIN:-0.02}
PHH_SHARE_RANGE=${PHH_SHARE_RANGE:-0.25}
PPO_SECONDS=${PPO_SECONDS:-79200}  # 22 h, leaving margin under the 2-day job limit
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
DEEP=${DEEP:-0.6}
PHH_SHARE=${PHH_SHARE:-0.35}
HU_SCALE=${HU_SCALE:-1}          # multiplies match_risk.DEFAULT_PAIRS; the PHH bot gets 200 * HU_SCALE pairs
T6_MATCHES=${T6_MATCHES:-2000}
T6P_MATCHES=${T6P_MATCHES:-1000}
RIVAL_HANDS=${RIVAL_HANDS:-6000}
PHH_HANDS=${PHH_HANDS:-4000}
CHUNKS=${CHUNKS:-32}
EVAL_SEED=${EVAL_SEED:-4200}
POOL_FILES=${POOL_FILES:-$MODELS/policy.npz $RUNS/v2/policy_0150.npz $RUNS/v4/policy_latest.npz $RUNS/refine/policy/policy_latest.npz $RUNS/league/r1/policy/policy_latest.npz $RUNS/league/r2/policy/policy_latest.npz $RUNS/league/r3/policy/policy_latest.npz $RUNS/league/r4/policy/policy_latest.npz $RUNS/league/r5/policy/policy_latest.npz $RUNS/league/r3/exploiter/policy_latest.npz $RUNS/league/r4/exploiter/policy_latest.npz $RUNS/league/r5/exploiter/policy_latest.npz $RUNS/exploit_v4/policy_latest.npz}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }
log "start: cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT"

# 0. weighted predictor
if ! done_ predictor; then
    if [ ! -f "$PREDICTOR/predictor.pt" ]; then
        log "predictor: training on $SHARDS"
        $PY training/train_predictor.py --data "$SHARDS" --out "$PREDICTOR" --torch-threads "$TORCH_THREADS" \
            --epochs "$PRED_EPOCHS" > "$OUT/predictor.out" 2>&1
    fi
    log "predictor: $(grep -A 8 'Folds' "$PREDICTOR/report.md" | grep 'Postflop bet' || true)"
    mark predictor
fi

# 1. PHH bot
PHH_BOT=$OUT/phh_bot.npz
export PHH_MODEL=$PHH_BOT
if ! done_ phh_bot; then
    $PY training/phh_bot.py export "$PREDICTOR/predictor.pt" "$PHH_BOT"
    $PY training/phh_bot.py stats "$PHH_BOT" --hands "$STATS_HANDS" > "$OUT/phh_bot_stats.txt" 2>&1
    log "PHH bot: $(tail -n 1 "$OUT/phh_bot_stats.txt")"
    mark phh_bot
fi

# 2. range rows from real hands
if ! done_ phh_range; then
    rm -rf "$OUT/phh_range"
    $PY training/phh_data.py "$ZIP" --out "$OUT/phh_range" --workers "$WORKERS" --range-rows \
        --keep-range "$KEEP_RANGE" --limit-files "$RANGE_LIMIT_FILES" --seed 11 > "$OUT/phh_range.out" 2>&1
    log "range rows: $(tail -n 1 "$OUT/phh_range.out")"
    mark phh_range
fi

# 3. range model
CAND_RANGE=$MODELS/range.npz
if ! done_ range; then
    pool_csv=$(for f in $POOL_FILES; do [ -f "$f" ] && echo "$f"; done | grep -v "^$MODELS/policy.npz$" | head -n 6 | paste -sd, -)
    $PY training/train_range.py --policy $MODELS/policy.npz --pool "$pool_csv" --decisions "$RANGE_DECISIONS" \
        --workers "$WORKERS" --epochs "$RANGE_EPOCHS" --no-ablation --phh-rows "$OUT/phh_range" \
        --phh-share "$PHH_SHARE_RANGE" --baseline $MODELS/range.npz --torch-threads "$TORCH_THREADS" \
        --out "$OUT/range" > "$OUT/range.out" 2>&1
    $PY - "$OUT/range/metrics.json" "$RANGE_MARGIN" > "$OUT/range_comparison.txt" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["models"]["memory"]["comparison"]
print("\n".join(m["text"]))
sp = m.get("self_play_combo_ce")
ok = sp is not None and sp["new"] <= sp["baseline"] + float(sys.argv[2])
print("verdict: " + ("use the new range model" if ok else f"keep the shipped range model (self-play test loss worse by more than {sys.argv[2]})"))
EOF
    log "range: $(tr '\n' ' ' < "$OUT/range_comparison.txt")"
    mark range
fi
if grep -q "use the new range model" "$OUT/range_comparison.txt"; then
    CAND_RANGE=$OUT/range/range_memory.npz
fi

# 4. policy
if ! done_ policy; then
    pool=$(for f in $POOL_FILES; do [ -f "$f" ] && echo "$f"; done | paste -sd, -)
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --range-model "$CAND_RANGE" --deep-stacks "$DEEP"
            --phh-model "$PHH_BOT" --phh-share "$PHH_SHARE" --field-adaptive --tilt --p-self 0.4 --p-pool 0.3
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES" --tables "$PPO_TABLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-end 0.003 --iters 100000
            --torch-threads "$TORCH_THREADS" --seed 404)
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    left=$(( left > 600 ? left : 600 ))
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY training/ppo.py "${common[@]}" --resume "$OUT/policy/checkpoint.pt" --time-limit-s "$left" \
            >> "$OUT/policy.out" 2>&1
    else
        log "policy: PPO from $MODELS/policy.npz for ${left}s, pool of $(echo "$pool" | tr ',' '\n' | wc -l | tr -d ' ')"
        $PY training/ppo.py "${common[@]}" --init-from $MODELS/policy.npz --pool-init "$pool" \
            --time-limit-s "$left" > "$OUT/policy.out" 2>&1
    fi
    $PY - "$OUT/policy/log.jsonl" > "$OUT/policy_summary.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print(f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions")
for r in rows[:1] + rows[-1:]:
    res = {k: v["bb_per_100"] for k, v in r["results"].items()}
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, mix {r.get('mix')}, results {res}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# 5. candidate models: the shipped directory with the new policy and range model
if ! done_ cand; then
    rm -rf "$OUT/cand_models"
    cp -r $MODELS "$OUT/cand_models"
    cp "$OUT/policy/policy_latest.npz" "$OUT/cand_models/policy.npz"
    cp "$CAND_RANGE" "$OUT/cand_models/range.npz"
    mark cand
fi

# 6. evaluation: the shipped configuration for both, identical seeds
E=$OUT/eval
mkdir -p "$E"
CFG=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
     --tournament-table $MODELS/tournament_table.npz --guards --raise-prior --equity-samples 8000)
HU_OPPS=rival,sdk_tag,tag,lag,nit,maniac,station,pushfold,sdk_call,sdk_random,phh
for tag in cand base; do
    models=(); policy=()
    if [ $tag = cand ]; then models=(--models "$OUT/cand_models"); policy=(--policy "$OUT/cand_models/policy.npz"); fi
    if [ ! -f "$E/hu_$tag.json" ]; then
        $PY sim/match_risk.py --opponents $HU_OPPS --pairs-scale "$HU_SCALE" "${CFG[@]}" ${models[@]+"${models[@]}"} \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/hu_$tag.json" > "$E/hu_$tag.txt" 2>&1
        log "eval $tag heads-up done"
    fi
    if [ ! -f "$E/t6_$tag.json" ]; then
        $PY sim/matches.py --table rival,tag,lag,station,maniac --matches "$T6_MATCHES" "${CFG[@]}" \
            ${models[@]+"${models[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED --out "$E/t6_$tag.json" > "$E/t6_$tag.txt" 2>&1
        log "eval $tag 6-seat: $(tail -n 1 "$E/t6_$tag.txt")"
    fi
    if [ ! -f "$E/t6p_$tag.json" ]; then
        $PY sim/matches.py --table rival,tag,phh,phh,phh --matches "$T6P_MATCHES" "${CFG[@]}" \
            ${models[@]+"${models[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED --out "$E/t6p_$tag.json" > "$E/t6p_$tag.txt" 2>&1
        log "eval $tag 6-seat with PHH bots: $(tail -n 1 "$E/t6p_$tag.txt")"
    fi
    for opp in rival phh; do
        hands=$RIVAL_HANDS; [ $opp = phh ] && hands=$PHH_HANDS
        if [ ! -f "$E/${opp}_$tag.json" ]; then
            $PY sim/evaluate.py --fixed-work --no-solver --guards --raise-prior --equity-samples 8000 \
                ${models[@]+"${models[@]}"} ${policy[@]+"${policy[@]}"} --opponents $opp --hands "$hands" --chunks "$CHUNKS" \
                --workers "$WORKERS" --seed $EVAL_SEED --out "$E/${opp}_$tag.json" > "$E/${opp}_$tag.txt" 2>&1
            log "eval $tag $opp cash: $(tail -n 1 "$E/${opp}_$tag.txt")"
        fi
    done
done

# 7. report
$PY sim/v4_report.py "$E" --out "$OUT/report.md" --guards \
    --extra "$OUT/phh_bot_stats.txt" "$OUT/range_comparison.txt" "$OUT/policy_summary.txt" > /dev/null
log "report: $(grep -A 2 '## Recommendation' "$OUT/report.md" | tail -n 1)"
log "done"
