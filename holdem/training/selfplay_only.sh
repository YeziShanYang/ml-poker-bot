#!/bin/bash
# One run that trains a candidate with no rule bots and no PHH bot: every training session
# is the learner against itself or against past policies (with per-session personalities,
# --tilt). Everything else matches the sizing run (training/v4.sh): seven actions, the
# privileged critic, deep-stack sessions, the same starting pool and that run's range
# model. The sizing run's candidate improved against the rule bots it trained with and
# got worse against opponents it never saw, so this run tests whether the rule bots are
# what moves training the wrong way. Each stage writes OUT/<stage>.done, so a rerun (or a
# requeued job) resumes where it stopped. Nothing is shipped.
#
#   1. policy: PPO from the shipped weights, sessions split between self-play and the pool
#   2. cand:   the candidate's model directory
#   3. eval:   heads-up and 6-seat freezeouts, rival and PHH-bot cash, and the Chipzen-like
#              6-max tables, both policies in the shipped configuration (guards off) on
#              identical seeds
#   4. report: OUT/report.md (sim/v4_report.py)
#
#   OUT=holdem/training/runs/selfplay_only bash holdem/training/selfplay_only.sh
set -euo pipefail
OUT=${OUT:-holdem/training/runs/selfplay_only}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}  # FarmShare CPUs are hyperthreads
RUNS=holdem/training/runs
MODELS=holdem/bot/models
RANGE=${RANGE:-$RUNS/v4_sizing/range/range_memory.npz}  # kept by the sizing run's range check
PHH_BOT=${PHH_BOT:-$RUNS/v4_sizing/phh_bot.npz}         # evaluation opponent only
PPO_SECONDS=${PPO_SECONDS:-36000}  # 10 h
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
DEEP=${DEEP:-0.6}
P_SELF=${P_SELF:-0.5}  # the rest of the sessions are past policies
HU_SCALE=${HU_SCALE:-1}
T6_MATCHES=${T6_MATCHES:-2000}
T6P_MATCHES=${T6P_MATCHES:-1000}
Z6_MATCHES=${Z6_MATCHES:-1000}
RIVAL_HANDS=${RIVAL_HANDS:-6000}
PHH_HANDS=${PHH_HANDS:-4000}
CHUNKS=${CHUNKS:-32}
EVAL_SEED=${EVAL_SEED:-4200}
Z6_SEED=${Z6_SEED:-6000}
POOL_FILES=${POOL_FILES:-$MODELS/policy.npz $RUNS/v2/policy_0150.npz $RUNS/v4/policy_latest.npz $RUNS/refine/policy/policy_latest.npz $RUNS/league/r1/policy/policy_latest.npz $RUNS/league/r2/policy/policy_latest.npz $RUNS/league/r3/policy/policy_latest.npz $RUNS/league/r4/policy/policy_latest.npz $RUNS/league/r5/policy/policy_latest.npz $RUNS/league/r3/exploiter/policy_latest.npz $RUNS/league/r4/exploiter/policy_latest.npz $RUNS/league/r5/exploiter/policy_latest.npz $RUNS/exploit_v4/policy_latest.npz}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f "$RANGE" ] || RANGE=$MODELS/range.npz
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }
log "start: cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT, range $RANGE"

# 1. policy
if ! done_ policy; then
    pool=$(for f in $POOL_FILES; do [ -f "$f" ] && echo "$f"; done | paste -sd, -)
    p_pool=$($PY -c "print(round(1 - $P_SELF, 6))")
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --range-model "$RANGE" --deep-stacks "$DEEP"
            --tilt --p-self "$P_SELF" --p-pool "$p_pool"
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES" --tables "$PPO_TABLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-end 0.003 --iters 100000
            --torch-threads "$TORCH_THREADS" --seed 505)
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    left=$(( left > 60 ? left : 60 ))
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY holdem/training/ppo.py "${common[@]}" --resume "$OUT/policy/checkpoint.pt" --time-limit-s "$left" \
            >> "$OUT/policy.out" 2>&1
    else
        log "policy: PPO from $MODELS/policy.npz for ${left}s, self-play $P_SELF, pool of $(echo "$pool" | tr ',' '\n' | wc -l | tr -d ' ')"
        $PY holdem/training/ppo.py "${common[@]}" --init-from $MODELS/policy.npz --pool-init "$pool" \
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

# 2. candidate models: the shipped directory with the new policy and range model
if ! done_ cand; then
    rm -rf "$OUT/cand_models"
    cp -r $MODELS "$OUT/cand_models"
    cp "$OUT/policy/policy_latest.npz" "$OUT/cand_models/policy.npz"
    cp "$RANGE" "$OUT/cand_models/range.npz"
    mark cand
fi

# 3. evaluation: the shipped configuration (guards off) for both, identical seeds
E=$OUT/eval
mkdir -p "$E"
CFG=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
     --tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples 8000)
HU_OPPS=${HU_OPPS:-rival,sdk_tag,tag,lag,nit,maniac,station,pushfold,sdk_call,sdk_random,phh}
CASH_OPPS="rival phh"
if [ -f "$PHH_BOT" ]; then
    export PHH_MODEL=$PHH_BOT
else
    log "no PHH bot at $PHH_BOT: PHH evaluations skipped"
    HU_OPPS=$(echo "$HU_OPPS" | tr ',' '\n' | grep -v '^phh$' | paste -sd, -)
    CASH_OPPS="rival"
    T6P_MATCHES=0
fi
for tag in cand base; do
    models=(); policy=()
    if [ $tag = cand ]; then models=(--models "$OUT/cand_models"); policy=(--policy "$OUT/cand_models/policy.npz"); fi
    if [ ! -f "$E/hu_$tag.json" ]; then
        $PY holdem/sim/match_risk.py --opponents "$HU_OPPS" --pairs-scale "$HU_SCALE" "${CFG[@]}" ${models[@]+"${models[@]}"} \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/hu_$tag.json" > "$E/hu_$tag.txt" 2>&1
        log "eval $tag heads-up done"
    fi
    if [ ! -f "$E/t6_$tag.json" ]; then
        $PY holdem/sim/matches.py --table rival,tag,lag,station,maniac --matches "$T6_MATCHES" "${CFG[@]}" \
            ${models[@]+"${models[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED --out "$E/t6_$tag.json" > "$E/t6_$tag.txt" 2>&1
        log "eval $tag 6-seat: $(tail -n 1 "$E/t6_$tag.txt")"
    fi
    if [ "$T6P_MATCHES" -gt 0 ] && [ ! -f "$E/t6p_$tag.json" ]; then
        $PY holdem/sim/matches.py --table rival,tag,phh,phh,phh --matches "$T6P_MATCHES" "${CFG[@]}" \
            ${models[@]+"${models[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED --out "$E/t6p_$tag.json" > "$E/t6p_$tag.txt" 2>&1
        log "eval $tag 6-seat with PHH bots: $(tail -n 1 "$E/t6p_$tag.txt")"
    fi
    for opp in $CASH_OPPS; do
        hands=$RIVAL_HANDS; [ $opp = phh ] && hands=$PHH_HANDS
        if [ ! -f "$E/${opp}_$tag.json" ]; then
            $PY holdem/sim/evaluate.py --fixed-work --no-solver --raise-prior --equity-samples 8000 \
                ${models[@]+"${models[@]}"} ${policy[@]+"${policy[@]}"} --opponents $opp --hands "$hands" --chunks "$CHUNKS" \
                --workers "$WORKERS" --seed $EVAL_SEED --out "$E/${opp}_$tag.json" > "$E/${opp}_$tag.txt" 2>&1
            log "eval $tag $opp cash: $(tail -n 1 "$E/${opp}_$tag.txt")"
        fi
    done
    for lineup in A B; do
        if [ ! -f "$E/z6${lineup}_$tag.json" ]; then
            $PY holdem/sim/chipzen6.py --lineup $lineup --matches "$Z6_MATCHES" ${models[@]+"${models[@]}"} \
                --workers "$WORKERS" --seed $Z6_SEED --out "$E/z6${lineup}_$tag.json" > "$E/z6${lineup}_$tag.txt" 2>&1
            log "eval $tag Chipzen-like table $lineup: $(grep -m 1 'first' "$E/z6${lineup}_$tag.txt" || true)"
        fi
    done
done

# 4. report
$PY holdem/sim/v4_report.py "$E" --out "$OUT/report.md" \
    --extra "$OUT/policy_summary.txt" > /dev/null
log "report: $(grep -A 2 '## Recommendation' "$OUT/report.md" | tail -n 1)"
log "done"
