#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# One cluster job: a v5 candidate trained and then evaluated against the shipped policy.
# MODE=shared (the default) trains one policy for heads-up and six-max: it reads the table
# size and the occupied seats, so the same weights play both formats. MODE=hu and MODE=6max
# train a specialist for one format.
#
# Changes from the shipped policy's training, all on the training side:
#   - The rule bots are the range-tracking population (field/population.py) instead of the
#     equity-threshold style bots, which call large bets with any decent hand and taught the
#     policy to limp and then overbet tight players. The style bots, the SDK bots, the rival
#     and the bots modeled on the Chipzen field are all held out of training and evaluated.
#   - Per-seat opponent inputs (features.seat_features), learned from zero weights.
#   - Opponent statistics are degraded for the learner in some sessions: no-history values
#     (--tendency-dropout) or a fixed logit misread per opponent (--tendency-noise).
#   - Past policies get personalities, a quarter of them extreme (--tilt-extreme): nits that
#     fold all but strong hands, stations and maniacs.
#   - Workers keep their tables across iterations (--persist-sessions). Before, every
#     iteration started fresh tables and 91% of training decisions came from a session's
#     first 20 hands, so long matches and confident opponent statistics were never trained.
#   - 60% of sessions are freezeouts at about 100 big blinds on Chipzen's blind schedule,
#     played until one player has every chip (--freezeout). The reward is still chips per hand.
#   - Optionally (AGENT_BOTS), a share of population seats are other rule bots from field/,
#     each built on its own method.
#   - shared and 6max: most multiway sessions start six-handed (--p-six) and population seats
#     are often replaced by past policies (--mix-pool), so tables mix regulars, weak players
#     and policies. shared: half the sessions are heads-up.
#
# Stages write OUT/<stage>.done, so a rerun or requeued job resumes. Nothing is shipped.
#   1. policy: PPO from the shipped weights (widened to 7 actions and the per-seat inputs)
#   2. cand:   the candidate's model directory
#   3. eval:   both policies in the shipped configuration (guards off) on identical seeds
#   4. report: OUT/report.md (sim/v4_report.py)
#
#   OUT=training/runs/v5_s515 bash training/v5.sh
#   MODE=hu OUT=training/runs/v5_hu bash training/v5.sh
set -euo pipefail
MODE=${MODE:-shared}
SEED=${SEED:-515}
OUT=${OUT:-training/runs/v5_${MODE}_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}  # FarmShare CPUs are hyperthreads
RUNS=training/runs
MODELS=bot/models
RANGE=${RANGE:-$MODELS/range.npz}
PHH_BOT=${PHH_BOT:-$RUNS/v4_sizing/phh_bot.npz}  # evaluation opponent only
PPO_SECONDS=${PPO_SECONDS:-43200}  # 12 h
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
DEEP=${DEEP:-0.5}
P_SELF=${P_SELF:-0.35}
P_POOL=${P_POOL:-0.30}  # the rest of the sessions are population tables
DROPOUT=${DROPOUT:-0.2}
NOISE=${NOISE:-0.2}
EXTREME=${EXTREME:-0.25}
FREEZEOUT=${FREEZEOUT:-0.6}
# Other rule bots in field/ for some population seats, optionally weighted. sim_bot
# takes about 13 ms a decision against 2-3 for the others; in a local test the three at
# these settings slowed rollouts by about 45%, most of it from ehs_bot and exploit_bot.
AGENT_BOTS=${AGENT_BOTS:-ehs_bot,exploit_bot,sim_bot=0.2}
AGENT_SHARE=${AGENT_SHARE:-0.3}  # share of population seats they take
CHUNKS=${CHUNKS:-32}
EVAL_SEED=${EVAL_SEED:-4200}
Z6_SEED=${Z6_SEED:-6000}
RIVAL_HANDS=${RIVAL_HANDS:-6000}
case $MODE in
    shared)
        P_HU=${P_HU:-0.5}; FORMAT=(--p-six "${P_SIX:-0.7}"); MIX_POOL=${MIX_POOL:-0.3}
        POP_WEIGHTS=${POP_WEIGHTS:-nit=0.26,reg=0.20,lag=0.12,overbettor=0.09,station=0.13,maniac=0.08,limper=0.12}
        HU_SCALE=${HU_SCALE:-1}; T6_MATCHES=${T6_MATCHES:-2000}; Z6_MATCHES=${Z6_MATCHES:-1000} ;;
    hu)
        P_HU=${P_HU:-1.0}; FORMAT=(); MIX_POOL=${MIX_POOL:-0.0}; POP_WEIGHTS=${POP_WEIGHTS:-}
        HU_SCALE=${HU_SCALE:-1}; T6_MATCHES=${T6_MATCHES:-0}; Z6_MATCHES=${Z6_MATCHES:-0} ;;
    6max)
        P_HU=${P_HU:-0.15}; FORMAT=(--p-six "${P_SIX:-0.7}"); MIX_POOL=${MIX_POOL:-0.3}
        POP_WEIGHTS=${POP_WEIGHTS:-nit=0.32,reg=0.18,lag=0.10,overbettor=0.08,station=0.12,maniac=0.08,limper=0.12}
        HU_SCALE=${HU_SCALE:-0.5}; T6_MATCHES=${T6_MATCHES:-2000}; Z6_MATCHES=${Z6_MATCHES:-1000} ;;
    *) echo "MODE must be shared, hu or 6max" >&2; exit 2 ;;
esac
POOL_FILES=${POOL_FILES:-$MODELS/policy.npz $RUNS/v2/policy_0150.npz $RUNS/v4/policy_latest.npz $RUNS/refine/policy/policy_latest.npz $RUNS/league/r1/policy/policy_latest.npz $RUNS/league/r2/policy/policy_latest.npz $RUNS/league/r3/policy/policy_latest.npz $RUNS/league/r4/policy/policy_latest.npz $RUNS/league/r5/policy/policy_latest.npz $RUNS/league/r3/exploiter/policy_latest.npz $RUNS/league/r4/exploiter/policy_latest.npz $RUNS/league/r5/exploiter/policy_latest.npz $RUNS/exploit_v4/policy_latest.npz}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }
log "start: mode $MODE, seed $SEED, agent bots ${AGENT_BOTS:-none}, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT"

# 1. policy
if ! done_ policy; then
    pool=$(for f in $POOL_FILES; do [ -f "$f" ] && echo "$f"; done | paste -sd, -)
    weights=(); [ -n "$POP_WEIGHTS" ] && weights=(--pop-weights "$POP_WEIGHTS")
    agents=(); [ -n "$AGENT_BOTS" ] && agents=(--agent-bots "$AGENT_BOTS" --agent-share "$AGENT_SHARE")
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --range-model "$RANGE" --deep-stacks "$DEEP"
            --p-self "$P_SELF" --p-pool "$P_POOL" --p-heads-up "$P_HU" ${FORMAT[@]+"${FORMAT[@]}"}
            --population --mix-pool "$MIX_POOL" ${weights[@]+"${weights[@]}"} ${agents[@]+"${agents[@]}"}
            --persist-sessions --freezeout "$FREEZEOUT"
            --tilt --tilt-extreme "$EXTREME" --tendency-dropout "$DROPOUT" --tendency-noise "$NOISE"
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES" --tables "$PPO_TABLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-end 0.003 --iters 100000
            --torch-threads "$TORCH_THREADS" --seed "$SEED")
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    left=$(( left > 60 ? left : 60 ))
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
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, players {r.get('players')}, "
          f"mix {r.get('mix')}, results {res}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# 2. candidate models: the shipped directory with the new policy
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
if [ -f "$PHH_BOT" ]; then
    export PHH_MODEL=$PHH_BOT
else
    log "no PHH bot at $PHH_BOT: PHH evaluations skipped"
    HU_OPPS=$(echo "$HU_OPPS" | tr ',' '\n' | grep -v '^phh$' | paste -sd, -)
fi
for tag in cand base; do
    models=(); policy=()
    if [ $tag = cand ]; then models=(--models "$OUT/cand_models"); policy=(--policy "$OUT/cand_models/policy.npz"); fi
    if [ ! -f "$E/hu_$tag.json" ]; then
        $PY sim/match_risk.py --opponents "$HU_OPPS" --pairs-scale "$HU_SCALE" "${CFG[@]}" ${models[@]+"${models[@]}"} \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/hu_$tag.json" > "$E/hu_$tag.txt" 2>&1
        log "eval $tag heads-up done"
    fi
    if [ "$T6_MATCHES" -gt 0 ] && [ ! -f "$E/t6_$tag.json" ]; then
        $PY sim/matches.py --table rival,tag,lag,station,maniac --matches "$T6_MATCHES" "${CFG[@]}" \
            ${models[@]+"${models[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED --out "$E/t6_$tag.json" > "$E/t6_$tag.txt" 2>&1
        log "eval $tag 6-seat: $(tail -n 1 "$E/t6_$tag.txt")"
    fi
    if [ ! -f "$E/rival_$tag.json" ]; then
        $PY sim/evaluate.py --fixed-work --no-solver --raise-prior --equity-samples 8000 \
            ${models[@]+"${models[@]}"} ${policy[@]+"${policy[@]}"} --opponents rival --hands "$RIVAL_HANDS" --chunks "$CHUNKS" \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/rival_$tag.json" > "$E/rival_$tag.txt" 2>&1
        log "eval $tag rival cash: $(tail -n 1 "$E/rival_$tag.txt")"
    fi
    if [ "$Z6_MATCHES" -gt 0 ]; then
        for lineup in A B; do
            if [ ! -f "$E/z6${lineup}_$tag.json" ]; then
                $PY sim/chipzen6.py --lineup $lineup --matches "$Z6_MATCHES" ${models[@]+"${models[@]}"} \
                    --workers "$WORKERS" --seed $Z6_SEED --out "$E/z6${lineup}_$tag.json" > "$E/z6${lineup}_$tag.txt" 2>&1
                log "eval $tag Chipzen-like table $lineup: $(grep -m 1 'first' "$E/z6${lineup}_$tag.txt" || true)"
            fi
        done
    fi
done

# 4. report
$PY sim/v4_report.py "$E" --out "$OUT/report.md" --extra "$OUT/policy_summary.txt" > /dev/null
log "report: $(grep -A 2 '## Recommendation' "$OUT/report.md" | tail -n 1)"
log "done"
