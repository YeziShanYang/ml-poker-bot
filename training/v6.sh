#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# One cluster job: a v6 specialist for one format, trained and then evaluated against its
# starting policy. Run MODE=hu and MODE=6max as two jobs; the bot routes hands dealt
# heads-up to the heads-up policy (bot.TransformerBot hu_models, or models/hu/).
#
# Changes from v5 (see PLAN.md):
#   - One format per job. hu: every session heads-up, starting from v3 (no v5 checkpoint
#     beat it heads-up). 6max: 3-6 seat sessions that end when two players are left,
#     starting from v5 (+50 and +15 first-place points at the Chipzen-like tables).
#   - The range model is retrained on this format's training tables and replaces the
#     shipped one if its validation loss is lower (test slices are reporting only).
#   - Opponent tokens with per-opponent range summaries, and a candidate-action head. The
#     starting policy is distilled into that architecture before PPO (training/distill.py).
#   - cfr_bot joins the agent-built training bots; exploit_bot's weight drops (v5 beat it
#     by about 1,100 bb/100). The style/SDK bots take some rule-bot seats again: v3 trained
#     against them, so they are not a held-out test for v3 either.
#   - Each archetype's and agent bot's share of hands follows its weight (--balance-hands),
#     and the entropy bonus holds policy entropy near a target (--entropy-target).
#
# Held out of training and evaluated: the rival (heads-up freezeouts and duplicate cash),
# the Chipzen-like 6-max lineups and the PHH bot.
#
# Stages write OUT/<stage>.done, so a rerun or requeued job resumes. Nothing is shipped.
#   1. range:   range data on this format's tables, train, compare with the shipped model
#   2. distill: the starting policy into the new architecture
#   3. policy:  PPO from the distilled student
#   4. cand:    the candidate's model directory
#   5. eval:    candidate and starting policy in the shipped configuration, identical seeds
#   6. report:  OUT/report.md (sim/v4_report.py)
#
#   MODE=hu bash training/v6.sh
#   MODE=6max bash training/v6.sh
set -euo pipefail
MODE=${MODE:?MODE must be hu or 6max}
SEED=${SEED:-616}
OUT=${OUT:-training/runs/v6_${MODE}_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}  # FarmShare CPUs are hyperthreads
RUNS=training/runs
MODELS=bot/models
SHIPPED_RANGE=$MODELS/range.npz
PHH_BOT=${PHH_BOT:-$RUNS/v4_sizing/phh_bot.npz}  # evaluation opponent only
PPO_SECONDS=${PPO_SECONDS:-39600}  # 11 h
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
RANGE_DECISIONS=${RANGE_DECISIONS:-900000}
DISTILL_DECISIONS=${DISTILL_DECISIONS:-2000000}
DEEP=${DEEP:-0.5}
P_SELF=${P_SELF:-0.30}
P_POOL=${P_POOL:-0.25}  # the rest of the sessions are rule-bot tables
DROPOUT=${DROPOUT:-0.2}
NOISE=${NOISE:-0.2}
EXTREME=${EXTREME:-0.25}
FREEZEOUT=${FREEZEOUT:-0.6}
CHUNKS=${CHUNKS:-32}
EVAL_SEED=${EVAL_SEED:-16420}  # fresh decks, not the v5 checkpoint-selection seeds
Z6_SEED=${Z6_SEED:-16600}
RIVAL_HANDS=${RIVAL_HANDS:-6000}
case $MODE in
    hu)
        START=${START:-$MODELS/policy.npz}  # v3
        BASE_MODELS=${BASE_MODELS:-$MODELS}
        HU_EVAL_MODELS=""
        TABLE=(--p-heads-up 1.0); RANGE_FORMAT=(--format hu)
        MIX_POOL=${MIX_POOL:-0.0}; POP_WEIGHTS=${POP_WEIGHTS:-}
        AGENT_BOTS=${AGENT_BOTS:-ehs_bot,cfr_bot,sim_bot=0.3,exploit_bot=0.3}
        AGENT_SHARE=${AGENT_SHARE:-0.35}; STYLE_SHARE=${STYLE_SHARE:-0.2}
        ENTROPY_TARGET=${ENTROPY_TARGET:-0.5}  # v3 starts near 0.58; v5 fell from there to 0.28
        HU_SCALE=${HU_SCALE:-1}; T6_MATCHES=0; Z6_MATCHES=0; RIVAL_CASH=1 ;;
    6max)
        START=${START:-$RUNS/v5_s515/cand_models/policy.npz}  # v5 (a checkpoint can be passed as START)
        BASE_MODELS=${BASE_MODELS:-}  # empty: the shipped directory with START as its policy
        HU_EVAL_MODELS=${HU_EVAL_MODELS:-$MODELS}  # both sides play heads-up endgames with v3
        TABLE=(--p-heads-up 0.0 --p-six "${P_SIX:-0.7}" --end-at-heads-up); RANGE_FORMAT=(--format 6max --p-six "${P_SIX:-0.7}")
        MIX_POOL=${MIX_POOL:-0.3}
        POP_WEIGHTS=${POP_WEIGHTS:-nit=0.32,reg=0.18,lag=0.10,overbettor=0.08,station=0.12,maniac=0.08,limper=0.12}
        AGENT_BOTS=${AGENT_BOTS:-ehs_bot,cfr_bot,sim_bot=0.2,exploit_bot=0.3}
        AGENT_SHARE=${AGENT_SHARE:-0.3}; STYLE_SHARE=${STYLE_SHARE:-0.15}
        ENTROPY_TARGET=${ENTROPY_TARGET:-0.28}  # where v5 ended: hold it there instead of letting it fall further
        HU_SCALE=0; T6_MATCHES=${T6_MATCHES:-2000}; Z6_MATCHES=${Z6_MATCHES:-1000}; RIVAL_CASH=0 ;;
    *) echo "MODE must be hu or 6max" >&2; exit 2 ;;
esac
POOL_FILES=${POOL_FILES:-$MODELS/policy.npz $RUNS/v5_s515/cand_models/policy.npz $RUNS/v5_s515/policy/policy_0300.npz $RUNS/v2/policy_0150.npz $RUNS/v4/policy_latest.npz $RUNS/refine/policy/policy_latest.npz $RUNS/league/r1/policy/policy_latest.npz $RUNS/league/r2/policy/policy_latest.npz $RUNS/league/r3/policy/policy_latest.npz $RUNS/league/r4/policy/policy_latest.npz $RUNS/league/r5/policy/policy_latest.npz $RUNS/league/r3/exploiter/policy_latest.npz $RUNS/league/r4/exploiter/policy_latest.npz $RUNS/league/r5/exploiter/policy_latest.npz $RUNS/exploit_v4/policy_latest.npz}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }
if [[ ",$AGENT_BOTS," == *",cfr_bot"* ]] && [ ! -f field/cfr_data/blueprint.npz ]; then
    log "missing field/cfr_data/blueprint.npz: sync the blueprint or explicitly remove cfr_bot from AGENT_BOTS"
    exit 1
fi
[ -f "$START" ] || { log "starting policy $START is missing"; exit 1; }
if [ -z "$BASE_MODELS" ]; then  # the evaluation baseline is the starting policy itself
    BASE_MODELS=$OUT/base_models
    if [ ! -f "$BASE_MODELS/policy.npz" ]; then
        rm -rf "$BASE_MODELS"
        cp -r $MODELS "$BASE_MODELS"
        rm -rf "$BASE_MODELS/hu"
        cp "$START" "$BASE_MODELS/policy.npz"
    fi
fi
for required in "$SHIPPED_RANGE" "$BASE_MODELS/policy.npz" "$BASE_MODELS/range.npz" \
                "$MODELS/tables.npz" "$MODELS/tournament.npz" "$MODELS/tournament_table.npz"; do
    [ -f "$required" ] || { log "required model $required is missing"; exit 1; }
done
if [ -n "$HU_EVAL_MODELS" ]; then
    for model in policy range tables; do
        [ -f "$HU_EVAL_MODELS/$model.npz" ] || { log "missing heads-up evaluation model $HU_EVAL_MODELS/$model.npz"; exit 1; }
    done
fi
log "start: mode $MODE, seed $SEED, start $START, agent bots $AGENT_BOTS, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT"
pool=$(for f in $POOL_FILES; do [ -f "$f" ] && echo "$f"; done | paste -sd, -)
weights=(); [ -n "$POP_WEIGHTS" ] && weights=(--pop-weights "$POP_WEIGHTS")
# Table flags shared by distillation and PPO (ppo.add_rollout_args)
tables=(--tables "$PPO_TABLES" --deep-stacks "$DEEP" --p-self "$P_SELF" --p-pool "$P_POOL" "${TABLE[@]}"
        --population --mix-pool "$MIX_POOL" ${weights[@]+"${weights[@]}"}
        --agent-bots "$AGENT_BOTS" --agent-share "$AGENT_SHARE" --style-share "$STYLE_SHARE"
        --freezeout "$FREEZEOUT" --tilt --tilt-extreme "$EXTREME"
        --tendency-dropout "$DROPOUT" --tendency-noise "$NOISE")

# 1. range model for this format
if ! done_ range; then
    $PY training/train_range.py --policy "$START" --pool "$pool" --policy-range-model "$SHIPPED_RANGE" \
        --decisions "$RANGE_DECISIONS" --workers "$WORKERS" --torch-threads "$TORCH_THREADS" --tables 40 --epochs 8 \
        "${RANGE_FORMAT[@]}" --population --mix-pool "$MIX_POOL" ${weights[@]+"${weights[@]}"} \
        --agent-bots "$AGENT_BOTS" --agent-share "$AGENT_SHARE" --style-share "$STYLE_SHARE" \
        --tilt-extreme "$EXTREME" --freezeout "$FREEZEOUT" --deep-share "$DEEP" --p-self "$P_SELF" --p-pool "$P_POOL" \
        --baseline "$SHIPPED_RANGE" --seed "$SEED" --no-ablation --out "$OUT/range" > "$OUT/range.out" 2>&1
    choice=$($PY - "$OUT/range/metrics.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
ce = m["models"]["memory"]["selection"].get("self_play_combo_ce") or {}
new, base = ce.get("new"), ce.get("baseline")
print("new" if new is not None and base is not None and new < base else "shipped", new, base)
EOF
)
    if [ "${choice%% *}" = new ]; then
        cp "$OUT/range/range_memory.npz" "$OUT/range.npz"
    else
        cp "$SHIPPED_RANGE" "$OUT/range.npz"
    fi
    log "range: kept the ${choice%% *} model (validation combo loss new / shipped: ${choice#* })"
    mark range
fi
RANGE=$OUT/range.npz

# 2. distill the starting policy into the opponent-token + candidate-head architecture
if ! done_ distill; then
    $PY training/distill.py --teacher "$START" --pool-init "$pool" --range-model "$RANGE" \
        --seat-tokens --cand-head --n-actions 7 --decisions "$DISTILL_DECISIONS" --workers "$WORKERS" \
        --torch-threads "$TORCH_THREADS" --epochs 6 --seed "$SEED" "${tables[@]}" --out "$OUT/distill" \
        > "$OUT/distill.out" 2>&1
    log "distill: $(tail -n 1 "$OUT/distill.out")"
    mark distill
fi

# 3. PPO
if ! done_ policy; then
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head --range-model "$RANGE"
            "${tables[@]}" --persist-sessions --balance-hands
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target "$ENTROPY_TARGET" --iters 100000
            --torch-threads "$TORCH_THREADS" --seed "$SEED")
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    left=$(( left > 60 ? left : 60 ))
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY training/ppo.py "${common[@]}" --resume "$OUT/policy/checkpoint.pt" --time-limit-s "$left" \
            >> "$OUT/policy.out" 2>&1
    else
        log "policy: PPO from the distilled student for ${left}s, pool of $(echo "$pool" | tr ',' '\n' | wc -l | tr -d ' ')"
        $PY training/ppo.py "${common[@]}" --init-from "$OUT/distill/student.npz" --pool-init "$pool" \
            --time-limit-s "$left" > "$OUT/policy.out" 2>&1
    fi
    $PY - "$OUT/policy/log.jsonl" > "$OUT/policy_summary.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print(f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions")
for r in rows[:1] + rows[-1:]:
    res = {k: v["bb_per_100"] for k, v in r["results"].items() if not k.startswith("seats:")}
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, entropy bonus {r.get('entropy_coef')}, "
          f"players {r.get('players')}, mix {r.get('mix')}, results {res}, balance {r.get('balance')}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# 4. candidate models: the shipped directory with the new policy and range model
if ! done_ cand; then
    rm -rf "$OUT/cand_models"
    cp -r $MODELS "$OUT/cand_models"
    rm -rf "$OUT/cand_models/hu"
    cp "$OUT/policy/policy_latest.npz" "$OUT/cand_models/policy.npz"
    cp "$RANGE" "$OUT/cand_models/range.npz"
    mark cand
fi

# 5. evaluation: candidate and starting policy in the shipped configuration (guards off), identical seeds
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
hu_eval=(); [ -n "$HU_EVAL_MODELS" ] && hu_eval=(--hu-models "$HU_EVAL_MODELS")
for tag in cand base; do
    if [ $tag = cand ]; then dir=$OUT/cand_models; else dir=$BASE_MODELS; fi
    models=(--models "$dir")
    if [ "$HU_SCALE" != 0 ] && [ ! -f "$E/hu_$tag.json" ]; then
        $PY sim/match_risk.py --opponents "$HU_OPPS" --pairs-scale "$HU_SCALE" "${CFG[@]}" "${models[@]}" \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/hu_$tag.json" > "$E/hu_$tag.txt" 2>&1
        log "eval $tag heads-up done"
    fi
    if [ "$T6_MATCHES" -gt 0 ] && [ ! -f "$E/t6_$tag.json" ]; then
        $PY sim/matches.py --table rival,tag,lag,station,maniac --matches "$T6_MATCHES" "${CFG[@]}" \
            "${models[@]}" ${hu_eval[@]+"${hu_eval[@]}"} --fixed-work --workers "$WORKERS" --seed $EVAL_SEED \
            --out "$E/t6_$tag.json" > "$E/t6_$tag.txt" 2>&1
        log "eval $tag 6-seat: $(tail -n 1 "$E/t6_$tag.txt")"
    fi
    if [ "$RIVAL_CASH" = 1 ] && [ ! -f "$E/rival_$tag.json" ]; then
        $PY sim/evaluate.py --fixed-work --no-solver --raise-prior --equity-samples 8000 \
            "${models[@]}" --policy "$dir/policy.npz" --opponents rival --hands "$RIVAL_HANDS" --chunks "$CHUNKS" \
            --workers "$WORKERS" --seed $EVAL_SEED --out "$E/rival_$tag.json" > "$E/rival_$tag.txt" 2>&1
        log "eval $tag rival cash: $(tail -n 1 "$E/rival_$tag.txt")"
    fi
    if [ "$Z6_MATCHES" -gt 0 ]; then
        for lineup in A B; do
            if [ ! -f "$E/z6${lineup}_$tag.json" ]; then
                $PY sim/chipzen6.py --lineup $lineup --matches "$Z6_MATCHES" "${models[@]}" \
                    ${hu_eval[@]+"${hu_eval[@]}"} --workers "$WORKERS" --seed $Z6_SEED \
                    --out "$E/z6${lineup}_$tag.json" > "$E/z6${lineup}_$tag.txt" 2>&1
                log "eval $tag Chipzen-like table $lineup: $(grep -m 1 'first' "$E/z6${lineup}_$tag.txt" || true)"
            fi
        done
    fi
done

# 6. report
extra=("$OUT/policy_summary.txt")
[ -f "$OUT/range/slice_report.txt" ] && extra+=("$OUT/range/slice_report.txt")
$PY sim/v4_report.py "$E" --selection "$MODE" --baseline-label "starting policy ($MODE)" \
    --out "$OUT/report.md" --extra "${extra[@]}" > /dev/null
log "report: $(grep -A 2 '## Recommendation' "$OUT/report.md" | tail -n 1)"
log "done"
