#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up warm-start versus fresh-start screening run (HU_FRESH_START_EXPERIMENT.md).
# One arm per job; initialization is the only intended difference between ARM=warm and
# ARM=fresh. Both use the v6 architecture, the frozen v6 heads-up range model and the same
# stronger opponent mix, seeds, schedules and evaluations:
#
#   sessions:  35% current self-play, 35% pool, 30% rule/population seats, of which half
#              cfr_bot and half population archetypes (reg 0.45, lag 0.25, overbettor 0.15,
#              nit, station, maniac 0.05 each, limper 0). No exploit_bot, SDK, style,
#              ehs_bot or sim_bot opponents. Rival, PHH and external benchmarks stay out.
#   pool:      the anchors below stay for the whole run (2 of the 4 pool opponents drawn
#              each iteration); each arm's snapshots fill a window of 40 under the same rule.
#   schedule:  300 PPO iterations or 6 h of training, whichever comes first; lr 2e-4 to 5e-5
#              over the 300 planned iterations; entropy target 0.5.
#
# Evaluation (deployment settings, identical decks for both arms and the references):
#   curve:        iterations 100, 200 and 300 against the rival (200 pairs) and the PHH bot
#                 (100 pairs) on the development seeds, with v3 and v6 heads-up as references;
#   confirmation: the primary checkpoint (300, or the largest planned one reached, labelled
#                 budget-limited) and both references on separate seeds: 400 rival pairs,
#                 200 PHH pairs and about 6,000 rival duplicate-cash pairs.
# The primary checkpoint is fixed by the plan, never by confirmation scores.
#
# Stages write OUT/<stage>.done, so a rerun resumes. Writes OUT/manifest.json and
# OUT/report.md (sim/hu_fresh_report.py). Nothing ships.
#
#   ARM=warm bash training/hu_fresh.sh
#   ARM=fresh bash training/hu_fresh.sh
#
# Reward arms reuse ARM=warm as their control (same start, opponents, seeds and evaluation
# decks) and change only the training reward:
#   ARM=basebb     rewards per the session's starting big blind (ppo.py --reward-unit base_bb),
#                  so a freezeout's late, high-blind hands weigh as much as early ones.
#   ARM=crosshand  the same, with freezeout returns carried across hands to the end of the match
#                  (ppo.py --cross-hand).
set -euo pipefail
ARM=${ARM:?ARM must be warm, fresh, basebb or crosshand}
case $ARM in
    warm|fresh) REWARD=() ;;
    basebb) REWARD=(--reward-unit base_bb) ;;
    crosshand) REWARD=(--reward-unit base_bb --cross-hand) ;;
    *) echo "ARM must be warm, fresh, basebb or crosshand" >&2; exit 2 ;;
esac
SEED=${SEED:-727}
OUT=${OUT:-training/runs/hu_${ARM}_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
RUNS=training/runs
MODELS=bot/models
V6=$RUNS/v6_hu_s616
RANGE=$V6/range.npz
STUDENT=$V6/distill/student.npz
export PHH_MODEL=${PHH_MODEL:-$RUNS/v4_sizing/phh_bot.npz}
ANCHORS=${ANCHORS:-$MODELS/policy.npz,$V6/cand_models/policy.npz,$RUNS/v5_s515/cand_models/policy.npz,$RUNS/v2/policy_0150.npz,$RUNS/league/r3/policy/policy_latest.npz,$RUNS/league/r5/exploiter/policy_latest.npz}
ITERS=${ITERS:-300}
PPO_SECONDS=${PPO_SECONDS:-21600}  # 6 h training cap
JOB_END=${JOB_END:-}               # epoch seconds; training stops early enough to leave EVAL_RESERVE
EVAL_RESERVE=${EVAL_RESERVE:-3000}
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
POP_WEIGHTS=reg=0.45,lag=0.25,overbettor=0.15,nit=0.05,station=0.05,maniac=0.05,limper=0
CURVE=${CURVE:-0100 0200 0300}
DEV_SEED=${DEV_SEED:-19250}
CONF_SEED=${CONF_SEED:-19850}
DEV_SCALE=${DEV_SCALE:-0.5}  # rival 200 pairs, PHH 100
CONF_SCALE=${CONF_SCALE:-1}  # rival 400 pairs, PHH 200
RIVAL_HANDS=${RIVAL_HANDS:-6000}
CHUNKS=${CHUNKS:-32}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
E=$OUT/eval
mkdir -p "$E" "$OUT/models"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }

# 0. preflight: every intended input must exist
need=("$RANGE" "$PHH_MODEL" field/cfr_data/blueprint.npz $MODELS/policy.npz $MODELS/range.npz
      $V6/cand_models/policy.npz)
[ "$ARM" != fresh ] && need+=("$STUDENT")
IFS=, read -r -a anchor_files <<< "$ANCHORS"
need+=("${anchor_files[@]}")
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$ARM" "$SEED" "$ITERS" "$PPO_SECONDS" "$DEV_SEED" "$CONF_SEED" "$CURVE" \
        "$POP_WEIGHTS" "${REWARD[*]+${REWARD[*]}}" "${need[@]}" <<'EOF'
import hashlib, json, sys
out, arm, seed, iters, secs, dev, conf, curve, pop, reward, *files = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "heads-up warm vs fresh start" if arm in ("warm", "fresh") else "heads-up reward unit",
           "arm": arm, "training_seed": int(seed),
           "initialization": "random" if arm == "fresh" else "v6 heads-up distilled student",
           "reward_flags": reward or "default (per current big blind, credit within each hand)",
           "planned_iterations": int(iters), "training_cap_s": int(secs),
           "primary_checkpoint": "iteration 300; else the largest planned checkpoint reached (budget-limited)",
           "primary_metric": "heads-up rival freezeout wins (luck-adjusted); cash is a separate robustness check",
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "sessions": {"self": 0.35, "pool": 0.35, "rule_bots": 0.30, "cfr_bot_share_of_rule_bots": 0.5,
                        "population_weights": pop},
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: arm $ARM, seed $SEED, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT"

# 1. PPO
if ! done_ policy; then
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head --range-model "$RANGE"
            --tables "$PPO_TABLES" --deep-stacks 0.5 --p-self 0.35 --p-pool 0.35 --p-heads-up 1.0
            --population --mix-pool 0 --pop-weights "$POP_WEIGHTS" --agent-bots cfr_bot --agent-share 0.5
            --style-share 0 --freezeout 0.6 --tilt --tilt-extreme 0.25 --tendency-dropout 0.2 --tendency-noise 0.2
            --persist-sessions --balance-hands --pool-anchors "$ANCHORS" --anchor-picks 2
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target 0.5 --iters "$ITERS"
            --torch-threads "$TORCH_THREADS" --seed "$SEED" ${REWARD[@]+"${REWARD[@]}"})
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    if [ -n "$JOB_END" ]; then
        by_job=$(( JOB_END - $(date +%s) - EVAL_RESERVE ))
        left=$(( left < by_job ? left : by_job ))
    fi
    left=$(( left > 60 ? left : 60 ))
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY training/ppo.py "${common[@]}" --resume "$OUT/policy/checkpoint.pt" --time-limit-s "$left" \
            >> "$OUT/policy.out" 2>&1
    else
        init=(); [ "$ARM" != fresh ] && init=(--init-from "$STUDENT")
        log "policy: PPO ($ARM start) for up to $ITERS iterations or ${left}s"
        $PY training/ppo.py "${common[@]}" ${init[@]+"${init[@]}"} --time-limit-s "$left" \
            > "$OUT/policy.out" 2>&1
    fi
    $PY - "$OUT/policy/log.jsonl" > "$OUT/policy_summary.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
secs = sum(r["rollout_s"] + r["learn_s"] for r in rows)
print(f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions, {secs / 3600:.2f} h")
for r in rows[:1] + rows[-1:]:
    res = {k: v["bb_per_100"] for k, v in r["results"].items() if not k.startswith("seats:")}
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, entropy bonus {r.get('entropy_coef')}, "
          f"mix {r.get('mix')}, results {res}, balance {r.get('balance')}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# model directories: the shipped folder with the policy and range model swapped
model_dir() {
    local tag=$1 policy=$2 range=$3 d=$OUT/models/$1
    rm -rf "$d"
    mkdir -p "$d"
    cp $MODELS/*.npz "$d/"
    cp "$policy" "$d/policy.npz"
    cp "$range" "$d/range.npz"
}
model_dir v3 $MODELS/policy.npz $MODELS/range.npz
model_dir v6 $V6/cand_models/policy.npz "$RANGE"
REACHED=""
for c in $CURVE; do
    if [ -f "$OUT/policy/policy_$c.npz" ]; then
        model_dir ck$c "$OUT/policy/policy_$c.npz" "$RANGE"
        REACHED="$REACHED $c"
    fi
done
[ -n "$REACHED" ] || { log "no planned checkpoint reached"; exit 1; }
PRIMARY=${REACHED##* }
LIMITED=0; [ "$PRIMARY" = "${CURVE##* }" ] || LIMITED=1
echo "{\"primary\": \"ck$PRIMARY\", \"budget_limited\": $LIMITED, \"reached\": \"${REACHED# }\"}" > "$OUT/primary.json"
log "primary checkpoint: $PRIMARY (budget-limited: $LIMITED); reached:$REACHED"

CFG=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
     --tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples 8000)
CASH=(--fixed-work --no-solver --raise-prior --equity-samples 8000)
freezeouts() {  # TAG SEED SCALE OUT
    [ -f "$4" ] && return 0
    $PY sim/match_risk.py --opponents rival,phh --pairs-scale "$3" "${CFG[@]}" --models "$OUT/models/$1" \
        --workers "$WORKERS" --seed "$2" --out "$4" > "${4%.json}.txt" 2>&1
    log "freezeouts $(basename "$4") done"
}
rival_cash() {  # TAG SEED OUT
    [ -f "$3" ] && return 0
    $PY sim/evaluate.py "${CASH[@]}" --models "$OUT/models/$1" --policy "$OUT/models/$1/policy.npz" \
        --opponents rival --hands "$RIVAL_HANDS" --chunks "$CHUNKS" --workers "$WORKERS" --seed "$2" \
        --out "$3" > "${3%.json}.txt" 2>&1
    log "rival cash $(basename "$3"): $(tail -n 1 "${3%.json}.txt")"
}

# 2. learning curve on the development seeds
for tag in v3 v6; do freezeouts $tag $DEV_SEED "$DEV_SCALE" "$E/dev_$tag.json"; done
for c in $REACHED; do freezeouts ck$c $DEV_SEED "$DEV_SCALE" "$E/dev_ck$c.json"; done

# 3. confirmation of the primary checkpoint and the references on separate seeds
for tag in v3 v6 ck$PRIMARY; do
    freezeouts $tag $CONF_SEED "$CONF_SCALE" "$E/conf_$tag.json"
    rival_cash $tag $CONF_SEED "$E/cash_$tag.json"
done

$PY sim/hu_fresh_report.py "$OUT" --out "$OUT/report.md" > /dev/null
log "done"
