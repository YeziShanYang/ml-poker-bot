#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up opponent-coverage run (PLAN.md, Tried: broader heads-up coverage, and the
# all-in rule retest under To do). One arm per job; the two arms
# differ only in the all-in rule:
#
#   ARM=cover      the opponent mix below, with rewards per starting big blind and returns
#                  carried across hands to the end of a freezeout (as hu_crosshand_s727)
#   ARM=coverrule  the same, with the all-in rule in the action set the policy trains with
#                  (ppo.py --allin-rule on: it may move in only when the all-in is at most 2.5x
#                  the pot after calling or the effective stack is at most 20 bb; calling an
#                  all-in is always allowed)
#
# Both start from the v6 heads-up distilled student, as the warm, basebb and crosshand arms
# did. hu_crosshand_s727 is the reference for the opponent mix and ARM=cover for the rule.
#
#   sessions:  20% self-play, 35% pool, 45% rule-bot seats.
#   pool:      anchors (2 of the 4 pool opponents drawn each iteration) are the policies that
#              beat or match deployed v3 in the opponent audit (training/runs/opponent_audit):
#              both reward-arm finals, v6 heads-up, v5, league r3 and the league r5 exploiter,
#              plus v3. Each plays with its own range model. v2 is dropped.
#   rule bots: 60% agent bots, cfr_bot and its styled variants (grinder, punisher, value,
#              bluff) at weight 1 and sim_bot at 0.5, the one frequent shover kept; 40%
#              population: reg 0.35, lag 0.25, overbettor 0.15, maniac 0.10, nit 0.075,
#              limper 0.075. A bot's weight fades toward a floor as the learner beats it
#              (--adaptive-bots), and hand balancing steers toward the faded weights. The
#              style and SDK bots, exploit_bot, ehs_bot and the population station stay out.
#   schedule:  300 PPO iterations or 8 h of training, lr 2e-4 to 5e-5, entropy target 0.5.
#
# Evaluation (deployment settings; the development and confirmation seeds of hu_fresh.sh, so
# the earlier arms' results are on the same decks):
#   curve:        iterations 50 to 300 in steps of 50 against the rival (200 pairs) and the
#                 PHH bot (100 pairs) on the development seeds, with v3 and v6 heads-up as
#                 references;
#   selection:    the checkpoint with the most rival plus PHH freezeout points over v3 on the
#                 development seeds (ties go to the later one), fixed before any confirmation;
#   confirmation: the selected checkpoint, iteration 300 when different, and both references
#                 on the confirmation seeds: 400 rival pairs, 200 PHH pairs and about 6,000
#                 rival duplicate-cash pairs.
#
# Stages write OUT/<stage>.done, so a rerun resumes. Writes OUT/manifest.json, OUT/primary.json
# and OUT/report.md (sim/hu_fresh_report.py; read its "Fresh" as this arm). Nothing ships.
#
#   ARM=cover bash training/hu_cover.sh
#   ARM=coverrule bash training/hu_cover.sh
set -euo pipefail
ARM=${ARM:?ARM must be cover or coverrule}
case $ARM in
    cover) RULE=() ;;
    coverrule) RULE=(--allin-rule on) ;;
    *) echo "ARM must be cover or coverrule" >&2; exit 2 ;;
esac
SEED=${SEED:-828}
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
CROSSHAND=$RUNS/hu_crosshand_s727/policy/policy_latest.npz  # iteration 300
BASEBB=$RUNS/hu_basebb_s727/policy/policy_0300.npz
ANCHORS=${ANCHORS:-$MODELS/policy.npz@$MODELS/range.npz,$V6/cand_models/policy.npz,$CROSSHAND,$BASEBB,$RUNS/v5_s515/cand_models/policy.npz@$RUNS/v5_s515/cand_models/range.npz,$RUNS/league/r3/policy/policy_latest.npz@$MODELS/range.npz,$RUNS/league/r5/exploiter/policy_latest.npz@$MODELS/range.npz}
ITERS=${ITERS:-300}
PPO_SECONDS=${PPO_SECONDS:-28800}  # 8 h training cap
JOB_END=${JOB_END:-}               # epoch seconds; training stops early enough to leave EVAL_RESERVE
EVAL_RESERVE=${EVAL_RESERVE:-4200}
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
POP_WEIGHTS=reg=0.35,lag=0.25,overbettor=0.15,maniac=0.10,nit=0.075,limper=0.075,station=0
AGENT_BOTS=cfr_bot,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff,sim_bot=0.5
CURVE=${CURVE:-0050 0100 0150 0200 0250 0300}
FINAL=${CURVE##* }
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
need=("$RANGE" "$PHH_MODEL" "$STUDENT" field/cfr_data/blueprint.npz $MODELS/policy.npz $MODELS/range.npz
      $V6/cand_models/policy.npz)
IFS=, read -r -a anchor_specs <<< "$ANCHORS"
for a in "${anchor_specs[@]}"; do
    need+=("${a%%@*}")
    [ "$a" = "${a#*@}" ] || need+=("${a#*@}")
done
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$ARM" "$SEED" "$ITERS" "$PPO_SECONDS" "$DEV_SEED" "$CONF_SEED" "$CURVE" \
        "$POP_WEIGHTS" "$AGENT_BOTS" "${RULE[*]+${RULE[*]}}" "${need[@]}" <<'EOF'
import hashlib, json, sys
out, arm, seed, iters, secs, dev, conf, curve, pop, agents, rule, *files = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "heads-up opponent coverage", "arm": arm, "training_seed": int(seed),
           "initialization": "v6 heads-up distilled student",
           "reward_flags": "--reward-unit base_bb --cross-hand",
           "allin_rule": rule or "off",
           "planned_iterations": int(iters), "training_cap_s": int(secs),
           "primary_checkpoint": "the curve checkpoint with the most rival + PHH freezeout points over v3 "
                                 "on the development seeds (ties to the later one)",
           "primary_metric": "heads-up rival freezeout wins (luck-adjusted); PHH freezeouts and rival cash "
                             "are robustness checks",
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "sessions": {"self": 0.20, "pool": 0.35, "rule_bots": 0.45, "agent_share_of_rule_bots": 0.6,
                        "agent_bots": agents, "population_weights": pop, "adaptive_weights": True},
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: arm $ARM, seed $SEED, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, out $OUT"

# 1. PPO
if ! done_ policy; then
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head --range-model "$RANGE"
            --tables "$PPO_TABLES" --deep-stacks 0.5 --p-self 0.20 --p-pool 0.35 --p-heads-up 1.0
            --population --mix-pool 0 --pop-weights "$POP_WEIGHTS" --agent-bots "$AGENT_BOTS" --agent-share 0.6
            --style-share 0 --adaptive-bots --balance-hands
            --freezeout 0.6 --tilt --tilt-extreme 0.25 --tendency-dropout 0.2 --tendency-noise 0.2
            --persist-sessions --pool-anchors "$ANCHORS" --anchor-picks 2
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target 0.5 --iters "$ITERS"
            --reward-unit base_bb --cross-hand
            --torch-threads "$TORCH_THREADS" --seed "$SEED" ${RULE[@]+"${RULE[@]}"})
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
        log "policy: PPO ($ARM, from the v6 student) for up to $ITERS iterations or ${left}s"
        $PY training/ppo.py "${common[@]}" --init-from "$STUDENT" --time-limit-s "$left" \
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
LIMITED=0; [ -f "$OUT/policy/policy_$FINAL.npz" ] || LIMITED=1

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

# 3. selection on the development seeds, written before any confirmation run
if [ ! -f "$OUT/primary.json" ]; then
    $PY - "$E" "$OUT/primary.json" "$LIMITED" $REACHED <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bot"); sys.path.insert(0, ".")
from sim.v4_report import heads_up, load
e, out, limited, *reached = sys.argv[1:]
e = Path(e)
base = load(e / "dev_v3.json")
scores = {}
for c in reached:
    per_opp, _, _ = heads_up(load(e / f"dev_ck{c}.json"), base)
    scores[c] = sum(per_opp[k][0] for k in ("rival", "phh") if k in per_opp)
best = max(reached, key=lambda c: (round(scores[c], 6), int(c)))
json.dump({"primary": f"ck{best}", "budget_limited": int(limited), "reached": " ".join(reached),
           "selected_by": "rival + PHH freezeout points over v3, development seeds",
           "dev_scores_points": {f"ck{c}": round(100 * s, 2) for c, s in scores.items()}}, open(out, "w"), indent=2)
EOF
fi
PRIMARY=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['primary'][2:])" "$OUT/primary.json")
log "primary checkpoint: $PRIMARY (selected on the development seeds; budget-limited: $LIMITED); reached:$REACHED"

# 4. confirmation on separate seeds
CONFIRM="v3 v6 ck$PRIMARY"
[ "$PRIMARY" = "${REACHED##* }" ] || CONFIRM="$CONFIRM ck${REACHED##* }"
for tag in $CONFIRM; do
    freezeouts $tag $CONF_SEED "$CONF_SCALE" "$E/conf_$tag.json"
    rival_cash $tag $CONF_SEED "$E/cash_$tag.json"
done

$PY sim/hu_fresh_report.py "$OUT" --out "$OUT/report.md" > /dev/null
if [ "$PRIMARY" != "${REACHED##* }" ]; then
    last=ck${REACHED##* }
    $PY - "$E" "$last" >> "$OUT/report.md" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, "bot"); sys.path.insert(0, ".")
from sim.hu_fresh_report import cash_diff, fz_diff
from sim.v4_report import load
e, last = Path(sys.argv[1]), sys.argv[2]
d = fz_diff(load(e / f"conf_{last}.json"), load(e / "conf_v3.json"))
print(f"\nLast checkpoint, confirmation seeds: {last} minus v3: rival freezeouts {d.get('rival', '-')} points, "
      f"PHH freezeouts {d.get('phh', '-')} points, rival cash "
      f"{cash_diff(load(e / f'cash_{last}.json'), load(e / 'cash_v3.json'))} bb/100.")
EOF
fi
log "done"
