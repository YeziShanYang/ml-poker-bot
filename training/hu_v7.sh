#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# v7 heads-up (PLAN.md): one network that reads its opponent and decides, trained on the match
# objective. One run; nothing ships.
#
#   1. recorded matches -> real.npz (chipzen_real.py), for the card-prediction loss on real hands;
#   2. init: the public trunk from the trained opponent model (PUB), a fresh policy trunk (width 128);
#   3. distill: the reference heads-up policy (TEACHER, at the read settings it trained with) plays
#      the training mix; the policy trunk learns its action mix, the value head the match objective's
#      returns, and Phi (the match-win potential behind the per-hand rewards) is refit to its episodes;
#   4. PPO on the match objective (payoff 1 for winning the freezeout; per-hand rewards are
#      potential-based shaping, all-in luck removed) with the card-prediction loss on simulated and
#      recorded hands. Every session is a heads-up freezeout on Chipzen's levels. Opponents: 20%
#      self-play, 30% pool (the hu_copies anchors and the teacher, each with its own range model,
#      plus v7 snapshots), 50% rule bots: 80% agent bots (the CFR family and the training copies, the
#      copies weighted to about a quarter of all sessions, as hu_copies.sh) and 20% population;
#   5. evaluation, duplicate freezeouts on Chipzen's blind levels, luck-adjusted:
#        curve:        v7 checkpoints, v6 and the reference against every held-out copy and the rival
#                      on the development seeds;
#        selection:    the v7 checkpoint with the highest mean over the held-out copies and the rival
#                      (each counting once), written to primary.json before any confirmation run;
#        confirmation: v6 (deployment settings), the reference (its training settings), the selected
#                      and the last v7 checkpoint on separate seeds: every held-out copy and the
#                      population copy, every training copy, the rival, the PHH bot and cfr_bot;
#   6. report.md (sim/hu_v7_report.py).
#
# Stages write OUT/<stage>.done or their output, so a rerun resumes. Run from the repository root.
set -euo pipefail
SEED=${SEED:-1031}
OUT=${OUT:-training/runs/hu_v7_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
RUNS=training/runs
MODELS=bot/models
V6=$RUNS/v6_hu_s616
RANGE=$V6/range.npz
PUB=${PUB:-$RUNS/opp1d/C60/stage_b.pt}
TEACHER=${TEACHER:-$RUNS/hu_copies_s929/policy/policy_0250.npz}
PAIRS=${PAIRS:-$RUNS/v7_tables/preflop_pairs.npz}
REAL_DIR=${REAL_DIR:-$RUNS/chipzen_top_cards}
SPLIT=${SPLIT:-$RUNS/chipzen_clone/split.json}
export CLONE_MODEL=${CLONE_MODEL:-$RUNS/chipzen_clone/clone.npz}
export PHH_MODEL=${PHH_MODEL:-$RUNS/v4_sizing/phh_bot.npz}
CROSSHAND=$RUNS/hu_crosshand_s727/policy/policy_latest.npz
BASEBB=$RUNS/hu_basebb_s727/policy/policy_0300.npz
ANCHORS=${ANCHORS:-$MODELS/policy.npz@$MODELS/range.npz,$V6/cand_models/policy.npz,$CROSSHAND,$BASEBB,$RUNS/v5_s515/cand_models/policy.npz@$RUNS/v5_s515/cand_models/range.npz,$RUNS/league/r3/policy/policy_latest.npz@$MODELS/range.npz,$RUNS/league/r5/exploiter/policy_latest.npz@$MODELS/range.npz,$TEACHER}
TEACHER_EQ=${TEACHER_EQ:-2000}      # the teacher's (and pool v6 seats') equity deals, as it trained
DEPLOY_EQ=8000                      # v6 at its deployment settings
DISTILL_DECISIONS=${DISTILL_DECISIONS:-1000000}
DISTILL_EPOCHS=${DISTILL_EPOCHS:-20}
DISTILL_SAMPLES=${DISTILL_SAMPLES:-4000}
DISTILL_DEADLINE=${DISTILL_DEADLINE:-}  # epoch seconds after which no distillation epoch starts
ITERS=${ITERS:-400}
PPO_SECONDS=${PPO_SECONDS:-34200}
JOB_END=${JOB_END:-}
EVAL_RESERVE=${EVAL_RESERVE:-10800}
PPO_SAMPLES=${PPO_SAMPLES:-3000}
SNAPSHOT=${SNAPSHOT:-5}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
POP_WEIGHTS=reg=0.35,lag=0.25,overbettor=0.15,maniac=0.10,nit=0.075,limper=0.075,station=0
CFR_BOTS=cfr_bot,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff,sim_bot=0.5
CFR_UNITS=5.5
COPY_TO_CFR=${COPY_TO_CFR:-1.6667}
AGENT_SHARE=${AGENT_SHARE:-0.8}
CURVE=${CURVE:-0025 0050 0075 0100 0150 0200 0250 0300 0400}
DEV_SEED=${DEV_SEED:-31250}
CONF_SEED=${CONF_SEED:-31850}
DEV_COPY_PAIRS=${DEV_COPY_PAIRS:-100}
DEV_RIVAL_PAIRS=${DEV_RIVAL_PAIRS:-200}
CONF_COPY_PAIRS=${CONF_COPY_PAIRS:-500}
CONF_TRAIN_PAIRS=${CONF_TRAIN_PAIRS:-100}
REF_SCALE=${REF_SCALE:-1}
THRESHOLDS=${THRESHOLDS:-}
REAL_MAX_MATCHES=${REAL_MAX_MATCHES:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
E=$OUT/eval
mkdir -p "$E" "$OUT/models"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }

# 0. preflight
need=("$RANGE" "$PHH_MODEL" "$PUB" "$TEACHER" "$PAIRS" "$CLONE_MODEL" "$SPLIT" field/cfr_data/blueprint.npz
      $MODELS/policy.npz $MODELS/range.npz $V6/cand_models/policy.npz)
for d in 007 010 015 025 040 060; do need+=("field/cfr_data/blueprint_s$d.npz"); done
IFS=, read -r -a anchor_specs <<< "$ANCHORS"
for a in "${anchor_specs[@]}"; do
    need+=("${a%%@*}")
    [ "$a" = "${a#*@}" ] || need+=("${a#*@}")
done
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
[ -d "$REAL_DIR" ] || { log "missing recorded matches $REAL_DIR"; exit 1; }
[ -f "$OUT/split.json" ] || cp "$SPLIT" "$OUT/split.json"
cmp -s "$SPLIT" "$OUT/split.json" || { log "$SPLIT differs from the run's split.json"; exit 1; }
read -r HELD TRAIN N_TRAIN < <($PY - "$OUT/split.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(",".join("clone:" + k for k in d["heldout"]), ",".join("clone:" + k for k in d["train"]), len(d["train"]))
EOF
)
[ "$N_TRAIN" -gt 0 ] || { log "no training copies in the split"; exit 1; }
COPY_W=$($PY -c "import sys; print(round(float(sys.argv[1]) * float(sys.argv[2]) / int(sys.argv[3]), 4))" \
    "$CFR_UNITS" "$COPY_TO_CFR" "$N_TRAIN")
AGENT_BOTS="$CFR_BOTS,$($PY -c "import sys; print(','.join(f'{k}={sys.argv[2]}' for k in sys.argv[1].split(',')))" \
    "$TRAIN" "$COPY_W")"
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$SEED" "$PUB" "$TEACHER" "$TEACHER_EQ" "$DISTILL_DECISIONS" "$ITERS" "$PPO_SECONDS" \
        "$DEV_SEED" "$CONF_SEED" "$CURVE" "$POP_WEIGHTS" "$CFR_BOTS" "$COPY_W" "$N_TRAIN" "$AGENT_SHARE" \
        "${need[@]}" <<'EOF'
import hashlib, json, sys
(out, seed, pub, teacher, teq, dd, iters, secs, dev, conf, curve, pop, cfr, copy_w, n_train, agent_share,
 *files) = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "v7 heads-up: one network reading opponents and acting, trained on the match objective",
           "seed": int(seed), "public_trunk": pub, "teacher": f"{teacher} ({teq} equity deals, 4-bet prior)",
           "distill_decisions": int(dd), "planned_iterations": int(iters), "training_cap_s": int(secs),
           "objective": "match win (1/0); per-hand potential-based shaping with Phi = W(share; edge), refit "
                        "to the teacher's episodes",
           "primary_checkpoint": "the v7 curve checkpoint with the highest mean match-win rate over the held-out "
                                 "copies and the rival on the development seeds (ties to the later one)",
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "sessions": {"freezeouts": 1.0, "self": 0.20, "pool": 0.30, "rule_bots": 0.50,
                        "agent_share_of_rule_bots": float(agent_share), "cfr_bots": cfr, "copies": int(n_train),
                        "weight_per_copy": float(copy_w), "population_weights": pop, "adaptive_weights": "300,0.25"},
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: seed $SEED, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, $N_TRAIN training copies at weight $COPY_W"

MIX=(--tables "$PPO_TABLES" --p-self 0.20 --p-pool 0.30 --population --mix-pool 0 --pop-weights "$POP_WEIGHTS"
     --agent-bots "$AGENT_BOTS" --agent-share "$AGENT_SHARE" --clone-model "$CLONE_MODEL" --style-share 0
     --tilt --tilt-extreme 0.25 --range-model "$RANGE" --equity-samples "$TEACHER_EQ" --raise-prior
     --pool-anchors "$ANCHORS" --pairs "$PAIRS" --workers "$WORKERS" --torch-threads "$TORCH_THREADS")

# 1. recorded matches
if [ ! -s "$OUT/real.npz" ]; then
    log "parsing recorded matches"
    $PY -I training/chipzen_real.py "$REAL_DIR" "$OUT/real.npz" --workers "$WORKERS" \
        ${REAL_MAX_MATCHES:+--max-matches "$REAL_MAX_MATCHES"} > "$OUT/real.log" 2>&1 \
        || { log "chipzen_real failed"; exit 1; }
fi
CARDS=(--real "$OUT/real.npz" --split "$OUT/split.json")

# 2. init
if [ ! -f "$OUT/init/init.pt" ]; then
    $PY training/v7_ppo.py init --out "$OUT/init" --pub "$PUB" --seed "$SEED" > "$OUT/init.out" 2>&1
    log "init: $(tail -n 1 "$OUT/init.out")"
fi

# 3. distill
if ! done_ distill; then
    log "distill: $DISTILL_DECISIONS teacher decisions, up to $DISTILL_EPOCHS epochs"
    $PY training/v7_ppo.py distill --out "$OUT/distill" --init "$OUT/init/init.pt" --teacher "$TEACHER" \
        "${MIX[@]}" "${CARDS[@]}" --decisions "$DISTILL_DECISIONS" --samples "$DISTILL_SAMPLES" \
        --epochs "$DISTILL_EPOCHS" --lr 0.0005 --lr-end 0.0001 --seed "$SEED" \
        ${DISTILL_DEADLINE:+--deadline "$DISTILL_DEADLINE"} >> "$OUT/distill.out" 2>&1
    [ -f "$OUT/distill/student.pt" ] || { log "distillation produced no student"; exit 1; }
    log "distill: $(grep 'best val KL' "$OUT/distill.out" | tail -n 1); $(grep 'Phi refit' "$OUT/distill.out" | tail -n 1 | cut -c1-200)"
    mark distill
fi

# 4. PPO
if ! done_ policy; then
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    if [ -n "$JOB_END" ]; then
        by_job=$(( JOB_END - $(date +%s) - EVAL_RESERVE ))
        left=$(( left < by_job ? left : by_job ))
    fi
    left=$(( left > 60 ? left : 60 ))
    common=(--out "$OUT/policy" "${MIX[@]}" "${CARDS[@]}" --persist-sessions --anchor-picks 2 --pool-size 40
            --snapshot "$SNAPSHOT" --samples "$PPO_SAMPLES" --iters "$ITERS" --lr 0.0002 --lr-end 0.00005
            --entropy-start 0.008 --entropy-target 0.5 --adaptive-bots --balance-hands --seed "$SEED"
            --time-limit-s "$left")
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY training/v7_ppo.py ppo "${common[@]}" --resume "$OUT/policy/checkpoint.pt" >> "$OUT/policy.out" 2>&1
    else
        log "policy: PPO from the distilled student for up to $ITERS iterations or ${left}s"
        $PY training/v7_ppo.py ppo "${common[@]}" --init "$OUT/distill/student.pt" \
            --objective "$OUT/distill/objective.json" > "$OUT/policy.out" 2>&1
    fi
    $PY - "$OUT/policy/log.jsonl" > "$OUT/policy_summary.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
secs = sum(r["rollout_s"] + r["learn_s"] for r in rows)
print(f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions, {secs / 3600:.2f} h, "
      f"{secs / max(1, len(rows)):.0f} s per iteration")
for r in rows[:1] + rows[-1:]:
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, card {r.get('card_sim')}/{r.get('card_real')}, "
          f"mix {r.get('mix')}, matches {r.get('matches')}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# 5. evaluation
model_dir() {  # TAG POLICY RANGE: the shipped folder with the policy and range model swapped
    local d=$OUT/models/$1
    rm -rf "$d"
    mkdir -p "$d"
    cp $MODELS/*.npz "$d/"
    cp "$2" "$d/policy.npz"
    cp "$3" "$d/range.npz"
}
model_dir v6 "$V6/cand_models/policy.npz" "$RANGE"
model_dir ref "$TEACHER" "$RANGE"
REACHED=""
for c in $CURVE; do
    if [ -f "$OUT/policy/policy_$c.npz" ]; then
        d=$OUT/models/v7_$c
        mkdir -p "$d"
        cp "$OUT/policy/policy_$c.npz" "$d/v7.npz"
        cp "$PAIRS" "$d/preflop_pairs.npz"
        REACHED="$REACHED $c"
    fi
done
[ -n "$REACHED" ] || { log "no planned checkpoint reached"; exit 1; }
LAST=${REACHED##* }
LIMITED=0; [ -f "$OUT/policy/policy_${CURVE##* }.npz" ] || LIMITED=1

hero() {  # TAG -> match_risk flags for that policy
    case $1 in
        v6) echo "--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz \
--tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples $DEPLOY_EQ --models $OUT/models/v6" ;;
        ref) echo "--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz \
--tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples $TEACHER_EQ --models $OUT/models/ref" ;;
        *) echo "--v7 $OUT/models/$1" ;;
    esac
}
run_mr() {  # TAG SEED OUT OPPONENTS [pair flags...]
    local tag=$1 seed=$2 out=$3 opps=$4
    shift 4
    [ -f "$out" ] && return 0
    # shellcheck disable=SC2046
    $PY sim/match_risk.py --opponents "$opps" "$@" --levels chipzen $(hero "$tag") \
        --workers "$WORKERS" --seed "$seed" --out "$out" > "${out%.json}.txt" 2>&1
    log "$(basename "$out") done"
}

for tag in v6 ref $(for c in $REACHED; do echo v7_$c; done); do
    run_mr "$tag" "$DEV_SEED" "$E/dev_${tag}_copies.json" "$HELD" --pairs "$DEV_COPY_PAIRS"
    run_mr "$tag" "$DEV_SEED" "$E/dev_${tag}_ref.json" rival --pairs "$DEV_RIVAL_PAIRS"
done

if [ ! -f "$OUT/primary.json" ]; then
    $PY - "$OUT" "$LIMITED" "$LAST" $REACHED <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bot"); sys.path.insert(0, ".")
from sim.hu_copies_report import merged, selection_score
run, limited, last, *reached = sys.argv[1:]
run = Path(run)
held = ["clone:" + k for k in json.loads((run / "split.json").read_text())["heldout"]]
score = lambda t: selection_score(merged([run / "eval" / f"dev_{t}_copies.json", run / "eval" / f"dev_{t}_ref.json"]), held)  # noqa: E731
scores = {f"v7_{c}": score(f"v7_{c}") for c in reached}
best = max(reached, key=lambda c: (round(scores[f"v7_{c}"], 6), int(c)))
json.dump({"primary": f"v7_{best}", "last": f"v7_{last}", "budget_limited": int(limited), "reached": " ".join(reached),
           "selected_by": "mean luck-adjusted match wins over the held-out copies and the rival, development seeds",
           "dev_scores": {k: round(100 * v, 2) for k, v in scores.items()},
           "v6_dev_score": round(100 * score("v6"), 2), "ref_dev_score": round(100 * score("ref"), 2)},
          open(run / "primary.json", "w"), indent=2)
EOF
fi
PRIMARY=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['primary'])" "$OUT/primary.json")
log "primary checkpoint: $PRIMARY (development seeds; budget-limited: $LIMITED); reached:$REACHED"

for tag in $(echo v6 ref "$PRIMARY" "v7_$LAST" | tr ' ' '\n' | awk '!seen[$0]++'); do
    run_mr "$tag" "$CONF_SEED" "$E/conf_${tag}_heldout.json" "$HELD,clone:pop" --pairs "$CONF_COPY_PAIRS"
    run_mr "$tag" "$CONF_SEED" "$E/conf_${tag}_train.json" "$TRAIN" --pairs "$CONF_TRAIN_PAIRS"
    run_mr "$tag" "$CONF_SEED" "$E/conf_${tag}_ref.json" rival,phh,x:cfr_bot --pairs-scale "$REF_SCALE"
done

$PY sim/hu_v7_report.py "$OUT" --out "$OUT/report.md" --thresholds "$THRESHOLDS" > /dev/null
log "done"
