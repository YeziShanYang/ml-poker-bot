#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up training against copies of recorded Chipzen bots, on the corrected heads-up setup
# (PLAN.md: "Use the copies in heads-up training and as a held-out test" and "Corrected
# heads-up control run"). One run; nothing ships.
#
#   start:     the v6 heads-up distilled student (as the warm, cover and reward arms).
#   sessions:  20% self-play, 30% pool, 50% rule-bot seats. Pool: v3, v6 heads-up, the two
#              reward arms, v5, league round 3 and its round 5 exploiter (2 of the 4 pool
#              opponents each iteration), each with its own range model.
#   rule bots: 80% agent bots, 20% population (reg 0.35, lag 0.25, overbettor 0.15, maniac 0.10,
#              nit 0.075, limper 0.075). Agent bots: the CFR family (cfr_bot and its styled variants
#              at weight 1, sim_bot 0.5; every one plays the blueprint nearest the hand's stack
#              depth, 7 to 100 bb) and the training copies, each copy at an equal weight that
#              together give the copies COPY_TO_CFR times the CFR family's weight (default 5/3:
#              about 25% of all sessions copies, 15% CFR, 10% population). Weights fade toward a
#              quarter as the learner beats a bot (--adaptive-bots), never below.
#   copies:    SPLIT (`chipzen_clone.py split`): training copies are seats here; held-out copies, the
#              population copy and copies that are not usable never are. The copy network is
#              CLONE_MODEL.
#   reads:     the live bot's read inputs in training: the 4-bet prior and TRAIN_EQ equity deals.
#              New checkpoints are scored with the same TRAIN_EQ; v6 always at its deployment
#              settings (8,000 deals, the prior).
#   other:     freezeouts on Chipzen's levels for 60% of sessions, rewards per starting big blind with
#              returns across hands, no exploit_bot.
#   schedule:  ITERS PPO iterations or PPO_SECONDS of training, whichever comes first (JOB_END
#              leaves EVAL_RESERVE for evaluation).
#
# Evaluation: duplicate freezeouts on Chipzen's blind levels, luck-adjusted, no solver, all-in
# check at 0.02.
#   curve:        CURVE checkpoints and v6 against every held-out copy (DEV_COPY_PAIRS each) and
#                 the rival (DEV_RIVAL_PAIRS) on the development seeds;
#   selection:    the highest mean match-win rate over the held-out copies and the rival (each
#                 counting once), development seeds, ties to the later checkpoint; written to
#                 primary.json before any confirmation run;
#   confirmation: v6, the selected checkpoint and the last one on separate seeds: every held-out
#                 copy and the population copy (CONF_COPY_PAIRS each), every training copy
#                 (CONF_TRAIN_PAIRS each, labeled training opponents), the rival (400), the PHH
#                 bot (200) and cfr_bot (200).
# report.md (sim/hu_copies_report.py; THRESHOLDS counts held-out copies above those win rates).
#
# Stages write OUT/<stage>.done or their output file, so a rerun resumes. Run from the repository
# root: SPLIT=<split.json> bash training/hu_copies.sh
set -euo pipefail
SEED=${SEED:-929}
OUT=${OUT:-training/runs/hu_copies_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
RUNS=training/runs
MODELS=bot/models
V6=$RUNS/v6_hu_s616
RANGE=$V6/range.npz
STUDENT=$V6/distill/student.npz
SPLIT=${SPLIT:-$RUNS/chipzen_clone/split.json}
export CLONE_MODEL=${CLONE_MODEL:-$RUNS/chipzen_clone/clone.npz}
export PHH_MODEL=${PHH_MODEL:-$RUNS/v4_sizing/phh_bot.npz}
CROSSHAND=$RUNS/hu_crosshand_s727/policy/policy_latest.npz  # iteration 300
BASEBB=$RUNS/hu_basebb_s727/policy/policy_0300.npz
ANCHORS=${ANCHORS:-$MODELS/policy.npz@$MODELS/range.npz,$V6/cand_models/policy.npz,$CROSSHAND,$BASEBB,$RUNS/v5_s515/cand_models/policy.npz@$RUNS/v5_s515/cand_models/range.npz,$RUNS/league/r3/policy/policy_latest.npz@$MODELS/range.npz,$RUNS/league/r5/exploiter/policy_latest.npz@$MODELS/range.npz}
ITERS=${ITERS:-400}
PPO_SECONDS=${PPO_SECONDS:-30600}
JOB_END=${JOB_END:-}               # epoch seconds; training stops early enough to leave EVAL_RESERVE
EVAL_RESERVE=${EVAL_RESERVE:-9000}
PPO_SAMPLES=${PPO_SAMPLES:-4000}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
TRAIN_EQ=${TRAIN_EQ:-2000}         # equity deals in training and when scoring new checkpoints: 8000 made
                                   # rollouts about four times slower, 2000 about 1.5 times
DEPLOY_EQ=8000                     # v6 at its deployment settings
POP_WEIGHTS=reg=0.35,lag=0.25,overbettor=0.15,maniac=0.10,nit=0.075,limper=0.075,station=0
CFR_BOTS=cfr_bot,cfr_grinder,cfr_punisher,cfr_value,cfr_bluff,sim_bot=0.5
CFR_UNITS=5.5                      # the CFR family's total weight above
COPY_TO_CFR=${COPY_TO_CFR:-1.6667}
AGENT_SHARE=${AGENT_SHARE:-0.8}
CURVE=${CURVE:-0025 0050 0075 0100 0150 0200 0250 0300 0400}
DEV_SEED=${DEV_SEED:-29250}
CONF_SEED=${CONF_SEED:-29850}
DEV_COPY_PAIRS=${DEV_COPY_PAIRS:-100}
DEV_RIVAL_PAIRS=${DEV_RIVAL_PAIRS:-200}
CONF_COPY_PAIRS=${CONF_COPY_PAIRS:-500}
CONF_TRAIN_PAIRS=${CONF_TRAIN_PAIRS:-100}
REF_SCALE=${REF_SCALE:-1}          # rival 400, PHH 200, cfr_bot 200 pairs at 1
THRESHOLDS=${THRESHOLDS:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
E=$OUT/eval
mkdir -p "$E" "$OUT/models"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }

# 0. preflight: every intended input must exist; the split travels with the run
need=("$RANGE" "$PHH_MODEL" "$STUDENT" "$CLONE_MODEL" "$SPLIT" field/cfr_data/blueprint.npz
      $MODELS/policy.npz $MODELS/range.npz $V6/cand_models/policy.npz)
for d in 007 010 015 025 040 060; do need+=("field/cfr_data/blueprint_s$d.npz"); done
IFS=, read -r -a anchor_specs <<< "$ANCHORS"
for a in "${anchor_specs[@]}"; do
    need+=("${a%%@*}")
    [ "$a" = "${a#*@}" ] || need+=("${a#*@}")
done
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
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
NEW_EQ=$TRAIN_EQ
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$SEED" "$ITERS" "$PPO_SECONDS" "$DEV_SEED" "$CONF_SEED" "$CURVE" "$POP_WEIGHTS" \
        "$CFR_BOTS" "$COPY_W" "$N_TRAIN" "$AGENT_SHARE" "$TRAIN_EQ" "${need[@]}" <<'EOF'
import hashlib, json, sys
out, seed, iters, secs, dev, conf, curve, pop, cfr, copy_w, n_train, agent_share, eq, *files = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "heads-up training against copies of recorded Chipzen bots", "training_seed": int(seed),
           "initialization": "v6 heads-up distilled student",
           "reward_flags": "--reward-unit base_bb --cross-hand",
           "read_settings": f"{eq} equity deals and the 4-bet prior in training and when scoring new checkpoints; "
                            "v6 at 8000 deals with the prior",
           "planned_iterations": int(iters), "training_cap_s": int(secs),
           "primary_checkpoint": "the curve checkpoint with the highest mean match-win rate over the held-out "
                                 "copies and the rival on the development seeds (ties to the later one)",
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "sessions": {"self": 0.20, "pool": 0.30, "rule_bots": 0.50, "agent_share_of_rule_bots": float(agent_share),
                        "cfr_bots": cfr, "copies": int(n_train), "weight_per_copy": float(copy_w),
                        "population_weights": pop, "adaptive_weights": "300,0.25"},
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: seed $SEED, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS, $N_TRAIN training copies at " \
    "weight $COPY_W, equity deals $TRAIN_EQ, out $OUT"

# 1. PPO
if ! done_ policy; then
    common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head --range-model "$RANGE"
            --tables "$PPO_TABLES" --deep-stacks 0.5 --p-self 0.20 --p-pool 0.30 --p-heads-up 1.0
            --population --mix-pool 0 --pop-weights "$POP_WEIGHTS" --agent-bots "$AGENT_BOTS"
            --agent-share "$AGENT_SHARE" --clone-model "$CLONE_MODEL"
            --style-share 0 --adaptive-bots --balance-hands
            --freezeout 0.6 --tilt --tilt-extreme 0.25 --tendency-dropout 0.2 --tendency-noise 0.2
            --persist-sessions --pool-anchors "$ANCHORS" --anchor-picks 2
            --pool-size 40 --snapshot 5 --workers "$WORKERS" --samples "$PPO_SAMPLES"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target 0.5 --iters "$ITERS"
            --reward-unit base_bb --cross-hand --raise-prior --equity-samples "$TRAIN_EQ"
            --torch-threads "$TORCH_THREADS" --seed "$SEED")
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
        log "policy: PPO from the v6 student for up to $ITERS iterations or ${left}s"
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
          f"mix {r.get('mix')}, results {res}, bot weights {r.get('bot_weights')}")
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
model_dir v6 $V6/cand_models/policy.npz "$RANGE"
REACHED=""
for c in $CURVE; do
    if [ -f "$OUT/policy/policy_$c.npz" ]; then
        model_dir ck$c "$OUT/policy/policy_$c.npz" "$RANGE"
        REACHED="$REACHED $c"
    fi
done
[ -n "$REACHED" ] || { log "no planned checkpoint reached"; exit 1; }
LAST=${REACHED##* }
LIMITED=0; [ -f "$OUT/policy/policy_${CURVE##* }.npz" ] || LIMITED=1

hero() {  # TAG -> match_risk flags for that policy's read settings
    local eq=$NEW_EQ
    [ "$1" = v6 ] && eq=$DEPLOY_EQ
    echo "--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz \
--tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples $eq --models $OUT/models/$1"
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

# 2. learning curve on the development seeds
for tag in v6 $(for c in $REACHED; do echo ck$c; done); do
    run_mr $tag $DEV_SEED "$E/dev_${tag}_copies.json" "$HELD" --pairs "$DEV_COPY_PAIRS"
    run_mr $tag $DEV_SEED "$E/dev_${tag}_ref.json" rival --pairs "$DEV_RIVAL_PAIRS"
done

# 3. selection on the development seeds, written before any confirmation run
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
scores = {f"ck{c}": score(f"ck{c}") for c in reached}
best = max(reached, key=lambda c: (round(scores[f"ck{c}"], 6), int(c)))
json.dump({"primary": f"ck{best}", "last": f"ck{last}", "budget_limited": int(limited), "reached": " ".join(reached),
           "selected_by": "mean luck-adjusted match wins over the held-out copies and the rival, development seeds",
           "dev_scores": {k: round(100 * v, 2) for k, v in scores.items()},
           "v6_dev_score": round(100 * score("v6"), 2)}, open(run / "primary.json", "w"), indent=2)
EOF
fi
PRIMARY=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['primary'])" "$OUT/primary.json")
log "primary checkpoint: $PRIMARY (development seeds; budget-limited: $LIMITED); reached:$REACHED"

# 4. confirmation on separate seeds
for tag in $(echo v6 "$PRIMARY" "ck$LAST" | tr ' ' '\n' | awk '!seen[$0]++'); do
    run_mr $tag $CONF_SEED "$E/conf_${tag}_heldout.json" "$HELD,clone:pop" --pairs "$CONF_COPY_PAIRS"
    run_mr $tag $CONF_SEED "$E/conf_${tag}_train.json" "$TRAIN" --pairs "$CONF_TRAIN_PAIRS"
    run_mr $tag $CONF_SEED "$E/conf_${tag}_ref.json" rival,phh,x:cfr_bot --pairs-scale "$REF_SCALE"
done

$PY sim/hu_copies_report.py "$OUT" --out "$OUT/report.md" --thresholds "$THRESHOLDS" > /dev/null
log "done"
