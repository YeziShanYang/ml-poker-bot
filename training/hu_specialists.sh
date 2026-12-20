#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up specialists against fixed copies of recorded Chipzen bots: a measure of how much a
# copy can be exploited by a policy that knows exactly which opponent it faces (PLAN.md,
# fixed-opponent specialists). One specialist per copy, trained in parallel; nothing ships.
#
#   start:     the hu_copies_s929 checkpoint 250 policy with the v6 heads-up range model it trained
#              with, the same read settings (TRAIN_EQ equity deals and the 4-bet prior) and reward flags
#              (rewards per starting big blind, returns across hands).
#   opponent:  only its copy (`clone:<key>` from CLONE_MODEL): no self-play, pool, population or other
#              bots. Every session is a heads-up freezeout on Chipzen's blind levels.
#   schedule:  ITERS PPO iterations or PPO_SECONDS of training each, whichever comes first, CPUS split
#              evenly between the specialists (JOB_END leaves EVAL_RESERVE for evaluation).
#
# Evaluation per copy: duplicate freezeouts on Chipzen's levels, luck-adjusted, no solver, all-in
# check at 0.02, every policy at TRAIN_EQ deals with the prior; the starting policy and the
# specialist's checkpoints play the same decks.
#   curve:        the starting policy and CURVE checkpoints against the copy (DEV_PAIRS) on the
#                 development seeds;
#   selection:    the checkpoint with the highest win rate there (ties to the later one), written to
#                 <copy>/primary.json before any confirmation run;
#   confirmation: the starting policy, the selected checkpoint and the last one against the copy
#                 (CONF_PAIRS) on separate seeds.
# report.md (training/specialists_report.py).
#
# Stages write their output file or <stage>.done, so a rerun resumes. Run from the repository root:
#   COPIES=<key>,<key>,<key> bash training/hu_specialists.sh
#
# Transfer check: with EVAL_CLONE_MODEL set to a copy network fitted on other matches of the same
# bots (chipzen_clone.py train --half A/B), every evaluation plays that network's copy instead, so
# the result shows how much of a specialist's gain carries over to data it never trained against.
#
# Earlier specialists: with PRIOR_DIR set, a file <copy key>.npz there (a policy trained before
# against an earlier copy of the same bot) is also scored on the confirmation seeds.
set -euo pipefail
COPIES=${COPIES:?COPIES must list the copy keys, comma-separated}
SEED=${SEED:-939}
OUT=${OUT:-training/runs/hu_specialists_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
RUNS=training/runs
MODELS=bot/models
RANGE=$RUNS/v6_hu_s616/range.npz
START=${START:-$RUNS/hu_copies_s929/policy/policy_0250.npz}
export CLONE_MODEL=${CLONE_MODEL:-$RUNS/chipzen_clone/clone.npz}
EVAL_CLONE_MODEL=${EVAL_CLONE_MODEL:-$CLONE_MODEL}
PRIOR_DIR=${PRIOR_DIR:-}           # optional: earlier specialists as <copy key>.npz
ITERS=${ITERS:-150}
PPO_SECONDS=${PPO_SECONDS:-10800}
JOB_END=${JOB_END:-}               # epoch seconds
EVAL_RESERVE=${EVAL_RESERVE:-3600}
SNAPSHOT=${SNAPSHOT:-5}
TRAIN_EQ=${TRAIN_EQ:-2000}
CURVE=${CURVE:-0010 0025 0050 0075 0100 0125 0150}
DEV_SEED=${DEV_SEED:-39250}
CONF_SEED=${CONF_SEED:-39850}
DEV_PAIRS=${DEV_PAIRS:-100}
CONF_PAIRS=${CONF_PAIRS:-500}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IFS=, read -r -a KEYS <<< "$COPIES"
N=${#KEYS[@]}
PER=$(( CPUS / N > 0 ? CPUS / N : 1 ))                  # workers per specialist
TORCH_THREADS=${TORCH_THREADS:-$(( PER / 2 > 0 ? PER / 2 : 1 ))}
PPO_SAMPLES=${PPO_SAMPLES:-$(( 40000 / PER ))}            # per worker: about 40,000 decisions per iteration
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
mkdir -p "$OUT/models"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
short() { echo "${1:0:8}"; }

# 0. preflight: every input must exist
need=("$RANGE" "$START" "$CLONE_MODEL" "$EVAL_CLONE_MODEL" $MODELS/tournament.npz $MODELS/tournament_table.npz)
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
# every copy needs its own vector in both copy networks (a bot without one plays the population copy)
$PY - "$CLONE_MODEL" "$EVAL_CLONE_MODEL" "${KEYS[@]}" <<'EOF' || { log "a copy key has no own vector"; exit 1; }
import json, sys
import numpy as np
nets, keys = sys.argv[1:3], sys.argv[3:]
missing = [(n, k) for n in nets for k in keys if k not in json.loads(str(np.load(n)["meta"]))["bots"]]
print("\n".join(f"{n}: no vector for {k}" for n, k in missing))
sys.exit(1 if missing else 0)
EOF
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$SEED" "$ITERS" "$PPO_SECONDS" "$DEV_SEED" "$CONF_SEED" "$CURVE" "$TRAIN_EQ" \
        "$COPIES" "$PER" "${need[@]}" <<'EOF'
import hashlib, json, sys
out, seed, iters, secs, dev, conf, curve, eq, copies, per, *files = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "heads-up specialists against fixed copies", "training_seed": int(seed),
           "initialization": "hu_copies_s929 checkpoint 250", "copies": copies.split(","),
           "opponents": "only the specialist's copy (no self-play, pool or other bots)",
           "reward_flags": "--reward-unit base_bb --cross-hand", "sessions": "heads-up freezeouts on Chipzen levels",
           "read_settings": f"{eq} equity deals and the 4-bet prior, in training and evaluation",
           "planned_iterations": int(iters), "training_cap_s": int(secs), "workers_per_specialist": int(per),
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "selection": "highest development-seed win rate against the copy, ties to the later checkpoint",
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: seed $SEED, cpus $CPUS, $N specialists with $PER workers and $TORCH_THREADS torch threads each, " \
    "equity deals $TRAIN_EQ, out $OUT"

# 1. PPO, one process per copy
train_one() {  # KEY INDEX
    local key=$1 i=$2 d=$OUT/$(short "$1")
    mkdir -p "$d"
    [ -f "$d/policy.done" ] && return 0
    local common=(--out "$d/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head --range-model "$RANGE"
                  --tables "$PPO_TABLES" --deep-stacks 0.5 --p-self 0 --p-pool 0 --p-heads-up 1.0
                  --population --mix-pool 0 --agent-bots "clone:$key" --agent-share 1.0 --clone-model "$CLONE_MODEL"
                  --style-share 0 --freezeout 1.0 --tendency-dropout 0.2 --tendency-noise 0.2
                  --persist-sessions --pool-size 40 --snapshot "$SNAPSHOT" --workers "$PER" --samples "$PPO_SAMPLES"
                  --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target 0.5 --iters "$ITERS"
                  --reward-unit base_bb --cross-hand --raise-prior --equity-samples "$TRAIN_EQ"
                  --torch-threads "$TORCH_THREADS" --seed $(( SEED + i )))
    [ -f "$d/policy_start_ts" ] || date +%s > "$d/policy_start_ts"
    local left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$d/policy_start_ts")) ))
    if [ -n "$JOB_END" ]; then
        local by_job=$(( JOB_END - $(date +%s) - EVAL_RESERVE ))
        left=$(( left < by_job ? left : by_job ))
    fi
    left=$(( left > 60 ? left : 60 ))
    if [ -f "$d/policy/checkpoint.pt" ]; then
        log "$(short "$key"): resuming PPO, ${left}s left"
        $PY training/ppo.py "${common[@]}" --resume "$d/policy/checkpoint.pt" --time-limit-s "$left" \
            >> "$d/policy.out" 2>&1
    else
        log "$(short "$key"): PPO from checkpoint 250 for up to $ITERS iterations or ${left}s"
        $PY training/ppo.py "${common[@]}" --init-from "$START" --time-limit-s "$left" > "$d/policy.out" 2>&1
    fi
    touch "$d/policy.done"
}
PIDS=()
for i in "${!KEYS[@]}"; do
    train_one "${KEYS[$i]}" "$i" &
    PIDS+=($!)
done
FAILED=0
for p in "${PIDS[@]}"; do wait "$p" || FAILED=1; done
[ "$FAILED" = 0 ] || { log "a PPO run failed; see <copy>/policy.out"; exit 1; }
log "training done"

# model directories: the shipped folder with the policy and range model swapped
model_dir() {  # DIR POLICY
    local d=$1
    rm -rf "$d"
    mkdir -p "$d"
    cp $MODELS/*.npz "$d/"
    cp "$2" "$d/policy.npz"
    cp "$RANGE" "$d/range.npz"
}
model_dir "$OUT/models/start" "$START"
HERO_FIXED=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
            --tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples "$TRAIN_EQ")
run_mr() {  # MODEL_DIR KEY SEED PAIRS OUT
    [ -f "$5" ] && return 0
    CLONE_MODEL=$EVAL_CLONE_MODEL $PY sim/match_risk.py --opponents "clone:$2" --pairs "$4" --levels chipzen "${HERO_FIXED[@]}" \
        --models "$1" --workers "$PER" --seed "$3" --out "$5" > "${5%.json}.txt" 2>&1
    log "$(short "$2"): $(basename "$5") done"
}

# 2-4. per copy, in parallel: curve, selection, confirmation
evaluate_one() {  # KEY
    local key=$1 d=$OUT/$(short "$1") reached="" c
    mkdir -p "$d/eval"
    for c in $CURVE; do
        if [ -f "$d/policy/policy_$c.npz" ]; then
            [ -d "$d/models/ck$c" ] || model_dir "$d/models/ck$c" "$d/policy/policy_$c.npz"
            reached="$reached $c"
        fi
    done
    if [ -z "$reached" ]; then log "$(short "$key"): no planned checkpoint reached"; return 1; fi
    local last=${reached##* }
    run_mr "$OUT/models/start" "$key" "$DEV_SEED" "$DEV_PAIRS" "$d/eval/dev_start.json"
    for c in $reached; do run_mr "$d/models/ck$c" "$key" "$DEV_SEED" "$DEV_PAIRS" "$d/eval/dev_ck$c.json"; done
    if [ ! -f "$d/primary.json" ]; then
        $PY - "$d" "$key" "$last" $reached <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bot"); sys.path.insert(0, ".")
from sim.hu_copies_report import merged, rate
d, key, last, *reached = sys.argv[1:]
d = Path(d)
score = lambda t: rate(merged([d / "eval" / f"dev_{t}.json"])["clone:" + key])[0]  # noqa: E731
scores = {f"ck{c}": score(f"ck{c}") for c in reached}
best = max(reached, key=lambda c: (round(scores[f"ck{c}"], 6), int(c)))
json.dump({"primary": f"ck{best}", "last": f"ck{last}", "reached": " ".join(reached),
           "selected_by": "highest luck-adjusted match wins against the copy, development seeds",
           "dev_scores": {k: round(100 * v, 2) for k, v in scores.items()},
           "start_dev_score": round(100 * score("start"), 2)}, open(d / "primary.json", "w"), indent=2)
EOF
    fi
    local primary
    primary=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['primary'])" "$d/primary.json")
    log "$(short "$key"): selected $primary (development seeds); reached:$reached"
    run_mr "$OUT/models/start" "$key" "$CONF_SEED" "$CONF_PAIRS" "$d/eval/conf_start.json"
    if [ -n "$PRIOR_DIR" ] && [ -f "$PRIOR_DIR/$key.npz" ]; then
        [ -d "$d/models/prior" ] || model_dir "$d/models/prior" "$PRIOR_DIR/$key.npz"
        run_mr "$d/models/prior" "$key" "$CONF_SEED" "$CONF_PAIRS" "$d/eval/conf_prior.json"
    fi
    for t in $(echo "$primary" "ck$last" | tr ' ' '\n' | awk '!seen[$0]++'); do
        run_mr "$d/models/$t" "$key" "$CONF_SEED" "$CONF_PAIRS" "$d/eval/conf_$t.json"
    done
}
PIDS=()
for key in "${KEYS[@]}"; do
    evaluate_one "$key" &
    PIDS+=($!)
done
FAILED=0
for p in "${PIDS[@]}"; do wait "$p" || FAILED=1; done
[ "$FAILED" = 0 ] || log "an evaluation failed; the report covers what finished"

$PY training/specialists_report.py "$OUT" --out "$OUT/report.md" > /dev/null
log "done"
