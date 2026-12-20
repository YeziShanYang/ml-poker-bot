#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# 6-max trained for the daily event's format (training/event6.py): PPO (training/ppo.py) from the
# deployed 6-max policy, on the event's tables (first-round tables that stop at three, later rounds
# with carried stacks and the blind level reached, final tables played to one with the deployed
# heads-up policy from two players, and a share of single tables), rewarded by the tournament
# objective (training/tourney.py; carried chips valued from the replica, event6.py objective), with
# 6-max copies of the event's field in the other seats. Then the event replica (sim/chipzen_event.py)
# scores checkpoints against the starting policy on the same events:
#
#   held out: the copies fitted on the other half of each bot's recorded matches (COPIES_EVAL),
#             without the fine-tuned copies; the starting policy and each checkpoint;
#   training field: the starting policy and the checkpoint that wins most often on the held-out
#             field, on the copies fitted on all matches with the fine-tuned copies (COPIES_ALL + STRONG).
#
# Missing inputs are made first: the training tables (event6.py pool, copies-only replica events on
# COPIES_ALL) and the objective (event6.py objective, carried chips valued from the starting policy's
# replica events on the training field). STRONG= (empty) runs without fine-tuned copies.
#
# Stages write their output (or OUT/<stage>.done), so a rerun resumes. Run from the repository root.
set -euo pipefail
PY=${PY:-.venv/bin/python}
RUNS=training/runs
OUT=${OUT:-$RUNS/format6/run}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$(( CPUS > 1 ? CPUS - 1 : 1 ))}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
SEED=${SEED:-1661}
BASE=${BASE:-$RUNS/chipzen_v63/bot/models}   # the deployed bot's models (6-max policy, range model, hu/)
POOL=${POOL:-$RUNS/format6/tables.json}
C=${COPIES_DIR:-$RUNS/chipzen_clone6}  # copies run folder (network files, field.json, names.json)
COPIES_TRAIN=${COPIES_TRAIN:-$C/copy6_halfA.npz}
COPIES_EVAL=${COPIES_EVAL:-copy6_halfB.npz}  # file name in $C
COPIES_ALL=${COPIES_ALL:-copy6_all.npz}
STRONG=${STRONG-$RUNS/copy_rl2/lam0.001/policy_00500.npz}  # fine-tuned copies; empty for none
OBJECTIVE=${OBJECTIVE:-$RUNS/format6/objective.json}  # training/event6.py objective (made if missing)
OBJ_BASE=${OBJ_BASE:-$RUNS/sm_v7_s1061/fit0/tourney.json}  # final-table fit the objective starts from
POOL_EVENTS=${POOL_EVENTS:-400}
POOL_SEED=${POOL_SEED:-9100}
SAMPLES=${SAMPLES:-2000}             # learner decisions per worker per iteration
TABLES=${TABLES:-$(( (SAMPLES + 39) / 40 ))}
LR=${LR:-5e-5}
LR_END=${LR_END:-$LR}
P_SELF=${P_SELF:-0.05}
P_POOL=${P_POOL:-0.15}               # the rest of the sessions are field tables (copies)
WARMUP=${WARMUP:-10}
ENTROPY_TARGET=${ENTROPY_TARGET:-0.5}  # the starting policy's entropy on these tables is about 0.54
TRAIN_END=${TRAIN_END:-}             # Unix time to stop training (default: TRAIN_SECONDS from the first start)
TRAIN_SECONDS=${TRAIN_SECONDS:-3600}
EVENTS=${EVENTS:-600}
EVAL_SEED=${EVAL_SEED:-7000}
PICKS=${PICKS:-3}                    # checkpoints scored on the held-out field (evenly spaced, the last included)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
for f in "$BASE/policy.npz" "$BASE/range.npz" "$BASE/hu/policy.npz" "$COPIES_TRAIN" "$C/$COPIES_EVAL" \
         "$C/$COPIES_ALL" "$C/field.json" ${STRONG:+"$STRONG"}; do
    [ -e "$f" ] || { log "missing $f"; exit 1; }
done
replica() {  # replica <out json> <models folder> <copy file in $C> [strong model]
    [ -f "$1" ] && return 0
    $PY -I sim/chipzen_event.py run --copies "$C" --model "$3" --models "$2" --events "$EVENTS" \
        --seed "$EVAL_SEED" --workers "$CPUS" --out "$1" ${4:+--strong-model "$4"} > "${1%.json}.log" 2>&1 \
        || log "evaluation $1 failed"
}
E=$OUT/eval
mkdir -p "$E"

# 0. training tables and objective for this field, when missing
if [ ! -f "$POOL" ]; then
    log "tables: $POOL_EVENTS copies-only events on $C/$COPIES_ALL"
    mkdir -p "$(dirname "$POOL")"
    $PY -I training/event6.py pool --copies "$C" --model "$COPIES_ALL" ${STRONG:+--strong-model "$STRONG"} \
        --events "$POOL_EVENTS" --workers "$CPUS" --seed "$POOL_SEED" --out "$POOL" > "$OUT/pool.log" 2>&1 \
        || { log "tables failed: $(tail -n 3 "$OUT/pool.log")"; exit 1; }
fi
if [ ! -f "$OBJECTIVE" ]; then
    replica "$E/base_strong.json" "$BASE" "$COPIES_ALL" "$STRONG"
    [ -f "$E/base_strong.json" ] || { log "no replica run for the objective"; exit 1; }
    mkdir -p "$(dirname "$OBJECTIVE")"
    $PY -I training/event6.py objective --base "$OBJ_BASE" --replica "$E/base_strong.json" --out "$OBJECTIVE" \
        2>&1 | tee -a "$OUT/summary.txt"
    [ -f "$OBJECTIVE" ] || { log "objective failed"; exit 1; }
fi

# 1. PPO
if [ ! -f "$OUT/policy.done" ]; then
    [ -f "$OUT/train_start_ts" ] || date +%s > "$OUT/train_start_ts"
    end=${TRAIN_END:-$(( $(cat "$OUT/train_start_ts") + TRAIN_SECONDS ))}
    left=$(( end - $(date +%s) ))
    if [ "$left" -gt 300 ]; then
        common=(--out "$OUT/policy" --n-actions 7 --privileged-critic --seat-tokens --cand-head
                --range-model "$BASE/range.npz" --event6-pool "$POOL" --copies6 "$COPIES_TRAIN" ${STRONG:+--copies6-strong "$STRONG"}
                --objective "$OBJECTIVE" --hu-models "$BASE/hu" --tables "$TABLES" --p-self "$P_SELF" --p-pool "$P_POOL"
                --p-heads-up 0
                --tilt --tilt-extreme 0.25 --tendency-dropout 0.2 --tendency-noise 0.2 --persist-sessions
                --pool-anchors "$BASE/policy.npz@$BASE/range.npz" --pool-size 20 --snapshot 5
                --workers "$WORKERS" --samples "$SAMPLES" --lr "$LR" --lr-end "$LR_END" --entropy-start 0.008
                --entropy-target "$ENTROPY_TARGET" --value-warmup "$WARMUP" --iters 100000
                --torch-threads "$TORCH_THREADS" --seed "$SEED" --time-limit-s "$left")
        if [ -f "$OUT/policy/checkpoint.pt" ]; then
            log "policy: resuming, ${left}s left"
            $PY training/ppo.py "${common[@]}" --resume "$OUT/policy/checkpoint.pt" >> "$OUT/policy.out" 2>&1
        else
            log "policy: PPO from $BASE/policy.npz for ${left}s, $WORKERS workers x $SAMPLES decisions"
            $PY training/ppo.py "${common[@]}" --init-from "$BASE/policy.npz" > "$OUT/policy.out" 2>&1
        fi
    fi
    touch "$OUT/policy.done"
    log "policy: $(grep -c . "$OUT/policy/log.jsonl" 2>/dev/null || echo 0) iterations"
fi

# 2. checkpoints as bot model folders (the deployed folder with the 6-max policy replaced)
models_for() {  # models_for <policy.npz> <folder>
    if [ ! -f "$2/policy.npz" ]; then
        rm -rf "$2.tmp"
        cp -r "$BASE" "$2.tmp"
        cp "$1" "$2.tmp/policy.npz"
        mv "$2.tmp" "$2"
    fi
}
ckpts=()
while IFS= read -r f; do [ -n "$f" ] && ckpts+=("$f"); done < <($PY -c '
import glob, sys
f = sorted(glob.glob(sys.argv[1] + "/policy_[0-9]*.npz"))
k = int(sys.argv[2])
idx = sorted({round((i + 1) * len(f) / k) - 1 for i in range(k)}) if f else []
print("\n".join(f[i] for i in idx if 0 <= i < len(f)))' "$OUT/policy" "$PICKS")
[ "${#ckpts[@]}" -gt 0 ] || { log "no checkpoints to score"; exit 1; }
replica "$E/base_heldout.json" "$BASE" "$COPIES_EVAL"
log "held out: base $(sed -n 2p "$E/base_heldout.txt" 2>/dev/null)"
best=""; best_won=-1
for f in "${ckpts[@]}"; do
    name=$(basename "$f" .npz)
    models_for "$f" "$E/models_$name"
    replica "$E/${name}_heldout.json" "$E/models_$name" "$COPIES_EVAL"
    won=$($PY -c "import json, sys; d = json.load(open(sys.argv[1])); print(sum(e['entrants']['hero']['won'] for e in d['events']))" "$E/${name}_heldout.json" 2>/dev/null || echo -1)
    log "held out: $name won $won of $EVENTS; vs base: $($PY -I sim/chipzen_event.py compare "$E/${name}_heldout.json" "$E/base_heldout.json" | head -n 3 | tr '\n' ';')"
    if [ "$won" -gt "$best_won" ]; then best=$name; best_won=$won; fi
done
echo "$best" > "$E/selected.txt"
log "selected $best (most held-out event wins)"
replica "$E/base_strong.json" "$BASE" "$COPIES_ALL" "$STRONG"
replica "$E/${best}_strong.json" "$E/models_$best" "$COPIES_ALL" "$STRONG"
{
    echo "selected $best; held-out field: $COPIES_EVAL; training field: $COPIES_ALL${STRONG:+ + fine-tuned copies}"
    for f in "${ckpts[@]}"; do
        name=$(basename "$f" .npz)
        echo "== $name vs base, held out"
        $PY -I sim/chipzen_event.py compare "$E/${name}_heldout.json" "$E/base_heldout.json"
    done
    echo "== $best vs base, copies of all matches${STRONG:+ with the fine-tuned copies}"
    $PY -I sim/chipzen_event.py compare "$E/${best}_strong.json" "$E/base_strong.json"
} > "$OUT/report.txt" 2>&1
cat "$OUT/report.txt" | tee -a "$OUT/summary.txt"
