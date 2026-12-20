#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Follow-up evaluation of the v6 runs. Evaluation only, on seeds no earlier run used.
#
# 1. Heads-up. The v6 heads-up candidate did not beat v3. These configurations locate the
#    step where it lost ground, each against the rival (freezeouts and duplicate cash) and
#    the PHH bot on identical decks:
#      H0  v3 policy, shipped range model (the deployed heads-up bot)
#      H1  v3 policy, v6 heads-up range model             (H1 - H0: the range-model swap)
#      H2  distilled student before PPO, v6 range model    (H2 - H1: the new architecture)
#      H3  v6 heads-up final, v6 range model               (H3 - H2: the PPO run)
#      V1  v1 policy, river solver on (policy-replay ranges, no hand-query model), all-in
#          veto and 4-bet prior off: an approximation of the live Yezi1 configuration
# 2. A checkpoint set fixed in advance (v6 heads-up iterations 150, 300, 450, 600, 750 and
#    the final) plays rival freezeouts on selection seeds. The one with the highest
#    luck-adjusted win rate is confirmed against H0 on separate seeds.
# 3. 6-max: the v6 candidate, with v3 for hands dealt heads-up, against the full v3 bot at
#    Chipzen-like tables A and B, a table of held-out regulars (rival, zreg) and an
#    aggressive table (lag, maniac, tag, rival).
#
# Results already saved are kept, so a rerun resumes. Writes OUT/report.md
# (sim/v6_followup_report.py). Nothing ships.
#
#   bash training/v6_followup.sh
set -euo pipefail
OUT=${OUT:-training/runs/v6_followup}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
RUNS=training/runs
MODELS=bot/models
HU=${HU:-$RUNS/v6_hu_s616}
SIX=${SIX:-$RUNS/v6_6max_s616}
V1_POLICY=${V1_POLICY:-$RUNS/v1/policy_latest.npz}
export PHH_MODEL=${PHH_MODEL:-$RUNS/v4_sizing/phh_bot.npz}
HU_SEED=${HU_SEED:-17420}
SEL_SEED=${SEL_SEED:-17520}
CONF_SEED=${CONF_SEED:-17620}
Z6_SEED=${Z6_SEED:-17700}
PAIRS_SCALE=${PAIRS_SCALE:-1}  # match_risk defaults: rival 400 pairs, PHH 200
RIVAL_HANDS=${RIVAL_HANDS:-6000}
CHUNKS=${CHUNKS:-32}
Z6_MATCHES=${Z6_MATCHES:-1000}
CHECKPOINTS=${CHECKPOINTS:-0150 0300 0450 0600 0750}
LINEUP_C=rival,zreg,rival,zreg,rival
LINEUP_D=lag,maniac,tag,rival,lag
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
E=$OUT/eval
mkdir -p "$OUT/models" "$E"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }

# A model directory: the shipped folder with the policy and range model swapped.
model_dir() {
    local tag=$1 policy=$2 range=$3 d=$OUT/models/$1
    for f in "$policy" "$range"; do [ -f "$f" ] || { log "missing model for $tag: $f"; exit 1; }; done
    rm -rf "$d"
    mkdir -p "$d"
    cp $MODELS/*.npz "$d/"
    cp "$policy" "$d/policy.npz"
    cp "$range" "$d/range.npz"
}
model_dir H0 $MODELS/policy.npz $MODELS/range.npz
model_dir H1 $MODELS/policy.npz $HU/range.npz
model_dir H2 $HU/distill/student.npz $HU/range.npz
model_dir H3 $HU/cand_models/policy.npz $HU/range.npz
model_dir V1 "$V1_POLICY" $MODELS/range.npz
rm -f "$OUT/models/V1/query.npz"  # the original solver path: ranges from replaying the policy
SEL_TAGS=""
for c in $CHECKPOINTS; do
    model_dir ck$c $HU/policy/policy_$c.npz $HU/range.npz
    SEL_TAGS="$SEL_TAGS ck$c"
done
SEL_TAGS="$SEL_TAGS H3"
for f in $SIX/cand_models/policy.npz $SIX/cand_models/range.npz "$PHH_MODEL"; do
    [ -f "$f" ] || { log "missing $f"; exit 1; }
done
log "start: workers $WORKERS; seeds heads-up $HU_SEED, selection $SEL_SEED, confirmation $CONF_SEED, 6-max $Z6_SEED"

# Deployment settings. V1 passes none of these: solver on, veto and 4-bet prior off.
CFG=(--no-solver --tournament 0.02 --tournament-model $MODELS/tournament.npz
     --tournament-table $MODELS/tournament_table.npz --raise-prior --equity-samples 8000)
CASH=(--fixed-work --no-solver --raise-prior --equity-samples 8000)

# freezeouts TAG SEED OPPONENTS OUT [settings...]   (match_risk.py always uses fixed work)
freezeouts() {
    local tag=$1 seed=$2 opps=$3 out=$4
    shift 4
    [ -f "$out" ] && return 0
    $PY sim/match_risk.py --opponents "$opps" --pairs-scale "$PAIRS_SCALE" "$@" --models "$OUT/models/$tag" \
        --workers "$WORKERS" --seed "$seed" --out "$out" > "${out%.json}.txt" 2>&1
    log "freezeouts $(basename "$out") done"
}
# rival_cash TAG SEED OUT [settings...]
rival_cash() {
    local tag=$1 seed=$2 out=$3
    shift 3
    [ -f "$out" ] && return 0
    $PY sim/evaluate.py "$@" --models "$OUT/models/$tag" --policy "$OUT/models/$tag/policy.npz" \
        --opponents rival --hands "$RIVAL_HANDS" --chunks "$CHUNKS" --workers "$WORKERS" --seed "$seed" \
        --out "$out" > "${out%.json}.txt" 2>&1
    log "rival cash $(basename "$out"): $(tail -n 1 "${out%.json}.txt")"
}

# 1. heads-up configurations
for tag in H0 H1 H2 H3; do
    freezeouts $tag $HU_SEED rival,phh "$E/hu_$tag.json" "${CFG[@]}"
    rival_cash $tag $HU_SEED "$E/cash_$tag.json" "${CASH[@]}"
done
freezeouts V1 $HU_SEED rival,phh "$E/hu_V1.json" --query-ranges none
rival_cash V1 $HU_SEED "$E/cash_V1.json" --fixed-work

# 2. checkpoints: select on one set of seeds, confirm on another
freezeouts H0 $SEL_SEED rival "$E/sel_H0.json" "${CFG[@]}"
for tag in $SEL_TAGS; do
    freezeouts $tag $SEL_SEED rival "$E/sel_$tag.json" "${CFG[@]}"
done
CHOSEN=$($PY sim/v6_followup_report.py select "$E" $SEL_TAGS 2>> "$OUT/summary.txt")
[ -n "$CHOSEN" ] || { log "no checkpoint selected"; exit 1; }
log "selected checkpoint: $CHOSEN"
for tag in H0 "$CHOSEN"; do
    freezeouts $tag $CONF_SEED rival,phh "$E/conf_$tag.json" "${CFG[@]}"
    rival_cash $tag $CONF_SEED "$E/confcash_$tag.json" "${CASH[@]}"
done

# 3. 6-max: v6 candidate (+ v3 for hands dealt heads-up) against the full v3 bot
for L in A B C D; do
    case $L in C) lineup=$LINEUP_C ;; D) lineup=$LINEUP_D ;; *) lineup=$L ;; esac
    for tag in cand v3; do
        out=$E/z6${L}_$tag.json
        [ -f "$out" ] && continue
        if [ $tag = cand ]; then m=(--models $SIX/cand_models --hu-models $MODELS); else m=(--models $MODELS); fi
        $PY sim/chipzen6.py --lineup "$lineup" --matches "$Z6_MATCHES" "${m[@]}" --workers "$WORKERS" \
            --seed "$Z6_SEED" --out "$out" > "${out%.json}.txt" 2>&1
        log "6-max $L $tag: $(grep -m 1 'first' "${out%.json}.txt" || true)"
    done
done

$PY sim/v6_followup_report.py report "$E" --checkpoints $SEL_TAGS --out "$OUT/report.md" > /dev/null
log "done"
