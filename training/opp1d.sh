#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Opponent model phase 1d (PLAN.md, opponent model redesign): copies of recorded Chipzen
# bots as simulated opponents, and the restated gates. One run that
#   1. turns the recorded card-revealed Chipzen matches into real-data rows (chipzen_real.py) and
#      checks that the copy network ($COPIES/clone.npz, trained by opp_copies.py exclude and
#      chipzen_clone.py train) excludes every real bot the real-data split holds out;
#   2. generates simulated heads-up data in two parts: the phase 1c mix (long sessions, mixed
#      population, depth CFR blueprints, past policies, self-play) and sessions against copies
#      only (field/clone_bot.make: a uniformly drawn copied bot, or the population vector on 15% of
#      seats), both with counterfactual replies; the test sessions of each part become the
#      evaluation files (eval_sim.npz, eval_copies.npz) and stay out of every training set;
#   3. trains two arms of the phase 1c M model (mean pooling, auxiliary loss), each in two stages
#      (simulated, then simulated plus real), on the same rows except for the share played by
#      copies:
#        C30  30% of training rows from copy sessions
#        C60  60%
#      Both arms see the same number of rows (about 900,000, as many as phase 1c trained on): C30 uses
#      all of the 1c-mix part and half of the copy part, C60 all of the copy part and four sevenths of
#      the 1c-mix part (whole sessions);
#   4. evaluates C30, C60, the phase 1c M model and the phase 1b model side by side on the same rows
#      (opponent_compare.py) and writes report.txt with the gates:
#        reads   held-out reads at least as good as the shipped model with its calibrator;
#        replies reply log loss on real held-out bots at most the running count's, overall and in
#                every hands-seen bin with 300+ rows;
#        paired  state accuracy >= 0.65 after 20+ hands and a predicted large-bet fold gap of at
#                least half the ideal estimate's on the same rows.
# Every step skips work whose output exists, so a rerun resumes. Run from the repository root.
set -u
OUT=${OUT:-training/runs/opp1d}
COPIES=${COPIES:-training/runs/opp1d_copies}   # clone.npz and excluded.json
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
D_BASE=${D_BASE:-700000}                    # 1c-mix decisions; about 630,000 after the test sessions
D_COPY=${D_COPY:-600000}                    # copy-session decisions; about 540,000 after the test sessions
HELDOUT=${HELDOUT:-60000}
PAIRS_DECISIONS=${PAIRS_DECISIONS:-20000}
SEED=${SEED:-4400}                          # not 4300: phase 1c's sessions must not reappear in evaluation
REAL_SEED=${REAL_SEED:-4200}                # the real-data split of phases 1b and 1c (same held-out bots)
T0=${T0:-$(date +%s)}
DEADLINE_A=${DEADLINE_A:-$((T0 + 18000))}   # stage A starts no epoch it cannot finish by 5 h
DEADLINE_B=${DEADLINE_B:-$((T0 + 29700))}   # stage B by 8 h 15 m; evaluation follows
EPOCHS_A=${EPOCHS_A:-40}
EPOCHS_B=${EPOCHS_B:-16}
PASSES=${PASSES:-0.5}
PATIENCE=${PATIENCE:-3}
AUX=${AUX:-1.0}
TRAIN_THREADS=${TRAIN_THREADS:-$(( CPUS / 4 > 0 ? CPUS / 4 : 1 ))}   # two trainings: half the CPUs
EVAL_THREADS=${EVAL_THREADS:-$(( CPUS / 6 > 0 ? CPUS / 6 : 1 ))}     # six evaluations at once
REAL_DIR=${REAL_DIR:-training/runs/chipzen_top_cards}
MODEL_1C=${MODEL_1C:-training/runs/opp1c/M/stage_b.pt}
MODEL_1B=${MODEL_1B:-training/runs/opponent_v2/stage_b.pt}
DEVICE=${DEVICE:-cpu}
export CLONE_BOT_MODEL=$PWD/$COPIES/clone.npz
mkdir -p "$OUT/compare" "$OUT/base" "$OUT/copies" "$OUT/C30" "$OUT/C60"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/progress.txt"; }
cat > "$OUT/notes.txt" <<EOF
seed $SEED (data, splits, training), real-data split seed $REAL_SEED (the held-out bots of phases 1b and 1c).
simulated data: $D_BASE decisions of the phase 1c mix (long sessions 150-450 hands, rebuy, 30% freezeouts) and
$D_COPY decisions against copies of recorded bots only (a copy network trained without any decision of the
real-data split's held-out bots: $COPIES/excluded.json; each seat a uniformly drawn copied bot with its own
vector, or the population vector on 15% of seats), both with counterfactual replies (a copy answers each of our
actions with one sampled reply, as the population bots do). Each part's test sessions (split seed $SEED) are the
evaluation files and stay out of training. Held-out simulated opponents: $HELDOUT decisions (rival, styled CFR).
arms: C30 and C60, the phase 1c M model (mean pooling, auxiliary loss weight $AUX; the parameter part is masked on
copy rows, the fold-by-size part kept) trained on the same number of rows with 30% / 60% from copy sessions.
epochs of $PASSES passes; stage A at most $EPOCHS_A epochs, stage B at most $EPOCHS_B, patience $PATIENCE; deadlines
$(date -d @$DEADLINE_A '+%H:%M' 2>/dev/null || echo $DEADLINE_A) and $(date -d @$DEADLINE_B '+%H:%M' 2>/dev/null || echo $DEADLINE_B); learning rate 3e-4, stage B half; $TRAIN_THREADS torch threads per arm.
1c_M: the phase 1c M model; 1b: the phase 1b model; both evaluated on the same rows.
gates: (1) reads on simulated held-out opponents and real held-out bots no worse than the shipped range model with
its calibrator; (2) reply log loss on real held-out bots at most the running count of each bot's replies, overall
and in every hands-seen bin with 300+ reply rows; (3) paired test: state accuracy >= 0.65 after 20+ hands, and the
predicted large-bet fold gap (size reader minus size-blind) at least half the ideal estimate's on the same rows.
ideal estimate: a Beta prior on the fold rate to our large bets (1.25 pot, 2x pot, all in), fitted by moments to the
simulated test groups (mean = pooled rate, strength from the between-group variance net of binomial noise), updated
with the opponent's large-bet replies in earlier hands of the session, i.e. what a well-calibrated running count of
that one statistic could show at each hand count. The accuracy reference is a Bayes classifier between the two
members on earlier replies to our small and large bets, given each member's true fold rates.
EOF

# 1. recorded matches, and the copy network's exclusions
if [ ! -s "$OUT/real.npz" ]; then
    log "parsing recorded matches"
    $PY -I training/chipzen_real.py "$REAL_DIR" "$OUT/real.npz" --workers "$WORKERS" \
        ${REAL_MAX_MATCHES:+--max-matches "$REAL_MAX_MATCHES"} > "$OUT/real.log" 2>&1 \
        || { log "chipzen_real failed"; exit 1; }
fi
if [ -z "${SKIP_COPY_CHECK:-}" ]; then
    $PY training/opp_copies.py check --real "$OUT/real.npz" --real-seed "$REAL_SEED" \
        --excluded "$COPIES/excluded.json" >> "$OUT/progress.txt" 2>&1 \
        || { log "the copy network does not exclude the held-out real bots; stopping"; exit 1; }
fi

# 2. simulated data: the 1c mix (with the held-out set) and copy sessions
if [ ! -s "$OUT/base/data_train.npz" ] || [ ! -s "$OUT/base/data_heldout.npz" ]; then
    log "generating the 1c-mix data"
    $PY training/train_opponent.py --out "$OUT/base" --mix long --decisions "$D_BASE" \
        --heldout-decisions "$HELDOUT" --workers "$WORKERS" --chunks 1 --seed "$SEED" --generate-only \
        > "$OUT/base/gen.log" 2>&1 || { log "1c-mix generation failed"; exit 1; }
fi
if [ ! -s "$OUT/copies/data_train.npz" ]; then
    log "generating copy sessions"
    $PY training/train_opponent.py --out "$OUT/copies" --mix copies --decisions "$D_COPY" \
        --heldout-decisions 0 --workers "$WORKERS" --chunks 1 --seed $((SEED + 20)) --generate-only \
        > "$OUT/copies/gen.log" 2>&1 || { log "copy generation failed"; exit 1; }
fi
for part in base:eval_sim copies:eval_copies; do
    src=${part%%:*} dst=${part##*:}
    if [ ! -s "$OUT/$dst.npz" ]; then
        $PY training/opponent_compare.py prepare --data "$OUT/$src/data_train.npz" --out "$OUT/$dst.npz" \
            --seed "$SEED" >> "$OUT/$src/gen.log" 2>&1 || { log "prepare $dst failed"; exit 1; }
    fi
done
log "data ready: 1c mix $(grep -h 'train data' "$OUT/base/gen.log" | tail -n 1); copies $(grep -h 'train data' "$OUT/copies/gen.log" | tail -n 1)"

# 3. both arms train at once; the paired data and the baselines meanwhile
train() {  # name share
    local name=$1 share=$2
    [ -s "$OUT/$name/stage_b.pt" ] && return 0
    $PY training/train_opponent.py --out "$OUT/$name" --data "$OUT/base/data_train.npz" \
        --extra-data "$OUT/copies/data_train.npz" --extra-share "$share" --drop-test --test-share 0 \
        --heldout-data "$OUT/base/data_heldout.npz" --real "$OUT/real.npz" --pool mean --aux-weight "$AUX" \
        --epochs "$EPOCHS_A" --stage-b-epochs "$EPOCHS_B" --passes "$PASSES" --patience "$PATIENCE" \
        --deadline-a "$DEADLINE_A" --deadline-b "$DEADLINE_B" --seed "$SEED" --real-seed "$REAL_SEED" --train-only \
        --reuse-stage-a --reuse-stage-b --torch-threads "$TRAIN_THREADS" --device "$DEVICE" \
        > "$OUT/$name/train.log" 2>&1
}
train C30 0.3 & PID_30=$!
train C60 0.6 & PID_60=$!
(
    if [ ! -s "$OUT/pairs_data.npz" ]; then
        $PY training/opponent_compare.py pairs --out "$OUT/pairs_data.npz" --decisions "$PAIRS_DECISIONS" \
            > "$OUT/pairs.log" 2>&1
    fi
    if [ ! -s "$OUT/compare/baselines.npz" ]; then
        $PY training/opponent_compare.py baselines --sim "$OUT/eval_sim.npz" --heldout "$OUT/base/data_heldout.npz" \
            --copies "$OUT/eval_copies.npz" --real "$OUT/real.npz" --seed "$SEED" --real-seed "$REAL_SEED" \
            --torch-threads 2 --out "$OUT/compare/baselines.npz" > "$OUT/compare/baselines.log" 2>&1
    fi
) & PID_B=$!
wait $PID_30; log "C30 trained (exit $?)"
wait $PID_60; log "C60 trained (exit $?)"
wait $PID_B; log "paired data and baselines (exit $?)"

# 4. evaluation
evaluate() {  # name weights light(0/1)
    local name=$1 w=$2 light=$3
    [ -s "$OUT/compare/$name.json" ] && return 0
    [ -s "$w" ] || { log "no weights for $name ($w)"; return 0; }
    local flags=(--aux)
    [ "$light" = 1 ] && flags+=(--light)
    [ "$name" = 1b ] && flags=()   # the phase 1b model has no auxiliary head
    $PY training/opponent_compare.py eval --name "$name" --weights "$w" --pool mean \
        --sim "$OUT/eval_sim.npz" --heldout "$OUT/base/data_heldout.npz" --copies "$OUT/eval_copies.npz" \
        --real "$OUT/real.npz" --pairs "$OUT/pairs_data.npz" --baselines "$OUT/compare/baselines.npz" \
        --seed "$SEED" --real-seed "$REAL_SEED" --torch-threads "$EVAL_THREADS" --device "$DEVICE" \
        --out "$OUT/compare/$name.json" ${flags[@]+"${flags[@]}"} > "$OUT/compare/$name.log" 2>&1
}
log "evaluating"
evaluate C30 "$OUT/C30/stage_b.pt" 0 &
evaluate C60 "$OUT/C60/stage_b.pt" 0 &
evaluate 1c_M "$MODEL_1C" 0 &
evaluate 1b "$MODEL_1B" 0 &
evaluate C30_stageA "$OUT/C30/stage_a.pt" 1 &
evaluate C60_stageA "$OUT/C60/stage_a.pt" 1 &
wait
log "writing the report"
$PY training/opponent_compare.py report --notes "$OUT/notes.txt" --out "$OUT/report.txt" \
    --inputs "$OUT/compare/C30.json" "$OUT/compare/C60.json" "$OUT/compare/1c_M.json" "$OUT/compare/1b.json" \
    "$OUT/compare/C30_stageA.json" "$OUT/compare/C60_stageA.json" > "$OUT/compare/report.log" 2>&1
log "done"
