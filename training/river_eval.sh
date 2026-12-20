#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Heads-up river re-solve in complete matches. The v6.2 heads-up setup (hu_copies_s929 checkpoint
# 250, the v6 heads-up range model, 2,000 equity deals, the 4-bet prior and the all-in check) plays
# freezeouts on Chipzen's blind levels with the re-solve off and with each re-solve setting on, on
# the same decks (sim/match_risk.py), and sim/river_eval_report.py pairs them.
#
# Arms (ARMS, any of):
#   read       our range by Bayes over our own pipeline, the opponent's from the range model's read
#   copy       the same, the opponent's range by Bayes over BOT_COPIES with the population vector
#   copyknown  the same, with the opponent's own vector in BOT_COPIES (needs clone:<key> opponents
#              that BOT_COPIES knows; against copies from the same network this is an upper bound)
#   estimate   the earlier re-solve (RangeEstimator ranges, two sizes, tendency tilt)
# The off arm always runs first.
#
# Environment: OUT (run folder), CPUS, SEED, OPPONENTS (comma-separated match_risk names),
# PAIRS_SCALE (scales match_risk's default pairs: 200 per copy, 400 rival), CLONE_MODEL (the
# opponents' copy network), BOT_COPIES, JOB_END (epoch seconds; an arm not started 30 minutes
# before it is skipped), PY.
set -euo pipefail
PY=${PY:-.venv/bin/python}
RUNS=training/runs
: "${OUT:?}" "${CPUS:?}" "${OPPONENTS:?}"
SEED=${SEED:-6100}
PAIRS_SCALE=${PAIRS_SCALE:-0.3}
ARMS=${ARMS:-read copy}
JOB_END=${JOB_END:-0}
M=$OUT/models
mkdir -p "$M"
cp bot/models/*.npz "$M/"
cp $RUNS/hu_copies_s929/policy/policy_0250.npz "$M/policy.npz"
cp $RUNS/v6_hu_s616/range.npz "$M/range.npz"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HERO=(--tournament 0.02 --tournament-model bot/models/tournament.npz
      --tournament-table bot/models/tournament_table.npz --raise-prior --equity-samples 2000
      --levels chipzen --models "$M" --workers "$CPUS" --seed "$SEED" --pairs-scale "$PAIRS_SCALE")
run_arm() {  # NAME ARGS...
    local name=$1
    shift
    if [ -f "$OUT/$name.json" ]; then log "$name: done earlier"; return 0; fi
    if [ "$JOB_END" -gt 0 ] && [ $(( $(date +%s) + 1800 )) -gt "$JOB_END" ]; then log "$name: skipped (time)"; return 0; fi
    log "$name: start"
    $PY sim/match_risk.py --opponents "$OPPONENTS" "${HERO[@]}" "$@" --out "$OUT/$name.json" \
        > "$OUT/$name.txt" 2>&1
    log "$name: done"
}
run_arm off --no-solver
for arm in $ARMS; do
    case $arm in
        read) run_arm read --river-ranges exact --river-opponent read ;;
        copy) run_arm copy --river-ranges exact --river-opponent copy --copies "${BOT_COPIES:?}" ;;
        copyknown) run_arm copyknown --river-ranges exact --river-opponent copy --copies "${BOT_COPIES:?}" --copy-known ;;
        estimate) run_arm estimate --river-ranges estimate ;;
        *) log "unknown arm $arm" ;;
    esac
done
ons=()
for arm in $ARMS; do [ -f "$OUT/$arm.json" ] && ons+=("$OUT/$arm.json"); done
[ ${#ons[@]} -gt 0 ] && $PY sim/river_eval_report.py "$OUT/off.json" "${ons[@]}" --out "$OUT/report.md"
log "end"
