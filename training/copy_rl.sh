#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Fine-tune the strongest 6-max copies (training/copy_rl.py) at several KL costs in parallel, then
# score each arm in the event replica (sim/chipzen_event.py) at checkpoints about 1/6, 1/3 and 2/3
# of the way through training and at its final policy, on the same event seeds as the unchanged
# copies, and write summary.txt.
#
# Env: OUT (run folder holding strong.json), COPIES (copies run folder), TRAIN_END (Unix time to
# stop training), CPUS (default 32), LAMS (default "0.003 0.01 0.03"), EVENTS (replica events per
# evaluation, default 400), SEED (default 1). Finished steps are skipped on a rerun.
set -euo pipefail
PY=${PY:-.venv/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
HOLDEM=$(dirname "$HERE")
LAMS=${LAMS:-"0.003 0.01 0.03"}
EVENTS=${EVENTS:-400}
SEED=${SEED:-1}
CPUS=${CPUS:-32}
n=$(echo $LAMS | wc -w)
WORKERS=$(( (CPUS - n) / n ))
echo "arms: $LAMS, $WORKERS rollout workers each, training until $(date -d @"$TRAIN_END" 2>/dev/null || echo "$TRAIN_END")"

pids=()
i=0
for LAM in $LAMS; do
    i=$((i + 1))
    [ -f "$OUT/lam$LAM/train.done" ] && continue
    ( $PY -I "$HERE/copy_rl.py" train --copies "$COPIES" --strong "$OUT/strong.json" --lam "$LAM" --out "$OUT/lam$LAM" \
          --workers "$WORKERS" --events-per-iter 32 --end-time "$TRAIN_END" --threads 1 --seed $((SEED * 10 + i)) \
          >> "$OUT/lam$LAM.log" 2>&1 && touch "$OUT/lam$LAM/train.done" ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || echo "an arm exited with status $?"; done
echo "training done $(date)"

replica() {  # replica() <out json> [strong model]
    [ -f "$1" ] && return 0
    $PY -I "$HOLDEM/sim/chipzen_event.py" run --copies "$COPIES" --no-hero --events "$EVENTS" --workers "$CPUS" \
        --seed 7000 --out "$1" ${2:+--strong-model "$2"} > "${1%.json}.log" 2>&1 || echo "evaluation $1 failed"
}
replica "$OUT/base_eval.json"
for LAM in $LAMS; do
    A=$OUT/lam$LAM
    [ -f "$A/final.npz" ] || continue
    picks=$($PY -I -c "import glob, sys; f = sorted(glob.glob(sys.argv[1] + '/policy_*.npz')); n = len(f); print(' '.join(f[i] for i in sorted({n // 6, n // 3, 2 * n // 3}) if n))" "$A")
    for f in $picks "$A/final.npz"; do
        replica "$A/eval_$(basename "$f" .npz).json" "$f"
    done
    echo "evaluated lam $LAM $(date)"
done
$PY -I "$HERE/copy_rl.py" summary --copies "$COPIES" --out "$OUT" --replica "$OUT/base_eval.json" || true
