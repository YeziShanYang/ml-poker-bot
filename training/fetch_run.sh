#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Copies a league or refine run's report, summaries, results and candidate weights from
# the cluster to the same path in this checkout, then prints the report. Uses the ssh
# alias in FARMSHARE_HOST (default `farmshare`) without prompting, so a shared ssh
# connection must already be open.
#
#   training/fetch_run.sh training/runs/refine
set -euo pipefail
RUN=${1:?usage: fetch_run.sh <run directory relative to the repository root>}
FARMSHARE_HOST=${FARMSHARE_HOST:-farmshare}
REMOTE_ROOT=${REMOTE_ROOT:-poker/ml-poker-bot}
LOCAL_ROOT=${LOCAL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
mkdir -p "$LOCAL_ROOT/$RUN"
rsync -a --prune-empty-dirs -e "ssh -o BatchMode=yes" \
    --include='*/' --include='*.md' --include='*.txt' --include='*.json' --include='*.jsonl' \
    --include='*.out' --include='*.key' --include='candidate/policy.npz' --exclude='*' \
    "$FARMSHARE_HOST:$REMOTE_ROOT/$RUN/" "$LOCAL_ROOT/$RUN/"
if [ -f "$LOCAL_ROOT/$RUN/report.md" ]; then
    cat "$LOCAL_ROOT/$RUN/report.md"
else
    echo "no report yet; latest summary lines:"
    tail -n 5 "$LOCAL_ROOT/$RUN/summary.txt" 2>/dev/null || echo "(no summary yet)"
fi
