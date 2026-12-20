# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Shared settings and steps for training/league.sh and training/refine.sh (sourced, not run).
# Expects OUT, PY and WORKERS to be set by the caller.

QUERY=bot/models/query.npz
RANGE=bot/models/range.npz
SHIPPED_POLICY=${SHIPPED_POLICY:-bot/models/policy.npz}
WEAK_TABLE=rival,tag,lag,station,maniac
STRONG_TABLE=shipped,shipped,rival,tag,lag
# Confirmation: fresh seeds relative to in-run evaluations; every policy plays identical decks.
CONFIRM_SEED=${CONFIRM_SEED:-9001}
CONFIRM_CHUNKS=${CONFIRM_CHUNKS:-96}
C_RIVAL_PAIRS=${C_RIVAL_PAIRS:-12000}
C_TABLE_DECKS=${C_TABLE_DECKS:-1200}
C_FZ_PAIRS=${C_FZ_PAIRS:-400}
C_H2H_PAIRS=${C_H2H_PAIRS:-4000}

# Rollout and evaluation workers use NumPy; one BLAS thread each. The learner sets its own.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }

# confirm_policy TAG POLICY [H2H]: the confirmation suite for one policy, saved as
# OUT/confirm/<test>_<TAG>.json. With H2H=1 it also plays POLICY against the shipped
# policy head to head. Results already saved are kept, so a rerun resumes.
confirm_policy() {
    local tag=$1 policy=$2 h2h=${3:-0} C="$OUT/confirm"
    mkdir -p "$C"
    [ -f "$C/rival_$tag.json" ] || $PY sim/evaluate.py --fixed-work --policy "$policy" \
        --query-ranges $QUERY --opponents rival --hands $C_RIVAL_PAIRS --chunks $CONFIRM_CHUNKS \
        --workers $WORKERS --seed $CONFIRM_SEED --out "$C/rival_$tag.json" > "$C/rival_$tag.txt" 2>&1
    [ -f "$C/t6s_$tag.json" ] || $PY sim/table_eval.py --lineup $STRONG_TABLE --hands $C_TABLE_DECKS \
        --chunks $CONFIRM_CHUNKS --workers $WORKERS --fixed-work --seed $CONFIRM_SEED --policy "$policy" \
        --out "$C/t6s_$tag.json" > "$C/t6s_$tag.txt" 2>&1
    [ -f "$C/t6w_$tag.json" ] || $PY sim/table_eval.py --lineup $WEAK_TABLE --hands $C_TABLE_DECKS \
        --chunks $CONFIRM_CHUNKS --workers $WORKERS --fixed-work --seed $CONFIRM_SEED --policy "$policy" \
        --out "$C/t6w_$tag.json" > "$C/t6w_$tag.txt" 2>&1
    [ -f "$C/fz_$tag.json" ] || $PY sim/matches.py --opponent rival --matches $C_FZ_PAIRS \
        --workers $WORKERS --fixed-work --seed $CONFIRM_SEED --policy "$policy" \
        --out "$C/fz_$tag.json" > "$C/fz_$tag.txt" 2>&1
    if [ "$h2h" = 1 ]; then
        [ -f "$C/h2h_$tag.json" ] || $PY sim/evaluate.py --fixed-work --policy "$policy" \
            --query-ranges $QUERY --baseline "$SHIPPED_POLICY" --baseline-query-ranges $QUERY \
            --hands $C_H2H_PAIRS --chunks $CONFIRM_CHUNKS --workers $WORKERS --seed $CONFIRM_SEED \
            --out "$C/h2h_$tag.json" > "$C/h2h_$tag.txt" 2>&1
    fi
    log "confirmed $tag ($policy)"
}

# reset_confirm CANDIDATE_KEY: drops saved confirmation results that no longer apply.
# Everything goes when the sizes, seed or reference policies change; only the
# candidate's results go when CANDIDATE_KEY (which identifies its weights) changes.
reset_confirm() {
    local C="$OUT/confirm"
    local settings="$CONFIRM_SEED $CONFIRM_CHUNKS $C_RIVAL_PAIRS $C_TABLE_DECKS $C_FZ_PAIRS $C_H2H_PAIRS $SHIPPED_POLICY ${START_POLICY:-}"
    mkdir -p "$C"
    if [ "$(cat "$C/settings.key" 2>/dev/null || true)" != "$settings" ]; then
        rm -f "$C"/*.json "$C"/*.txt "$C"/candidate.key
        echo "$settings" > "$C/settings.key"
    fi
    if [ "$(cat "$C/candidate.key" 2>/dev/null || true)" != "$1" ]; then
        rm -f "$C"/*_cand.json "$C"/*_cand.txt
        echo "$1" > "$C/candidate.key"
    fi
}
