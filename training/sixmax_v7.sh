#!/bin/bash
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# v7 6-max (PLAN.md): the 6-max model, separate from the heads-up one, trained on the tournament
# objective. One run; nothing ships.
#
#   1. recorded 6-max tables -> real6.npz (chipzen_real.py --format 6max), for the card-prediction loss;
#   2. fit0: the tournament objective (training/tourney.py fit) with the reference 6-max bot (v6.1) as the
#      hero against a Chipzen-like field: final-table and heads-up edges, the potential's corrections, and
#      the carried stacks final-table episodes start from (finals.json);
#   3. init: the public trunk from the 6-max opponent model (PUB, opp6's stage_b.pt), a fresh policy trunk;
#   4. distill: v6 6-max (TEACHER, with its range model) plays tournament episodes; the policy trunk learns its
#      action mix, the value head the objective's returns, and the potential's corrections are refit to its
#      episodes;
#   5. fit1: the tournament objective again with the distilled v7 model as the hero (its own edges);
#   6. PPO on the tournament objective (tables of four to six that stop at the advance count, final tables
#      with carried stacks and winner-take-all single tables, both played down to two; potential-based
#      per-hand rewards; the potential's corrections refit every REFIT_EVERY iterations) with the
#      card-prediction loss on simulated and recorded 6-max hands (the real-data split's held-out bots
#      left out). Opponents as v6 6-max trained: self-play, the v6 6-max anchors with their own range
#      models plus v7 snapshots, population bots at v6 6-max's weights, ehs/cfr/sim/exploit bots and style
#      bots. The Chipzen-like bots and the rival are held out;
#   7. evaluation (paired by seed; the v7 hero plays hands dealt heads-up with the v6.1 heads-up policy, as the
#      reference does, so only the 6-max model differs):
#        curve:        v7 checkpoints and v6.1 in the same simulated tournaments (first-round tables: advance
#                      rate; final tables: wins) on the development seeds;
#        selection:    the v7 checkpoint with the highest mean of advance rate and final-table win rate,
#                      written to primary.json before any confirmation run;
#        confirmation: v6.1, the selected and the last v7 checkpoint on separate seeds, plus the Chipzen-like
#                      lineups A-D (sim/chipzen6.py, winner-take-all tables);
#   8. report.md (sim/sixmax_v7_report.py).
#
# Stages write their output or OUT/<stage>.done, so a rerun resumes. Run from the repository root.
set -euo pipefail
SEED=${SEED:-1061}
OUT=${OUT:-training/runs/sixmax_v7_s$SEED}
PY=${PY:-.venv/bin/python}
CPUS=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}
WORKERS=${WORKERS:-$CPUS}
TORCH_THREADS=${TORCH_THREADS:-$(( CPUS / 2 > 0 ? CPUS / 2 : 1 ))}
RUNS=training/runs
MODELS=bot/models
V6=$RUNS/v6_6max_s616/cand_models
REF_MODELS=${REF_MODELS:-$RUNS/chipzen_v6/bot/models}  # the v6.1 image's models (v6 6-max, v6 heads-up in hu/)
PUB=${PUB:-$RUNS/opp6/stage_b.pt}
TEACHER=${TEACHER:-$V6/policy.npz}
RANGE=${RANGE:-$V6/range.npz}
PAIRS=${PAIRS:-$RUNS/v7_tables/preflop_pairs.npz}
REAL_DIR=${REAL_DIR:-$RUNS/chipzen_top_cards}
REAL_SEED=${REAL_SEED:-6600}          # the 6-max opponent model's real-data split (same held-out bots)
REAL_HOLDOUT_BOTS=${REAL_HOLDOUT_BOTS:-6}
ANCHORS=${ANCHORS:-$V6/policy.npz@$V6/range.npz,$MODELS/policy.npz@$MODELS/range.npz,$RUNS/v5_s515/cand_models/policy.npz@$RUNS/v5_s515/cand_models/range.npz,$RUNS/league/r3/policy/policy_latest.npz@$MODELS/range.npz}
TEACHER_EQ=${TEACHER_EQ:-1000}        # the teacher's and v6 pool seats' equity deals in training
REF_EQ=${REF_EQ:-2000}                # the reference bot's equity deals in the evaluation tournaments
FIT_TABLES=${FIT_TABLES:-600}
FIT_FINALS=${FIT_FINALS:-400}
DISTILL_DECISIONS=${DISTILL_DECISIONS:-800000}
DISTILL_EPOCHS=${DISTILL_EPOCHS:-20}
DISTILL_SAMPLES=${DISTILL_SAMPLES:-4000}
DISTILL_DEADLINE=${DISTILL_DEADLINE:-}
ITERS=${ITERS:-400}
PPO_SECONDS=${PPO_SECONDS:-30600}
JOB_END=${JOB_END:-}
EVAL_RESERVE=${EVAL_RESERVE:-10800}
PPO_SAMPLES=${PPO_SAMPLES:-3000}
SNAPSHOT=${SNAPSHOT:-5}
REFIT_EVERY=${REFIT_EVERY:-50}
PPO_TABLES=${PPO_TABLES:-$(( (160 * PPO_SAMPLES + 6000) / 12000 ))}
POP_WEIGHTS=nit=0.32,reg=0.18,lag=0.10,overbettor=0.08,station=0.12,maniac=0.08,limper=0.12
AGENT_BOTS=${AGENT_BOTS:-ehs_bot,cfr_bot,sim_bot=0.2,exploit_bot=0.3}
CURVE=${CURVE:-0025 0050 0100 0150 0200 0250 0300 0400}
DEV_SEED=${DEV_SEED:-61250}
CONF_SEED=${CONF_SEED:-61850}
DEV_TABLES=${DEV_TABLES:-300}
DEV_FINALS=${DEV_FINALS:-150}
CONF_TABLES=${CONF_TABLES:-800}
CONF_FINALS=${CONF_FINALS:-400}
LINEUP_MATCHES=${LINEUP_MATCHES:-200}
REAL_MAX_MATCHES=${REAL_MAX_MATCHES:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
E=$OUT/eval
mkdir -p "$E" "$OUT/models"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$OUT/summary.txt"; }
done_() { [ -f "$OUT/$1.done" ]; }
mark() { touch "$OUT/$1.done"; }

# 0. preflight
need=("$PUB" "$TEACHER" "$RANGE" "$PAIRS" "$REF_MODELS/policy.npz" "$REF_MODELS/range.npz" "$REF_MODELS/hu/policy.npz"
      field/cfr_data/blueprint.npz $MODELS/policy.npz $MODELS/range.npz $MODELS/tables.npz)
IFS=, read -r -a anchor_specs <<< "$ANCHORS"
for a in "${anchor_specs[@]}"; do
    need+=("${a%%@*}")
    [ "$a" = "${a#*@}" ] || need+=("${a#*@}")
done
for f in "${need[@]}"; do [ -f "$f" ] || { log "missing input $f"; exit 1; }; done
[ -d "$REAL_DIR" ] || { log "missing recorded matches $REAL_DIR"; exit 1; }
if [ ! -f "$OUT/manifest.json" ]; then
    $PY - "$OUT/manifest.json" "$SEED" "$PUB" "$TEACHER" "$TEACHER_EQ" "$DISTILL_DECISIONS" "$ITERS" "$PPO_SECONDS" \
        "$DEV_SEED" "$CONF_SEED" "$CURVE" "$POP_WEIGHTS" "$AGENT_BOTS" "$REFIT_EVERY" "${need[@]}" <<'EOF'
import hashlib, json, sys
(out, seed, pub, teacher, teq, dd, iters, secs, dev, conf, curve, pop, agents, refit, *files) = sys.argv[1:]
h = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
json.dump({"experiment": "v7 6-max: one network reading every opponent and acting, trained on the tournament objective",
           "seed": int(seed), "public_trunk": pub, "teacher": f"{teacher} ({teq} equity deals, 4-bet prior)",
           "distill_decisions": int(dd), "planned_iterations": int(iters), "training_cap_s": int(secs),
           "objective": "tourney.SixMaxTourney: first-round tables pay the fitted value of the chips carried, final "
                        "tables the heads-up win chance at two players; potential-based per-hand shaping, "
                        f"corrections refit every {refit} iterations",
           "primary_checkpoint": "the v7 curve checkpoint with the highest mean of advance rate and final-table win "
                                 "rate in the simulated tournaments on the development seeds (ties to the later one)",
           "curve_checkpoints": curve.split(), "seeds": {"development": int(dev), "confirmation": int(conf)},
           "sessions": {"tournament_tables": 1.0, "self": 0.30, "pool": 0.25, "rule_bots": 0.45,
                        "agent_share_of_rule_bots": 0.3, "agent_bots": agents, "style_share": 0.15,
                        "population_weights": pop},
           "held_out": "the Chipzen-like 6-max bots (znit, zreg, zstation) and the rival",
           "inputs": {f: h(f) for f in files}}, open(out, "w"), indent=2)
EOF
fi
log "start: seed $SEED, cpus $CPUS, workers $WORKERS, torch threads $TORCH_THREADS"

MIX=(--format 6max --tables "$PPO_TABLES" --p-self 0.30 --p-pool 0.25 --population --mix-pool 0
     --pop-weights "$POP_WEIGHTS" --agent-bots "$AGENT_BOTS" --agent-share 0.3 --style-share 0.15
     --tilt --tilt-extreme 0.25 --range-model "$RANGE" --equity-samples "$TEACHER_EQ" --raise-prior
     --pool-anchors "$ANCHORS" --pairs "$PAIRS" --workers "$WORKERS" --torch-threads "$TORCH_THREADS")

# 1. recorded 6-max tables
if [ ! -s "$OUT/real6.npz" ]; then
    log "parsing recorded 6-max tables"
    $PY -I training/chipzen_real.py "$REAL_DIR" "$OUT/real6.npz" --workers "$WORKERS" --format 6max \
        ${REAL_MAX_MATCHES:+--max-matches "$REAL_MAX_MATCHES"} > "$OUT/real.log" 2>&1 \
        || { log "chipzen_real failed"; exit 1; }
fi
CARDS=(--real "$OUT/real6.npz" --real-seed "$REAL_SEED" --real-holdout-bots "$REAL_HOLDOUT_BOTS")

# 2. fit0: the tournament objective with the reference bot as the hero
if [ ! -s "$OUT/fit0/tourney.json" ]; then
    log "fit0: $FIT_TABLES first-round tables, $FIT_FINALS final tables, v6.1 as the hero"
    $PY training/tourney.py fit --out "$OUT/fit0" --tables "$FIT_TABLES" --finals "$FIT_FINALS" \
        --workers "$WORKERS" --seed "$SEED" --hero-models "$REF_MODELS" --equity-samples "$TEACHER_EQ" \
        > "$OUT/fit0.out" 2>&1 || { log "fit0 failed"; exit 1; }
    log "fit0: $(sed -n 2p "$OUT/fit0/report.txt")"
fi

# 3. init
if [ ! -f "$OUT/init/init.pt" ]; then
    $PY training/v7_ppo.py init --out "$OUT/init" --pub "$PUB" --seed "$SEED" > "$OUT/init.out" 2>&1
    log "init: $(tail -n 1 "$OUT/init.out")"
fi

# 4. distill
if ! done_ distill; then
    log "distill: $DISTILL_DECISIONS teacher decisions, up to $DISTILL_EPOCHS epochs"
    $PY training/v7_ppo.py distill --out "$OUT/distill" --init "$OUT/init/init.pt" --teacher "$TEACHER" \
        "${MIX[@]}" "${CARDS[@]}" --objective "$OUT/fit0/tourney.json" --finals "$OUT/fit0/finals.json" \
        --decisions "$DISTILL_DECISIONS" --samples "$DISTILL_SAMPLES" --epochs "$DISTILL_EPOCHS" \
        --lr 0.0005 --lr-end 0.0001 --seed "$SEED" ${DISTILL_DEADLINE:+--deadline "$DISTILL_DEADLINE"} \
        >> "$OUT/distill.out" 2>&1
    [ -f "$OUT/distill/student.pt" ] || { log "distillation produced no student"; exit 1; }
    log "distill: $(grep 'best val KL' "$OUT/distill.out" | tail -n 1)"
    mark distill
fi

v7_dir() {  # TAG CHECKPOINT: a v7 6-max model folder
    local d=$OUT/models/$1
    mkdir -p "$d"
    cp "$2" "$d/v7_6max.npz"
    cp "$PAIRS" "$d/preflop_pairs.npz"
}

# 5. fit1: the objective with the distilled model as the hero
if [ ! -s "$OUT/fit1/tourney.json" ]; then
    v7_dir student "$OUT/distill/student.npz"
    log "fit1: the distilled v7 model as the hero"
    $PY training/tourney.py fit --out "$OUT/fit1" --tables "$FIT_TABLES" --finals "$FIT_FINALS" \
        --workers "$WORKERS" --seed "$((SEED + 1))" --hero-v7 "$OUT/models/student" --fallback "$REF_MODELS" \
        > "$OUT/fit1.out" 2>&1 || { log "fit1 failed"; exit 1; }
    log "fit1: $(sed -n 2p "$OUT/fit1/report.txt")"
fi

# 6. PPO
if ! done_ policy; then
    [ -f "$OUT/policy_start_ts" ] || date +%s > "$OUT/policy_start_ts"
    left=$(( PPO_SECONDS - ($(date +%s) - $(cat "$OUT/policy_start_ts")) ))
    if [ -n "$JOB_END" ]; then
        by_job=$(( JOB_END - $(date +%s) - EVAL_RESERVE ))
        left=$(( left < by_job ? left : by_job ))
    fi
    left=$(( left > 60 ? left : 60 ))
    common=(--out "$OUT/policy" "${MIX[@]}" "${CARDS[@]}" --finals "$OUT/fit0/finals.json" --persist-sessions
            --anchor-picks 2 --pool-size 40 --snapshot "$SNAPSHOT" --samples "$PPO_SAMPLES" --iters "$ITERS"
            --lr 0.0002 --lr-end 0.00005 --entropy-start 0.008 --entropy-target 0.5 --balance-hands
            --refit-every "$REFIT_EVERY" --seed "$SEED" --time-limit-s "$left")
    if [ -f "$OUT/policy/checkpoint.pt" ]; then
        log "policy: resuming, ${left}s left"
        $PY training/v7_ppo.py ppo "${common[@]}" --resume "$OUT/policy/checkpoint.pt" >> "$OUT/policy.out" 2>&1
    else
        log "policy: PPO from the distilled student for up to $ITERS iterations or ${left}s"
        $PY training/v7_ppo.py ppo "${common[@]}" --init "$OUT/distill/student.pt" \
            --objective "$OUT/fit1/tourney.json" > "$OUT/policy.out" 2>&1
    fi
    $PY - "$OUT/policy/log.jsonl" > "$OUT/policy_summary.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
secs = sum(r["rollout_s"] + r["learn_s"] for r in rows)
print(f"{len(rows)} iterations, {sum(r['samples'] for r in rows):,} learner decisions, {secs / 3600:.2f} h, "
      f"{secs / max(1, len(rows)):.0f} s per iteration")
for r in rows[:1] + rows[-1:]:
    print(f"iteration {r['iter']}: kl {r.get('kl')}, entropy {r.get('ent')}, card {r.get('card_sim')}/{r.get('card_real')}, "
          f"mix {r.get('mix')}, episode payoffs {r.get('matches')}")
for r in rows:
    if "refit" in r:
        print(f"refit at iteration {r['iter']}: {r['refit']['samples']} samples, potential cross-entropy "
              f"{r['refit']['log_loss_before']} -> {r['refit']['log_loss_after']}")
EOF
    log "policy: $(head -n 1 "$OUT/policy_summary.txt")"
    mark policy
fi

# 7. evaluation
REACHED=""
for c in $CURVE; do
    if [ -f "$OUT/policy/policy_$c.npz" ]; then
        v7_dir "v7_$c" "$OUT/policy/policy_$c.npz"
        REACHED="$REACHED $c"
    fi
done
[ -n "$REACHED" ] || { log "no planned checkpoint reached"; exit 1; }
LAST=${REACHED##* }
LIMITED=0; [ -f "$OUT/policy/policy_${CURVE##* }.npz" ] || LIMITED=1

tour_eval() {  # TAG SEED TABLES FINALS OUT [FINALS_FROM]
    local tag=$1 seed=$2 tables=$3 finals=$4 out=$5 from=${6:-}
    [ -f "$out" ] && return 0
    local hero=(--hero-models "$REF_MODELS" --equity-samples "$REF_EQ")
    [ "$tag" = v6 ] || hero=(--hero-v7 "$OUT/models/$tag" --fallback "$REF_MODELS")
    $PY training/tourney.py eval --out "$out" --tables "$tables" --finals "$finals" --workers "$WORKERS" \
        --seed "$seed" "${hero[@]}" ${from:+--finals-from "$from"} > "${out%.json}.txt" 2>&1
    log "$(basename "$out"): $(tail -n 1 "${out%.json}.txt")"
}
lineups() {  # TAG SEED
    local tag=$1 seed=$2 lu
    for lu in A B C D; do
        local out=$E/conf_${tag}_lineup$lu.json
        [ -f "$out" ] && continue
        local hero=(--models "$REF_MODELS" --equity-samples 8000)
        [ "$tag" = v6 ] || hero=(--v7 "$OUT/models/$tag" --fallback "$REF_MODELS")
        $PY sim/chipzen6.py --lineup "$lu" --matches "$LINEUP_MATCHES" --workers "$WORKERS" --seed "$seed" \
            "${hero[@]}" --out "$out" > "${out%.json}.txt" 2>&1
        log "$(basename "$out") done"
    done
}

tour_eval v6 "$DEV_SEED" "$DEV_TABLES" "$DEV_FINALS" "$E/dev_v6.json"
for c in $REACHED; do
    tour_eval "v7_$c" "$DEV_SEED" "$DEV_TABLES" "$DEV_FINALS" "$E/dev_v7_$c.json" "$E/dev_v6.json"
done

if [ ! -f "$OUT/primary.json" ]; then
    $PY - "$OUT" "$LIMITED" "$LAST" $REACHED <<'EOF'
import json, sys
from pathlib import Path
run, limited, last, *reached = sys.argv[1:]
run = Path(run)
def score(tag):
    d = json.loads((run / "eval" / f"dev_{tag}.json").read_text())
    adv = sum(r["advanced"] for r in d["first_round"]) / max(1, len(d["first_round"]))
    won = sum(r["won"] for r in d["finals"]) / max(1, len(d["finals"]))
    return 0.5 * (adv + won), adv, won
scores = {f"v7_{c}": score(f"v7_{c}") for c in reached}
best = max(reached, key=lambda c: (round(scores[f"v7_{c}"][0], 6), int(c)))
json.dump({"primary": f"v7_{best}", "last": f"v7_{last}", "budget_limited": int(limited), "reached": " ".join(reached),
           "selected_by": "mean of advance rate and final-table win rate, simulated tournaments, development seeds",
           "dev_scores": {k: [round(100 * x, 2) for x in v] for k, v in scores.items()},
           "v6_dev_score": [round(100 * x, 2) for x in score("v6")]}, open(run / "primary.json", "w"), indent=2)
EOF
fi
PRIMARY=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['primary'])" "$OUT/primary.json")
log "primary checkpoint: $PRIMARY (development seeds; budget-limited: $LIMITED); reached:$REACHED"

tour_eval v6 "$CONF_SEED" "$CONF_TABLES" "$CONF_FINALS" "$E/conf_v6.json"
for tag in $(echo "$PRIMARY" "v7_$LAST" | tr ' ' '\n' | awk '!seen[$0]++'); do
    tour_eval "$tag" "$CONF_SEED" "$CONF_TABLES" "$CONF_FINALS" "$E/conf_$tag.json" "$E/conf_v6.json"
done
for tag in $(echo v6 "$PRIMARY" "v7_$LAST" | tr ' ' '\n' | awk '!seen[$0]++'); do
    lineups "$tag" "$CONF_SEED"
done

$PY sim/sixmax_v7_report.py "$OUT" --out "$OUT/report.md" > /dev/null
log "done"
