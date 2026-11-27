#!/usr/bin/env bash
# Next-step run book (follows the 2026-10-16 tuning sweep of scripts/run_next_step.sh).
#
#   bash scripts/run_next_step_v2.sh check       # tests + exact regression vs relation_offline_eval.py
#   bash scripts/run_next_step_v2.sh variants4   # n=4 one-sided rules x extended lambda (no re-scoring)
#   bash scripts/run_next_step_v2.sh variants5   # n=5 same, on the existing n=5 tuning caches (no re-scoring)
#   bash scripts/run_next_step_v2.sh eventrate4  # n=4 event-rate sensitivity (builds 3 small tuning caches)
#   bash scripts/run_next_step_v2.sh select      # pre-declared selection rule -> variants/selection.json
#   RATIONALE="..." bash scripts/run_next_step_v2.sh freeze   # writes protocol/relation_final_protocol.json
#   bash scripts/run_next_step_v2.sh final4      # fresh n=4 caches + frozen evaluation (cheap replicate)
#   bash scripts/run_next_step_v2.sh final5      # fresh n=5 caches + frozen evaluation (expensive)
#   bash scripts/run_next_step_v2.sh report [DIR...]   # compact tables (REPORT_LAMBDAS=4,6,8,inf)
#   bash scripts/run_next_step_v2.sh status
#
# Environment: PYTHON (default python), WORKERS (default cores-1), LAMBDAS, RULES,
# RULE / LAMBDA / K to override the rule-based pick at freeze time (recorded as such).
# Every cache build is resumable: re-run the same stage after an interruption.
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

PY="${PYTHON:-python}"
WORKERS="${WORKERS:-$($PY -c 'import os; print(max(1, (os.cpu_count() or 2) - 1))')}"
ROOT="results/relation_conformal/cache"
OLD="results/relation_conformal/offline"
VAR="results/relation_conformal/variants"
FIN="results/relation_conformal/final"
PROTO="${PROTOCOL:-protocol/relation_final_protocol.json}"
LAMBDAS="${LAMBDAS:-1.5,2,3,4,6,8,12,inf}"
RULES="${RULES:-abstain,floor0,floor1,floor2,floor4,floor8,unanimity}"
K4="2,3,5,10,20,50,full"
K5="2,5,10,20,50,full"
# tuning seeds + seeds already simulated elsewhere (33101/33104 were used by a sandbox dry run of
# the protocol path; 41001/41004 by a pilot): none of them may feed the final evaluation.
TUNE_SEEDS="31001,31002,31003,31004,31005,31006,31007,32001,32004,33101,33104,41001,41004"
FINAL_SEEDS="n5:isa=33001,n5:mix10=33004,n4:isa=33201,n4:dollo1=33202,n4:parallel1=33203,n4:mix10=33204"

build () {  # build NAME N M CASES SEED ENV [extra args...]
  local name="$1" n="$2" m="$3" cases="$4" seed="$5" env="$6"; shift 6
  mkdir -p "$ROOT"
  $PY scripts/build_relation_evidence_cache.py \
    --n "$n" --m "$m" --cases "$cases" --seed "$seed" --environment "$env" \
    --workers "$WORKERS" --out-dir "$ROOT/$name" "$@" 2>&1 | tee -a "$ROOT/$name.log"
}

need () {
  local d
  for d in "$@"; do
    if [ ! -f "$ROOT/$d/evidence_cache.npz" ]; then
      echo "missing $ROOT/$d/evidence_cache.npz -- build it first (see RELATION_CONFORMAL_COMMANDS.md)" >&2
      exit 1
    fi
  done
}

regress () {  # regress OLD_DIR NEW_DIR  (skipped when the old run is absent)
  if [ -f "$1/offline_eval_summary.csv" ]; then
    $PY scripts/check_variant_regression.py --old "$1" --new "$2"
  else
    echo "regression skipped: $1 not found"
  fi
}

veval () { $PY scripts/relation_variant_eval.py "$@"; }

stage="${1:-}"
mkdir -p "$VAR" "$FIN"
case "$stage" in
  check)
    $PY -m py_compile phyloid/relation_variants.py phyloid/relation_conformal.py phyloid/calibration.py \
      scripts/relation_variant_eval.py scripts/freeze_relation_protocol.py scripts/check_variant_regression.py
    $PY -m pytest tests/test_relation_variants.py tests/test_relation_conformal.py \
      tests/test_relation_pipeline.py tests/test_relation_evidence_cache.py tests/test_calibration.py
    C="$ROOT/tune_n4_m30_isa/evidence_cache.npz"
    if [ -f "$C" ]; then
      veval --cal "isa=$C" --lambdas 1.5,3 --top-k 5,full --rules abstain,unanimity \
        --calibration-cases 50 --test-cases 200 --reps 200 --out-dir "$VAR/_regression_n4"
      regress "$OLD/n4_isa_cal50" "$VAR/_regression_n4"
    else
      echo "no tuning cache found; building a 30-case smoke cache"
      build _smoke_v2 4 30 30 1 isa
      veval --cal "isa=$ROOT/_smoke_v2/evidence_cache.npz" --lambdas 3,inf --top-k 5,full \
        --calibration-cases 10 --test-cases 20 --reps 5 --out-dir "$VAR/_smoke"
    fi
    echo NEXT_STEP_V2_CHECK_OK
    ;;

  variants4)
    need tune_n4_m30_isa tune_n4_m30_dollo1 tune_n4_m30_parallel1 tune_n4_m30_mix10
    C="$ROOT/tune_n4_m30"
    # Same splits as the 2026-10-16 runs (seed, sizes, cache order) -> abstain/tree are checked
    # against the old joint/tree_conformal rows after each run.
    veval --cal "isa=${C}_isa/evidence_cache.npz" --lambdas "$LAMBDAS" --top-k "$K4" --rules "$RULES" \
      --calibration-cases 50 --test-cases 200 --reps 200 --out-dir "$VAR/n4_cal_isa"
    regress "$OLD/n4_isa_cal50" "$VAR/n4_cal_isa"
    veval --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --test "dollo1=${C}_dollo1/evidence_cache.npz" --test "parallel1=${C}_parallel1/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k "$K4" --rules "$RULES" \
      --calibration-cases 100 --test-cases 200 --reps 100 --out-dir "$VAR/n4_cal_mix10"
    regress "$OLD/n4_shift_cal_mix10" "$VAR/n4_cal_mix10"
    veval --cal "isa=${C}_isa/evidence_cache.npz" --cal "dollo1=${C}_dollo1/evidence_cache.npz" \
      --cal "parallel1=${C}_parallel1/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k "$K4" --rules "$RULES" \
      --calibration-cases 50 --test-cases 200 --reps 100 --out-dir "$VAR/n4_byenv_max"
    regress "$OLD/n4_byenv_max" "$VAR/n4_byenv_max"
    ;;

  variants5)
    need tune_n5_m100_isa tune_n5_m100_mix10
    C="$ROOT/tune_n5_m100"
    veval --cal "isa=${C}_isa/evidence_cache.npz" \
      --test "isa=${C}_isa/evidence_cache.npz" --test "mix10=${C}_mix10/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k "$K5" --rules "$RULES" \
      --calibration-cases 50 --test-cases 200 --reps 200 --out-dir "$VAR/n5_cal_isa"
    regress "$OLD/n5_cal_isa" "$VAR/n5_cal_isa"
    veval --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k "$K5" --rules "$RULES" \
      --calibration-cases 100 --test-cases 200 --reps 200 --out-dir "$VAR/n5_cal_mix10"
    regress "$OLD/n5_cal_mix10" "$VAR/n5_cal_mix10"
    ;;

  eventrate4)
    need tune_n4_m30_isa tune_n4_m30_mix10
    build tune_n4_m30_mix05 4 30 600 31005 mixture --event-prob 0.05
    build tune_n4_m30_mix20 4 30 600 31006 mixture --event-prob 0.20
    build tune_n4_m30_mix30 4 30 600 31007 mixture --event-prob 0.30
    C="$ROOT/tune_n4_m30"
    TESTS=(--test "isa=${C}_isa/evidence_cache.npz" --test "mix05=${C}_mix05/evidence_cache.npz"
           --test "mix10=${C}_mix10/evidence_cache.npz" --test "mix20=${C}_mix20/evidence_cache.npz"
           --test "mix30=${C}_mix30/evidence_cache.npz")
    for CAL in mix10 mix20; do
      veval --cal "${CAL}=${C}_${CAL}/evidence_cache.npz" "${TESTS[@]}" \
        --lambdas "${ER_LAMBDAS:-3,4,6,8,inf}" --top-k 5,10,full --rules "${ER_RULES:-abstain,floor2,unanimity}" \
        --calibration-cases 100 --test-cases 200 --reps 100 --out-dir "$VAR/n4_eventrate_cal_${CAL}"
    done
    ;;

  select)
    [ -f "$VAR/n5_cal_mix10/variant_eval_summary.csv" ] || { echo "run variants5 first" >&2; exit 1; }
    SEC=()
    [ -f "$VAR/n4_cal_mix10/variant_eval_summary.csv" ] && SEC=(--secondary "$VAR/n4_cal_mix10:mix10")
    $PY scripts/freeze_relation_protocol.py select --summary "$VAR/n5_cal_mix10:mix10" ${SEC[@]+"${SEC[@]}"} \
      --k-set "$K5" --out "$VAR/selection.json"
    ;;

  freeze)
    : "${RATIONALE:?set RATIONALE='one paragraph: why this rule/lambda (stored in the protocol)'}"
    $PY scripts/freeze_relation_protocol.py freeze --selection "$VAR/selection.json" \
      ${RULE:+--rule "$RULE"} ${LAMBDA:+--lambda "$LAMBDA"} --top-k "${K:-$K5}" \
      --alpha 0.10 --calibration-env mix10 --calibration-cases 200 --test-cases 400 --reps 200 \
      --eval-seed 20261101 --extra-tune-seeds "$TUNE_SEEDS" --final-seeds "$FINAL_SEEDS" \
      --rationale "$RATIONALE" --out "$PROTO"
    ;;

  final4)
    [ -f "$PROTO" ] || { echo "freeze the protocol first ($PROTO)" >&2; exit 1; }
    build final_n4_m30_isa       4 30 1000 33201 isa
    build final_n4_m30_dollo1    4 30  600 33202 dollo1
    build final_n4_m30_parallel1 4 30  600 33203 parallel1
    build final_n4_m30_mix10     4 30 1000 33204 mixture --event-prob 0.10
    C="$ROOT/final_n4_m30"
    veval --protocol "$PROTO" --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --test "dollo1=${C}_dollo1/evidence_cache.npz" --test "parallel1=${C}_parallel1/evidence_cache.npz" \
      --out-dir "$FIN/n4"
    ;;

  final5)
    [ -f "$PROTO" ] || { echo "freeze the protocol first ($PROTO)" >&2; exit 1; }
    build final_n5_m100_isa   5 100 1000 33001 isa
    build final_n5_m100_mix10 5 100 1000 33004 mixture --event-prob 0.10
    C="$ROOT/final_n5_m100"
    veval --protocol "$PROTO" --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --out-dir "$FIN/n5"
    ;;

  report)
    shift || true
    if [ $# -gt 0 ]; then RUNS=("$@"); else RUNS=("$VAR"/n*_*); fi   # bash-3.2 safe
    $PY scripts/report_variants.py "${RUNS[@]}" ${REPORT_LAMBDAS:+--lambdas "$REPORT_LAMBDAS"}
    ;;

  status)
    echo "caches:"; ls -1 "$ROOT" 2>/dev/null | grep -v '\.log$' | sed 's/^/  /' || true
    for d in "$ROOT"/*/; do
      [ -d "$d" ] || continue
      if [ -f "$d/evidence_cache.npz" ]; then s=done; else s="$(ls "$d/cases" 2>/dev/null | wc -l | tr -d ' ') cases scored"; fi
      echo "  $(basename "$d"): $s"
    done
    echo "variant runs:"; ls -1 "$VAR" 2>/dev/null | sed 's/^/  /' || true
    echo "protocol: $( [ -f "$PROTO" ] && echo "$PROTO" || echo 'not frozen')"
    echo "final runs:"; ls -1 "$FIN" 2>/dev/null | sed 's/^/  /' || true
    ;;

  *)
    sed -n '2,18p' "$0"; exit 1 ;;
esac
