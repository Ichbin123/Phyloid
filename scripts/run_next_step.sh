#!/usr/bin/env bash
# Staged run book: lambda-free evidence caches + offline relation-conformal sweeps.
#
#   bash scripts/run_next_step.sh check     # tests + 20-second smoke
#   bash scripts/run_next_step.sh tune4     # n=4 tuning caches (minutes)
#   bash scripts/run_next_step.sh eval4     # n=4 offline sweeps (no re-scoring)
#   bash scripts/run_next_step.sh tune5     # n=5, m=100 caches (~1 h each on 8 cores)
#   bash scripts/run_next_step.sh eval5
#   LAMBDA=... K=... METHOD=... bash scripts/run_next_step.sh final5   # frozen choices, fresh seeds
#
# WORKERS defaults to (cores - 1).  Every cache build is resumable: re-run the
# same stage after an interruption.
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

WORKERS="${WORKERS:-$(python -c 'import os; print(max(1, (os.cpu_count() or 2) - 1))')}"
ROOT="results/relation_conformal/cache"
EVAL="results/relation_conformal/offline"
LAMBDAS="0.5,1,1.5,2,3,4,6"
SHARES="0.25,0.5,0.75"

build () {  # build NAME N M CASES SEED ENV [extra args...]
  local name="$1" n="$2" m="$3" cases="$4" seed="$5" env="$6"; shift 6
  python scripts/build_relation_evidence_cache.py \
    --n "$n" --m "$m" --cases "$cases" --seed "$seed" --environment "$env" \
    --workers "$WORKERS" --out-dir "$ROOT/$name" "$@" 2>&1 | tee -a "$ROOT/$name.log"
}

need () {  # need DIR...: stop early with a clear message if a cache is missing
  local d
  for d in "$@"; do
    if [ ! -f "$ROOT/$d/evidence_cache.npz" ]; then
      echo "missing $ROOT/$d/evidence_cache.npz -- run the matching tune stage first" >&2
      exit 1
    fi
  done
}

stage="${1:-}"
mkdir -p "$ROOT" "$EVAL"
case "$stage" in
  check)
    pytest -q tests/test_relation_evidence_cache.py tests/test_relation_conformal.py tests/test_relation_pipeline.py
    python scripts/build_relation_evidence_cache.py --n 4 --m 30 --cases 30 --seed 1 \
      --workers "$WORKERS" --out-dir "$ROOT/_smoke"
    python scripts/relation_offline_eval.py --cal "isa=$ROOT/_smoke/evidence_cache.npz" \
      --lambdas 1.5,3 --top-k 5,full --calibration-cases 10 --test-cases 20 --reps 5 \
      --out-dir "$EVAL/_smoke"
    echo NEXT_STEP_CHECK_OK
    ;;

  tune4)
    # Same simulation regime as paper/iid_repeats_robust_n4_m30, new seeds.
    build tune_n4_m30_isa        4 30 600 31001 isa
    build tune_n4_m30_dollo1     4 30 300 31002 dollo1
    build tune_n4_m30_parallel1  4 30 300 31003 parallel1
    build tune_n4_m30_mix10      4 30 600 31004 mixture --event-prob 0.10
    ;;

  eval4)
    need tune_n4_m30_isa tune_n4_m30_dollo1 tune_n4_m30_parallel1 tune_n4_m30_mix10
    C="$ROOT/tune_n4_m30"
    # (a) ISA only: reproduces the old n=4 table and adds the lambda / sign-split sweep.
    python scripts/relation_offline_eval.py --cal "isa=${C}_isa/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 2,3,5,10,20,full --pos-shares "$SHARES" \
      --calibration-cases 50 --test-cases 200 --reps 200 --out-dir "$EVAL/n4_isa_cal50"
    # (b) same, 200 calibration cases: how much of the split variance is just n_cal?
    python scripts/relation_offline_eval.py --cal "isa=${C}_isa/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 5,10,full --pos-shares "$SHARES" \
      --calibration-cases 200 --test-cases 200 --reps 200 --out-dir "$EVAL/n4_isa_cal200"
    # (c) shift stress: calibrate on ISA, test on every environment.
    python scripts/relation_offline_eval.py --cal "isa=${C}_isa/evidence_cache.npz" \
      --test "isa=${C}_isa/evidence_cache.npz" --test "dollo1=${C}_dollo1/evidence_cache.npz" \
      --test "parallel1=${C}_parallel1/evidence_cache.npz" --test "mix10=${C}_mix10/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 5,10,full --pos-shares 0.5 \
      --calibration-cases 50 --test-cases 200 --reps 100 --out-dir "$EVAL/n4_shift_cal_isa"
    # (d) calibrate on a realistic event mixture.
    python scripts/relation_offline_eval.py --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --test "dollo1=${C}_dollo1/evidence_cache.npz" --test "parallel1=${C}_parallel1/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 5,10,full --pos-shares 0.5 \
      --calibration-cases 100 --test-cases 200 --reps 100 --out-dir "$EVAL/n4_shift_cal_mix10"
    # (e) worst-case environment calibration (max of per-environment quantiles).
    python scripts/relation_offline_eval.py --cal "isa=${C}_isa/evidence_cache.npz" \
      --cal "dollo1=${C}_dollo1/evidence_cache.npz" --cal "parallel1=${C}_parallel1/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 5,10,full --pos-shares 0.5 \
      --calibration-cases 50 --test-cases 200 --reps 100 --out-dir "$EVAL/n4_byenv_max"
    ;;

  tune5)
    build tune_n5_m100_isa    5 100 500 32001 isa
    build tune_n5_m100_mix10  5 100 500 32004 mixture --event-prob 0.10
    ;;

  eval5)
    need tune_n5_m100_isa tune_n5_m100_mix10
    C="$ROOT/tune_n5_m100"
    python scripts/relation_offline_eval.py --cal "isa=${C}_isa/evidence_cache.npz" \
      --test "isa=${C}_isa/evidence_cache.npz" --test "mix10=${C}_mix10/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 2,5,10,20,50,full --pos-shares "$SHARES" \
      --calibration-cases 50 --test-cases 200 --reps 200 --out-dir "$EVAL/n5_cal_isa"
    python scripts/relation_offline_eval.py --cal "mix10=${C}_mix10/evidence_cache.npz" \
      --test "mix10=${C}_mix10/evidence_cache.npz" --test "isa=${C}_isa/evidence_cache.npz" \
      --lambdas "$LAMBDAS" --top-k 2,5,10,20,50,full --pos-shares "$SHARES" \
      --calibration-cases 100 --test-cases 200 --reps 200 --out-dir "$EVAL/n5_cal_mix10"
    ;;

  final5)
    # Only after LAMBDA, K and METHOD are frozen from the tuning output (write them down first).
    : "${LAMBDA:?set LAMBDA}" "${K:?set K, e.g. 5,10,full}" "${CAL_ENV:=mix10}"
    build final_n5_m100_isa    5 100 1000 33001 isa
    build final_n5_m100_mix10  5 100 1000 33004 mixture --event-prob 0.10
    C="$ROOT/final_n5_m100"
    python scripts/relation_offline_eval.py --cal "${CAL_ENV}=${C}_${CAL_ENV}/evidence_cache.npz" \
      --test "isa=${C}_isa/evidence_cache.npz" --test "mix10=${C}_mix10/evidence_cache.npz" \
      --lambdas "$LAMBDA" --top-k "$K" --pos-shares "${SHARES_FINAL:-0.5}" \
      --calibration-cases 200 --test-cases 400 --reps 200 --out-dir "$EVAL/final_n5"
    ;;

  *)
    sed -n '2,13p' "$0"; exit 1 ;;
esac
