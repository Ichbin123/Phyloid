#!/usr/bin/env bash
# Reproduce every table and figure, preparing missing evidence caches first.
#
#   bash scripts/run_reproduce_all.sh                # validate/reuse caches; build missing ones
#   CHECK_ONLY=1 bash scripts/run_reproduce_all.sh    # inspect prerequisites and cache plan
#   BUILD_CACHES=0 bash scripts/run_reproduce_all.sh  # require caches; never build them
#   STEPS=caches CACHE_NAMES=final_n5_m100_isa bash scripts/run_reproduce_all.sh
#   BUILD_CACHES=1 bash scripts/run_reproduce_all.sh  # ensure all 10 caches; reuse valid ones
#   STEPS="sim tradeoff" bash scripts/run_reproduce_all.sh   # run selected steps only
#
# Steps: caches confirm sim events tradeoff scite baselines real realtables clones anonymize
# n=5 takes days on one core; interrupted cache builds resume per-case checkpoints.
# Environment: CACHE, RES, OUT, WORKERS, SCITE_BIN, PYTHON, BUILD_CACHES,
#              CACHE_NAMES (space-separated; caches step only), CHECK_ONLY (0/1)
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 0
fi
if [ "$#" -ne 0 ]; then
  echo "Unexpected argument: $1 (use --help; configuration is via environment variables)" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CACHE="${CACHE:-results/relation_conformal/cache}"
RES="${RES:-results/relation_conformal}"
OUT="${OUT:-paper_outputs}"
WORKERS="${WORKERS:-7}"
PYTHON="${PYTHON:-python}"
BUILD_CACHES="${BUILD_CACHES:-auto}"
CHECK_ONLY="${CHECK_ONLY:-0}"
case "$CHECK_ONLY" in 0|1) ;; *) echo "CHECK_ONLY must be 0 or 1" >&2; exit 2 ;; esac
SCITE_BIN="${SCITE_BIN:-third_party/SCITE/scite}"
# SCITE runs from a temporary working directory, so its executable must be absolute.
if [[ "$SCITE_BIN" != */* ]]; then
  SCITE_PATH="$(command -v "$SCITE_BIN" || true)"
  [ -z "$SCITE_PATH" ] || SCITE_BIN="$SCITE_PATH"
fi
[[ "$SCITE_BIN" == /* ]] || SCITE_BIN="$PWD/$SCITE_BIN"
STEPS="${STEPS:-confirm sim events tradeoff scite baselines real realtables clones anonymize}"
read -r -a STEP_LIST <<< "${STEPS//$'\n'/ }"
STEPS="${STEP_LIST[*]}"
[ "$BUILD_CACHES" = "1" ] && STEPS="caches $STEPS"
PROTO=protocol/relation_final_protocol.json
has() { [[ " $STEPS " == *" $1 "* ]]; }

# Check every selected input before scoring; completed caches are never rebuilt.
PREPARE=("$PYTHON" scripts/prepare_reproduction.py --steps "$STEPS" --cache "$CACHE"
  --res "$RES" --workers "$WORKERS" --build-caches "$BUILD_CACHES"
  --cache-names "${CACHE_NAMES:-}" --scite-bin "$SCITE_BIN")
if [ "$CHECK_ONLY" = "1" ]; then
  "${PREPARE[@]}" --check-only
  exit 0
fi
"${PREPARE[@]}"
mkdir -p "$OUT"

if has confirm; then  # Tables 1, 4, 5 inputs (frozen protocol; refuses changed code or seeds)
  "$PYTHON" scripts/relation_variant_eval.py --protocol "$PROTO" --cal "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" \
    --test "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" --test "isa=$CACHE/final_n5_m100_isa/evidence_cache.npz" \
    --out-dir "$RES/final/n5"
  "$PYTHON" scripts/relation_variant_eval.py --protocol "$PROTO" --cal "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" \
    --test "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" --test "isa=$CACHE/final_n4_m30_isa/evidence_cache.npz" \
    --test "dollo1=$CACHE/final_n4_m30_dollo1/evidence_cache.npz" --test "parallel1=$CACHE/final_n4_m30_parallel1/evidence_cache.npz" \
    --out-dir "$RES/final/n4"
fi

if has sim; then
  "$PYTHON" scripts/make_sim_tables.py --final "$RES/final" --out-dir "$OUT/tables"
fi

if has events; then  # actual event counts + FWER by actual event status (corrects "every case carried an event")
  mkdir -p "$OUT/tables" && rm -f "$OUT/tables/actual_events.csv"
  for c in final_n5_m100_mix10 final_n5_m100_isa final_n4_m30_mix10 final_n4_m30_isa final_n4_m30_dollo1 \
           final_n4_m30_parallel1 real_n4_m300_mix10_b10 real_n4_m300_mix10_b20 real_n4_m300_dollo1_b20 real_n4_m300_parallel1_b20; do
    "$PYTHON" scripts/count_actual_events.py --cache "$c=$CACHE/$c/evidence_cache.npz" --out "$OUT/tables/actual_events.csv"
  done
  "$PYTHON" scripts/count_actual_events.py --from-csv "$OUT/tables/actual_events.csv" --tex "$OUT/tables/actual_events.tex"
  "$PYTHON" scripts/relation_event_stratified_eval.py --protocol "$PROTO" --cal "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" \
    --test "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" --test "isa=$CACHE/final_n4_m30_isa/evidence_cache.npz" \
    --test "dollo1=$CACHE/final_n4_m30_dollo1/evidence_cache.npz" --test "parallel1=$CACHE/final_n4_m30_parallel1/evidence_cache.npz" \
    --reference "$RES/final/n4/variant_eval_summary.csv" --out-dir "$RES/stratified/n4"
  "$PYTHON" scripts/relation_event_stratified_eval.py --protocol "$PROTO" --cal "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" \
    --test "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" --test "isa=$CACHE/final_n5_m100_isa/evidence_cache.npz" \
    --reference "$RES/final/n5/variant_eval_summary.csv" --out-dir "$RES/stratified/n5"
fi

if has tradeoff; then  # Table 6 (S3), Figure 1 (exploratory, on the confirmatory n=4 caches)
  T=(--test "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz"
     --test "isa=$CACHE/final_n4_m30_isa/evidence_cache.npz"
     --test "dollo1=$CACHE/final_n4_m30_dollo1/evidence_cache.npz"
     --test "parallel1=$CACHE/final_n4_m30_parallel1/evidence_cache.npz")
  "$PYTHON" scripts/relation_variant_eval.py --cal "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" "${T[@]}" \
    --lambdas 1.5,2,3,4,6,8,12,inf --top-k full --rules floor4 --calibration-cases 200 --test-cases 400 --reps 200 \
    --seed 20261101 --out-dir "$RES/tradeoff/n4_lambda_sweep"
  "$PYTHON" scripts/relation_variant_eval.py --cal "mix10=$CACHE/final_n4_m30_mix10/evidence_cache.npz" \
    --cal "dollo1=$CACHE/final_n4_m30_dollo1/evidence_cache.npz" --cal "parallel1=$CACHE/final_n4_m30_parallel1/evidence_cache.npz" "${T[@]}" \
    --lambdas 6 --top-k 2,5,10,20,50,full --rules floor4 --calibration-cases 200 --test-cases 400 --reps 200 \
    --seed 20261101 --out-dir "$RES/tradeoff/n4_robust"
  "$PYTHON" scripts/make_tradeoff_figure.py --sweep "$RES/tradeoff/n4_lambda_sweep/variant_eval_summary.csv" \
    --robust "$RES/tradeoff/n4_robust/variant_eval_summary.csv" --out-dir "$OUT/figures"
fi

if has scite; then  # SCITE inputs of Table 2 (bash scripts/install_scite.sh first)
  "$PYTHON" scripts/run_scite_on_cache.py --cache "$CACHE/final_n5_m100_mix10/evidence_cache.npz" --scite-bin "$SCITE_BIN" \
    --loops 20000 --sample-every 20 --fp 0.01 --fn 0.10 --workers "$WORKERS" --out-dir "$RES/scite/final_n5_m100_mix10"
fi

if has baselines; then  # Table 2 (relation calls compared)
  SC=()
  [ -d "$RES/scite/final_n5_m100_mix10" ] && SC=(--scite-dir "$RES/scite/final_n5_m100_mix10")
  "$PYTHON" scripts/relation_baselines.py --cache "$CACHE/final_n5_m100_mix10/evidence_cache.npz" ${SC[@]+"${SC[@]}"} --seed 20261023 \
    --out-dir "$RES/baselines/n5_mix10"
fi

if has real; then  # runs A, B, B robust (post hoc applications of the frozen rule)
  "$PYTHON" scripts/apply_relation_to_real.py --protocol "$PROTO" --real data/tapestri/miles_n5_m100 --workers "$WORKERS" \
    --cal "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" --out-dir "$RES/real/A_miles_n5_m100_mix10"
  "$PYTHON" scripts/apply_relation_to_real.py --protocol "$PROTO" --real data/tapestri/miles_n4_m300 --workers "$WORKERS" \
    --cal "b10=$CACHE/real_n4_m300_mix10_b10/evidence_cache.npz" --cal "b20=$CACHE/real_n4_m300_mix10_b20/evidence_cache.npz" \
    --out-dir "$RES/real/B_miles_n4_m300_b10b20"
  "$PYTHON" scripts/apply_relation_to_real.py --protocol "$PROTO" --real data/tapestri/miles_n4_m300 --workers "$WORKERS" \
    --cal "b10=$CACHE/real_n4_m300_mix10_b10/evidence_cache.npz" --cal "b20=$CACHE/real_n4_m300_mix10_b20/evidence_cache.npz" \
    --cal "dollo1_b20=$CACHE/real_n4_m300_dollo1_b20/evidence_cache.npz" \
    --cal "parallel1_b20=$CACHE/real_n4_m300_parallel1_b20/evidence_cache.npz" --out-dir "$RES/real/B_miles_n4_m300_robust"
  "$PYTHON" scripts/check_real_with_cache.py --run-dir "$RES/real/A_miles_n5_m100_mix10" \
    --cal "mix10=$CACHE/final_n5_m100_mix10/evidence_cache.npz" --out "$RES/real/checks_A.json"
  "$PYTHON" scripts/check_real_with_cache.py --run-dir "$RES/real/B_miles_n4_m300_b10b20" \
    --cal "b10=$CACHE/real_n4_m300_mix10_b10/evidence_cache.npz" --cal "b20=$CACHE/real_n4_m300_mix10_b20/evidence_cache.npz" \
    --out "$RES/real/checks_B.json"
fi

if has realtables; then  # Table 3 (real data), Tables 7-9 (S6, S5, S4), Figure 2
  "$PYTHON" scripts/make_real_tables.py --run "A=$RES/real/A_miles_n5_m100_mix10" --run "B=$RES/real/B_miles_n4_m300_b10b20" \
    --robust "B=$RES/real/B_miles_n4_m300_robust" \
    --fit-cache "A=$CACHE/final_n5_m100_mix10/evidence_cache.npz" --fit-cache "B=$CACHE/real_n4_m300_mix10_b20/evidence_cache.npz" \
    --calib-label 'A=mixture, $b=0.10$, 5\% missing' --calib-label 'B=mixtures, $b\in\{0.10,0.20\}$' --out-dir "$OUT/real"
fi

if has clones; then  # comparison with the published clone genotypes (with frequency stratification)
  "$PYTHON" scripts/compare_clone_tables.py --run "A=$RES/real/A_miles_n5_m100_mix10" --run "B=$RES/real/B_miles_n4_m300_b10b20" \
    --run "B_robust=$RES/real/B_miles_n4_m300_robust" --out-dir "$OUT/real/clone_tables"
fi

if has anonymize; then  # double-blind: strip absolute home paths from every shipped output
  "$PYTHON" scripts/anonymize_outputs.py --log "$OUT/ANONYMIZATION_LOG.csv" "$RES" "$OUT"
  "$PYTHON" scripts/anonymize_outputs.py --check "$RES" "$OUT"
fi
echo "REPRODUCE_ALL_OK (steps: $STEPS)"
