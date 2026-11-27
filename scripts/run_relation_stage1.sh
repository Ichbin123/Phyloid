#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUT_ROOT="${1:-results/relation_conformal/stage1}"
mkdir -p "$OUT_ROOT"

bash scripts/check_relation_package.sh

python scripts/run_relation_exact_small.py \
  --n 4 \
  --m 80 \
  --calibration-cases 20 \
  --test-cases 50 \
  --alpha 0.10 \
  --score-mode isa_fast \
  --output-dir "$OUT_ROOT/exact_n4_fast"

python scripts/run_candidate_miss_stress.py \
  --n 4 \
  --m 80 \
  --calibration-cases 25 \
  --test-cases 50 \
  --alpha 0.10 \
  --top-k 5,10,20,50,125 \
  --score-mode isa_fast \
  --output-dir "$OUT_ROOT/candidate_miss_n4_fast"

printf '%s\n' "RELATION_STAGE1_OK output=$OUT_ROOT"
