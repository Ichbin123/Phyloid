#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m py_compile \
  phyloid/relation_conformal.py \
  phyloid/relation_pipeline.py \
  scripts/relation_cli.py \
  scripts/relation_smoke.py \
  scripts/run_relation_exact_small.py \
  scripts/run_candidate_miss_stress.py
pytest -q tests/test_relation_conformal.py tests/test_relation_pipeline.py
python scripts/relation_smoke.py
printf '%s\n' 'RELATION_PACKAGE_CHECK_OK'
