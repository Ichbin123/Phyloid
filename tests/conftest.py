"""Source-only release: skip only original tests requiring absent paper inputs.

No scientific test data are generated here. The original test files are unchanged.
Once the corresponding original artifacts and optional dependencies are restored,
these integration checks are collected and run normally.
"""
from importlib.util import find_spec
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(items):
    final = REPO / "results/relation_conformal/final"
    summaries = [final / group / "variant_eval_summary.csv" for group in ("n4", "n5")]
    all_tables = [final / group / name for group in ("n4", "n5") for name in (
        "variant_eval_summary.csv", "variant_eval_reps.csv", "summary.json")]
    real_inputs = all(any((REPO / "data/tapestri" / group).glob("*.npz"))
                      for group in ("miles_n5_m100", "miles_n4_m300"))
    clone_input = (REPO / "data/tapestri_msk/final_sample_summary.rds").is_file()
    for item in items:
        node = item.nodeid
        reason = None
        if ("test_reproduction_preflight.py::test_standalone_stage_dependency_preflight[" in node
                and getattr(getattr(item, "callspec", None), "params", {}).get("step") == "events"):
            if not all(path.is_file() for path in summaries):
                reason = "Original n4/n5 confirmatory summaries not bundled in source-only release"
        elif node.endswith("test_reproduction_preflight.py::test_shell_sim_only_reproduces_tables_without_cache"):
            if not all(path.is_file() for path in all_tables):
                reason = "Original n4/n5 summary, repetitions and metadata files not bundled"
        elif node.endswith("test_reproduction_shell_paths.py::test_all_downstream_steps_keep_paths_with_spaces_in_single_arguments"):
            if not (real_inputs and clone_input and find_spec("rdata") is not None):
                reason = "Requires converted real-data inputs, original clone RDS and optional rdata"
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
