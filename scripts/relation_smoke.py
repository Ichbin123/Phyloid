#!/usr/bin/env python3
"""Dependency-light smoke test for the relation-conformal API."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution from a source checkout before installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.relation_conformal import calibrate_relation_threshold, infer_relations

ROOT = 2
STAR = np.array([ROOT, ROOT], dtype=np.int64)
ZERO_TO_ONE = np.array([ROOT, 0], dtype=np.int64)
ONE_TO_ZERO = np.array([1, ROOT], dtype=np.int64)


def records(a: float, b: float, c: float):
    return [
        {"parent": STAR, "score": a},
        {"parent": ZERO_TO_ONE, "score": b},
        {"parent": ONE_TO_ZERO, "score": c},
    ]


def main() -> None:
    calibration = [
        (records(10, 9, 8), STAR),
        (records(8, 10, 7), ZERO_TO_ONE),
        (records(8, 7, 10), ONE_TO_ZERO),
        (records(9, 8.5, 8), STAR),
    ]
    artifact = calibrate_relation_threshold(calibration, alpha_level=0.25)
    result = infer_relations(records(10, 8, 7), calibration=artifact)
    assert result.candidate_count == 3
    assert 0.0 <= result.resolved_fraction <= 1.0
    print(f"RELATION_SMOKE_OK threshold={artifact.threshold:.6g} resolved={result.resolved_fraction:.6g}")


if __name__ == "__main__":
    main()
