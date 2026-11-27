#!/usr/bin/env python3
"""Check that relation_variant_eval.py reproduces relation_offline_eval.py exactly.

``abstain`` must equal the old ``joint`` method and ``tree`` the old
``tree_conformal`` method on every overlapping (test_env, lambda, K) row, when both
runs used the same caches, seed, calibration/test sizes and number of splits.
Exit status 0 = identical, 1 = mismatch.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

PAIRS = [
    ("joint", "abstain", "mean_error", "calibrated_error"),
    ("joint", "abstain", "mean_resolved", "mean_resolved"),
    ("joint", "abstain", "p10_resolved", "p10_resolved"),
    ("joint", "abstain", "mean_positive_recall", "mean_positive_recall"),
    ("joint", "abstain", "mean_negative_recall", "mean_negative_recall"),
    ("joint", "abstain", "frac_q_plus_at_lambda", "frac_cliff"),
    ("tree_conformal", "tree", "mean_error", "calibrated_error"),
    ("tree_conformal", "tree", "mean_resolved", "mean_resolved"),
    ("tree_conformal", "tree", "mean_set_size", "mean_set_size"),
]


def load(path: Path, name: str):
    p = path / name if path.is_dir() else path
    with p.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(text: str) -> float:
    return float(text) if text not in ("", None) else math.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, help="relation_offline_eval.py output dir")
    ap.add_argument("--new", required=True, help="relation_variant_eval.py output dir")
    ap.add_argument("--tol", type=float, default=1e-12)
    args = ap.parse_args()
    old = load(Path(args.old), "offline_eval_summary.csv")
    new = load(Path(args.new), "variant_eval_summary.csv")
    index = {(r["test_env"], num(r["lambda"]), int(r["top_k"]), r["method"]): r for r in new}
    worst, compared = 0.0, 0
    for row in old:
        for m_old, m_new, c_old, c_new in PAIRS:
            if row["method"] != m_old:
                continue
            other = index.get((row["test_env"], num(row["lambda"]), int(row["top_k"]), m_new))
            if other is None:
                continue
            a, b = num(row[c_old]), num(other[c_new])
            if math.isnan(a) and math.isnan(b):
                continue
            diff = abs(a - b) if not (math.isnan(a) or math.isnan(b)) else math.inf
            worst = max(worst, diff)
            compared += 1
    if compared == 0:
        print("REGRESSION_NOTHING_COMPARED (no overlapping rows)")
        sys.exit(1)
    status = "REGRESSION_OK" if worst <= args.tol else "REGRESSION_MISMATCH"
    print(f"{status} compared={compared} max_abs_diff={worst:.3g}")
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == "__main__":
    main()
