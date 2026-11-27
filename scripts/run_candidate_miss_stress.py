#!/usr/bin/env python3
"""IID truth-free top-K candidate-miss stress test for relation conformal inference.

This is a drop-in replacement for ``scripts/run_candidate_miss_stress.py``.

Key protocol fixes relative to the earlier version
--------------------------------------------------
1. Tree-prior regimes are sampled i.i.d. for every calibration/test case rather
   than scheduled by case index.  This restores the intended exchangeability of
   the declared prior mixture.
2. A complete-tree conformal baseline with an infinite calibration threshold is
   represented formally as ``vacuous_full_space``: the confidence set is the
   entire exact tree universe, so coverage is 1, relation resolution is 0, and
   set size is the full tree count.  Candidate-only diagnostics are retained
   separately under ``tree_candidate_only_*`` and are not formal coverage.
3. Relation metrics are also reported separately for test cases whose true tree
   is present vs. absent from the top-K candidate pool.
4. Per-case metrics and generation manifests are saved for audit/reproduction.

The candidate truncation remains truth-free: the full exact tree space is scored
first and only the top-K trees under the fixed data score are retained.  A fresh
relation-conformal threshold is calibrated for each K because changing K changes
the deployed prediction pipeline.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

# Allow direct execution from a source checkout before editable installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.calibration import conformal_quantile
from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.relation_conformal import (
    calibrate_relation_threshold,
    infer_relations,
    relation_assertion_summary,
)
from phyloid.relation_pipeline import (
    score_candidate_trees,
    truncate_scored_records,
    truth_in_scored_records,
)
from phyloid.trees import (
    enumerate_rooted_trees,
    number_of_rooted_trees,
    relation_state,
    resolved_fraction,
    tree_key,
)


def parse_ints(value: str) -> tuple[int, ...]:
    vals = tuple(sorted(set(int(part.strip()) for part in value.split(",") if part.strip())))
    if not vals or vals[0] <= 0:
        raise argparse.ArgumentTypeError("top-k must contain positive integers")
    return vals


def parse_strings(value: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in value.split(",") if part.strip())
    if not vals:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--m", type=int, default=80)
    p.add_argument("--calibration-cases", type=int, default=25)
    p.add_argument("--test-cases", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--top-k", type=parse_ints, default=(5, 10, 20, 50, 125))
    p.add_argument("--score-mode", choices=("robust", "isa_fast"), default="isa_fast")
    p.add_argument("--environment", default="isa")
    p.add_argument(
        "--tree-priors",
        type=parse_strings,
        default=("uniform", "chain", "star", "recursive"),
        help="i.i.d. prior mixture; comma-separated",
    )
    p.add_argument("--seed", type=int, default=20260903)
    p.add_argument("--output-dir", default="results/relation_conformal/candidate_miss")
    return p


def mean_or_none(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values]
    return float(np.mean(vals)) if vals else None


def tree_gap_nonconformity(records: list[dict], truth: np.ndarray) -> float:
    """Complete-tree candidate-set nonconformity.

    A missing truth receives +infinity.  If the conformal quantile is therefore
    +infinity, the formal prediction set over the complete label space is the
    entire tree universe (a valid but vacuous baseline).
    """

    truth_key = tree_key(truth)
    if not records:
        return math.inf
    best = float(records[0]["score"])
    for record in records:
        if tree_key(np.asarray(record["parent"], dtype=np.int64)) == truth_key:
            return float(best - float(record["score"]))
    return math.inf


def tree_candidate_set_metrics(
    records: list[dict],
    truth: np.ndarray,
    threshold: float,
) -> tuple[bool, float, int]:
    """Metrics inside the truncated candidate pool.

    When ``threshold`` is infinite this is *only* a candidate-pool diagnostic,
    not a valid formal complete-tree conformal result.
    """

    if not records:
        return False, 0.0, 0
    best = float(records[0]["score"])
    selected = [
        np.asarray(record["parent"], dtype=np.int64)
        for record in records
        if best - float(record["score"]) <= threshold
    ]
    truth_key_value = tree_key(truth)
    covered = any(tree_key(parent) == truth_key_value for parent in selected)
    resolution = resolved_fraction(relation_state(selected)) if selected else 0.0
    return bool(covered), float(resolution), len(selected)


def subgroup_metrics(
    errors: list[bool],
    resolutions: list[float],
    truth_hits: list[bool],
    target_hit: bool,
) -> tuple[int, float | None, float | None]:
    idx = [i for i, hit in enumerate(truth_hits) if bool(hit) is bool(target_hit)]
    if not idx:
        return 0, None, None
    return (
        len(idx),
        float(np.mean([errors[i] for i in idx])),
        float(np.mean([resolutions[i] for i in idx])),
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.calibration_cases <= 0 or args.test_cases <= 0:
        raise ValueError("calibration-cases and test-cases must be positive")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie in (0,1)")

    total = number_of_rooted_trees(args.n)
    if total > 20000:
        raise ValueError(f"n={args.n} has {total:,} rooted trees; stress script caps at 20,000")
    if max(args.top_k) > total:
        raise ValueError(f"top-k contains value above exact tree count {total}")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    priors = tuple(str(value) for value in args.tree_priors)
    trees = list(enumerate_rooted_trees(args.n, max_trees=20000))

    # Case id/index is metadata only.  It never controls the data-generating
    # regime.  Every case independently draws from the same declared mixture.
    def make_full_case(split: str, local_index: int) -> dict:
        prior = str(rng.choice(priors))
        item = simulate_environment(
            EvolutionConfig(
                model=args.environment,
                n=args.n,
                m=args.m,
                alpha=0.01,
                beta=0.10,
                missing=0.05,
                tree_prior=prior,
            ),
            rng=rng,
        )
        records = score_candidate_trees(
            item["G"],
            trees,
            score_mode=args.score_mode,
            alpha=item["alpha"],
            beta=item["beta"],
        )
        return {
            "split": split,
            "case_index": int(local_index),
            "prior": prior,
            "records": records,
            "truth": np.asarray(item["parent"], dtype=np.int64),
        }

    calibration_full = [
        make_full_case("calibration", i) for i in range(args.calibration_cases)
    ]
    test_full = [make_full_case("test", i) for i in range(args.test_cases)]

    manifest_rows = []
    for case in calibration_full + test_full:
        manifest_rows.append(
            {
                "split": case["split"],
                "case_index": case["case_index"],
                "prior": case["prior"],
                "truth_parent": ";".join(map(str, tree_key(case["truth"]))),
            }
        )
    with (outdir / "case_generation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    calibration_prior_counts = dict(Counter(case["prior"] for case in calibration_full))
    test_prior_counts = dict(Counter(case["prior"] for case in test_full))

    rows: list[dict] = []
    all_case_metric_rows: list[dict] = []

    for k in args.top_k:
        calibration = [
            (truncate_scored_records(case["records"], k), case["truth"])
            for case in calibration_full
        ]
        artifact = calibrate_relation_threshold(calibration, alpha_level=args.alpha)
        artifact.save(outdir / f"calibration_top{k}.json")

        tree_scores = [tree_gap_nonconformity(records, truth) for records, truth in calibration]
        tree_threshold = conformal_quantile(tree_scores, args.alpha)
        tree_threshold_finite = bool(math.isfinite(tree_threshold))

        rel_errors: list[bool] = []
        rel_resolutions: list[float] = []
        rel_supported_pairs: list[int] = []
        test_truth_hits: list[bool] = []

        candidate_tree_coverage: list[bool] = []
        candidate_tree_resolution: list[float] = []
        candidate_tree_set_sizes: list[int] = []

        # Formal tree metrics are populated only when calibration is feasible.
        formal_tree_coverage: list[bool] = []
        formal_tree_resolution: list[float] = []
        formal_tree_set_sizes: list[int] = []

        for case in test_full:
            truth = case["truth"]
            records = truncate_scored_records(case["records"], k)
            truth_hit = truth_in_scored_records(records, truth)
            test_truth_hits.append(truth_hit)

            result = infer_relations(records, calibration=artifact)
            evaluation = relation_assertion_summary(result.relation_state, truth)
            relation_error = bool(evaluation["familywise_relation_error"])
            relation_resolution = float(evaluation["resolved_fraction"])
            rel_errors.append(relation_error)
            rel_resolutions.append(relation_resolution)
            rel_supported_pairs.append(int(result.supported_pair_count))

            diagnostic_threshold = tree_threshold if tree_threshold_finite else math.inf
            covered, tree_resolution_value, set_size = tree_candidate_set_metrics(
                records, truth, diagnostic_threshold
            )
            candidate_tree_coverage.append(covered)
            candidate_tree_resolution.append(tree_resolution_value)
            candidate_tree_set_sizes.append(set_size)

            if tree_threshold_finite:
                formal_tree_coverage.append(covered)
                formal_tree_resolution.append(tree_resolution_value)
                formal_tree_set_sizes.append(set_size)

            all_case_metric_rows.append(
                {
                    "top_k": int(k),
                    "case_index": int(case["case_index"]),
                    "prior": case["prior"],
                    "truth_in_candidates": int(truth_hit),
                    "relation_familywise_error": int(relation_error),
                    "relation_resolved_fraction": relation_resolution,
                    "relation_supported_pair_count": int(result.supported_pair_count),
                    "tree_conformal_status": (
                        "finite" if tree_threshold_finite else "vacuous_full_space"
                    ),
                    "tree_formal_covered": 1 if not tree_threshold_finite else int(covered),
                    "tree_formal_resolved_fraction": (
                        0.0 if not tree_threshold_finite else tree_resolution_value
                    ),
                    "tree_formal_set_size": int(total) if not tree_threshold_finite else int(set_size),
                    "tree_candidate_only_covered": int(covered),
                    "tree_candidate_only_resolved_fraction": tree_resolution_value,
                    "tree_candidate_only_set_size": int(set_size),
                }
            )

        calib_truth_hits = [
            truth_in_scored_records(records, truth) for records, truth in calibration
        ]
        hit_n, hit_fwer, hit_resolution = subgroup_metrics(
            rel_errors, rel_resolutions, test_truth_hits, True
        )
        miss_n, miss_fwer, miss_resolution = subgroup_metrics(
            rel_errors, rel_resolutions, test_truth_hits, False
        )
        hit_error_count = int(
            sum(int(error) for error, hit in zip(rel_errors, test_truth_hits, strict=True) if hit)
        )
        miss_error_count = int(
            sum(int(error) for error, hit in zip(rel_errors, test_truth_hits, strict=True) if not hit)
        )

        # q=+inf is not an invalid method: over the complete tree label space it
        # yields the whole universe.  That is coverage 1 with zero relation
        # resolution and full-universe set size.  The truncated-pool behavior is
        # kept only as a separate diagnostic below.
        if tree_threshold_finite:
            formal_tree_coverage_value = float(np.mean(formal_tree_coverage))
            formal_tree_resolution_value = float(np.mean(formal_tree_resolution))
            formal_tree_set_size_value = float(np.mean(formal_tree_set_sizes))
            tree_status = "finite"
        else:
            formal_tree_coverage_value = 1.0
            formal_tree_resolution_value = 0.0
            formal_tree_set_size_value = float(total)
            tree_status = "vacuous_full_space"

        row = {
            "top_k": int(k),
            "candidate_fraction": float(k / total),
            "calibration_truth_recall": float(np.mean(calib_truth_hits)),
            "test_truth_recall": float(np.mean(test_truth_hits)),
            "relation_threshold": float(artifact.threshold),
            "relation_familywise_error_count": int(np.count_nonzero(rel_errors)),
            "relation_empirical_fwer": float(np.mean(rel_errors)),
            "relation_mean_resolved_fraction": float(np.mean(rel_resolutions)),
            "relation_mean_supported_pair_count": float(np.mean(rel_supported_pairs)),
            "truth_hit_test_cases": int(hit_n),
            "relation_familywise_error_count_truth_hit": int(hit_error_count),
            "relation_fwer_truth_hit": hit_fwer,
            "relation_resolution_truth_hit": hit_resolution,
            "truth_miss_test_cases": int(miss_n),
            "relation_familywise_error_count_truth_miss": int(miss_error_count),
            "relation_fwer_truth_miss": miss_fwer,
            "relation_resolution_truth_miss": miss_resolution,
            "tree_threshold": float(tree_threshold) if tree_threshold_finite else None,
            "tree_threshold_finite": int(tree_threshold_finite),
            "tree_conformal_status": tree_status,
            # Formal complete-tree conformal metrics over the full tree universe.
            "tree_empirical_coverage": formal_tree_coverage_value,
            "tree_mean_resolved_fraction": formal_tree_resolution_value,
            "tree_mean_set_size": formal_tree_set_size_value,
            # Diagnostic behavior inside the truncated pool.  These fields are
            # deliberately named so they cannot be confused with formal coverage.
            "tree_candidate_only_coverage": float(np.mean(candidate_tree_coverage)),
            "tree_candidate_only_mean_resolved_fraction": float(
                np.mean(candidate_tree_resolution)
            ),
            "tree_candidate_only_mean_set_size": float(np.mean(candidate_tree_set_sizes)),
        }
        rows.append(row)
        print(json.dumps(row, allow_nan=False))

    with (outdir / "candidate_miss_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (outdir / "candidate_miss_case_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_case_metric_rows[0]))
        writer.writeheader()
        writer.writerows(all_case_metric_rows)

    summary = {
        "experiment": "iid_truth_free_topk_candidate_miss_stress",
        "protocol_version": "iid_prior_v3_vacuous_tree_baseline",
        "n": int(args.n),
        "m": int(args.m),
        "total_tree_count": int(total),
        "calibration_cases": int(args.calibration_cases),
        "test_cases": int(args.test_cases),
        "alpha": float(args.alpha),
        "score_mode": args.score_mode,
        "environment": args.environment,
        "tree_priors": list(priors),
        "calibration_prior_counts": calibration_prior_counts,
        "test_prior_counts": test_prior_counts,
        "seed": int(args.seed),
        "notes": [
            "Calibration and test cases independently draw tree_prior from the same declared mixture.",
            "Top-K truncation is truth-free and a fresh relation threshold is calibrated for each K.",
            "An infinite complete-tree threshold is represented as a valid but vacuous full-tree-space confidence set (coverage=1, relation resolution=0, set size=total_tree_count).",
            "tree_candidate_only_* fields describe only the truncated pool and are diagnostics, not formal complete-tree conformal coverage.",
            "Relation truth-hit/truth-miss subgroup metrics are descriptive; the formal conformal guarantee is marginal over the declared exchangeable case distribution unless separately calibrated by subgroup/environment.",
        ],
        "rows": rows,
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("RELATION_CANDIDATE_MISS_STRESS_IID_OK")


if __name__ == "__main__":
    main()
