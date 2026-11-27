#!/usr/bin/env python3
"""Aggregate repeated IID candidate-miss experiments across independent seeds.

The primary validity diagnostic is repeated-split marginal behavior.  Truth-hit
and truth-miss subgroup metrics are descriptive only unless those subgroups are
separately calibrated.

This summarizer accepts both the earlier ``iid_prior_v2`` output and the revised
``iid_prior_v3_vacuous_tree_baseline`` output.  For v2 runs, an infinite tree
threshold is normalized to its formal full-label-space interpretation: coverage
1, relation resolution 0, and set size equal to the complete exact tree count.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

SUPPORTED_PROTOCOLS = {
    "iid_prior_v2",
    "iid_prior_v3_vacuous_tree_baseline",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input-root",
        required=True,
        help="Directory containing repeated experiment subdirectories",
    )
    p.add_argument("--pattern", default="iid_seed_*/summary.json")
    p.add_argument(
        "--output-dir",
        default=None,
        help="Default: <input-root>/aggregate",
    )
    return p


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def maybe_mean(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return mean(finite) if finite else None


def subgroup_error_count(row: dict, *, hit: bool) -> int:
    suffix = "truth_hit" if hit else "truth_miss"
    explicit = row.get(f"relation_familywise_error_count_{suffix}")
    if explicit is not None:
        return int(explicit)
    n = int(row[f"{suffix}_test_cases"])
    rate = row.get(f"relation_fwer_{suffix}")
    if n == 0 or rate is None:
        return 0
    # v2 summaries stored an exact subgroup mean of Boolean error indicators;
    # rounding rate*n reconstructs the integer count.
    return int(round(float(rate) * n))


def weighted_subgroup_resolution(per_rep: list[dict], *, hit: bool) -> float | None:
    suffix = "truth_hit" if hit else "truth_miss"
    total_n = sum(int(r[f"{suffix}_test_cases"]) for r in per_rep)
    if total_n == 0:
        return None
    weighted_sum = 0.0
    for row in per_rep:
        n = int(row[f"{suffix}_test_cases"])
        value = row.get(f"relation_resolution_{suffix}")
        if n and value is not None:
            weighted_sum += float(value) * n
    return float(weighted_sum / total_n)


def formal_tree_metrics(row: dict, summary: dict) -> tuple[float, float, float]:
    if int(row["tree_threshold_finite"]):
        return (
            float(row["tree_empirical_coverage"]),
            float(row["tree_mean_resolved_fraction"]),
            float(row["tree_mean_set_size"]),
        )
    # q=+inf includes the complete label universe under the extended-real score
    # convention: valid but entirely uninformative.
    return 1.0, 0.0, float(summary["total_tree_count"])


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.input_root)
    paths = sorted(root.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"no summary.json files matched {root / args.pattern}")

    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for path, summary in zip(paths, summaries, strict=True):
        protocol = summary.get("protocol_version")
        if protocol not in SUPPORTED_PROTOCOLS:
            raise ValueError(
                f"{path}: unsupported protocol_version={protocol!r}; "
                f"expected one of {sorted(SUPPORTED_PROTOCOLS)}"
            )

    alpha_values = {float(s["alpha"]) for s in summaries}
    n_values = {int(s["n"]) for s in summaries}
    m_values = {int(s["m"]) for s in summaries}
    score_modes = {str(s["score_mode"]) for s in summaries}
    environments = {str(s["environment"]) for s in summaries}
    test_case_counts = {int(s["test_cases"]) for s in summaries}
    calibration_case_counts = {int(s["calibration_cases"]) for s in summaries}
    tree_counts = {int(s["total_tree_count"]) for s in summaries}
    for name, values in (
        ("alpha", alpha_values),
        ("n", n_values),
        ("m", m_values),
        ("score_mode", score_modes),
        ("environment", environments),
        ("test_cases", test_case_counts),
        ("calibration_cases", calibration_case_counts),
        ("total_tree_count", tree_counts),
    ):
        if len(values) != 1:
            raise ValueError(f"repeated runs disagree on {name}: {sorted(values)}")

    topk_sets = [tuple(int(row["top_k"]) for row in s["rows"]) for s in summaries]
    if len(set(topk_sets)) != 1:
        raise ValueError("repeated runs have different top-K grids")
    topks = topk_sets[0]
    alpha = next(iter(alpha_values))
    test_cases = next(iter(test_case_counts))

    rows: list[dict] = []
    for top_k in topks:
        per_rep: list[dict] = []
        per_rep_summaries: list[dict] = []
        for summary in summaries:
            row = next(r for r in summary["rows"] if int(r["top_k"]) == top_k)
            per_rep.append(row)
            per_rep_summaries.append(summary)

        fwers = [float(r["relation_empirical_fwer"]) for r in per_rep]
        resolutions = [float(r["relation_mean_resolved_fraction"]) for r in per_rep]
        thresholds = [float(r["relation_threshold"]) for r in per_rep]
        calib_recalls = [float(r["calibration_truth_recall"]) for r in per_rep]
        test_recalls = [float(r["test_truth_recall"]) for r in per_rep]
        error_counts = [
            int(
                r.get(
                    "relation_familywise_error_count",
                    round(float(r["relation_empirical_fwer"]) * test_cases),
                )
            )
            for r in per_rep
        ]
        pooled_tests = test_cases * len(per_rep)
        pooled_errors = sum(error_counts)

        finite_tree = [int(r["tree_threshold_finite"]) for r in per_rep]
        hit_fwers = [r.get("relation_fwer_truth_hit") for r in per_rep]
        miss_fwers = [r.get("relation_fwer_truth_miss") for r in per_rep]
        hit_res = [r.get("relation_resolution_truth_hit") for r in per_rep]
        miss_res = [r.get("relation_resolution_truth_miss") for r in per_rep]

        pooled_hit_cases = sum(int(r["truth_hit_test_cases"]) for r in per_rep)
        pooled_miss_cases = sum(int(r["truth_miss_test_cases"]) for r in per_rep)
        pooled_hit_errors = sum(subgroup_error_count(r, hit=True) for r in per_rep)
        pooled_miss_errors = sum(subgroup_error_count(r, hit=False) for r in per_rep)

        formal_tree = [
            formal_tree_metrics(row, summary)
            for row, summary in zip(per_rep, per_rep_summaries, strict=True)
        ]

        aggregate = {
            "top_k": int(top_k),
            "repetitions": len(per_rep),
            "mean_calibration_truth_recall": mean(calib_recalls),
            "mean_test_truth_recall": mean(test_recalls),
            "mean_relation_threshold": mean(thresholds),
            "mean_split_fwer": mean(fwers),
            "median_split_fwer": float(statistics.median(fwers)),
            "sd_split_fwer": float(statistics.stdev(fwers)) if len(fwers) > 1 else 0.0,
            "min_split_fwer": min(fwers),
            "max_split_fwer": max(fwers),
            "fraction_splits_above_alpha": mean([float(v > alpha) for v in fwers]),
            "pooled_relation_error_count": int(pooled_errors),
            "pooled_test_case_count": int(pooled_tests),
            "pooled_relation_fwer_point_estimate": float(pooled_errors / pooled_tests),
            "mean_relation_resolved_fraction": mean(resolutions),
            # Split-level subgroup summaries are retained for continuity.
            "mean_relation_fwer_truth_hit": maybe_mean(hit_fwers),
            "mean_relation_resolution_truth_hit": maybe_mean(hit_res),
            "mean_relation_fwer_truth_miss": maybe_mean(miss_fwers),
            "mean_relation_resolution_truth_miss": maybe_mean(miss_res),
            # Pooled subgroup counts/rates are the preferred descriptive summary.
            "pooled_truth_hit_test_cases": int(pooled_hit_cases),
            "pooled_relation_error_count_truth_hit": int(pooled_hit_errors),
            "pooled_relation_fwer_truth_hit": (
                float(pooled_hit_errors / pooled_hit_cases) if pooled_hit_cases else None
            ),
            "pooled_relation_resolution_truth_hit": weighted_subgroup_resolution(
                per_rep, hit=True
            ),
            "pooled_truth_miss_test_cases": int(pooled_miss_cases),
            "pooled_relation_error_count_truth_miss": int(pooled_miss_errors),
            "pooled_relation_fwer_truth_miss": (
                float(pooled_miss_errors / pooled_miss_cases) if pooled_miss_cases else None
            ),
            "pooled_relation_resolution_truth_miss": weighted_subgroup_resolution(
                per_rep, hit=False
            ),
            "fraction_tree_threshold_finite": mean([float(v) for v in finite_tree]),
            "fraction_tree_vacuous_full_space": mean([float(not v) for v in finite_tree]),
            "mean_tree_formal_coverage": mean([v[0] for v in formal_tree]),
            "mean_tree_formal_resolution": mean([v[1] for v in formal_tree]),
            "mean_tree_formal_set_size": mean([v[2] for v in formal_tree]),
            "mean_tree_coverage_when_finite": maybe_mean(
                [r.get("tree_empirical_coverage") if int(r["tree_threshold_finite"]) else None for r in per_rep]
            ),
            "mean_tree_resolution_when_finite": maybe_mean(
                [r.get("tree_mean_resolved_fraction") if int(r["tree_threshold_finite"]) else None for r in per_rep]
            ),
        }
        rows.append(aggregate)
        print(json.dumps(aggregate, allow_nan=False))

    outdir = Path(args.output_dir) if args.output_dir else root / "aggregate"
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "candidate_miss_repeat_aggregate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "experiment": "iid_candidate_miss_repeated_split_aggregate",
        "protocol_version": "iid_repeat_aggregate_v3",
        "source_protocol_versions": sorted(
            {str(summary["protocol_version"]) for summary in summaries}
        ),
        "source_summaries": [str(path) for path in paths],
        "repetitions": len(paths),
        "alpha": alpha,
        "n": next(iter(n_values)),
        "m": next(iter(m_values)),
        "score_mode": next(iter(score_modes)),
        "environment": next(iter(environments)),
        "calibration_cases_per_rep": next(iter(calibration_case_counts)),
        "test_cases_per_rep": test_cases,
        "notes": [
            "mean_split_fwer is the primary repeated-split marginal diagnostic.",
            "pooled_relation_fwer_point_estimate is a descriptive point estimate; no naive binomial CI is reported because test cases within a repetition share one calibration split.",
            "Truth-hit/miss subgroup metrics are descriptive unless separately calibrated for those subgroups.",
            "When the complete-tree threshold is infinite, formal tree conformal is normalized to the entire exact tree universe: coverage=1, relation resolution=0, set size=total_tree_count.",
        ],
        "rows": rows,
    }
    (outdir / "summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("RELATION_CANDIDATE_MISS_REPEAT_AGGREGATE_OK")


if __name__ == "__main__":
    main()
