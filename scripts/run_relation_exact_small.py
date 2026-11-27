#!/usr/bin/env python3
"""Exact-small-n validation for relation-level split conformal inference.

Calibration and test cases are sampled i.i.d. from the same declared mixture of
Tree-prior regimes.  Case indices are metadata only and never determine the
simulation regime.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

# Allow direct execution from a source checkout before installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.likelihood import LikelihoodConfig
from phyloid.relation_conformal import (
    calibrate_relation_threshold,
    infer_relations,
    relation_assertion_summary,
)
from phyloid.relation_pipeline import score_candidate_trees
from phyloid.trees import enumerate_rooted_trees, number_of_rooted_trees, tree_key


def parse_models(value: str) -> tuple[str, ...]:
    models = tuple(part.strip() for part in value.split(",") if part.strip())
    if not models:
        raise argparse.ArgumentTypeError("models cannot be empty")
    return models


def parse_strings(value: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return values


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--m", type=int, default=80)
    p.add_argument("--calibration-cases", type=int, default=20)
    p.add_argument("--test-cases", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--alpha-obs", type=float, default=0.01)
    p.add_argument("--beta-obs", type=float, default=0.10)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--environment", default="isa")
    p.add_argument("--models", type=parse_models, default=("isa", "dollo1", "parallel1"))
    p.add_argument("--score-mode", choices=("robust", "isa_fast"), default="isa_fast")
    p.add_argument(
        "--tree-priors",
        type=parse_strings,
        default=("uniform", "chain", "star", "recursive"),
        help="i.i.d. prior mixture; comma-separated",
    )
    p.add_argument("--seed", type=int, default=20260903)
    p.add_argument("--output-dir", default="results/relation_conformal/exact_small")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.calibration_cases <= 0 or args.test_cases <= 0:
        raise ValueError("calibration-cases and test-cases must be positive")
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must lie in (0,1)")

    total = number_of_rooted_trees(args.n)
    if total > 20000:
        raise ValueError(f"n={args.n} has {total:,} rooted trees; exact-small script caps at 20,000")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    priors = tuple(str(value) for value in args.tree_priors)
    trees = list(enumerate_rooted_trees(args.n, max_trees=20000))
    likelihood = LikelihoodConfig()

    def make_case(split: str, local_index: int) -> dict:
        # The prior is sampled i.i.d.; the index is never used to select a regime.
        prior = str(rng.choice(priors))
        item = simulate_environment(
            EvolutionConfig(
                model=args.environment,
                n=args.n,
                m=args.m,
                alpha=args.alpha_obs,
                beta=args.beta_obs,
                missing=args.missing,
                tree_prior=prior,
            ),
            rng=rng,
        )
        records = score_candidate_trees(
            item["G"],
            trees,
            score_mode=args.score_mode,
            models=args.models,
            likelihood_config=likelihood,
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
        make_case("calibration", index) for index in range(args.calibration_cases)
    ]
    test_full = [make_case("test", index) for index in range(args.test_cases)]

    manifest_rows = [
        {
            "split": case["split"],
            "case_index": case["case_index"],
            "prior": case["prior"],
            "truth_parent": ";".join(map(str, tree_key(case["truth"]))),
        }
        for case in calibration_full + test_full
    ]
    with (outdir / "case_generation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    calibration_cases = [
        (case["records"], case["truth"]) for case in calibration_full
    ]
    artifact = calibrate_relation_threshold(calibration_cases, alpha_level=args.alpha)
    artifact.save(outdir / "calibration.json")

    rows: list[dict] = []
    for case in test_full:
        result = infer_relations(case["records"], calibration=artifact)
        evaluation = relation_assertion_summary(result.relation_state, case["truth"])
        rows.append(
            {
                "case": int(case["case_index"]),
                "prior": case["prior"],
                "familywise_relation_error": int(evaluation["familywise_relation_error"]),
                "positive_assertion_error": int(evaluation["positive_assertion_error"]),
                "negative_assertion_error": int(evaluation["negative_assertion_error"]),
                "positive_assertion_count": int(evaluation["positive_assertion_count"]),
                "negative_assertion_count": int(evaluation["negative_assertion_count"]),
                "resolved_fraction": float(evaluation["resolved_fraction"]),
                "supported_pair_count": int(result.supported_pair_count),
            }
        )

    with (outdir / "case_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fwer = float(np.mean([row["familywise_relation_error"] for row in rows]))
    mean_resolution = float(np.mean([row["resolved_fraction"] for row in rows]))
    calibration_prior_counts = dict(Counter(case["prior"] for case in calibration_full))
    test_prior_counts = dict(Counter(case["prior"] for case in test_full))

    summary = {
        "experiment": "exact_small_relation_conformal",
        "protocol_version": "iid_prior_v1",
        "n": args.n,
        "m": args.m,
        "tree_count": len(trees),
        "calibration_cases": args.calibration_cases,
        "test_cases": args.test_cases,
        "alpha": args.alpha,
        "environment": args.environment,
        "models": list(args.models),
        "score_mode": args.score_mode,
        "tree_priors": list(priors),
        "calibration_prior_counts": calibration_prior_counts,
        "test_prior_counts": test_prior_counts,
        "seed": args.seed,
        "threshold": artifact.threshold,
        "familywise_relation_error_count": int(
            sum(row["familywise_relation_error"] for row in rows)
        ),
        "empirical_familywise_relation_error": fwer,
        "mean_resolved_fraction": mean_resolution,
        "notes": [
            "Calibration and test cases independently draw tree_prior from the same declared mixture.",
            "The finite-sample conformal guarantee is marginal over the declared exchangeable case distribution.",
        ],
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print("RELATION_EXACT_SMALL_IID_OK")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
