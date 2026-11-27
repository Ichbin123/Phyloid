#!/usr/bin/env python3
"""Portable CLI for relation-conformal calibration and inference."""
from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution from a source checkout before installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
from phyloid.relation_conformal import (
    RelationCalibrationArtifact,
    calibrate_relation_threshold,
    infer_relations,
    relation_assertion_summary,
)
from phyloid.relation_pipeline import read_case_file


def _cmd_calibrate(args: argparse.Namespace) -> None:
    cases = read_case_file(args.input)
    calibration_cases = []
    for index, case in enumerate(cases):
        if case.get("true_parent") is None:
            raise ValueError(f"calibration case {index} is missing true_parent")
        calibration_cases.append((case["candidates"], case["true_parent"]))
    artifact = calibrate_relation_threshold(
        calibration_cases,
        alpha_level=args.alpha,
        one_sided=args.one_sided,
        margin_decimals=None if args.margin_decimals < 0 else args.margin_decimals,
    )
    artifact.save(args.output)
    print(
        f"RELATION_CALIBRATION_OK cases={len(calibration_cases)} threshold={artifact.threshold:.12g} "
        f"one_sided={artifact.one_sided_rule}"
    )
    print(args.output)


def _cmd_infer(args: argparse.Namespace) -> None:
    cases = read_case_file(args.input)
    artifact = RelationCalibrationArtifact.load(args.calibration)
    out = []
    for index, case in enumerate(cases):
        result = infer_relations(
            case["candidates"],
            calibration=artifact,
            coherent=not args.no_coherence,
        )
        record = {
            "case_id": case.get("case_id", index),
            **result.__dict__,
        }
        if case.get("true_parent") is not None:
            record["evaluation"] = relation_assertion_summary(
                result.relation_state,
                case["true_parent"],
            )
        out.append(record)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"RELATION_INFERENCE_OK cases={len(out)}")
    print(args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("calibrate", help="calibrate a split-conformal relation threshold")
    p.add_argument("--input", required=True, help="JSON calibration case file")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument(
        "--one-sided",
        default="abstain",
        help="rule for pairs on which the pool is unanimous: abstain | unanimity | floor<d> "
        "(stored in the artifact; inference always uses the stored rule)",
    )
    p.add_argument(
        "--margin-decimals",
        type=int,
        default=-1,
        help="round margins to this many decimals at calibration and inference (negative: no rounding)",
    )
    p.add_argument("--output", required=True)
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("infer", help="infer calibrated partial ancestral relations")
    p.add_argument("--input", required=True, help="JSON inference case file")
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--no-coherence", action="store_true")
    p.set_defaults(func=_cmd_infer)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
