"""Experiment and I/O helpers for relation-level conformal inference.

This module intentionally keeps candidate generation, scoring, calibration and
relation inference separate.  Formal split-conformal validity applies only when
the candidate/search/scoring pipeline is fixed before calibration outcomes are
inspected and the calibration/test cases are exchangeable.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .likelihood import LikelihoodConfig, score_tree_pool, score_tree_pool_isa_fast
from .trees import tree_key


def score_candidate_trees(
    G: np.ndarray,
    trees: Iterable[np.ndarray],
    *,
    score_mode: str = "robust",
    models: Sequence[str] = ("isa", "dollo1", "parallel1"),
    likelihood_config: LikelihoodConfig | None = None,
    alpha: float = 0.01,
    beta: float = 0.10,
) -> list[dict]:
    """Score a fixed tree pool and return relation-conformal compatible records.

    ``robust`` uses the full profile likelihood across the requested evolutionary
    models. ``isa_fast`` is a faster fixed-error ISA score for smoke tests and
    diagnostics; it should not silently replace the paper's pre-registered final
    scoring rule.
    """

    tree_list = [np.asarray(parent, dtype=np.int64) for parent in trees]
    mode = str(score_mode).lower()
    if mode == "robust":
        records = score_tree_pool(
            np.asarray(G, dtype=np.int8),
            tree_list,
            models=tuple(models),
            config=likelihood_config or LikelihoodConfig(),
            verbose=False,
        )
        return [
            {
                "parent": np.asarray(record["parent"], dtype=np.int64),
                "score": float(record["score"]),
            }
            for record in records
        ]
    if mode == "isa_fast":
        scores = score_tree_pool_isa_fast(
            np.asarray(G, dtype=np.int8),
            tree_list,
            alpha=float(alpha),
            beta=float(beta),
        )
        records = [
            {"parent": parent, "score": float(score)}
            for parent, score in zip(tree_list, scores, strict=True)
        ]
        records.sort(key=lambda record: record["score"], reverse=True)
        return records
    raise ValueError("score_mode must be 'robust' or 'isa_fast'")


def truncate_scored_records(
    scored_records: Iterable[Mapping],
    top_k: int | None,
    *,
    score_key: str = "score",
) -> list[dict]:
    """Truth-free top-K candidate truncation by the already-computed score."""

    records = [dict(record) for record in scored_records]
    records.sort(key=lambda record: float(record[score_key]), reverse=True)
    if top_k is None:
        return records
    k = int(top_k)
    if k <= 0:
        raise ValueError("top_k must be positive")
    return records[:k]


def truth_in_scored_records(
    scored_records: Iterable[Mapping],
    true_parent: Sequence[int] | np.ndarray,
    *,
    parent_key: str = "parent",
) -> bool:
    truth = tree_key(np.asarray(true_parent, dtype=np.int64))
    return any(
        tree_key(np.asarray(record[parent_key], dtype=np.int64)) == truth
        for record in scored_records
    )


def scored_records_to_jsonable(scored_records: Iterable[Mapping]) -> list[dict]:
    out: list[dict] = []
    for record in scored_records:
        item = dict(record)
        item["parent"] = [int(x) for x in np.asarray(item["parent"], dtype=np.int64)]
        item["score"] = float(item["score"])
        out.append(item)
    return out


def write_case_file(
    path: str | Path,
    cases: Iterable[Mapping],
) -> None:
    """Write a portable JSON case collection for the command-line interface."""

    payload = []
    for case in cases:
        item = dict(case)
        if "true_parent" in item and item["true_parent"] is not None:
            item["true_parent"] = [
                int(x) for x in np.asarray(item["true_parent"], dtype=np.int64)
            ]
        item["candidates"] = scored_records_to_jsonable(item["candidates"])
        payload.append(item)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_case_file(path: str | Path) -> list[dict]:
    """Read JSON case collections produced by :func:`write_case_file`."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "cases" in payload:
        payload = payload["cases"]
    if not isinstance(payload, list):
        raise ValueError("case file must contain a JSON list or {'cases': [...]} object")
    out: list[dict] = []
    for index, case in enumerate(payload):
        if not isinstance(case, dict) or "candidates" not in case:
            raise ValueError(f"case {index} must be an object with candidates")
        item = dict(case)
        records = []
        for record in item["candidates"]:
            records.append(
                {
                    **record,
                    "parent": np.asarray(record["parent"], dtype=np.int64),
                    "score": float(record["score"]),
                }
            )
        item["candidates"] = records
        if item.get("true_parent") is not None:
            item["true_parent"] = np.asarray(item["true_parent"], dtype=np.int64)
        out.append(item)
    return out


def finite_float(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None
