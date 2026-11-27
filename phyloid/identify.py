"""Robust partial identification of rooted tumor phylogenies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from amortclone.arborescence import parent_to_ancestor

from .calibration import CalibrationArtifact
from .candidates import CandidateConfig, generate_candidate_pool
from .likelihood import LikelihoodConfig, score_tree_pool
from .trees import ancestry_intersection, ancestry_union, relation_state, resolved_fraction, tree_key


@dataclass
class PhyloIDResult:
    threshold: float
    confidence_set_size: int
    candidate_pool_size: int
    candidate_mode: str
    best_parent: list[int]
    best_model: str
    best_score: float
    confidence_parents: list[list[int]]
    certain_ancestry: list[list[int]]
    possible_ancestry: list[list[int]]
    relation_state: list[list[int]]
    resolved_fraction: float
    score_table: list[dict]
    notes: list[str]

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _compact_record(record: dict) -> dict:
    return {
        "parent": [int(x) for x in record["parent"]],
        "score": float(record["score"]),
        "gap": float(record["gap"]),
        "model": str(record["model"]),
        "event": record["event"],
        "alpha": float(record["alpha"]),
        "beta": float(record["beta"]),
    }


def identify(
    G: np.ndarray,
    *,
    calibration: CalibrationArtifact | None = None,
    threshold: float | None = None,
    models: tuple[str, ...] | list[str] | None = None,
    alpha_obs: float = 0.01,
    beta_obs: float = 0.10,
    likelihood_config: LikelihoodConfig | None = None,
    candidate_config: CandidateConfig | None = None,
    verbose: bool = False,
) -> PhyloIDResult:
    G = np.asarray(G, dtype=np.int8)
    if G.ndim != 2:
        raise ValueError("G must be cells x mutations")
    if calibration is not None:
        if threshold is None:
            threshold = calibration.threshold
        if models is None:
            models = calibration.models
        if likelihood_config is None:
            likelihood_config = LikelihoodConfig(**calibration.likelihood_config)
        if candidate_config is None:
            candidate_config = CandidateConfig(**calibration.candidate_config)
    if threshold is None:
        raise ValueError("provide a threshold or CalibrationArtifact")
    models = list(models or ("isa", "dollo1", "parallel1"))
    lcfg = likelihood_config or LikelihoodConfig()
    ccfg = candidate_config or CandidateConfig()
    pool, pool_info = generate_candidate_pool(G, alpha_obs, beta_obs, ccfg)
    scored = score_tree_pool(G, pool, models, lcfg, verbose=verbose)
    selected = [r for r in scored if r["gap"] <= float(threshold) + 1e-12]
    if not selected:
        selected = [scored[0]]
    parents = [r["parent"] for r in selected]
    certain = ancestry_intersection(parents)
    possible = ancestry_union(parents)
    state = relation_state(parents)
    notes = [
        "certain_ancestry is the intersection of all calibrated candidate trees.",
        "relation_state uses 1=certain, 0=unresolved, -1=impossible within the candidate confidence set.",
    ]
    if pool_info["mode"] != "exact":
        notes.append(
            "Candidate-mode validity depends on candidate recall. Use independently trained posterior ensembles and deterministic reattachment closure, and report candidate recall separately."
        )
    return PhyloIDResult(
        threshold=float(threshold),
        confidence_set_size=len(selected),
        candidate_pool_size=len(pool),
        candidate_mode=pool_info["mode"],
        best_parent=[int(x) for x in scored[0]["parent"]],
        best_model=str(scored[0]["model"]),
        best_score=float(scored[0]["score"]),
        confidence_parents=[[int(x) for x in p] for p in parents],
        certain_ancestry=certain.astype(int).tolist(),
        possible_ancestry=possible.astype(int).tolist(),
        relation_state=state.astype(int).tolist(),
        resolved_fraction=resolved_fraction(state),
        score_table=[_compact_record(r) for r in scored[: min(500, len(scored))]],
        notes=notes,
    )


def relation_assertion_summary(
    result: PhyloIDResult,
    true_parent: np.ndarray,
) -> dict[str, float | bool | int]:
    """Evaluate positive and negative relation assertions separately.

    ``relation_state`` uses 1=certain ancestor, -1=declared impossible, and
    0=unresolved.  Treating only false positive ancestor assertions as errors
    can make a method look safe while incorrectly excluding true ancestors.
    """
    state = np.asarray(result.relation_state, dtype=int)
    truth = parent_to_ancestor(np.asarray(true_parent, dtype=np.int64)).astype(int)
    n = state.shape[0]
    mask = ~np.eye(n, dtype=bool)

    false_positive = (state == 1) & (truth == 0) & mask
    false_impossible = (state == -1) & (truth == 1) & mask
    positive_assertions = (state == 1) & mask
    negative_assertions = (state == -1) & mask

    return {
        "positive_assertion_error": bool(np.any(false_positive)),
        "negative_assertion_error": bool(np.any(false_impossible)),
        "familywise_relation_error": bool(
            np.any(false_positive) or np.any(false_impossible)
        ),
        "false_positive_assertion_count": int(np.count_nonzero(false_positive)),
        "false_impossible_assertion_count": int(np.count_nonzero(false_impossible)),
        "positive_resolved_fraction": float(np.mean(positive_assertions[mask])),
        "negative_resolved_fraction": float(np.mean(negative_assertions[mask])),
    }


def assertion_error(result: PhyloIDResult, true_parent: np.ndarray) -> bool:
    """Backward-compatible alias for positive ancestor assertion error."""
    return bool(
        relation_assertion_summary(result, true_parent)[
            "positive_assertion_error"
        ]
    )
