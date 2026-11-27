"""Support-aware conformal inference for ancestral relations.

This module calibrates *relation assertions* directly rather than constructing a
confidence set of complete trees.  The input search procedure may be approximate
and need not include the true tree.  Validity is obtained by calibrating the
actual relation margins produced by the fixed, truth-free search/scoring
pipeline on exchangeable calibration cases.

For an ordered mutation pair (i, j), let

    S_plus(i,j)  = best candidate score with i ancestral to j
    S_minus(i,j) = best candidate score with i not ancestral to j
    M(i,j)       = S_plus(i,j) - S_minus(i,j).

A relation is supported only when the candidate pool contains witnesses on both
sides.  Given a non-negative conformal threshold q, the raw rule asserts
``ancestor`` when M > q, ``not ancestor`` when M < -q, and abstains otherwise.
The calibration nonconformity is the largest wrong-signed margin over all
supported ordered pairs in a case.  Therefore, under exchangeability, the
probability that *any* emitted relation assertion is wrong is at most alpha.

The optional coherence projection only removes direct assertions and adds
logical consequences of retained positive assertions (transitive ancestry and
reverse non-ancestry).  Consequently it cannot introduce an error unless a
calibrated direct assertion was already wrong.

One-sided pairs
---------------
``one_sided`` selects how pairs on which the pool is unanimous are treated
(``phyloid.relation_variants``): ``abstain`` (released default, never asserted),
``floor<d>`` (missing side scored min(pool) - d) or ``unanimity`` (margin +/-inf).
The rule is stored in the calibration artifact and inference refuses a different
rule, because calibration and deployment must use the same deterministic map.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from amortclone.arborescence import is_valid_parent, parent_to_ancestor

from .calibration import conformal_quantile
from .relation_variants import ABSTAIN, canonical_rule, pool_margin, pool_unanimity
from .trees import resolved_fraction


@dataclass(frozen=True)
class RelationEvidence:
    """Best supporting/refuting scores and their signed margins."""

    best_ancestor_score: np.ndarray
    best_nonancestor_score: np.ndarray
    margin: np.ndarray
    supported: np.ndarray  # eligible for assertion under ``one_sided_rule``
    candidate_count: int
    one_sided_rule: str = ABSTAIN
    two_sided: np.ndarray | None = None  # both witness types present in the pool


@dataclass
class RelationCalibrationArtifact:
    """Serializable split-conformal calibration artifact for relations."""

    alpha_level: float
    threshold: float
    calibration_scores: list[float]
    per_environment_threshold: dict[str, float] = field(default_factory=dict)
    scores_by_environment: dict[str, list[float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    one_sided_rule: str = ABSTAIN
    margin_decimals: int | None = None

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RelationCalibrationArtifact":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class RelationInferenceResult:
    """Relation-level output with raw and structurally coherent assertions."""

    threshold: float
    candidate_count: int
    supported_pair_count: int
    margin: list[list[float | None]]
    supported: list[list[int]]
    raw_state: list[list[int]]
    relation_state: list[list[int]]
    resolved_fraction: float
    notes: list[str]
    one_sided_rule: str = ABSTAIN
    two_sided_pair_count: int = -1
    pool_unanimous: list[list[int]] | None = None

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def _normalise_scored_records(scored_records: Iterable[Mapping]) -> list[Mapping]:
    records = list(scored_records)
    if not records:
        raise ValueError("at least one scored candidate tree is required")
    return records


def build_relation_evidence(
    scored_records: Iterable[Mapping],
    *,
    parent_key: str = "parent",
    score_key: str = "score",
    one_sided: str = ABSTAIN,
    decimals: int | None = None,
) -> RelationEvidence:
    """Aggregate the strongest candidate witness on each side of every relation.

    Parameters
    ----------
    scored_records:
        Iterable of mappings containing a valid ``parent`` vector and a finite
        scalar ``score`` where larger values are better.
    parent_key, score_key:
        Optional field names for interoperability with other search backends.
    one_sided:
        Rule for pairs on which the pool is unanimous (see module docstring).
    decimals:
        Optional rounding of margins (the cache experiments use 9) applied
        identically at calibration and inference.
    """

    records = _normalise_scored_records(scored_records)
    first_parent = np.asarray(records[0][parent_key], dtype=np.int64)
    if not is_valid_parent(first_parent):
        raise ValueError("candidate parent vector is invalid")
    n = len(first_parent)

    plus = np.full((n, n), -np.inf, dtype=np.float64)
    minus = np.full((n, n), -np.inf, dtype=np.float64)
    off_diagonal = ~np.eye(n, dtype=bool)
    pool_min = math.inf

    for record in records:
        parent = np.asarray(record[parent_key], dtype=np.int64)
        if parent.shape != (n,):
            raise ValueError("all candidate parent vectors must have equal length")
        if not is_valid_parent(parent):
            raise ValueError("candidate parent vector is invalid")
        score = float(record[score_key])
        if not math.isfinite(score):
            raise ValueError("candidate scores must be finite")
        pool_min = min(pool_min, score)

        ancestry = parent_to_ancestor(parent).astype(bool)
        plus_mask = ancestry & off_diagonal
        minus_mask = (~ancestry) & off_diagonal
        plus[plus_mask] = np.maximum(plus[plus_mask], score)
        minus[minus_mask] = np.maximum(minus[minus_mask], score)

    rule = canonical_rule(one_sided)
    margin, supported = pool_margin(plus, minus, pool_min, rule, decimals)
    two_sided = np.isfinite(plus) & np.isfinite(minus) & off_diagonal

    return RelationEvidence(
        best_ancestor_score=plus,
        best_nonancestor_score=minus,
        margin=margin,
        supported=supported,
        candidate_count=len(records),
        one_sided_rule=rule,
        two_sided=two_sided,
    )


def relation_nonconformity(
    evidence: RelationEvidence,
    true_parent: Sequence[int] | np.ndarray,
) -> float:
    """Largest wrong-signed supported relation margin for one calibration case.

    The score is clipped below at zero.  If no pair has two-sided candidate
    support, the procedure emits no assertions and the case score is zero.
    """

    parent = np.asarray(true_parent, dtype=np.int64)
    if not is_valid_parent(parent):
        raise ValueError("true_parent must encode a valid rooted tree")
    if evidence.margin.shape != (len(parent), len(parent)):
        raise ValueError("truth and relation evidence dimensions do not match")

    truth = parent_to_ancestor(parent).astype(bool)
    mask = evidence.supported & (~np.eye(len(parent), dtype=bool))
    if not np.any(mask):
        return 0.0

    # Positive margin argues that the relation is true.  It is wrong-signed for
    # false relations; a negative margin is wrong-signed for true relations.
    wrong_signed = np.where(truth, -evidence.margin, evidence.margin)
    return float(max(0.0, np.max(wrong_signed[mask])))


def raw_relation_state(evidence: RelationEvidence, threshold: float) -> np.ndarray:
    """Return 1=ancestor, -1=not ancestor, 0=abstain before coherence cleanup."""

    q = float(threshold)
    if math.isnan(q) or q < 0:
        raise ValueError("relation threshold must be non-negative")
    state = np.zeros(evidence.margin.shape, dtype=np.int8)
    if math.isinf(q):
        # An infinite split-conformal threshold (possible for the unanimity rule
        # when too many calibration pools are unanimous on a wrong relation)
        # means the calibrated procedure asserts nothing.
        return state
    state[evidence.supported & (evidence.margin > q)] = 1
    state[evidence.supported & (evidence.margin < -q)] = -1
    np.fill_diagonal(state, 0)
    return state


def _find_directed_cycle(adjacency: np.ndarray) -> list[tuple[int, int]] | None:
    """Return one directed cycle as an edge list, or ``None`` for a DAG."""

    n = adjacency.shape[0]
    colour = np.zeros(n, dtype=np.int8)  # 0 unseen, 1 active, 2 finished
    parent = np.full(n, -1, dtype=np.int64)

    def visit(start: int) -> list[tuple[int, int]] | None:
        # Explicit stack avoids recursion limits for larger mutation sets.
        stack: list[tuple[int, int, list[int]]] = [
            (start, 0, np.flatnonzero(adjacency[start]).astype(int).tolist())
        ]
        colour[start] = 1
        while stack:
            node, next_index, neighbours = stack[-1]
            if next_index >= len(neighbours):
                colour[node] = 2
                stack.pop()
                continue
            nxt = neighbours[next_index]
            stack[-1] = (node, next_index + 1, neighbours)
            if colour[nxt] == 0:
                parent[nxt] = node
                colour[nxt] = 1
                stack.append(
                    (nxt, 0, np.flatnonzero(adjacency[nxt]).astype(int).tolist())
                )
            elif colour[nxt] == 1:
                # Back-edge node -> nxt.  Recover nxt ... node -> nxt.
                path_nodes = [node]
                cursor = node
                while cursor != nxt:
                    cursor = int(parent[cursor])
                    if cursor < 0:
                        raise RuntimeError("failed to reconstruct directed cycle")
                    path_nodes.append(cursor)
                path_nodes.reverse()
                edges = [
                    (path_nodes[k], path_nodes[k + 1])
                    for k in range(len(path_nodes) - 1)
                ]
                edges.append((node, nxt))
                return edges
        return None

    for node in range(n):
        if colour[node] == 0:
            cycle = visit(node)
            if cycle is not None:
                return cycle
    return None


def _transitive_closure(adjacency: np.ndarray) -> np.ndarray:
    closure = np.asarray(adjacency, dtype=bool).copy()
    n = closure.shape[0]
    for pivot in range(n):
        closure |= closure[:, [pivot]] & closure[[pivot], :]
    np.fill_diagonal(closure, False)
    return closure


def coherent_relation_state(
    raw_state: np.ndarray,
    margin: np.ndarray,
) -> np.ndarray:
    """Project assertions to a logically coherent partial ancestry relation.

    Cycles are broken by deleting their weakest positive edge.  Deletion cannot
    create an error.  The retained positive DAG is then transitively closed and
    reverse directions are marked impossible; these are logical consequences of
    correct positive ancestry assertions.  Explicit negative assertions that
    conflict with the positive closure are conservatively dropped.
    """

    raw = np.asarray(raw_state, dtype=np.int8)
    margins = np.asarray(margin, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or margins.shape != raw.shape:
        raise ValueError("raw_state and margin must be matching square matrices")

    positive = raw == 1
    np.fill_diagonal(positive, False)
    while True:
        cycle = _find_directed_cycle(positive)
        if cycle is None:
            break
        # A calibrated all-correct event cannot contain a positive ancestry
        # cycle.  On a rare error event, retain maximal information by deleting
        # the weakest edge in the detected cycle, with deterministic tie-breaks.
        weakest = min(cycle, key=lambda edge: (float(margins[edge]), edge))
        positive[weakest] = False

    closure = _transitive_closure(positive)
    state = np.zeros_like(raw, dtype=np.int8)
    state[closure] = 1

    explicit_negative = raw == -1
    explicit_negative &= ~closure
    state[explicit_negative] = -1

    # Ancestry in a rooted tree is antisymmetric off the diagonal.
    reverse_negative = closure.T & (~closure)
    state[reverse_negative] = -1
    np.fill_diagonal(state, 0)
    return state


def _json_margin(margin: np.ndarray) -> list[list[float | None]]:
    return [
        [None if not math.isfinite(float(value)) else float(value) for value in row]
        for row in np.asarray(margin)
    ]


def infer_relations(
    scored_records: Iterable[Mapping],
    *,
    calibration: RelationCalibrationArtifact | None = None,
    threshold: float | None = None,
    coherent: bool = True,
    parent_key: str = "parent",
    score_key: str = "score",
    one_sided: str | None = None,
    margin_decimals: int | None = None,
) -> RelationInferenceResult:
    """Produce calibrated partial ancestry assertions from a scored tree pool."""

    if calibration is not None and threshold is None:
        threshold = calibration.threshold
    if threshold is None:
        raise ValueError("provide threshold or RelationCalibrationArtifact")

    rule = canonical_rule(one_sided) if one_sided is not None else ABSTAIN
    decimals = margin_decimals
    if calibration is not None:
        calibrated_rule = canonical_rule(getattr(calibration, "one_sided_rule", ABSTAIN))
        if one_sided is not None and rule != calibrated_rule:
            raise ValueError(
                f"one_sided={rule!r} differs from the calibration artifact's rule {calibrated_rule!r}"
            )
        rule = calibrated_rule
        calibrated_decimals = getattr(calibration, "margin_decimals", None)
        if margin_decimals is not None and margin_decimals != calibrated_decimals:
            raise ValueError("margin_decimals differs from the calibration artifact")
        decimals = calibrated_decimals

    evidence = build_relation_evidence(
        scored_records,
        parent_key=parent_key,
        score_key=score_key,
        one_sided=rule,
        decimals=decimals,
    )
    raw = raw_relation_state(evidence, float(threshold))
    state = coherent_relation_state(raw, evidence.margin) if coherent else raw.copy()
    if rule == ABSTAIN:
        support_note = "A pair is asserted only when the candidate pool contains both an ancestry witness and a non-ancestry witness."
    else:
        support_note = (
            f"One-sided rule {rule!r}: pairs on which the whole pool agrees receive an imputed margin "
            "and can be asserted; the same rule was used for calibration."
        )
    notes = [
        support_note,
        "Finite-sample familywise validity requires a fixed truth-free search/scoring pipeline and exchangeability with the calibration cases.",
        "Approximate search affects resolution; the true complete tree need not occur in the candidate pool.",
    ]
    if coherent:
        notes.append(
            "The reported relation_state removes positive cycles and applies logically safe transitive/antisymmetric closure."
        )

    return RelationInferenceResult(
        threshold=float(threshold),
        candidate_count=evidence.candidate_count,
        supported_pair_count=int(np.count_nonzero(evidence.supported)),
        margin=_json_margin(evidence.margin),
        supported=evidence.supported.astype(int).tolist(),
        raw_state=raw.astype(int).tolist(),
        relation_state=state.astype(int).tolist(),
        resolved_fraction=resolved_fraction(state),
        notes=notes,
        one_sided_rule=rule,
        two_sided_pair_count=int(np.count_nonzero(evidence.two_sided)),
        pool_unanimous=pool_unanimity(
            evidence.best_ancestor_score, evidence.best_nonancestor_score
        ).astype(int).tolist(),
    )


def calibrate_relation_threshold(
    calibration_cases: Iterable[tuple[Iterable[Mapping], Sequence[int] | np.ndarray]],
    *,
    alpha_level: float = 0.10,
    parent_key: str = "parent",
    score_key: str = "score",
    one_sided: str = ABSTAIN,
    margin_decimals: int | None = None,
) -> RelationCalibrationArtifact:
    """Calibrate one marginal familywise threshold from exchangeable cases."""

    rule = canonical_rule(one_sided)
    scores: list[float] = []
    for scored_records, true_parent in calibration_cases:
        evidence = build_relation_evidence(
            scored_records,
            parent_key=parent_key,
            score_key=score_key,
            one_sided=rule,
            decimals=margin_decimals,
        )
        scores.append(relation_nonconformity(evidence, true_parent))
    threshold = conformal_quantile(scores, alpha_level)
    return RelationCalibrationArtifact(
        alpha_level=float(alpha_level),
        threshold=float(threshold),
        calibration_scores=[float(value) for value in scores],
        notes=[
            "The calibration score is the largest wrong-signed supported relation margin in a case.",
            "The threshold controls the marginal probability of any false emitted relation assertion under exchangeability.",
            "Use a separate training split for learned proposal/search components; do not tune the search on calibration outcomes.",
            f"One-sided rule: {rule}.",
        ],
        one_sided_rule=rule,
        margin_decimals=margin_decimals,
    )


def calibrate_relation_threshold_by_environment(
    cases_by_environment: Mapping[
        str,
        Iterable[tuple[Iterable[Mapping], Sequence[int] | np.ndarray]],
    ],
    *,
    alpha_level: float = 0.10,
    parent_key: str = "parent",
    score_key: str = "score",
    one_sided: str = ABSTAIN,
    margin_decimals: int | None = None,
) -> RelationCalibrationArtifact:
    """Use the maximum environment-specific quantile for declared robustness."""

    rule = canonical_rule(one_sided)

    if not cases_by_environment:
        raise ValueError("cases_by_environment cannot be empty")
    scores_by_environment: dict[str, list[float]] = {}
    thresholds: dict[str, float] = {}
    pooled: list[float] = []

    for environment, cases in cases_by_environment.items():
        values: list[float] = []
        for scored_records, true_parent in cases:
            evidence = build_relation_evidence(
                scored_records,
                parent_key=parent_key,
                score_key=score_key,
                one_sided=rule,
                decimals=margin_decimals,
            )
            values.append(relation_nonconformity(evidence, true_parent))
        if not values:
            raise ValueError(f"environment {environment!r} has no calibration cases")
        values = [float(value) for value in values]
        scores_by_environment[str(environment)] = values
        thresholds[str(environment)] = conformal_quantile(values, alpha_level)
        pooled.extend(values)

    robust_threshold = max(thresholds.values())
    return RelationCalibrationArtifact(
        alpha_level=float(alpha_level),
        threshold=float(robust_threshold),
        calibration_scores=pooled,
        per_environment_threshold={
            key: float(value) for key, value in thresholds.items()
        },
        scores_by_environment=scores_by_environment,
        notes=[
            "The deployed threshold is the maximum split-conformal quantile across declared environments.",
            "This gives an environment-wise guarantee only when the test case is exchangeable with the corresponding environment calibration sample.",
            "Unseen distribution shifts require stress testing or abstention; they are not covered automatically.",
            f"One-sided rule: {rule}.",
        ],
        one_sided_rule=rule,
        margin_decimals=margin_decimals,
    )


def relation_assertion_summary(
    relation_state: Sequence[Sequence[int]] | np.ndarray,
    true_parent: Sequence[int] | np.ndarray,
) -> dict[str, float | bool | int]:
    """Evaluate positive, negative and familywise relation assertion errors."""

    state = np.asarray(relation_state, dtype=np.int8)
    parent = np.asarray(true_parent, dtype=np.int64)
    if not is_valid_parent(parent):
        raise ValueError("true_parent must encode a valid rooted tree")
    n = len(parent)
    if state.shape != (n, n):
        raise ValueError("relation_state and truth dimensions do not match")

    truth = parent_to_ancestor(parent).astype(bool)
    mask = ~np.eye(n, dtype=bool)
    false_positive = (state == 1) & (~truth) & mask
    false_negative = (state == -1) & truth & mask
    positive = (state == 1) & mask
    negative = (state == -1) & mask

    return {
        "positive_assertion_error": bool(np.any(false_positive)),
        "negative_assertion_error": bool(np.any(false_negative)),
        "familywise_relation_error": bool(
            np.any(false_positive) or np.any(false_negative)
        ),
        "false_positive_assertion_count": int(np.count_nonzero(false_positive)),
        "false_negative_assertion_count": int(np.count_nonzero(false_negative)),
        "positive_assertion_count": int(np.count_nonzero(positive)),
        "negative_assertion_count": int(np.count_nonzero(negative)),
        "resolved_fraction": resolved_fraction(state),
    }
