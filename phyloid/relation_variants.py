"""One-sided-support rules for relation-level conformal inference on candidate pools.

For an ordered mutation pair (i, j) a candidate pool P has a *plus* witness when
some tree in P has i ancestral to j, and a *minus* witness when some tree does not.
``S_plus`` / ``S_minus`` are the best scores of each witness type (``-inf`` when
absent).  The released rule only defines a margin for two-sided pairs; this module
adds deterministic, truth-free alternatives for pairs on which the pool is unanimous:

    abstain     margin undefined, the pair can never be asserted     (released rule)
    floor<d>    the missing side's best score is set to min(P) - d, d >= 0
    unanimity   margin = +inf (only plus witnesses) / -inf (only minus witnesses);
                identical to floor<d> with d = inf

For every rule the calibration score of a case is the largest wrong-signed eligible
margin (clipped at 0) and the deployed rule asserts sign(M) iff |M| > q.  For finite
q >= 0, a familywise error occurs iff score > q, so split-conformal FWER <= alpha
holds for every rule under exchangeability.  Which rule to deploy is a design choice
that must be frozen on tuning data before the final evaluation.

Proposition (unanimity vs complete-tree conformal restricted to the same pool).
Let S_tree = max(P) - score(truth) if truth in P else +inf, and S_un the unanimity
score.  Then S_un <= S_tree for every case, so q_un <= q_tree on every calibration
split, and when q_tree < inf every relation resolved by the tree set
{T in P : max(P) - score(T) <= q_tree} is asserted with the same sign by the raw
unanimity rule at q_un.  This holds for any truth-free pool, not only exact top-K.
(Proof: RELATION_CONFORMAL_SPEC.md.)  ``dominance_violations`` checks it numerically.

This module deliberately imports nothing from ``relation_conformal`` at module level
(``relation_conformal`` imports this module).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import math
import re
from typing import Sequence

import numpy as np

ABSTAIN = "abstain"
FLOOR = "floor"
UNANIMITY = "unanimity"

METRIC_NAMES = (
    "fwer",
    "resolved_fraction",
    "positive_recall",
    "negative_recall",
    "positive_assertions",
    "negative_assertions",
)
NULL_METRICS = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

_FLOOR_PATTERN = re.compile(r"^floor[:_]?([0-9]*\.?[0-9]+|inf)$")


# --------------------------------------------------------------------------
# Rule names
# --------------------------------------------------------------------------


def parse_rule(name: str) -> tuple[str, float]:
    """Return ``(kind, offset)``: ``("abstain", nan)`` or ``("floor", d)`` with d in [0, inf]."""

    text = str(name).strip().lower()
    if text in ("abstain", "joint", "two_sided"):
        return ABSTAIN, math.nan
    if text in ("unanimity", "unanimous"):
        return FLOOR, math.inf
    match = _FLOOR_PATTERN.match(text)
    if match:
        offset = float(match.group(1))
        if offset < 0:
            raise ValueError("floor offset must be non-negative")
        return FLOOR, offset
    raise ValueError(
        f"unknown one-sided rule {name!r}; use abstain, unanimity, or floor<d> (e.g. floor0, floor2)"
    )


def canonical_rule(name: str) -> str:
    kind, offset = parse_rule(name)
    if kind == ABSTAIN:
        return ABSTAIN
    if math.isinf(offset):
        return UNANIMITY
    return f"floor{offset:g}"


def parse_rule_list(value: str | Sequence[str]) -> list[str]:
    items = value.split(",") if isinstance(value, str) else list(value)
    out: list[str] = []
    for item in items:
        if str(item).strip():
            name = canonical_rule(item)
            if name not in out:
                out.append(name)
    if not out:
        raise ValueError("at least one rule is required")
    return out


# --------------------------------------------------------------------------
# Margins and scores
# --------------------------------------------------------------------------


def pool_margin(
    best_plus: np.ndarray,
    best_minus: np.ndarray,
    pool_min_score: float,
    rule: str,
    decimals: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Margin matrix and eligibility mask for one pool under one rule.

    ``best_plus[i, j]`` / ``best_minus[i, j]`` are the best pool scores with / without
    i ancestral to j (``-inf`` when the pool has no such tree).  For ``abstain`` the
    result is bit-identical to ``PrefixEvidence.margin`` and ``build_relation_evidence``.
    """

    kind, offset = parse_rule(rule)
    plus = np.asarray(best_plus, dtype=np.float64)
    minus = np.asarray(best_minus, dtype=np.float64)
    if plus.ndim != 2 or plus.shape != minus.shape or plus.shape[0] != plus.shape[1]:
        raise ValueError("best_plus and best_minus must be matching square matrices")
    n = plus.shape[0]
    off = ~np.eye(n, dtype=bool)
    has_plus = np.isfinite(plus)
    has_minus = np.isfinite(minus)
    margin = np.full((n, n), np.nan, dtype=np.float64)
    if kind == ABSTAIN:
        eligible = off & has_plus & has_minus
        margin[eligible] = plus[eligible] - minus[eligible]
    else:
        floor = float(pool_min_score)
        if not math.isfinite(floor):
            raise ValueError("pool_min_score must be finite")
        fill = floor - offset  # -inf for unanimity
        p = np.where(has_plus, plus, fill)
        m = np.where(has_minus, minus, fill)
        eligible = off & (has_plus | has_minus)
        margin[eligible] = p[eligible] - m[eligible]
    if decimals is not None:
        margin = np.round(margin, int(decimals))
    return margin, eligible


def pool_unanimity(best_plus: np.ndarray, best_minus: np.ndarray) -> np.ndarray:
    """+1: every pool tree has i ancestral to j; -1: none does; 0: two-sided or diagonal."""

    plus = np.isfinite(np.asarray(best_plus, dtype=np.float64))
    minus = np.isfinite(np.asarray(best_minus, dtype=np.float64))
    out = np.zeros(plus.shape, dtype=np.int8)
    out[plus & ~minus] = 1
    out[~plus & minus] = -1
    np.fill_diagonal(out, 0)
    return out


def wrong_signed_score(margin: np.ndarray, eligible: np.ndarray, truth_anc: np.ndarray) -> float:
    """Largest wrong-signed eligible margin, clipped below at 0 (may be +inf)."""

    truth = np.asarray(truth_anc, dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    margin = np.asarray(margin, dtype=np.float64)
    false_anc = eligible & ~truth
    true_anc = eligible & truth
    s_plus = float(np.max(margin[false_anc])) if np.any(false_anc) else 0.0
    s_minus = float(np.max(-margin[true_anc])) if np.any(true_anc) else 0.0
    return max(0.0, s_plus, s_minus)


def state_at_threshold(margin: np.ndarray, eligible: np.ndarray, threshold: float) -> np.ndarray:
    """Raw assertions: sign(M) where eligible and |M| > threshold; nothing when threshold=inf."""

    q = float(threshold)
    if math.isnan(q):
        raise ValueError("threshold must not be NaN")
    n = margin.shape[0]
    state = np.zeros((n, n), dtype=np.int8)
    if math.isinf(q) and q > 0:
        return state
    with np.errstate(invalid="ignore"):
        selected = np.asarray(eligible, dtype=bool) & (np.abs(margin) > q)
        state[selected & (margin > 0)] = 1
        state[selected & (margin < 0)] = -1
    np.fill_diagonal(state, 0)
    return state


def tree_gap_score(sorted_scores: np.ndarray, truth_position: int, pool_size: int, decimals: int | None) -> float:
    """Complete-tree nonconformity inside a pool: gap of the truth, +inf on a miss."""

    if truth_position >= pool_size:
        return math.inf
    gap = float(sorted_scores[0] - sorted_scores[truth_position])
    return float(np.round(gap, decimals)) if decimals is not None else gap


# --------------------------------------------------------------------------
# Metric curves: metrics as an exact step function of the threshold
# --------------------------------------------------------------------------


def metric_vector(state: np.ndarray, truth_anc: np.ndarray) -> np.ndarray:
    from .relation_evidence_cache import assertion_metrics

    met = assertion_metrics(state, np.asarray(truth_anc, dtype=bool))
    return np.array(
        [
            met["error"],
            met["resolved_fraction"],
            met["positive_recall"],
            met["negative_recall"],
            met["positive_assertions"],
            met["negative_assertions"],
        ],
        dtype=np.float64,
    )


@dataclass
class ThresholdCurve:
    """Exact piecewise-constant behaviour of one (pool, rule) as the threshold q >= 0 varies.

    ``breaks`` are the sorted distinct finite |M| values of eligible pairs.  For q in
    [breaks[j-1], breaks[j]) the asserted set is {eligible: |M| > breaks[j-1]}, so the
    interval index is ``bisect_right(breaks, q)``.  States/metrics are computed lazily.
    """

    margin: np.ndarray
    eligible: np.ndarray
    breaks: list[float]

    @classmethod
    def build(cls, margin: np.ndarray, eligible: np.ndarray) -> "ThresholdCurve":
        values = np.abs(np.asarray(margin)[np.asarray(eligible, dtype=bool)])
        finite = values[np.isfinite(values)]
        return cls(margin=margin, eligible=eligible, breaks=[float(v) for v in np.unique(finite)])

    def interval(self, q: float) -> int:
        """Interval index for a finite q >= 0 (caller handles q = inf)."""

        return bisect.bisect_right(self.breaks, float(q))

    def threshold_for_interval(self, j: int) -> float:
        return -1.0 if j == 0 else self.breaks[j - 1]

    def raw_state(self, j: int) -> np.ndarray:
        return state_at_threshold(self.margin, self.eligible, self.threshold_for_interval(j))

    def coherent_state(self, j: int) -> np.ndarray:
        from .relation_conformal import coherent_relation_state

        return coherent_relation_state(self.raw_state(j), self.margin)


# --------------------------------------------------------------------------
# Dominance diagnostic
# --------------------------------------------------------------------------


def dominance_violations(tree_state: np.ndarray, relation_state: np.ndarray) -> int:
    """Number of relations resolved by the tree set that the relation state does not
    assert with the same sign (0 means the relation state dominates)."""

    tree_state = np.asarray(tree_state)
    relation_state = np.asarray(relation_state)
    resolved = tree_state != 0
    return int(np.count_nonzero(resolved & (relation_state != tree_state)))


def tree_set_state(anc: np.ndarray, order: np.ndarray, length: int) -> np.ndarray:
    """Relation state of the top-``length`` trees (same semantics as trees.relation_state)."""

    n = anc.shape[1]
    state = np.zeros((n, n), dtype=np.int8)
    if length <= 0:
        return state
    A = anc[np.asarray(order[:length])]
    state[A.all(axis=0)] = 1
    state[~A.any(axis=0)] = -1
    np.fill_diagonal(state, 0)
    return state


def exact_error_bound(n_calibration: int, alpha: float) -> float:
    """Expected miscoverage of split conformal with continuous scores (ties only lower it)."""

    n = int(n_calibration)
    rank = conformal_rank(n, alpha)
    if rank > n:
        return 0.0
    return (n - rank + 1) / (n + 1)


def conformal_rank(n: int, alpha: float) -> int:
    return int(math.ceil((int(n) + 1) * (1.0 - float(alpha)) - 1e-9))
