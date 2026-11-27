"""Lambda-free evidence cache for relation-level conformal experiments.

Why this module exists
----------------------
The robust profile score used by the relation-conformal experiments is

    score(T; lam) = max( LL_null(T), LL_event(T) - lam )

where ``LL_null`` is the best profiled log-likelihood over the event-free
configurations of tree ``T`` (across the declared model families and the
sequencing-error grid) and ``LL_event`` is the best profiled log-likelihood over
all single-event (loss / parallel-gain) configurations.  ``lam`` is
``LikelihoodConfig.event_penalty``.  Both components are independent of
``lam``, so storing them once per (case, tree) lets every downstream variant
(event-penalty sweeps, top-K truncation, alpha sweeps, sign-split calibration,
repeated splits, environment shift) be evaluated offline without re-scoring.

Numerical agreement
-------------------
* Clone matrices are deduplicated by their exact bytes, so identical latent
  configurations (including those reached by different trees) are scored once
  and therefore receive bit-identical values.
* The batched engine performs the same operations as
  ``observation_loglik_matrix`` / ``fit_attachment_mixture``, including the
  per-problem early-stopping rule.  Whether results are *bitwise* equal depends
  on the platform: vectorised exp/log kernels (SIMD body + scalar tail) can round
  the last bit differently for different array shapes.  It is bitwise equal on
  Linux x86-64 / numpy 2.4 and differs by ~1e-14 on macOS arm64 / numpy 1.x.
  ``engine_agreement`` therefore checks agreement to ``ENGINE_RTOL`` (= the EM
  convergence tolerance, i.e. the precision the original scorer itself
  guarantees).  ``engine="reference"`` calls the original functions.
* ``max(a - lam, b - lam) == max(a, b) - lam`` holds exactly in IEEE arithmetic.

Margin rounding
---------------
A margin produced by one-event emulation is ``x - (x - lam)``, which equals
``lam`` only up to rounding (e.g. 3.0 + 3.6e-15).  With a threshold sitting on
the same atom, such pairs would be asserted or not by rounding noise.
``PrefixEvidence.margin(k, decimals=9)`` rounds margins before both calibration
and inference; the same deterministic map on calibration and test cases leaves
split-conformal validity unchanged.

Sign-split calibration
----------------------
For a case with truth ancestry ``A`` and supported margins ``M``:

    S_plus  = max(0, max M[supported & ~A])     (worst false-ancestor margin)
    S_minus = max(0, max -M[supported &  A])    (worst false-non-ancestor margin)

The original joint score is ``max(S_plus, S_minus)``.  Calibrating
``q_plus`` at ``alpha_plus`` on ``S_plus`` and ``q_minus`` at ``alpha_minus`` on
``S_minus`` and asserting ``ancestor`` iff ``M > q_plus`` and ``non-ancestor``
iff ``M < -q_minus`` gives familywise error at most ``alpha_plus + alpha_minus``
by the union bound.  Its purpose is to stop the atom of ``S_plus`` at the event
penalty from suppressing negative assertions.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.special import logsumexp

from amortclone.arborescence import parent_to_ancestor

from .calibration import conformal_quantile
from .evolution import model_configurations
from .likelihood import (
    LikelihoodConfig,
    _subsample_configs,
    fit_attachment_mixture,
    observation_loglik_matrix,
)
from .relation_conformal import coherent_relation_state
from .trees import tree_key

CACHE_FORMAT_VERSION = "relation_evidence_cache_v1"
ENGINE_RTOL = 1e-7  # LikelihoodConfig.em_tol: precision the original EM guarantees
ENGINE_ATOL = 1e-9


def engine_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare batched and reference log-likelihoods."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = np.abs(a - b)
    finite = np.isfinite(a) & np.isfinite(b)
    same_inf = (~np.isfinite(a)) & (~np.isfinite(b)) & (a == b)
    rel = diff[finite] / np.maximum(1.0, np.abs(b[finite])) if np.any(finite) else np.zeros(0)
    ok = bool(np.all(finite | same_inf)) and bool(
        np.allclose(a[finite], b[finite], rtol=ENGINE_RTOL, atol=ENGINE_ATOL)
    )
    return {
        "ok": ok,
        "max_abs_diff": float(diff[finite].max()) if np.any(finite) else 0.0,
        "max_rel_diff": float(rel.max()) if rel.size else 0.0,
        "bitwise_equal_fraction": float(np.mean(a == b)),
    }


# --------------------------------------------------------------------------
# Pool structure: G-independent mapping tree -> unique clone matrices
# --------------------------------------------------------------------------


@dataclass
class PoolStructure:
    trees: np.ndarray  # (T, n) int64, enumeration order
    clone_bank: np.ndarray  # (U, k, n) int8, unique latent clone matrices
    null_ids: list[np.ndarray]  # per tree: indices of event-free configurations
    event_ids: list[np.ndarray]  # per tree: indices of single-event configurations
    models: tuple[str, ...]
    max_event_configs: int

    @property
    def tree_count(self) -> int:
        return int(self.trees.shape[0])

    @property
    def unique_clone_count(self) -> int:
        return int(self.clone_bank.shape[0])


def build_pool_structure(
    trees: Iterable[np.ndarray],
    *,
    models: Sequence[str] = ("isa", "dollo1", "parallel1"),
    config: LikelihoodConfig | None = None,
    allowed_losses: np.ndarray | None = None,
) -> PoolStructure:
    """Enumerate every latent configuration exactly as ``tree_model_profile`` does."""

    cfg = config or LikelihoodConfig()
    tree_list = [np.asarray(parent, dtype=np.int64) for parent in trees]
    if not tree_list:
        raise ValueError("at least one tree is required")
    index: dict[bytes, int] = {}
    bank: list[np.ndarray] = []
    null_ids: list[np.ndarray] = []
    event_ids: list[np.ndarray] = []
    shape = None
    for parent in tree_list:
        nulls: set[int] = set()
        events: set[int] = set()
        for model in models:
            configs = _subsample_configs(
                model_configurations(parent, model, allowed_losses),
                cfg.max_event_configs,
            )
            for latent in configs:
                clones = np.ascontiguousarray(latent["clones"], dtype=np.int8)
                if shape is None:
                    shape = clones.shape
                elif clones.shape != shape:
                    raise ValueError("all latent clone matrices must share one shape")
                key = clones.tobytes()
                uid = index.get(key)
                if uid is None:
                    uid = len(bank)
                    index[key] = uid
                    bank.append(clones)
                if latent["event"]["type"] == "none":
                    nulls.add(uid)
                else:
                    events.add(uid)
        null_ids.append(np.asarray(sorted(nulls), dtype=np.int64))
        event_ids.append(np.asarray(sorted(events), dtype=np.int64))
    return PoolStructure(
        trees=np.stack(tree_list).astype(np.int64),
        clone_bank=np.stack(bank).astype(np.int8),
        null_ids=null_ids,
        event_ids=event_ids,
        models=tuple(str(m) for m in models),
        max_event_configs=int(cfg.max_event_configs),
    )


# --------------------------------------------------------------------------
# Batched exact EM
# --------------------------------------------------------------------------


def _batched_cell_loglik(G: np.ndarray, clones: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Batched copy of ``observation_loglik_matrix``; returns (B, m, k)."""

    G = np.asarray(G, dtype=np.int8)
    clones = np.asarray(clones, dtype=np.int8)
    obs = G >= 0
    X = (G == 1).astype(float)
    p1 = np.where(clones == 1, 1.0 - beta, alpha)
    p1 = np.clip(p1, 1e-12, 1 - 1e-12)
    logp1 = np.log(p1)
    logp0 = np.log1p(-p1)
    contrib = (
        X[None, :, None, :] * logp1[:, None, :, :]
        + (1 - X[None, :, None, :]) * logp0[:, None, :, :]
    )
    return (contrib * obs[None, :, None, :]).sum(axis=3)


def _batched_fit_attachment_mixture(
    ll: np.ndarray,
    *,
    steps: int,
    tol: float,
    pseudocount: float,
) -> np.ndarray:
    """Batched copy of ``fit_attachment_mixture`` with per-problem stopping."""

    P, _, k = ll.shape
    weights = np.full((P, k), 1.0 / k)
    previous = np.full(P, -np.inf)
    active = np.ones(P, dtype=bool)
    for _ in range(max(1, int(steps))):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        sub = ll[idx]
        joint = sub + np.log(np.clip(weights[idx], 1e-15, 1))[:, None, :]
        normalizer = logsumexp(joint, axis=2)
        responsibilities = np.exp(joint - normalizer[:, :, None])
        counts = responsibilities.sum(axis=1) + pseudocount
        weights[idx] = counts / counts.sum(axis=1, keepdims=True)
        objective = normalizer.sum(axis=1)
        prev = previous[idx]
        converged = np.isfinite(prev) & (
            np.abs(objective - prev) <= tol * np.maximum(1.0, np.abs(prev))
        )
        previous[idx] = objective
        active[idx[converged]] = False
    joint = ll + np.log(np.clip(weights, 1e-15, 1))[:, None, :]
    return logsumexp(joint, axis=2).sum(axis=1)


def best_grid_loglik(
    G: np.ndarray,
    clone_bank: np.ndarray,
    config: LikelihoodConfig | None = None,
    *,
    engine: str = "batched",
    max_elements: int = 20_000_000,
) -> np.ndarray:
    """Best profiled log-likelihood over the (alpha, beta) grid per clone matrix."""

    cfg = config or LikelihoodConfig()
    bank = np.asarray(clone_bank, dtype=np.int8)
    U, k, n = bank.shape
    out = np.full(U, -np.inf, dtype=np.float64)
    grid = [(float(a), float(b)) for a in cfg.alpha_grid for b in cfg.beta_grid]

    if engine == "reference":
        for u in range(U):
            best = -np.inf
            for a, b in grid:
                cell = observation_loglik_matrix(G, bank[u], a, b)
                loglik, _ = fit_attachment_mixture(
                    cell,
                    steps=cfg.em_steps,
                    tol=cfg.em_tol,
                    pseudocount=cfg.dirichlet_pseudocount,
                )
                best = max(best, loglik)
            out[u] = best
        return out
    if engine != "batched":
        raise ValueError("engine must be 'batched' or 'reference'")

    m = int(np.asarray(G).shape[0])
    chunk = max(1, int(max_elements // max(1, m * k * n * len(grid))))
    for start in range(0, U, chunk):
        block = bank[start : start + chunk]
        cells = np.concatenate(
            [_batched_cell_loglik(G, block, a, b) for a, b in grid], axis=0
        )  # (len(grid) * B, m, k), grid-major
        loglik = _batched_fit_attachment_mixture(
            cells,
            steps=cfg.em_steps,
            tol=cfg.em_tol,
            pseudocount=cfg.dirichlet_pseudocount,
        )
        out[start : start + len(block)] = loglik.reshape(len(grid), len(block)).max(axis=0)
    return out


def pool_components(
    G: np.ndarray,
    structure: PoolStructure,
    config: LikelihoodConfig | None = None,
    *,
    engine: str = "batched",
) -> tuple[np.ndarray, np.ndarray]:
    """Return lambda-free (LL_null, LL_event), each shape (T,)."""

    best = best_grid_loglik(G, structure.clone_bank, config, engine=engine)
    ll_null = np.array(
        [best[ids].max() if ids.size else -np.inf for ids in structure.null_ids]
    )
    ll_event = np.array(
        [best[ids].max() if ids.size else -np.inf for ids in structure.event_ids]
    )
    return ll_null, ll_event


def scores_at_lambda(ll_null: np.ndarray, ll_event: np.ndarray, lam: float) -> np.ndarray:
    """Exact robust profile score for event penalty ``lam``."""

    return np.maximum(np.asarray(ll_null), np.asarray(ll_event) - float(lam))


# --------------------------------------------------------------------------
# Prefix (top-K) relation evidence
# --------------------------------------------------------------------------


def ancestor_tensor(trees: np.ndarray) -> np.ndarray:
    return np.stack([parent_to_ancestor(p).astype(bool) for p in np.asarray(trees)])


@dataclass
class PrefixEvidence:
    """Relation evidence for every top-K prefix of one scored pool."""

    order: np.ndarray  # stable descending order (matches truncate_scored_records)
    sorted_scores: np.ndarray
    cum_plus: np.ndarray  # (T, n, n) best score with i ancestral to j among top-(t+1)
    cum_minus: np.ndarray  # (T, n, n) best score with i not ancestral to j
    cum_and: np.ndarray  # (T, n, n) ancestry intersection of top-(t+1)
    cum_or: np.ndarray  # (T, n, n) ancestry union of top-(t+1)

    def margin(self, k: int, decimals: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        plus = self.cum_plus[k - 1]
        minus = self.cum_minus[k - 1]
        supported = np.isfinite(plus) & np.isfinite(minus)
        np.fill_diagonal(supported, False)
        margin = np.full(plus.shape, np.nan)
        margin[supported] = plus[supported] - minus[supported]
        if decimals is not None:
            margin = np.round(margin, int(decimals))
        return margin, supported

    def tree_set_state(self, length: int) -> np.ndarray:
        """Relation state of the top-``length`` trees (same semantics as trees.relation_state)."""

        n = self.cum_and.shape[1]
        state = np.zeros((n, n), dtype=np.int8)
        if length <= 0:
            return state
        state[self.cum_and[length - 1]] = 1
        state[~self.cum_or[length - 1]] = -1
        np.fill_diagonal(state, 0)
        return state


def prefix_evidence(scores: np.ndarray, anc: np.ndarray) -> PrefixEvidence:
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    A = anc[order]
    n = A.shape[1]
    off = ~np.eye(n, dtype=bool)
    plus = np.where(A, s[:, None, None], -np.inf)
    minus = np.where((~A) & off[None], s[:, None, None], -np.inf)
    return PrefixEvidence(
        order=order,
        sorted_scores=s,
        cum_plus=np.maximum.accumulate(plus, axis=0),
        cum_minus=np.maximum.accumulate(minus, axis=0),
        cum_and=np.logical_and.accumulate(A, axis=0),
        cum_or=np.logical_or.accumulate(A, axis=0),
    )


# --------------------------------------------------------------------------
# Nonconformity scores and assertion rules
# --------------------------------------------------------------------------


def split_nonconformity(
    margin: np.ndarray, supported: np.ndarray, truth_anc: np.ndarray
) -> tuple[float, float]:
    """Return (S_plus, S_minus); the original joint score is their maximum."""

    false_anc = supported & ~truth_anc
    true_anc = supported & truth_anc
    s_plus = float(max(0.0, np.max(margin[false_anc]))) if np.any(false_anc) else 0.0
    s_minus = float(max(0.0, np.max(-margin[true_anc]))) if np.any(true_anc) else 0.0
    return s_plus, s_minus


def raw_state_two_thresholds(
    margin: np.ndarray, supported: np.ndarray, q_plus: float, q_minus: float
) -> np.ndarray:
    state = np.zeros(margin.shape, dtype=np.int8)
    if math.isfinite(q_plus):
        state[supported & (margin > q_plus)] = 1
    if math.isfinite(q_minus):
        state[supported & (margin < -q_minus)] = -1
    np.fill_diagonal(state, 0)
    return state


def assertion_metrics(state: np.ndarray, truth_anc: np.ndarray) -> dict[str, float]:
    n = state.shape[0]
    off = ~np.eye(n, dtype=bool)
    pos = (state == 1) & off
    neg = (state == -1) & off
    false_pos = pos & ~truth_anc
    false_neg = neg & truth_anc
    true_anc = truth_anc & off
    true_non = (~truth_anc) & off
    return {
        "error": float(np.any(false_pos) or np.any(false_neg)),
        "resolved_fraction": float(np.mean(state[off] != 0)),
        "positive_recall": (
            float(np.count_nonzero(pos & truth_anc) / np.count_nonzero(true_anc))
            if np.any(true_anc)
            else math.nan
        ),
        "negative_recall": float(
            np.count_nonzero(neg & ~truth_anc) / max(1, np.count_nonzero(true_non))
        ),
        "positive_assertions": float(np.count_nonzero(pos)),
        "negative_assertions": float(np.count_nonzero(neg)),
    }


def coherent_state(raw: np.ndarray, margin: np.ndarray) -> np.ndarray:
    return coherent_relation_state(raw, margin)


def quantile(values: Sequence[float], alpha_level: float) -> float:
    if alpha_level <= 0:
        return math.inf
    return conformal_quantile(values, alpha_level)


# --------------------------------------------------------------------------
# Cache I/O
# --------------------------------------------------------------------------


def sha256_of_files(paths: Iterable[str | Path]) -> dict[str, str]:
    out = {}
    for path in paths:
        p = Path(path)
        if p.exists():
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def load_cache(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        cache = {key: data[key] for key in data.files}
    if str(cache.get("format_version", "")) != CACHE_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {CACHE_FORMAT_VERSION} file")
    return cache


def truth_tree_indices(trees: np.ndarray, truths: np.ndarray) -> np.ndarray:
    lookup = {tree_key(t): i for i, t in enumerate(trees)}
    out = np.full(len(truths), -1, dtype=np.int64)
    for c, truth in enumerate(truths):
        out[c] = lookup.get(tree_key(truth), -1)
    return out
