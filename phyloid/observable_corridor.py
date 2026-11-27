"""Decision-neutral observable ranking audit for descent-corridor candidates.

This module never changes search decisions.  Given one generated layer, it
computes how truth-identified descent gateways *would* rank under a small set of
pre-registered, truth-independent observable ranking rules.  Truth is used only
outside this module to choose audit targets and to evaluate top-k controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

Array = np.ndarray
BIG_RANK = np.iinfo(np.int32).max // 4


@dataclass(frozen=True)
class ObservableAuditResult:
    target_rows: list[dict]
    top_indices_by_rule: dict[str, list[int]]


def _rank_from_order(order: Array, n: int) -> Array:
    ranks = np.empty(n, dtype=np.int32)
    ranks[np.asarray(order, dtype=np.int64)] = np.arange(1, n + 1, dtype=np.int32)
    return ranks


def _descending_ranks(values: Array) -> tuple[Array, Array]:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(-values, kind="stable")
    return order, _rank_from_order(order, len(values))


def _ascending_ranks(values: Array) -> tuple[Array, Array]:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    return order, _rank_from_order(order, len(values))


def _archive_band(archive_rank: int, cutoffs: Sequence[int]) -> int:
    value = int(archive_rank)
    for i, cutoff in enumerate(cutoffs):
        if value <= int(cutoff):
            return i
    return len(tuple(cutoffs))


def _minimum_parent_local_neural_rank(
    candidate_count: int,
    neural_scores: Array,
    provenance_candidates: Array,
    provenance_parents: Array,
) -> Array:
    """Minimum neural rank of each candidate within any provenance parent."""
    out = np.full(candidate_count, BIG_RANK, dtype=np.int32)
    if len(provenance_candidates) == 0:
        return out
    order = np.argsort(provenance_parents, kind="stable")
    parents = provenance_parents[order]
    candidates = provenance_candidates[order]
    boundaries = np.concatenate((
        np.asarray([0], dtype=np.int64),
        np.flatnonzero(np.diff(parents)) + 1,
        np.asarray([len(parents)], dtype=np.int64),
    ))
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        members = np.unique(candidates[int(start):int(stop)])
        if len(members) == 0:
            continue
        local = members[np.argsort(-neural_scores[members], kind="stable")]
        local_ranks = np.arange(1, len(local) + 1, dtype=np.int32)
        np.minimum.at(out, local, local_ranks)
    return out


def audit_observable_rankings(
    *,
    neural_scores: Array,
    cheap_scores: Array,
    exact_indices: Array,
    isa_scores: Array,
    provenance_candidates: Array,
    provenance_parents: Array,
    provenance_children: Array,
    source_archive_ranks: Array,
    selected_child_rank_by_group: Mapping[tuple[int, int], int],
    target_candidates: Sequence[int],
    archive_rank_cutoffs: Sequence[int],
    topk: int = 512,
) -> ObservableAuditResult:
    """Compute target ranks under the pre-registered Stage-25 rules.

    Rules:
      * neural_only: global neural score.
      * isa_only: exact-scored candidates only, by ISA score.
      * neural_isa_borda: normalized neural + ISA ranks in the exact pool.
      * neural_provenance: normalized neural rank + dense provenance rank.
      * archive_child_neural: archive band, selected-child rank, neural rank.
      * parent_conditioned_neural: best parent-local neural rank, archive rank,
        global neural rank.
    """
    neural_scores = np.asarray(neural_scores, dtype=np.float64)
    cheap_scores = np.asarray(cheap_scores, dtype=np.float64)
    exact_indices = np.asarray(exact_indices, dtype=np.int64)
    isa_scores = np.asarray(isa_scores, dtype=np.float64)
    provenance_candidates = np.asarray(provenance_candidates, dtype=np.int64)
    provenance_parents = np.asarray(provenance_parents, dtype=np.int64)
    provenance_children = np.asarray(provenance_children, dtype=np.int64)
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    n = len(neural_scores)
    if len(cheap_scores) != n:
        raise ValueError("neural_scores and cheap_scores must have equal length")
    if len(exact_indices) != len(isa_scores):
        raise ValueError("exact_indices and isa_scores must have equal length")
    targets = [int(x) for x in target_candidates if 0 <= int(x) < n]
    if not targets:
        return ObservableAuditResult(target_rows=[], top_indices_by_rule={})

    indices = np.arange(n, dtype=np.int64)
    neural_order, neural_rank = _descending_ranks(neural_scores)
    cheap_order, cheap_rank = _descending_ranks(cheap_scores)

    counts = np.bincount(provenance_candidates, minlength=n).astype(np.int32)
    distinct_counts = np.unique(counts)[::-1]
    count_to_dense = {int(v): i + 1 for i, v in enumerate(distinct_counts)}
    prov_dense = np.fromiter(
        (count_to_dense[int(v)] for v in counts), count=n, dtype=np.int32
    )
    neural_pct = (
        (neural_rank.astype(np.float64) - 1.0) / max(1, n - 1)
    )
    prov_pct = (
        (prov_dense.astype(np.float64) - 1.0)
        / max(1, len(distinct_counts) - 1)
    )
    neural_prov_score = neural_pct + prov_pct
    neural_prov_order, neural_prov_rank = _ascending_ranks(neural_prov_score)

    min_archive = np.full(n, BIG_RANK, dtype=np.int32)
    if len(provenance_candidates):
        route_archive = source_archive_ranks[provenance_parents].astype(np.int32)
        np.minimum.at(min_archive, provenance_candidates, route_archive)

    best_band = np.full(n, len(tuple(archive_rank_cutoffs)) + 1, dtype=np.int16)
    best_child = np.full(n, BIG_RANK, dtype=np.int32)
    best_selected_archive = np.full(n, BIG_RANK, dtype=np.int32)
    # This diagnostic loop is intentionally explicit: provenance multiplicity is
    # modest relative to the main likelihood work, and the tuple comparison is
    # easier to audit than an opaque vectorized encoding.
    for cand, parent, child in zip(
        provenance_candidates.tolist(),
        provenance_parents.tolist(),
        provenance_children.tolist(),
    ):
        selected_rank = selected_child_rank_by_group.get((int(parent), int(child)))
        if selected_rank is None:
            continue
        archive_rank = int(source_archive_ranks[int(parent)])
        band = _archive_band(archive_rank, archive_rank_cutoffs)
        current = (
            int(best_band[int(cand)]),
            int(best_child[int(cand)]),
            int(best_selected_archive[int(cand)]),
        )
        proposed = (band, int(selected_rank), archive_rank)
        if proposed < current:
            best_band[int(cand)] = int(band)
            best_child[int(cand)] = int(selected_rank)
            best_selected_archive[int(cand)] = int(archive_rank)

    archive_child_order = np.lexsort((
        indices,
        neural_rank.astype(np.int64),
        best_selected_archive.astype(np.int64),
        best_child.astype(np.int64),
        best_band.astype(np.int64),
    ))
    archive_child_rank = _rank_from_order(archive_child_order, n)

    min_parent_local = _minimum_parent_local_neural_rank(
        n,
        neural_scores,
        provenance_candidates,
        provenance_parents,
    )
    parent_conditioned_order = np.lexsort((
        indices,
        neural_rank.astype(np.int64),
        min_archive.astype(np.int64),
        min_parent_local.astype(np.int64),
    ))
    parent_conditioned_rank = _rank_from_order(parent_conditioned_order, n)

    exact_rank_lookup: dict[int, int] = {}
    exact_neural_rank_lookup: dict[int, int] = {}
    exact_borda_rank_lookup: dict[int, int] = {}
    isa_order_global = np.empty(0, dtype=np.int64)
    borda_order_global = np.empty(0, dtype=np.int64)
    if len(exact_indices):
        isa_local_order, isa_local_rank = _descending_ranks(isa_scores)
        exact_neural_order, exact_neural_rank = _descending_ranks(
            neural_scores[exact_indices]
        )
        isa_order_global = exact_indices[isa_local_order]
        for local, global_idx in enumerate(exact_indices):
            exact_rank_lookup[int(global_idx)] = int(isa_local_rank[local])
            exact_neural_rank_lookup[int(global_idx)] = int(exact_neural_rank[local])
        denom = max(1, len(exact_indices) - 1)
        borda_score = (
            (isa_local_rank.astype(np.float64) - 1.0) / denom
            + (exact_neural_rank.astype(np.float64) - 1.0) / denom
        )
        borda_local_order, borda_local_rank = _ascending_ranks(borda_score)
        borda_order_global = exact_indices[borda_local_order]
        for local, global_idx in enumerate(exact_indices):
            exact_borda_rank_lookup[int(global_idx)] = int(borda_local_rank[local])

    topk = max(1, int(topk))
    top_indices_by_rule = {
        "neural_only": [int(x) for x in neural_order[:topk]],
        "neural_provenance": [int(x) for x in neural_prov_order[:topk]],
        "archive_child_neural": [int(x) for x in archive_child_order[:topk]],
        "parent_conditioned_neural": [int(x) for x in parent_conditioned_order[:topk]],
        "isa_only": [int(x) for x in isa_order_global[:topk]],
        "neural_isa_borda": [int(x) for x in borda_order_global[:topk]],
    }

    rows: list[dict] = []
    for target in targets:
        local_exact = np.flatnonzero(exact_indices == int(target))
        isa_score = (
            None if len(local_exact) == 0 else float(isa_scores[int(local_exact[0])])
        )
        rows.append({
            "candidate_index": int(target),
            "neural_score": float(neural_scores[target]),
            "cheap_score": float(cheap_scores[target]),
            "global_neural_rank": int(neural_rank[target]),
            "global_cheap_rank": int(cheap_rank[target]),
            "provenance_count": int(counts[target]),
            "minimum_source_archive_rank": (
                None if int(min_archive[target]) >= BIG_RANK else int(min_archive[target])
            ),
            "minimum_selected_child_rank": (
                None if int(best_child[target]) >= BIG_RANK else int(best_child[target])
            ),
            "minimum_parent_local_neural_rank": (
                None
                if int(min_parent_local[target]) >= BIG_RANK
                else int(min_parent_local[target])
            ),
            "isa_score": isa_score,
            "rule_ranks": {
                "neural_only": int(neural_rank[target]),
                "isa_only": exact_rank_lookup.get(target),
                "neural_isa_borda": exact_borda_rank_lookup.get(target),
                "neural_provenance": int(neural_prov_rank[target]),
                "archive_child_neural": int(archive_child_rank[target]),
                "parent_conditioned_neural": int(parent_conditioned_rank[target]),
            },
        })
    return ObservableAuditResult(
        target_rows=rows,
        top_indices_by_rule=top_indices_by_rule,
    )
