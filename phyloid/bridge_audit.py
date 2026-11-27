"""All-shortest-bridge and moved-child suspiciousness diagnostics.

This module is truth-aware and intended only for synthetic audit experiments.
It never participates in candidate generation, frontier selection, stopping, or
real-data inference.

For a selected source tree ``T`` at parent-vector distance two from truth
``T*``, an all-shortest bridge is a legal one-edge neighbour ``B`` of ``T``
that is itself one legal reattachment from ``T*``.  Because ``B`` and ``T*``
are valid rooted trees and differ in exactly one parent, parent distance one is
sufficient to establish the second legal move.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .anytime_search import (
    _containment_edge_scores,
    _tree_containment_scores,
    compact_tree_key,
    parent_distance,
)
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .stratified_search import StratifiedSearchResult
from .trees import reattachment_neighbors

Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


@dataclass
class BridgeAuditResult:
    """Serializable result of :func:`audit_all_shortest_bridges`."""

    source_summaries: list[dict]
    bridge_records: list[dict]
    diagnostics: dict

    def to_summary_dict(self) -> dict:
        return {
            "source_summaries": self.source_summaries,
            "bridge_records": self.bridge_records,
            "diagnostics": self.diagnostics,
        }


def _rank_desc(values: Array, index: int, mask: Array | None = None) -> int:
    scores = np.asarray(values, dtype=np.float64)
    indices = (
        np.arange(len(scores), dtype=np.int64)
        if mask is None
        else np.flatnonzero(np.asarray(mask, dtype=bool))
    )
    order = indices[np.argsort(-scores[indices], kind="stable")]
    positions = {int(candidate): rank for rank, candidate in enumerate(order, start=1)}
    return int(positions[int(index)])


def _ranks_desc(values: Array, valid: Array | None = None) -> Array:
    scores = np.asarray(values, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(scores)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(scores)
    ranks = np.zeros(len(scores), dtype=np.int64)
    indices = np.flatnonzero(valid)
    order = indices[np.argsort(-scores[indices], kind="stable")]
    for rank, index in enumerate(order, start=1):
        ranks[int(index)] = int(rank)
    return ranks


def _unique_trees(trees: Sequence[Array] | Array) -> list[Array]:
    array = np.asarray(trees, dtype=np.int64)
    if array.ndim == 1:
        array = array[None, :]
    unique: dict[bytes, Array] = {}
    for tree in array:
        key = compact_tree_key(tree)
        if key not in unique:
            unique[key] = np.asarray(tree, dtype=np.int64).copy()
    return list(unique.values())


def _archive_rank_map(
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
) -> tuple[dict[bytes, int], dict[bytes, float], int]:
    archive = _unique_trees(smc_archive)
    if not archive:
        return {}, {}, 0
    scores = np.asarray(likelihood_oracle.score_many(archive), dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    rank_map: dict[bytes, int] = {}
    score_map: dict[bytes, float] = {}
    for rank, index in enumerate(order, start=1):
        key = compact_tree_key(archive[int(index)])
        rank_map[key] = int(rank)
        score_map[key] = float(scores[int(index)])
    return rank_map, score_map, len(archive)


def _mean_neural_edges(neural_edge_scores: Sequence[Array] | Array | None) -> Array | None:
    if neural_edge_scores is None:
        return None
    scores = np.asarray(neural_edge_scores, dtype=np.float64)
    if scores.ndim == 2:
        return scores
    if scores.ndim != 3:
        raise ValueError("neural_edge_scores must have shape (n+1,n) or (k,n+1,n)")
    return scores.mean(axis=0)


def _search_annotation(key: bytes, search_result: StratifiedSearchResult | None) -> dict:
    if search_result is None:
        return {
            "search_generated_depth": None,
            "search_exact_scored_depth": None,
            "search_exact_selection_source": None,
            "search_selected_frontier_depth": None,
            "search_frontier_selection_source": None,
            "search_expanded_frontier_depth": None,
        }
    state = search_result.audit_state
    explicit_protected = state.get(
        "protected_by_any_provenance_by_key", {}
    ).get(key)
    if explicit_protected is None:
        explicit_protected = str(
            state.get("frontier_source_by_key", {}).get(key, "")
        ).startswith("selected_child_local_rank")
    return {
        "search_generated_depth": state.get("generated_depth_by_key", {}).get(key),
        "search_exact_scored_depth": state.get("exact_depth_by_key", {}).get(key),
        "search_exact_selection_source": state.get("exact_source_by_key", {}).get(key),
        "search_selected_child_rank": state.get(
            "selected_child_rank_by_key", {}
        ).get(key),
        "search_selected_frontier_depth": state.get(
            "selected_frontier_depth_by_key", {}
        ).get(key),
        "search_frontier_selection_source": state.get(
            "frontier_source_by_key", {}
        ).get(key),
        "search_same_child_exact_rank": state.get(
            "same_child_exact_rank_by_key", {}
        ).get(key),
        "search_protected_by_child_band": bool(explicit_protected),
        "search_protected_by_any_provenance": bool(explicit_protected),
        "search_provenance_count": state.get(
            "provenance_count_by_key", {}
        ).get(key),
        "search_provenance_source_archive_ranks": state.get(
            "provenance_source_archive_ranks_by_key", {}
        ).get(key),
        "search_provenance_selected_child_ranks": state.get(
            "provenance_selected_child_ranks_by_key", {}
        ).get(key),
        "search_provenance_same_child_exact_ranks": state.get(
            "provenance_same_child_exact_ranks_by_key", {}
        ).get(key),
        "search_provenance_source_parent_exact_ranks": state.get(
            "provenance_source_parent_exact_ranks_by_key", {}
        ).get(key),
        "search_provenance_moved_child_exact_ranks": state.get(
            "provenance_moved_child_exact_ranks_by_key", {}
        ).get(key),
        "search_provenance_source_parent_score_gaps": state.get(
            "provenance_source_parent_score_gaps_by_key", {}
        ).get(key),
        "search_provenance_parent_child_score_gaps": state.get(
            "provenance_parent_child_score_gaps_by_key", {}
        ).get(key),
        "search_exact_global_rank": state.get(
            "exact_global_rank_by_key", {}
        ).get(key),
        "search_protection_eligible": bool(state.get(
            "protection_eligible_by_key", {}
        ).get(key, False)),
        "search_frontier_prebudget_rank": state.get(
            "frontier_prebudget_rank_by_key", {}
        ).get(key),
        "search_frontier_prebudget_source": state.get(
            "frontier_prebudget_source_by_key", {}
        ).get(key),
        "search_frontier_rejection_reason": state.get(
            "frontier_rejection_reason_by_key", {}
        ).get(key),
        "search_frontier_budget_dropped": bool(state.get(
            "frontier_budget_dropped_by_key", {}
        ).get(key, False)),
        "search_protection_trigger_source_rank": state.get(
            "protection_trigger_source_rank_by_key", {}
        ).get(key),
        "search_protection_trigger_child": state.get(
            "protection_trigger_child_by_key", {}
        ).get(key),
        "search_protection_trigger_local_rank": state.get(
            "protection_trigger_local_rank_by_key", {}
        ).get(key),
        "search_source_parent_champion_sources": state.get(
            "source_parent_champion_sources_by_key", {}
        ).get(key),
        "search_near_tie_evidence_mode": state.get(
            "near_tie_evidence_mode_by_key", {}
        ).get(key),
        "search_near_tie_local_rank": state.get(
            "near_tie_local_rank_by_key", {}
        ).get(key),
        "search_near_tie_source_parent_rank": state.get(
            "near_tie_source_parent_rank_by_key", {}
        ).get(key),
        "search_near_tie_score_gap": state.get(
            "near_tie_score_gap_by_key", {}
        ).get(key),
        "search_near_tie_local_rank_source_archive_rank": state.get(
            "near_tie_local_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_near_tie_parent_rank_source_archive_rank": state.get(
            "near_tie_parent_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_near_tie_score_gap_source_archive_rank": state.get(
            "near_tie_score_gap_source_archive_rank_by_key", {}
        ).get(key),
        "search_observable_proxy_eligible": bool(state.get(
            "observable_proxy_eligible_by_key", {}
        ).get(key, False)),
        "search_observable_proxy_pool_rank": state.get(
            "observable_proxy_pool_rank_by_key", {}
        ).get(key),
        "search_observable_proxy_stratum_rank": state.get(
            "observable_proxy_stratum_rank_by_key", {}
        ).get(key),
        "search_observable_proxy_spread_rank": state.get(
            "observable_proxy_spread_rank_by_key", {}
        ).get(key),
        "search_observable_proxy_selected": bool(state.get(
            "observable_proxy_selected_by_key", {}
        ).get(key, False)),
        "search_parent_beam_eligible": bool(state.get(
            "parent_beam_eligible_by_key", {}
        ).get(key, False)),
        "search_parent_beam_pool_rank": state.get(
            "parent_beam_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_incremental_pool_rank": state.get(
            "parent_beam_incremental_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_postbudget_incremental_pool_rank": state.get(
            "parent_beam_postbudget_incremental_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_stratum_key": state.get(
            "parent_beam_stratum_key_by_key", {}
        ).get(key),
        "search_parent_beam_stratum_candidate_count": state.get(
            "parent_beam_stratum_candidate_count_by_key", {}
        ).get(key),
        "search_parent_beam_stratum_pool_rank": state.get(
            "parent_beam_stratum_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_incremental_stratum_candidate_count": state.get(
            "parent_beam_incremental_stratum_candidate_count_by_key", {}
        ).get(key),
        "search_parent_beam_incremental_stratum_pool_rank": state.get(
            "parent_beam_incremental_stratum_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_postbudget_incremental_stratum_candidate_count": state.get(
            "parent_beam_postbudget_incremental_stratum_candidate_count_by_key", {}
        ).get(key),
        "search_parent_beam_postbudget_incremental_stratum_pool_rank": state.get(
            "parent_beam_postbudget_incremental_stratum_pool_rank_by_key", {}
        ).get(key),
        "search_parent_beam_rejection_reason": state.get(
            "parent_beam_rejection_reason_by_key", {}
        ).get(key),
        "search_parent_beam_min_source_parent_rank": state.get(
            "parent_beam_min_source_parent_rank_by_key", {}
        ).get(key),
        "search_parent_beam_min_local_rank": state.get(
            "parent_beam_min_local_rank_by_key", {}
        ).get(key),
        "search_parent_beam_parent_rank_source_archive_rank": state.get(
            "parent_beam_parent_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_parent_beam_local_rank_source_archive_rank": state.get(
            "parent_beam_local_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_parent_beam_parent_rank_source_selected_child_rank": state.get(
            "parent_beam_parent_rank_source_selected_child_rank_by_key", {}
        ).get(key),
        "search_parent_beam_local_rank_source_selected_child_rank": state.get(
            "parent_beam_local_rank_source_selected_child_rank_by_key", {}
        ).get(key),
        "search_parent_beam_parent_rank_source_child": state.get(
            "parent_beam_parent_rank_source_child_by_key", {}
        ).get(key),
        "search_parent_beam_local_rank_source_child": state.get(
            "parent_beam_local_rank_source_child_by_key", {}
        ).get(key),
        "search_global_structural_eligible": bool(state.get(
            "global_structural_eligible_by_key", {}
        ).get(key, False)),
        "search_global_structural_pool_rank": state.get(
            "global_structural_pool_rank_by_key", {}
        ).get(key),
        "search_global_structural_incremental_pool_rank": state.get(
            "global_structural_incremental_pool_rank_by_key", {}
        ).get(key),
        "search_global_structural_postbudget_incremental_pool_rank": state.get(
            "global_structural_postbudget_incremental_pool_rank_by_key", {}
        ).get(key),
        "search_global_structural_rejection_reason": state.get(
            "global_structural_rejection_reason_by_key", {}
        ).get(key),
        "search_global_structural_min_source_parent_rank": state.get(
            "global_structural_min_source_parent_rank_by_key", {}
        ).get(key),
        "search_global_structural_min_local_rank": state.get(
            "global_structural_min_local_rank_by_key", {}
        ).get(key),
        "search_global_structural_parent_rank_source_archive_rank": state.get(
            "global_structural_parent_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_global_structural_local_rank_source_archive_rank": state.get(
            "global_structural_local_rank_source_archive_rank_by_key", {}
        ).get(key),
        "search_expanded_frontier_depth": state.get(
            "expanded_frontier_depth_by_key", {}
        ).get(key),
    }


def _child_suspiciousness(
    source: Array,
    records: list[tuple[Array, int, int, int]],
    neural_scores: Array,
    containment_scores: Array,
    cheap_scores: Array,
    exact_scores: Array,
    containment_edges: Array | None,
    mean_neural_edges: Array | None,
    source_neural: float,
    source_containment: float,
    source_cheap: float,
    source_exact: float,
    bridge_children: set[int],
) -> tuple[list[dict], dict[str, int | None]]:
    n = len(source)
    children = np.asarray([record[1] for record in records], dtype=np.int64)
    old_parents = np.asarray([record[2] for record in records], dtype=np.int64)
    new_parents = np.asarray([record[3] for record in records], dtype=np.int64)

    rows: list[dict] = []
    valid = np.zeros(n, dtype=bool)
    low_current_neural = np.full(n, -np.inf, dtype=np.float64)
    low_current_containment = np.full(n, -np.inf, dtype=np.float64)
    best_neural_tree_gain = np.full(n, -np.inf, dtype=np.float64)
    best_containment_tree_gain = np.full(n, -np.inf, dtype=np.float64)
    best_cheap_tree_gain = np.full(n, -np.inf, dtype=np.float64)
    best_exact_tree_gain = np.full(n, -np.inf, dtype=np.float64)
    best_neural_edge_gain = np.full(n, -np.inf, dtype=np.float64)
    best_containment_edge_gain = np.full(n, -np.inf, dtype=np.float64)

    for child in range(n):
        indices = np.flatnonzero(children == child)
        if not len(indices):
            rows.append({
                "child": int(child),
                "candidate_count": 0,
                "is_bridge_child": bool(child in bridge_children),
            })
            continue
        valid[child] = True
        old_parent = int(source[child])
        current_neural_edge = (
            float(mean_neural_edges[old_parent, child])
            if mean_neural_edges is not None
            else None
        )
        current_containment_edge = (
            float(containment_edges[old_parent, child])
            if containment_edges is not None
            else None
        )
        neural_tree_gain = neural_scores[indices] - float(source_neural)
        containment_tree_gain = containment_scores[indices] - float(source_containment)
        cheap_tree_gain = cheap_scores[indices] - float(source_cheap)
        exact_tree_gain = exact_scores[indices] - float(source_exact)
        best_neural_tree_gain[child] = float(np.max(neural_tree_gain))
        best_containment_tree_gain[child] = float(np.max(containment_tree_gain))
        best_cheap_tree_gain[child] = float(np.max(cheap_tree_gain))
        best_exact_tree_gain[child] = float(np.max(exact_tree_gain))

        if mean_neural_edges is not None:
            edge_gain = (
                mean_neural_edges[new_parents[indices], child]
                - mean_neural_edges[old_parents[indices], child]
            )
            best_neural_edge_gain[child] = float(np.max(edge_gain))
            low_current_neural[child] = -float(current_neural_edge)
        if containment_edges is not None:
            containment_gain = (
                containment_edges[new_parents[indices], child]
                - containment_edges[old_parents[indices], child]
            )
            best_containment_edge_gain[child] = float(np.max(containment_gain))
            low_current_containment[child] = -float(current_containment_edge)

        rows.append({
            "child": int(child),
            "candidate_count": int(len(indices)),
            "current_parent": int(old_parent),
            "is_bridge_child": bool(child in bridge_children),
            "current_neural_edge_score": current_neural_edge,
            "current_containment_edge_score": current_containment_edge,
            "best_neural_tree_gain": float(best_neural_tree_gain[child]),
            "best_containment_tree_gain": float(best_containment_tree_gain[child]),
            "best_cheap_tree_gain": float(best_cheap_tree_gain[child]),
            "best_exact_tree_gain": float(best_exact_tree_gain[child]),
            "best_neural_edge_gain": (
                None if not np.isfinite(best_neural_edge_gain[child])
                else float(best_neural_edge_gain[child])
            ),
            "best_containment_edge_gain": (
                None if not np.isfinite(best_containment_edge_gain[child])
                else float(best_containment_edge_gain[child])
            ),
        })

    metric_values = {
        "low_current_neural_edge": low_current_neural,
        "low_current_containment_edge": low_current_containment,
        "best_neural_tree_gain": best_neural_tree_gain,
        "best_containment_tree_gain": best_containment_tree_gain,
        "best_cheap_tree_gain": best_cheap_tree_gain,
        "best_exact_tree_gain": best_exact_tree_gain,
        "best_neural_edge_gain": best_neural_edge_gain,
        "best_containment_edge_gain": best_containment_edge_gain,
    }
    rank_vectors = {
        name: _ranks_desc(values, valid)
        for name, values in metric_values.items()
    }
    by_child = {int(row["child"]): row for row in rows}
    for child, row in by_child.items():
        if not valid[child]:
            continue
        row["suspiciousness_ranks"] = {
            name: (None if ranks[child] == 0 else int(ranks[child]))
            for name, ranks in rank_vectors.items()
        }

    best_bridge_ranks: dict[str, int | None] = {}
    for name, ranks in rank_vectors.items():
        candidates = [int(ranks[child]) for child in bridge_children if ranks[child] > 0]
        best_bridge_ranks[name] = min(candidates) if candidates else None
    return rows, best_bridge_ranks


def audit_all_shortest_bridges(
    initial_frontier_trees: Sequence[Array] | Array,
    initial_frontier_sources: Sequence[str],
    smc_archive: Sequence[Array] | Array,
    truth: Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    *,
    neural_edge_scores: Sequence[Array] | Array | None = None,
    neural_weight: float = 1.0,
    containment_weight: float = 10.0,
    search_result: StratifiedSearchResult | None = None,
    max_source_parents: int = 0,
    include_all_child_metrics: bool = True,
) -> BridgeAuditResult:
    """Enumerate every depth-two bridge from the selected initial frontier.

    Only source trees at parent distance two are enumerated.  For each source,
    all legal neighbours are scored once and every neighbour at parent distance
    one from truth is retained as an all-shortest bridge.
    """
    started = perf_counter()
    calls_start = int(likelihood_oracle.calls)
    truth_arr = np.asarray(truth, dtype=np.int64)
    frontier = [
        np.asarray(tree, dtype=np.int64).copy()
        for tree in np.asarray(initial_frontier_trees, dtype=np.int64)
    ]
    if len(frontier) != len(initial_frontier_sources):
        raise ValueError("initial frontier trees and sources must have equal length")

    archive_rank, archive_score, archive_count = _archive_rank_map(
        smc_archive, likelihood_oracle
    )
    containment_edges = (
        _containment_edge_scores(likelihood_oracle.G)
        if isinstance(likelihood_oracle, ISALikelihoodOracle)
        else None
    )
    mean_neural_edges = _mean_neural_edges(neural_edge_scores)

    source_candidates = [
        (index, tree, str(initial_frontier_sources[index]))
        for index, tree in enumerate(frontier)
        if parent_distance(tree, truth_arr) == 2
    ]
    truncated = False
    if int(max_source_parents) > 0 and len(source_candidates) > int(max_source_parents):
        source_candidates = source_candidates[: int(max_source_parents)]
        truncated = True

    source_summaries: list[dict] = []
    bridge_records: list[dict] = []
    unique_bridge_keys: set[bytes] = set()
    all_bridge_children: set[int] = set()

    for frontier_index, source, source_label in source_candidates:
        records = list(reattachment_neighbors(source, with_move=True))
        if not records:
            continue
        trees = np.asarray([record[0] for record in records], dtype=np.int64)
        bridge_indices = [
            index for index, tree in enumerate(trees)
            if parent_distance(tree, truth_arr) == 1
        ]
        if not bridge_indices:
            source_summaries.append({
                "initial_frontier_rank": int(frontier_index + 1),
                "initial_frontier_source": source_label,
                "source_archive_rank": archive_rank.get(compact_tree_key(source)),
                "source_parent_distance": 2,
                "candidate_count": int(len(records)),
                "bridge_count": 0,
                "bridge_moved_children": [],
                "best_bridge_ranks": {},
                "best_bridge_child_suspiciousness_ranks": {},
                "any_bridge_exact_scored": False,
                "any_bridge_selected": False,
                "any_bridge_expanded": False,
            })
            continue

        neural_scores = np.asarray(log_q_function(trees), dtype=np.float64)
        containment_scores = (
            np.zeros(len(trees), dtype=np.float64)
            if containment_edges is None
            else _tree_containment_scores(trees, containment_edges)
        )
        cheap_scores = (
            float(neural_weight) * neural_scores
            + float(containment_weight) * containment_scores
        )
        exact_scores = np.asarray(likelihood_oracle.score_many(trees), dtype=np.float64)
        source_neural = float(np.asarray(log_q_function(source[None, :]))[0])
        source_containment = (
            0.0
            if containment_edges is None
            else float(_tree_containment_scores(source[None, :], containment_edges)[0])
        )
        source_cheap = (
            float(neural_weight) * source_neural
            + float(containment_weight) * source_containment
        )
        source_key = compact_tree_key(source)
        source_exact = archive_score.get(source_key)
        if source_exact is None:
            source_exact = float(likelihood_oracle.score(source))

        children = np.asarray([record[1] for record in records], dtype=np.int64)
        old_parents = np.asarray([record[2] for record in records], dtype=np.int64)
        new_parents = np.asarray([record[3] for record in records], dtype=np.int64)
        edge_scores = (
            np.zeros(len(records), dtype=np.float64)
            if containment_edges is None
            else containment_edges[new_parents, children]
        )
        bridge_children = {int(children[index]) for index in bridge_indices}
        all_bridge_children.update(bridge_children)
        child_metrics, best_child_ranks = _child_suspiciousness(
            source,
            records,
            neural_scores,
            containment_scores,
            cheap_scores,
            exact_scores,
            containment_edges,
            mean_neural_edges,
            source_neural,
            source_containment,
            source_cheap,
            float(source_exact),
            bridge_children,
        )

        local_bridge_rows: list[dict] = []
        for bridge_index in bridge_indices:
            bridge, child, old_parent, new_parent = records[int(bridge_index)]
            bridge_key = compact_tree_key(bridge)
            unique_bridge_keys.add(bridge_key)
            same_child = children == int(child)
            second_children = np.flatnonzero(bridge != truth_arr)
            second_child = int(second_children[0]) if len(second_children) == 1 else None
            second_old_parent = (
                None if second_child is None else int(bridge[second_child])
            )
            second_new_parent = (
                None if second_child is None else int(truth_arr[second_child])
            )
            row = {
                "source_initial_frontier_rank": int(frontier_index + 1),
                "source_initial_frontier_source": source_label,
                "source_archive_rank": archive_rank.get(source_key),
                "source_exact_score": float(source_exact),
                "bridge_child": int(child),
                "bridge_old_parent": int(old_parent),
                "bridge_new_parent": int(new_parent),
                "truth_completion_child": second_child,
                "truth_completion_old_parent": second_old_parent,
                "truth_completion_new_parent": second_new_parent,
                "global_cheap_rank": _rank_desc(cheap_scores, int(bridge_index)),
                "global_exact_rank": _rank_desc(exact_scores, int(bridge_index)),
                "global_neural_rank": _rank_desc(neural_scores, int(bridge_index)),
                "global_containment_rank": _rank_desc(
                    containment_scores, int(bridge_index)
                ),
                "global_edge_reassignment_rank": _rank_desc(
                    edge_scores, int(bridge_index)
                ),
                "same_child_candidate_count": int(np.count_nonzero(same_child)),
                "same_child_cheap_rank": _rank_desc(
                    cheap_scores, int(bridge_index), same_child
                ),
                "same_child_exact_rank": _rank_desc(
                    exact_scores, int(bridge_index), same_child
                ),
                "same_child_neural_rank": _rank_desc(
                    neural_scores, int(bridge_index), same_child
                ),
                "same_child_containment_rank": _rank_desc(
                    containment_scores, int(bridge_index), same_child
                ),
                "same_child_edge_reassignment_rank": _rank_desc(
                    edge_scores, int(bridge_index), same_child
                ),
                "cheap_score": float(cheap_scores[int(bridge_index)]),
                "exact_score": float(exact_scores[int(bridge_index)]),
                "neural_score": float(neural_scores[int(bridge_index)]),
                "containment_score": float(containment_scores[int(bridge_index)]),
                "edge_reassignment_score": float(edge_scores[int(bridge_index)]),
            }
            row.update(_search_annotation(bridge_key, search_result))
            bridge_records.append(row)
            local_bridge_rows.append(row)

        def best_rank(field: str) -> int | None:
            values = [int(row[field]) for row in local_bridge_rows if row.get(field) is not None]
            return min(values) if values else None

        source_summaries.append({
            "initial_frontier_rank": int(frontier_index + 1),
            "initial_frontier_source": source_label,
            "source_archive_rank": archive_rank.get(source_key),
            "source_parent_distance": 2,
            "candidate_count": int(len(records)),
            "bridge_count": int(len(local_bridge_rows)),
            "bridge_moved_children": sorted(bridge_children),
            "best_bridge_ranks": {
                field: best_rank(field)
                for field in (
                    "global_cheap_rank",
                    "global_exact_rank",
                    "same_child_cheap_rank",
                    "same_child_exact_rank",
                    "same_child_neural_rank",
                    "same_child_containment_rank",
                    "same_child_edge_reassignment_rank",
                )
            },
            "best_bridge_child_suspiciousness_ranks": best_child_ranks,
            "any_bridge_exact_scored": bool(
                any(row["search_exact_scored_depth"] is not None for row in local_bridge_rows)
            ),
            "any_bridge_selected": bool(
                any(row["search_selected_frontier_depth"] is not None for row in local_bridge_rows)
            ),
            "any_bridge_expanded": bool(
                any(row["search_expanded_frontier_depth"] is not None for row in local_bridge_rows)
            ),
            "child_suspiciousness": child_metrics if include_all_child_metrics else [
                row for row in child_metrics if row.get("is_bridge_child")
            ],
        })

    sources_with_bridge = [row for row in source_summaries if row["bridge_count"] > 0]

    def best_across_sources(path: tuple[str, str] | tuple[str]) -> int | None:
        values: list[int] = []
        for row in sources_with_bridge:
            current: object = row
            for key in path:
                if not isinstance(current, dict):
                    current = None
                    break
                current = current.get(key)
            if current is not None:
                values.append(int(current))
        return min(values) if values else None

    diagnostics = {
        "selected_initial_frontier_count": int(len(frontier)),
        "smc_archive_unique_count": int(archive_count),
        "distance_two_source_count": int(len(source_candidates)),
        "sources_audited": int(len(source_summaries)),
        "sources_with_shortest_bridge": int(len(sources_with_bridge)),
        "source_limit_truncated": bool(truncated),
        "bridge_record_count": int(len(bridge_records)),
        "unique_bridge_count": int(len(unique_bridge_keys)),
        "bridge_moved_children": sorted(all_bridge_children),
        "best_bridge_ranks": {
            field: best_across_sources(("best_bridge_ranks", field))
            for field in (
                "global_cheap_rank",
                "global_exact_rank",
                "same_child_cheap_rank",
                "same_child_exact_rank",
                "same_child_neural_rank",
                "same_child_containment_rank",
                "same_child_edge_reassignment_rank",
            )
        },
        "best_bridge_child_suspiciousness_ranks": {
            metric: best_across_sources(
                ("best_bridge_child_suspiciousness_ranks", metric)
            )
            for metric in (
                "low_current_neural_edge",
                "low_current_containment_edge",
                "best_neural_tree_gain",
                "best_containment_tree_gain",
                "best_cheap_tree_gain",
                "best_exact_tree_gain",
                "best_neural_edge_gain",
                "best_containment_edge_gain",
            )
        },
        "any_bridge_exact_scored": bool(
            any(row["any_bridge_exact_scored"] for row in sources_with_bridge)
        ),
        "any_bridge_selected": bool(
            any(row["any_bridge_selected"] for row in sources_with_bridge)
        ),
        "any_bridge_expanded": bool(
            any(row["any_bridge_expanded"] for row in sources_with_bridge)
        ),
        "exact_evaluations": int(likelihood_oracle.calls) - calls_start,
        "seconds": float(perf_counter() - started),
        "truth_used_for_audit_only": True,
    }
    return BridgeAuditResult(
        source_summaries=source_summaries,
        bridge_records=bridge_records,
        diagnostics=diagnostics,
    )
