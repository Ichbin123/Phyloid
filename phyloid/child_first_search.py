"""Child-first exhaustive-parent layered search.

The v0.3.6 bridge audit showed that whole-tree cheap scores often suppress the
correct intermediate tree, while truth-independent moved-child diagnostics can
identify the edge that should be reconsidered.  This module therefore:

1. selects one suspicious child for every source tree;
2. exact-scores every legal reattachment of that child;
3. uses the remaining exact budget for global cheap-score leaders; and
4. protects several local ISA branches per source according to its archive
   rank before expanding the next layer.

``truth`` is accepted only for synthetic diagnostics.  With the default
``stop_on_truth=False`` it cannot affect generation, scoring, selection, or
stopping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .anytime_search import (
    _containment_edge_scores,
    _tree_containment_scores,
    compact_tree_key,
    parent_distance,
)
from .layered_search import (
    LayeredSearchConfig,
    _compact_storage_dtype,
    _frontier_score,
    _top_indices_fast,
    _unique_tree_map,
    reattachment_degree,
    select_layered_initial_frontier,
)
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .stratified_search import _count_labels, _count_sources, _parent_coverage_stats
from .trees import reattachment_neighbors

Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


SELECTOR_LOW_CURRENT_NEURAL_EDGE = "low_current_neural_edge"
SELECTOR_NEURAL_GAIN_LOW_EDGE_MIN_RANK = "neural_gain_low_edge_min_rank"
VALID_CHILD_SELECTORS = {
    SELECTOR_LOW_CURRENT_NEURAL_EDGE,
    SELECTOR_NEURAL_GAIN_LOW_EDGE_MIN_RANK,
}


@dataclass(frozen=True)
class ChildFirstSearchConfig:
    """Configuration for child-first exhaustive-parent search."""

    archive_top_seeds: int = 1500
    archive_diversity_seeds: int = 0
    diversity_pool_width: int = 15000
    initial_frontier_width: int = 1500

    # Depth one expands about 1500 archive seeds.  The protected depth-one
    # frontier has at most 3750 trees, so the second budget is larger.
    layer_generated_budgets: tuple[int, ...] = (400_000, 800_000)
    layer_exact_budgets: tuple[int, ...] = (25_000, 25_000)
    layer_frontier_widths: tuple[int, ...] = (3750, 0)

    child_selector: str = SELECTOR_LOW_CURRENT_NEURAL_EDGE
    selected_children_per_parent: int = 1

    # Source-rank bands are inclusive upper bounds.  The default protects
    # local ISA top-4 for archive ranks 1-250, top-3 for 251-1000, and top-1
    # for 1001-1500.  Unused width is filled by global ISA order.
    frontier_rank_cutoffs: tuple[int, ...] = (250, 1000, 1500)
    frontier_local_topk: tuple[int, ...] = (4, 3, 1)

    neural_weight: float = 1.0
    containment_weight: float = 10.0
    depth_penalty: float = 0.5

    retain_generated_trees: bool = False
    stop_on_truth: bool = False

    def __post_init__(self) -> None:
        lengths = {
            len(self.layer_generated_budgets),
            len(self.layer_exact_budgets),
            len(self.layer_frontier_widths),
        }
        if len(lengths) != 1 or next(iter(lengths), 0) <= 0:
            raise ValueError("all layer budget tuples must have equal positive length")
        if self.layer_frontier_widths[-1] != 0:
            raise ValueError("the final layer frontier width must be zero")
        if self.child_selector not in VALID_CHILD_SELECTORS:
            raise ValueError(f"unknown child selector: {self.child_selector}")
        if self.selected_children_per_parent <= 0:
            raise ValueError("selected_children_per_parent must be positive")
        if len(self.frontier_rank_cutoffs) != len(self.frontier_local_topk):
            raise ValueError("frontier rank cutoffs and top-k tuples must match")
        if not self.frontier_rank_cutoffs:
            raise ValueError("at least one frontier rank band is required")
        if any(value <= 0 for value in self.frontier_rank_cutoffs):
            raise ValueError("frontier rank cutoffs must be positive")
        if tuple(sorted(self.frontier_rank_cutoffs)) != self.frontier_rank_cutoffs:
            raise ValueError("frontier rank cutoffs must be increasing")
        if any(value < 0 for value in self.frontier_local_topk):
            raise ValueError("frontier local top-k values cannot be negative")
        for values in (
            self.layer_generated_budgets,
            self.layer_exact_budgets,
            self.layer_frontier_widths,
        ):
            if any(int(value) < 0 for value in values):
                raise ValueError("layer budgets cannot be negative")

    @property
    def max_search_depth(self) -> int:
        return len(self.layer_generated_budgets)


@dataclass
class ChildFirstSearchResult:
    initial_frontier_trees: list[Array]
    initial_frontier_sources: list[str]
    retained_generated_trees: list[Array] | None
    history: list[dict]
    diagnostics: dict
    audit_state: dict

    def to_summary_dict(self) -> dict:
        return {
            "initial_frontier_count": int(len(self.initial_frontier_trees)),
            "history": self.history,
            "diagnostics": self.diagnostics,
        }


def _mean_neural_edges(neural_edge_scores: Sequence[Array] | Array) -> Array:
    scores = np.asarray(neural_edge_scores, dtype=np.float64)
    if scores.ndim == 2:
        return scores
    if scores.ndim != 3:
        raise ValueError("neural_edge_scores must have shape (n+1,n) or (k,n+1,n)")
    return scores.mean(axis=0)


def _descending_ranks(values: Array, children: Array) -> dict[int, int]:
    values = np.asarray(values, dtype=np.float64)
    children = np.asarray(children, dtype=np.int64)
    order = np.lexsort((children, -values))
    return {int(children[index]): rank for rank, index in enumerate(order, start=1)}


def select_suspicious_children(
    parent_sources: Array,
    child_nodes: Array,
    neural_scores: Array,
    source_trees: Sequence[Array],
    mean_neural_edges: Array,
    *,
    selector: str,
    count: int = 1,
) -> tuple[dict[int, list[int]], dict]:
    """Select suspicious moved children independently for each source tree."""
    if selector not in VALID_CHILD_SELECTORS:
        raise ValueError(f"unknown child selector: {selector}")
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    neural_scores = np.asarray(neural_scores, dtype=np.float64)
    selected: dict[int, list[int]] = {}
    rows: list[dict] = []

    for parent_index, source in enumerate(source_trees):
        candidate_indices = np.flatnonzero(parent_sources == parent_index)
        children = np.unique(child_nodes[candidate_indices])
        if not len(children):
            selected[parent_index] = []
            continue
        source = np.asarray(source, dtype=np.int64)
        low_current = np.asarray(
            [-float(mean_neural_edges[int(source[child]), int(child)]) for child in children],
            dtype=np.float64,
        )
        best_neural = np.asarray(
            [
                float(np.max(neural_scores[candidate_indices[child_nodes[candidate_indices] == child]]))
                for child in children
            ],
            dtype=np.float64,
        )
        low_ranks = _descending_ranks(low_current, children)
        gain_ranks = _descending_ranks(best_neural, children)

        if selector == SELECTOR_LOW_CURRENT_NEURAL_EDGE:
            ordered = sorted(
                (int(child) for child in children),
                key=lambda child: (low_ranks[child], gain_ranks[child], child),
            )
        else:
            ordered = sorted(
                (int(child) for child in children),
                key=lambda child: (
                    min(low_ranks[child], gain_ranks[child]),
                    low_ranks[child] + gain_ranks[child],
                    low_ranks[child],
                    child,
                ),
            )
        chosen = ordered[: max(1, int(count))]
        selected[parent_index] = chosen
        for child in chosen:
            rows.append({
                "parent_source_index": int(parent_index),
                "child": int(child),
                "low_current_neural_edge_rank": int(low_ranks[child]),
                "best_neural_tree_rank": int(gain_ranks[child]),
                "selection_min_rank": int(min(low_ranks[child], gain_ranks[child])),
                "selection_rank_sum": int(low_ranks[child] + gain_ranks[child]),
            })

    return selected, {
        "selector": selector,
        "selected_parent_count": int(sum(bool(value) for value in selected.values())),
        "selected_child_count": int(sum(len(value) for value in selected.values())),
        "selected_children": rows,
    }


def select_child_first_exact_indices(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    neural_scores: Array,
    source_trees: Sequence[Array],
    source_archive_ranks: Array,
    mean_neural_edges: Array,
    *,
    exact_budget: int,
    selector: str,
    selected_children_per_parent: int = 1,
) -> tuple[list[int], list[str], dict]:
    """Exact-score every new parent for selected children, then global fill."""
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    cheap_scores = np.asarray(cheap_scores, dtype=np.float64)
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    budget = min(max(0, int(exact_budget)), len(cheap_scores))
    if budget == 0:
        return [], [], {"requested_budget": int(exact_budget), "selected_count": 0}

    selected_children, child_diag = select_suspicious_children(
        parent_sources,
        child_nodes,
        neural_scores,
        source_trees,
        mean_neural_edges,
        selector=selector,
        count=selected_children_per_parent,
    )
    parent_order = sorted(
        range(len(source_trees)),
        key=lambda index: (int(source_archive_ranks[index]), int(index)),
    )
    selected: list[int] = []
    labels: list[str] = []
    selected_set: set[int] = set()
    exhaustive_parent_count = 0
    truncated_parent_count = 0
    child_first_candidate_count = 0

    for parent_index in parent_order:
        chosen_children = selected_children.get(parent_index, [])
        group = np.flatnonzero(
            (parent_sources == parent_index)
            & np.isin(child_nodes, np.asarray(chosen_children, dtype=np.int64))
        )
        group = np.asarray(
            sorted((int(index) for index in group), key=lambda idx: (-float(cheap_scores[idx]), idx)),
            dtype=np.int64,
        )
        child_first_candidate_count += int(len(group))
        remaining = budget - len(selected)
        if len(group) <= remaining:
            exhaustive_parent_count += 1
            for index in group:
                selected.append(int(index))
                labels.append("child_first_exhaustive")
                selected_set.add(int(index))
        else:
            truncated_parent_count += 1
            # Do not pretend this source was exhaustively evaluated.  Use the
            # remaining slots in deterministic cheap-score order.
            for index in group[:remaining]:
                selected.append(int(index))
                labels.append("child_first_truncated")
                selected_set.add(int(index))
            break

    if len(selected) < budget:
        for index in _top_indices_fast(cheap_scores, len(cheap_scores)):
            if int(index) in selected_set:
                continue
            selected.append(int(index))
            labels.append("global_cheap_fill")
            selected_set.add(int(index))
            if len(selected) >= budget:
                break

    counts = _count_labels(labels)
    return selected, labels, {
        "requested_budget": int(exact_budget),
        "selected_count": int(len(selected)),
        "child_first_candidate_count": int(child_first_candidate_count),
        "exhaustive_parent_count": int(exhaustive_parent_count),
        "truncated_parent_count": int(truncated_parent_count),
        "selection_source_counts": counts,
        "child_selection": child_diag,
    }


def local_topk_for_archive_rank(
    archive_rank: int,
    cutoffs: Sequence[int],
    topk: Sequence[int],
) -> int:
    for cutoff, value in zip(cutoffs, topk):
        if int(archive_rank) <= int(cutoff):
            return int(value)
    return int(topk[-1])


def select_rank_banded_frontier_indices(
    parent_sources: Array,
    source_archive_ranks: Array,
    isa_scores: Array,
    *,
    width: int,
    rank_cutoffs: Sequence[int],
    local_topk: Sequence[int],
) -> tuple[list[int], list[str], dict]:
    """Protect local ISA branches by root source archive rank."""
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    isa_scores = np.asarray(isa_scores, dtype=np.float64)
    width = min(max(0, int(width)), len(isa_scores))
    if width == 0:
        return [], [], {"requested_width": int(width), "selected_count": 0}

    protected: list[tuple[int, int, int, int]] = []
    per_parent: dict[int, list[int]] = {}
    for index, parent in enumerate(parent_sources):
        per_parent.setdefault(int(parent), []).append(int(index))
    for parent, indices in per_parent.items():
        rank = int(source_archive_ranks[parent])
        keep = local_topk_for_archive_rank(rank, rank_cutoffs, local_topk)
        ordered = sorted(indices, key=lambda idx: (-float(isa_scores[idx]), idx))
        for local_rank, index in enumerate(ordered[:keep], start=1):
            protected.append((rank, local_rank, index, keep))
    protected.sort(key=lambda row: (row[1], row[0], -float(isa_scores[row[2]]), row[2]))

    selected: list[int] = []
    labels: list[str] = []
    selected_set: set[int] = set()
    for _, _, index, keep in protected:
        if index in selected_set or len(selected) >= width:
            continue
        selected.append(index)
        labels.append(f"source_local_top{keep}")
        selected_set.add(index)
    protected_count = len(selected)
    for index in _top_indices_fast(isa_scores, len(isa_scores)):
        if len(selected) >= width:
            break
        if int(index) in selected_set:
            continue
        selected.append(int(index))
        labels.append("global_isa_fill")
        selected_set.add(int(index))
        if len(selected) >= width:
            break
    return selected, labels, {
        "requested_width": int(width),
        "selected_count": int(len(selected)),
        "protected_candidate_count": int(len(protected)),
        "protected_selected_count": int(protected_count),
        "global_fill_count": int(len(selected) - protected_count),
        "selection_source_counts": _count_labels(labels),
        "rank_cutoffs": [int(value) for value in rank_cutoffs],
        "local_topk": [int(value) for value in local_topk],
    }


def _archive_rank_map(
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
) -> dict[bytes, int]:
    unique = list(_unique_tree_map(np.asarray(smc_archive, dtype=np.int64)).values())
    if not unique:
        return {}
    scores = np.asarray(likelihood_oracle.score_many(unique), dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    return {
        compact_tree_key(unique[int(index)]): int(rank)
        for rank, index in enumerate(order, start=1)
    }


def select_child_first_initial_frontier(
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
    config: ChildFirstSearchConfig,
) -> tuple[list[Array], list[str], list[int], dict]:
    compatibility = LayeredSearchConfig(
        archive_top_seeds=config.archive_top_seeds,
        archive_diversity_seeds=config.archive_diversity_seeds,
        diversity_pool_width=config.diversity_pool_width,
        initial_frontier_width=config.initial_frontier_width,
        layer_generated_budgets=config.layer_generated_budgets,
        layer_prescreen_widths=config.layer_generated_budgets,
        layer_exact_budgets=config.layer_exact_budgets,
        layer_frontier_widths=config.layer_frontier_widths,
        prescreen_diversity_fraction=0.0,
        exact_diversity_fraction=0.0,
        frontier_diversity_fraction=0.0,
        neural_weight=config.neural_weight,
        containment_weight=config.containment_weight,
        depth_penalty=config.depth_penalty,
    )
    trees, sources, diagnostics = select_layered_initial_frontier(
        smc_archive, likelihood_oracle, compatibility
    )
    rank_map = _archive_rank_map(smc_archive, likelihood_oracle)
    ranks = [int(rank_map[compact_tree_key(tree)]) for tree in trees]
    diagnostics = dict(diagnostics)
    diagnostics["selected_archive_rank_min"] = min(ranks) if ranks else None
    diagnostics["selected_archive_rank_max"] = max(ranks) if ranks else None
    return trees, sources, ranks, diagnostics


def _budget_records_in_order(
    records: list[dict], *, max_width: int, attempt_budget: int
) -> tuple[list[dict], dict]:
    selected: list[dict] = []
    attempts = 0
    skipped = 0
    for record in records:
        if len(selected) >= int(max_width):
            break
        degree = int(record.get("degree", reattachment_degree(record["tree"])))
        if attempts + degree > int(attempt_budget):
            skipped += 1
            continue
        item = dict(record)
        item["degree"] = degree
        selected.append(item)
        attempts += degree
    return selected, {
        "requested_width": int(max_width),
        "selected_width": int(len(selected)),
        "planned_generated_attempts": int(attempts),
        "attempt_budget": int(attempt_budget),
        "budget_skipped_count": int(skipped),
        "selected_source_counts": _count_sources(selected),
    }


def run_child_first_layered_search(
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    neural_edge_scores: Sequence[Array] | Array,
    config: ChildFirstSearchConfig,
    *,
    truth: Array | None = None,
) -> ChildFirstSearchResult:
    """Run truth-independent child-first exhaustive-parent layered search."""
    started = perf_counter()
    exact_start = int(likelihood_oracle.calls)
    archive_map = _unique_tree_map(np.asarray(smc_archive, dtype=np.int64))
    base_keys = set(archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else compact_tree_key(truth_arr)
    base_hit = bool(truth_key is not None and truth_key in base_keys)

    initial_trees, initial_sources, initial_ranks, seed_diag = (
        select_child_first_initial_frontier(list(archive_map.values()), likelihood_oracle, config)
    )
    frontier_records = [
        {
            "tree": np.asarray(tree, dtype=np.int64).copy(),
            "source": str(source),
            "degree": reattachment_degree(tree),
            "root_archive_rank": int(rank),
        }
        for tree, source, rank in zip(initial_trees, initial_sources, initial_ranks)
    ]
    mean_neural_edges = _mean_neural_edges(neural_edge_scores)
    containment_edges = (
        _containment_edge_scores(likelihood_oracle.G)
        if isinstance(likelihood_oracle, ISALikelihoodOracle)
        else None
    )

    generated_depth_by_key: dict[bytes, int] = {}
    exact_depth_by_key: dict[bytes, int] = {}
    exact_source_by_key: dict[bytes, str] = {}
    selected_frontier_depth_by_key: dict[bytes, int] = {
        compact_tree_key(record["tree"]): 0 for record in frontier_records
    }
    frontier_source_by_key: dict[bytes, str] = {
        compact_tree_key(record["tree"]): str(record["source"])
        for record in frontier_records
    }
    expanded_frontier_depth_by_key: dict[bytes, int] = {}
    retained: list[Array] | None = [] if config.retain_generated_trees else None

    history: list[dict] = []
    truth_hit = base_hit
    truth_first_hit_depth: int | None = 0 if base_hit else None
    minimum_generated_distance: int | None = None
    distance_one_generated = 0
    distance_one_exact = 0
    distance_one_selected = 0
    distance_one_expanded = 0
    truth_generated_from_distance_one = False
    total_generated_attempts = 0
    total_generated_unique = 0
    total_exact_selected = 0

    for layer_index in range(config.max_search_depth):
        depth = layer_index + 1
        generated_budget = int(config.layer_generated_budgets[layer_index])
        frontier_width_requested = int(config.layer_frontier_widths[layer_index])
        for record in frontier_records:
            key = compact_tree_key(record["tree"])
            if key in expanded_frontier_depth_by_key:
                raise RuntimeError("frontier tree selected more than once")
            expanded_frontier_depth_by_key[key] = depth - 1
        if truth_arr is not None:
            distance_one_expanded += sum(
                parent_distance(record["tree"], truth_arr) == 1
                for record in frontier_records
            )

        n = len(frontier_records[0]["tree"]) if frontier_records else (
            len(next(iter(archive_map.values()))) if archive_map else 0
        )
        dtype = _compact_storage_dtype(n)
        tree_buffer = np.empty((generated_budget, n), dtype=dtype)
        child_buffer = np.empty(generated_budget, dtype=np.int16)
        old_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        new_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        parent_source_buffer = np.empty(generated_budget, dtype=np.int32)

        planned_attempts = sum(int(record["degree"]) for record in frontier_records)
        if planned_attempts > generated_budget:
            raise RuntimeError("frontier budget planning failed")

        layer_attempts = 0
        layer_unique = 0
        truth_hit_this_layer = False
        d1_generated_layer = 0
        d1_exact_layer = 0
        d1_selected_layer = 0
        truth_from_d1_layer = False

        for parent_index, record in enumerate(frontier_records):
            tree = np.asarray(record["tree"], dtype=np.int64)
            parent_is_d1 = bool(
                truth_arr is not None and parent_distance(tree, truth_arr) == 1
            )
            for neighbour, child, old_parent, new_parent in reattachment_neighbors(
                tree, with_move=True
            ):
                layer_attempts += 1
                total_generated_attempts += 1
                key = compact_tree_key(neighbour)
                if key in base_keys or key in generated_depth_by_key:
                    if parent_is_d1 and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                    continue
                if layer_unique >= generated_budget:
                    raise RuntimeError("unique candidates exceeded generated budget")
                generated_depth_by_key[key] = depth
                tree_buffer[layer_unique] = np.asarray(neighbour, dtype=dtype)
                child_buffer[layer_unique] = int(child)
                old_parent_buffer[layer_unique] = int(old_parent)
                new_parent_buffer[layer_unique] = int(new_parent)
                parent_source_buffer[layer_unique] = int(parent_index)
                if retained is not None:
                    retained.append(np.asarray(neighbour, dtype=np.int64).copy())
                if truth_arr is not None:
                    distance = parent_distance(neighbour, truth_arr)
                    if minimum_generated_distance is None or distance < minimum_generated_distance:
                        minimum_generated_distance = int(distance)
                    if distance == 1:
                        distance_one_generated += 1
                        d1_generated_layer += 1
                    if truth_key is not None and key == truth_key:
                        truth_hit = True
                        truth_hit_this_layer = True
                        if truth_first_hit_depth is None:
                            truth_first_hit_depth = depth
                    if parent_is_d1 and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                layer_unique += 1
                total_generated_unique += 1

        trees = tree_buffer[:layer_unique]
        child_nodes = child_buffer[:layer_unique]
        old_parents = old_parent_buffer[:layer_unique]
        new_parents = new_parent_buffer[:layer_unique]
        parent_sources = parent_source_buffer[:layer_unique]
        source_trees = [np.asarray(record["tree"], dtype=np.int64) for record in frontier_records]
        source_archive_ranks = np.asarray(
            [int(record["root_archive_rank"]) for record in frontier_records],
            dtype=np.int64,
        )

        if layer_unique:
            neural_scores = np.asarray(log_q_function(trees), dtype=np.float64)
            containment_scores = (
                np.zeros(layer_unique, dtype=np.float64)
                if containment_edges is None
                else _tree_containment_scores(trees, containment_edges)
            )
            cheap_scores = (
                config.neural_weight * neural_scores
                + config.containment_weight * containment_scores
                - config.depth_penalty * depth
            )
        else:
            neural_scores = np.empty(0, dtype=np.float64)
            containment_scores = np.empty(0, dtype=np.float64)
            cheap_scores = np.empty(0, dtype=np.float64)

        exact_indices, exact_sources, exact_diag = select_child_first_exact_indices(
            parent_sources,
            child_nodes,
            cheap_scores,
            neural_scores,
            source_trees,
            source_archive_ranks,
            mean_neural_edges,
            exact_budget=int(config.layer_exact_budgets[layer_index]),
            selector=config.child_selector,
            selected_children_per_parent=config.selected_children_per_parent,
        )
        exact_array = np.asarray(exact_indices, dtype=np.int64)
        exact_trees = trees[exact_array] if len(exact_array) else np.empty((0, n), dtype=dtype)
        isa_scores = (
            np.asarray(likelihood_oracle.score_many(exact_trees), dtype=np.float64)
            if len(exact_trees)
            else np.empty(0, dtype=np.float64)
        )
        total_exact_selected += len(exact_indices)
        for local_index, global_index in enumerate(exact_indices):
            key = compact_tree_key(trees[global_index])
            exact_depth_by_key[key] = depth
            exact_source_by_key[key] = str(exact_sources[local_index])
            if truth_arr is not None and parent_distance(trees[global_index], truth_arr) == 1:
                distance_one_exact += 1
                d1_exact_layer += 1

        next_records: list[dict] = []
        frontier_diag = {"requested_width": 0, "selected_count": 0}
        budget_diag = {
            "requested_width": 0,
            "selected_width": 0,
            "planned_generated_attempts": 0,
            "attempt_budget": 0,
            "budget_skipped_count": 0,
            "selected_source_counts": {},
        }
        if frontier_width_requested > 0 and exact_indices:
            exact_parent_sources = parent_sources[exact_array]
            exact_source_ranks = source_archive_ranks[exact_parent_sources]
            exact_neural = neural_scores[exact_array]
            exact_containment = containment_scores[exact_array]
            frontier_scores = _frontier_score(
                isa_scores,
                exact_neural,
                exact_containment,
                depth,
                LayeredSearchConfig(
                    archive_top_seeds=0,
                    archive_diversity_seeds=0,
                    diversity_pool_width=0,
                    initial_frontier_width=0,
                    layer_generated_budgets=(1,),
                    layer_prescreen_widths=(1,),
                    layer_exact_budgets=(1,),
                    layer_frontier_widths=(0,),
                    neural_weight=config.neural_weight,
                    containment_weight=config.containment_weight,
                    depth_penalty=config.depth_penalty,
                ),
            )
            selected_local, selected_labels, frontier_diag = (
                select_rank_banded_frontier_indices(
                    exact_parent_sources,
                    source_archive_ranks,
                    isa_scores,
                    width=min(frontier_width_requested, len(exact_indices)),
                    rank_cutoffs=config.frontier_rank_cutoffs,
                    local_topk=config.frontier_local_topk,
                )
            )
            ordered_records: list[dict] = []
            for local_index, label in zip(selected_local, selected_labels):
                global_index = int(exact_indices[local_index])
                parent_index = int(parent_sources[global_index])
                tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                ordered_records.append({
                    "tree": tree,
                    "source": str(label),
                    "score": float(frontier_scores[local_index]),
                    "degree": reattachment_degree(tree),
                    "child": int(child_nodes[global_index]),
                    "old_parent": int(old_parents[global_index]),
                    "new_parent": int(new_parents[global_index]),
                    "parent_source_index": parent_index,
                    "root_archive_rank": int(source_archive_ranks[parent_index]),
                })
            next_budget = int(config.layer_generated_budgets[layer_index + 1])
            next_records, budget_diag = _budget_records_in_order(
                ordered_records,
                max_width=frontier_width_requested,
                attempt_budget=next_budget,
            )
            for record in next_records:
                key = compact_tree_key(record["tree"])
                selected_frontier_depth_by_key[key] = depth
                frontier_source_by_key[key] = str(record["source"])
                if truth_arr is not None and parent_distance(record["tree"], truth_arr) == 1:
                    distance_one_selected += 1
                    d1_selected_layer += 1

        history.append({
            "depth": int(depth),
            "input_frontier_count": int(len(frontier_records)),
            "input_frontier_source_counts": _count_sources(frontier_records),
            "input_frontier_archive_rank_min": int(np.min(source_archive_ranks)) if len(source_archive_ranks) else None,
            "input_frontier_archive_rank_max": int(np.max(source_archive_ranks)) if len(source_archive_ranks) else None,
            "planned_generated_attempts": int(planned_attempts),
            "generated_attempts": int(layer_attempts),
            "generated_candidate_count": int(layer_unique),
            "exact_scored_count": int(len(exact_indices)),
            "exact_selection_source_counts": _count_labels(exact_sources),
            "exact_selection_diagnostics": exact_diag,
            "exact_parent_coverage": _parent_coverage_stats(parent_sources, exact_indices),
            "frontier_selection_diagnostics": frontier_diag,
            "next_frontier_count": int(len(next_records)),
            "next_frontier_budget_planning": budget_diag,
            "truth_hit": bool(truth_hit_this_layer) if truth_arr is not None else None,
            "oracle_distance_one_generated_count": int(d1_generated_layer) if truth_arr is not None else None,
            "oracle_distance_one_exact_scored_count": int(d1_exact_layer) if truth_arr is not None else None,
            "oracle_distance_one_selected_count": int(d1_selected_layer) if truth_arr is not None else None,
            "oracle_truth_generated_from_distance_one": bool(truth_from_d1_layer) if truth_arr is not None else None,
        })

        frontier_records = next_records
        if truth_hit and config.stop_on_truth:
            break
        if not frontier_records and depth < config.max_search_depth:
            break

    selected_counts: dict[str, int] = {}
    expanded_counts: dict[str, int] = {}
    unexpanded_counts: dict[str, int] = {}
    for depth in range(config.max_search_depth):
        selected_keys = {
            key for key, value in selected_frontier_depth_by_key.items() if value == depth
        }
        expanded_keys = {
            key for key, value in expanded_frontier_depth_by_key.items() if value == depth
        }
        selected_counts[str(depth)] = int(len(selected_keys))
        expanded_counts[str(depth)] = int(len(expanded_keys))
        unexpanded_counts[str(depth)] = int(len(selected_keys - expanded_keys))

    minimum_archive_distance = None
    if truth_arr is not None and archive_map:
        minimum_archive_distance = min(
            parent_distance(tree, truth_arr) for tree in archive_map.values()
        )
    minimum_union_distance = None
    if truth_arr is not None:
        candidates = [
            value for value in (minimum_archive_distance, minimum_generated_distance)
            if value is not None
        ]
        minimum_union_distance = min(candidates) if candidates else None

    diagnostics = {
        "config": asdict(config),
        "base_smc_candidate_count": int(len(archive_map)),
        "base_smc_truth_hit": bool(base_hit),
        "initial_frontier_diagnostics": seed_diag,
        "generated_candidate_count": int(total_generated_unique),
        "generated_attempts": int(total_generated_attempts),
        "candidate_union_count": int(len(archive_map) + total_generated_unique),
        "exact_selected_count": int(total_exact_selected),
        "exact_evaluations": int(likelihood_oracle.calls) - exact_start,
        "truth_hit": bool(truth_hit) if truth_arr is not None else None,
        "truth_first_hit_depth": truth_first_hit_depth,
        "truth_first_hit_source": (
            "smc" if base_hit else (
                None if truth_first_hit_depth is None else f"child_first_depth_{truth_first_hit_depth}"
            )
        ) if truth_arr is not None else None,
        "minimum_parent_distance_smc_archive": minimum_archive_distance,
        "minimum_parent_distance_generated": minimum_generated_distance,
        "minimum_parent_distance_union": minimum_union_distance,
        "oracle_distance_one_generated_count": int(distance_one_generated) if truth_arr is not None else None,
        "oracle_distance_one_exact_scored_count": int(distance_one_exact) if truth_arr is not None else None,
        "oracle_distance_one_selected_count": int(distance_one_selected) if truth_arr is not None else None,
        "oracle_distance_one_expanded_count": int(distance_one_expanded) if truth_arr is not None else None,
        "oracle_truth_generated_from_distance_one": bool(truth_generated_from_distance_one) if truth_arr is not None else None,
        "selected_frontier_count_by_depth": selected_counts,
        "expanded_frontier_count_by_depth": expanded_counts,
        "unexpanded_selected_frontier_count_by_depth": unexpanded_counts,
        "frontier_expansion_invariant_holds": bool(
            all(value == 0 for value in unexpanded_counts.values())
        ),
        "termination_reason": (
            "truth_hit_stop" if truth_hit and config.stop_on_truth
            else "frontier_exhausted" if not frontier_records and len(history) < config.max_search_depth
            else f"completed_depth_{len(history)}"
        ),
        "retained_generated_trees": bool(config.retain_generated_trees),
        "seconds": float(perf_counter() - started),
    }
    audit_state = {
        "generated_depth_by_key": generated_depth_by_key,
        "exact_depth_by_key": exact_depth_by_key,
        "exact_source_by_key": exact_source_by_key,
        "selected_frontier_depth_by_key": selected_frontier_depth_by_key,
        "frontier_source_by_key": frontier_source_by_key,
        "expanded_frontier_depth_by_key": expanded_frontier_depth_by_key,
    }
    return ChildFirstSearchResult(
        initial_frontier_trees=initial_trees,
        initial_frontier_sources=initial_sources,
        retained_generated_trees=retained,
        history=history,
        diagnostics=diagnostics,
        audit_state=audit_state,
    )
