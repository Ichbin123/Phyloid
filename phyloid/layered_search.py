"""Layered global-frontier search and truth-only legal-distance diagnostics.

This module replaces the mixed-depth, per-parent best-first allocator used in
v0.3.3.  Search decisions are made layer by layer:

1. expand every tree in the current frontier exactly once;
2. deduplicate all generated neighbours globally;
3. allocate cheap prescreen and exact ISA budgets across the whole layer;
4. select the next frontier with independent score and edge-diversity quotas;
5. budget-limit the next frontier *before* expansion, using its exact legal
   reattachment degree, so selected frontiers are never left unexpanded.

Truth-aware A* and path-rank diagnostics are deliberately separated from the
search.  They are intended only for synthetic diagnostics and cannot alter
seed selection, exact-score allocation, frontier selection, or stopping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import math
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np

from .anytime_search import (
    _containment_edge_scores,
    _tree_containment_scores,
    compact_tree_key,
    parent_distance,
    structural_signature,
)
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .trees import children, reattachment_neighbors


Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


@dataclass(frozen=True)
class LayeredSearchConfig:
    """Configuration for truth-independent layered global-frontier search."""

    archive_top_seeds: int = 5000
    archive_diversity_seeds: int = 1000
    diversity_pool_width: int = 15000
    initial_frontier_width: int = 6000

    # One value per generated depth.  The defaults enforce a total hard budget
    # of one million attempted neighbours over two layers.
    layer_generated_budgets: tuple[int, ...] = (400_000, 600_000)
    layer_prescreen_widths: tuple[int, ...] = (100_000, 100_000)
    layer_exact_budgets: tuple[int, ...] = (25_000, 25_000)
    # Frontier selected *after* each layer.  Final-layer width must be zero.
    layer_frontier_widths: tuple[int, ...] = (6000, 0)

    prescreen_diversity_fraction: float = 0.25
    exact_diversity_fraction: float = 0.25
    frontier_diversity_fraction: float = 0.25

    neural_weight: float = 1.0
    containment_weight: float = 10.0
    depth_penalty: float = 0.5

    retain_generated_trees: bool = False
    stop_on_truth: bool = False

    def __post_init__(self) -> None:
        lengths = {
            len(self.layer_generated_budgets),
            len(self.layer_prescreen_widths),
            len(self.layer_exact_budgets),
            len(self.layer_frontier_widths),
        }
        if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
            raise ValueError("all layer budget tuples must have the same positive length")
        if self.layer_frontier_widths[-1] != 0:
            raise ValueError("the final layer frontier width must be zero")
        for name in (
            "archive_top_seeds",
            "archive_diversity_seeds",
            "diversity_pool_width",
            "initial_frontier_width",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in (
            "layer_generated_budgets",
            "layer_prescreen_widths",
            "layer_exact_budgets",
            "layer_frontier_widths",
        ):
            if any(int(value) < 0 for value in getattr(self, name)):
                raise ValueError(f"{name} cannot contain negative values")
        for name in (
            "prescreen_diversity_fraction",
            "exact_diversity_fraction",
            "frontier_diversity_fraction",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")

    @property
    def max_search_depth(self) -> int:
        return len(self.layer_generated_budgets)


@dataclass
class LayeredSearchResult:
    """Result of :func:`run_layered_global_frontier_search`."""

    initial_frontier_trees: list[Array]
    initial_frontier_sources: list[str]
    retained_generated_trees: list[Array] | None
    history: list[dict]
    diagnostics: dict
    # Internal truth-free key sets used only to annotate an oracle path after
    # the search has completed.  They are never serialized by default.
    audit_state: dict

    def to_summary_dict(self) -> dict:
        return {
            "initial_frontier_count": int(len(self.initial_frontier_trees)),
            "history": self.history,
            "diagnostics": self.diagnostics,
        }


@dataclass
class OracleLegalDistanceResult:
    """Truth-only bounded multi-source A* result."""

    found: bool
    distance: int | None
    path: list[Array]
    moves: list[dict]
    diagnostics: dict

    def to_summary_dict(self) -> dict:
        return {
            "found": bool(self.found),
            "distance": self.distance,
            "path": [[int(value) for value in tree] for tree in self.path],
            "moves": self.moves,
            "diagnostics": self.diagnostics,
        }


def _unique_tree_map(trees: Iterable[Array]) -> dict[bytes, Array]:
    output: dict[bytes, Array] = {}
    for tree in trees:
        arr = np.asarray(tree, dtype=np.int64)
        output.setdefault(compact_tree_key(arr), arr.copy())
    return output


def reattachment_degree(parent: Array) -> int:
    """Return the exact number of legal single-node reattachments."""
    arr = np.asarray(parent, dtype=np.int64)
    n = len(arr)
    child_lists = children(arr)
    subtree_sizes = np.ones(n + 1, dtype=np.int64)

    def visit(node: int) -> int:
        total = 1
        for child in child_lists[node]:
            total += visit(int(child))
        if node < n:
            subtree_sizes[node] = total
        return total

    visit(n)
    return int(sum(n - int(subtree_sizes[node]) for node in range(n)))


def _top_indices_fast(values: Array, count: int) -> list[int]:
    scores = np.asarray(values, dtype=np.float64)
    count = min(max(0, int(count)), len(scores))
    if count == 0:
        return []
    if count == len(scores):
        candidates = np.arange(len(scores), dtype=np.int64)
    else:
        candidates = np.argpartition(-scores, count - 1)[:count]
    order = np.lexsort((candidates, -scores[candidates]))
    return [int(value) for value in candidates[order]]


def _structurally_diverse_indices(
    trees: Sequence[Array],
    scores: Array,
    count: int,
    *,
    excluded: set[int] | None = None,
) -> list[int]:
    count = min(max(0, int(count)), len(trees))
    excluded = set() if excluded is None else set(excluded)
    if count == 0:
        return []
    buckets: dict[tuple, list[int]] = {}
    for index, tree in enumerate(trees):
        if index in excluded:
            continue
        buckets.setdefault(structural_signature(tree), []).append(index)
    for indices in buckets.values():
        indices.sort(key=lambda idx: (-float(scores[idx]), idx))
    order = sorted(
        buckets,
        key=lambda signature: (-float(scores[buckets[signature][0]]), signature),
    )
    offsets = {signature: 0 for signature in order}
    selected: list[int] = []
    while len(selected) < count:
        progressed = False
        for signature in order:
            offset = offsets[signature]
            if offset >= len(buckets[signature]):
                continue
            selected.append(int(buckets[signature][offset]))
            offsets[signature] = offset + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def _edge_quota_diverse_indices(
    child_nodes: Array,
    new_parents: Array,
    scores: Array,
    count: int,
    *,
    excluded: set[int] | None = None,
) -> list[int]:
    """Select high-scoring candidates with a cap per moved-edge bucket."""
    scores = np.asarray(scores, dtype=np.float64)
    count = min(max(0, int(count)), len(scores))
    excluded = set() if excluded is None else set(excluded)
    if count == 0:
        return []
    n_parent_values = int(np.max(new_parents)) + 1 if len(new_parents) else 1
    codes = np.asarray(child_nodes, dtype=np.int64) * n_parent_values + np.asarray(
        new_parents, dtype=np.int64
    )
    available_codes = sorted({int(code) for idx, code in enumerate(codes) if idx not in excluded})
    if not available_codes:
        return []
    cap = max(1, int(math.ceil(count / len(available_codes))))
    bucket_counts: dict[int, int] = {code: 0 for code in available_codes}
    selected: list[int] = []
    order = np.argsort(-scores, kind="stable")
    for raw_index in order:
        index = int(raw_index)
        if index in excluded:
            continue
        code = int(codes[index])
        if bucket_counts.get(code, 0) >= cap:
            continue
        selected.append(index)
        bucket_counts[code] = bucket_counts.get(code, 0) + 1
        if len(selected) >= count:
            return selected
    # Fill any residual quota in global score order.
    selected_set = set(selected) | excluded
    for raw_index in order:
        index = int(raw_index)
        if index in selected_set:
            continue
        selected.append(index)
        selected_set.add(index)
        if len(selected) >= count:
            break
    return selected


def _select_top_and_diverse(
    child_nodes: Array,
    new_parents: Array,
    scores: Array,
    width: int,
    diversity_fraction: float,
) -> tuple[list[int], list[str]]:
    width = min(max(0, int(width)), len(scores))
    if width == 0:
        return [], []
    diverse_target = min(width, int(round(width * float(diversity_fraction))))
    top_target = width - diverse_target
    top = _top_indices_fast(scores, top_target)
    top_set = set(top)
    diverse = _edge_quota_diverse_indices(
        child_nodes,
        new_parents,
        scores,
        diverse_target,
        excluded=top_set,
    )
    selected = list(top) + list(diverse)
    sources = ["score_top"] * len(top) + ["edge_diversity"] * len(diverse)
    selected_set = set(selected)
    if len(selected) < width:
        for index in _top_indices_fast(scores, len(scores)):
            if index in selected_set:
                continue
            selected.append(index)
            sources.append("score_fill")
            selected_set.add(index)
            if len(selected) >= width:
                break
    return selected, sources


def _interleave_source_records(
    records_by_source: dict[str, list[dict]],
    targets: dict[str, int],
) -> list[dict]:
    """Deterministically interleave pools while preserving target proportions."""
    positions = {source: 0 for source in records_by_source}
    selected_counts = {source: 0 for source in records_by_source}
    output: list[dict] = []
    while True:
        available = [
            source
            for source, records in records_by_source.items()
            if positions[source] < len(records)
            and selected_counts[source] < max(0, int(targets.get(source, 0)))
        ]
        if not available:
            break
        source = min(
            available,
            key=lambda item: (
                selected_counts[item] / max(1, int(targets.get(item, 0))),
                item,
            ),
        )
        output.append(records_by_source[source][positions[source]])
        positions[source] += 1
        selected_counts[source] += 1
    return output


def _budget_frontier_records(
    records_by_source: dict[str, list[dict]],
    targets: dict[str, int],
    *,
    max_width: int,
    attempt_budget: int,
) -> tuple[list[dict], dict]:
    ordered = _interleave_source_records(records_by_source, targets)
    selected: list[dict] = []
    attempts = 0
    skipped = 0
    for record in ordered:
        if len(selected) >= max(0, int(max_width)):
            break
        degree = int(record.get("degree", reattachment_degree(record["tree"])))
        if attempts + degree > int(attempt_budget):
            skipped += 1
            continue
        item = dict(record)
        item["degree"] = degree
        selected.append(item)
        attempts += degree
    source_counts: dict[str, int] = {}
    for record in selected:
        source = str(record["source"])
        source_counts[source] = source_counts.get(source, 0) + 1
    return selected, {
        "requested_width": int(max_width),
        "selected_width": int(len(selected)),
        "planned_generated_attempts": int(attempts),
        "attempt_budget": int(attempt_budget),
        "budget_skipped_count": int(skipped),
        "selected_source_counts": source_counts,
    }


def select_layered_initial_frontier(
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
    config: LayeredSearchConfig,
) -> tuple[list[Array], list[str], dict]:
    """Select archive-only top and non-overlapping structural-diversity seeds."""
    archive_unique = list(_unique_tree_map(np.asarray(smc_archive, dtype=np.int64)).values())
    if not archive_unique:
        return [], [], {
            "smc_archive_unique_count": 0,
            "selected_seed_count": 0,
            "selected_seed_source_counts": {},
        }
    scores = np.asarray(likelihood_oracle.score_many(archive_unique), dtype=np.float64)
    top_indices = _top_indices_fast(scores, config.archive_top_seeds)
    top_set = set(top_indices)
    pool_indices = _top_indices_fast(
        scores,
        min(config.diversity_pool_width, len(archive_unique)),
    )
    pool_trees = [archive_unique[index] for index in pool_indices]
    pool_scores = scores[pool_indices]
    pool_excluded = {
        local_index
        for local_index, global_index in enumerate(pool_indices)
        if global_index in top_set
    }
    diverse_local = _structurally_diverse_indices(
        pool_trees,
        pool_scores,
        config.archive_diversity_seeds,
        excluded=pool_excluded,
    )
    diverse_indices = [pool_indices[index] for index in diverse_local]

    top_records = [
        {
            "tree": archive_unique[index],
            "source": "archive_top",
            "score": float(scores[index]),
            "rank": rank,
            "degree": reattachment_degree(archive_unique[index]),
        }
        for rank, index in enumerate(top_indices, start=1)
    ]
    diverse_records = [
        {
            "tree": archive_unique[index],
            "source": "archive_diversity",
            "score": float(scores[index]),
            "rank": int(np.count_nonzero(scores > scores[index]) + 1),
            "degree": reattachment_degree(archive_unique[index]),
        }
        for index in diverse_indices
    ]
    selected, budget_diag = _budget_frontier_records(
        {
            "archive_top": top_records,
            "archive_diversity": diverse_records,
        },
        {
            "archive_top": config.archive_top_seeds,
            "archive_diversity": config.archive_diversity_seeds,
        },
        max_width=config.initial_frontier_width,
        attempt_budget=config.layer_generated_budgets[0],
    )
    trees = [np.asarray(record["tree"], dtype=np.int64).copy() for record in selected]
    sources = [str(record["source"]) for record in selected]
    diagnostics = {
        "smc_archive_unique_count": int(len(archive_unique)),
        "archive_top_requested": int(config.archive_top_seeds),
        "archive_top_available": int(len(top_records)),
        "archive_diversity_requested": int(config.archive_diversity_seeds),
        "archive_diversity_available_nonoverlap": int(len(diverse_records)),
        "selected_seed_count": int(len(trees)),
        "selected_seed_source_counts": budget_diag["selected_source_counts"],
        "budget_planning": budget_diag,
    }
    return trees, sources, diagnostics


def _compact_storage_dtype(n: int) -> np.dtype:
    return np.dtype(np.int16 if n <= np.iinfo(np.int16).max - 1 else np.int32)


def _frontier_score(
    isa_scores: Array,
    neural_scores: Array,
    containment_scores: Array,
    depth: int,
    config: LayeredSearchConfig,
) -> Array:
    return (
        np.asarray(isa_scores, dtype=np.float64)
        + config.neural_weight * np.asarray(neural_scores, dtype=np.float64)
        + config.containment_weight * np.asarray(containment_scores, dtype=np.float64)
        - config.depth_penalty * int(depth)
    )


def run_layered_global_frontier_search(
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    config: LayeredSearchConfig,
    *,
    truth: Array | None = None,
) -> LayeredSearchResult:
    """Run layer-wise global candidate search under hard planned budgets.

    ``truth`` is used only for diagnostics and optional smoke-test stopping.
    With the default ``stop_on_truth=False``, it cannot affect any search
    decision or generated candidate set.
    """
    started = perf_counter()
    exact_start = int(likelihood_oracle.calls)
    archive_map = _unique_tree_map(np.asarray(smc_archive, dtype=np.int64))
    base_keys = set(archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else compact_tree_key(truth_arr)
    base_hit = bool(truth_key is not None and truth_key in base_keys)

    initial_trees, initial_sources, seed_diag = select_layered_initial_frontier(
        list(archive_map.values()), likelihood_oracle, config
    )
    frontier_records = [
        {
            "tree": tree,
            "source": source,
            "degree": reattachment_degree(tree),
        }
        for tree, source in zip(initial_trees, initial_sources)
    ]

    containment_edges = None
    if isinstance(likelihood_oracle, ISALikelihoodOracle):
        containment_edges = _containment_edge_scores(likelihood_oracle.G)

    generated_depth_by_key: dict[bytes, int] = {}
    exact_depth_by_key: dict[bytes, int] = {}
    selected_frontier_depth_by_key: dict[bytes, int] = {
        compact_tree_key(record["tree"]): 0 for record in frontier_records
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
        frontier_keys = [compact_tree_key(record["tree"]) for record in frontier_records]

        # Every selected frontier tree is expanded exactly once.
        for key in frontier_keys:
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
        storage_dtype = _compact_storage_dtype(n)
        tree_buffer = np.empty((generated_budget, n), dtype=storage_dtype)
        child_buffer = np.empty(generated_budget, dtype=np.int16)
        old_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        new_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        parent_source_buffer = np.empty(generated_budget, dtype=np.int32)

        layer_attempts = 0
        layer_unique = 0
        truth_hit_this_layer = False
        distance_one_generated_layer = 0
        truth_from_d1_layer = False

        planned_attempts = sum(int(record["degree"]) for record in frontier_records)
        if planned_attempts > generated_budget:
            raise RuntimeError(
                "frontier budget planning failed: planned attempts exceed layer budget"
            )

        for parent_index, record in enumerate(frontier_records):
            tree = np.asarray(record["tree"], dtype=np.int64)
            parent_is_distance_one = bool(
                truth_arr is not None and parent_distance(tree, truth_arr) == 1
            )
            for neighbour, child, old_parent, new_parent in reattachment_neighbors(
                tree, with_move=True
            ):
                layer_attempts += 1
                total_generated_attempts += 1
                key = compact_tree_key(neighbour)
                if key in base_keys or key in generated_depth_by_key:
                    if parent_is_distance_one and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                    continue
                if layer_unique >= generated_budget:
                    raise RuntimeError("internal error: unique candidates exceeded planned budget")
                generated_depth_by_key[key] = depth
                tree_buffer[layer_unique] = np.asarray(neighbour, dtype=storage_dtype)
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
                        distance_one_generated_layer += 1
                    if truth_key is not None and key == truth_key:
                        truth_hit = True
                        truth_hit_this_layer = True
                        if truth_first_hit_depth is None:
                            truth_first_hit_depth = depth
                    if parent_is_distance_one and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                layer_unique += 1
                total_generated_unique += 1

        trees = tree_buffer[:layer_unique]
        child_nodes = child_buffer[:layer_unique]
        new_parents = new_parent_buffer[:layer_unique]
        old_parents = old_parent_buffer[:layer_unique]
        parent_sources = parent_source_buffer[:layer_unique]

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

        prescreen_width = min(
            int(config.layer_prescreen_widths[layer_index]), layer_unique
        )
        prescreen_indices, prescreen_sources = _select_top_and_diverse(
            child_nodes,
            new_parents,
            cheap_scores,
            prescreen_width,
            config.prescreen_diversity_fraction,
        )
        exact_width = min(
            int(config.layer_exact_budgets[layer_index]), len(prescreen_indices)
        )
        if prescreen_indices:
            prescreen_array = np.asarray(prescreen_indices, dtype=np.int64)
            local_indices, local_sources = _select_top_and_diverse(
                child_nodes[prescreen_array],
                new_parents[prescreen_array],
                cheap_scores[prescreen_array],
                exact_width,
                config.exact_diversity_fraction,
            )
            exact_indices = [int(prescreen_indices[index]) for index in local_indices]
            exact_sources = list(local_sources)
        else:
            exact_indices = []
            exact_sources = []

        exact_trees = trees[exact_indices] if exact_indices else np.empty((0, n), dtype=storage_dtype)
        isa_scores = (
            np.asarray(likelihood_oracle.score_many(exact_trees), dtype=np.float64)
            if len(exact_trees)
            else np.empty(0, dtype=np.float64)
        )
        total_exact_selected += len(exact_indices)
        distance_one_exact_layer = 0
        for index in exact_indices:
            key = compact_tree_key(trees[index])
            exact_depth_by_key[key] = depth
            if truth_arr is not None and parent_distance(trees[index], truth_arr) == 1:
                distance_one_exact += 1
                distance_one_exact_layer += 1

        next_frontier_records: list[dict] = []
        frontier_budget_diag = {
            "requested_width": 0,
            "selected_width": 0,
            "planned_generated_attempts": 0,
            "attempt_budget": 0,
            "budget_skipped_count": 0,
            "selected_source_counts": {},
        }
        distance_one_selected_layer = 0
        if frontier_width_requested > 0 and exact_indices:
            exact_indices_array = np.asarray(exact_indices, dtype=np.int64)
            scores_for_frontier = _frontier_score(
                isa_scores,
                neural_scores[exact_indices_array],
                containment_scores[exact_indices_array],
                depth,
                config,
            )
            selected_local, selected_sources = _select_top_and_diverse(
                child_nodes[exact_indices_array],
                new_parents[exact_indices_array],
                scores_for_frontier,
                min(frontier_width_requested, len(exact_indices)),
                config.frontier_diversity_fraction,
            )
            by_source: dict[str, list[dict]] = {
                "isa_top": [],
                "edge_diversity": [],
                "score_fill": [],
            }
            for local_index, source in zip(selected_local, selected_sources):
                global_index = int(exact_indices[local_index])
                normalized_source = (
                    "isa_top" if source == "score_top"
                    else "edge_diversity" if source == "edge_diversity"
                    else "score_fill"
                )
                tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                by_source[normalized_source].append({
                    "tree": tree,
                    "source": normalized_source,
                    "score": float(scores_for_frontier[local_index]),
                    "degree": reattachment_degree(tree),
                    "child": int(child_nodes[global_index]),
                    "old_parent": int(old_parents[global_index]),
                    "new_parent": int(new_parents[global_index]),
                    "parent_source_index": int(parent_sources[global_index]),
                })
            # Each source list is already score ordered because selection is.
            next_budget = int(config.layer_generated_budgets[layer_index + 1])
            top_target = int(round(frontier_width_requested * (1.0 - config.frontier_diversity_fraction)))
            diversity_target = frontier_width_requested - top_target
            next_frontier_records, frontier_budget_diag = _budget_frontier_records(
                by_source,
                {
                    "isa_top": top_target,
                    "edge_diversity": diversity_target,
                    "score_fill": frontier_width_requested,
                },
                max_width=frontier_width_requested,
                attempt_budget=next_budget,
            )
            for record in next_frontier_records:
                key = compact_tree_key(record["tree"])
                selected_frontier_depth_by_key[key] = depth
                if truth_arr is not None and parent_distance(record["tree"], truth_arr) == 1:
                    distance_one_selected += 1
                    distance_one_selected_layer += 1

        history.append({
            "depth": int(depth),
            "input_frontier_count": int(len(frontier_records)),
            "input_frontier_source_counts": _count_sources(frontier_records),
            "planned_generated_attempts": int(planned_attempts),
            "generated_attempts": int(layer_attempts),
            "generated_candidate_count": int(layer_unique),
            "prescreen_count": int(len(prescreen_indices)),
            "prescreen_source_counts": _count_labels(prescreen_sources),
            "exact_scored_count": int(len(exact_indices)),
            "exact_selection_source_counts": _count_labels(exact_sources),
            "next_frontier_count": int(len(next_frontier_records)),
            "next_frontier_budget_planning": frontier_budget_diag,
            "truth_hit": bool(truth_hit_this_layer) if truth_arr is not None else None,
            "oracle_distance_one_generated_count": (
                int(distance_one_generated_layer) if truth_arr is not None else None
            ),
            "oracle_distance_one_exact_scored_count": (
                int(distance_one_exact_layer) if truth_arr is not None else None
            ),
            "oracle_distance_one_selected_count": (
                int(distance_one_selected_layer) if truth_arr is not None else None
            ),
            "oracle_truth_generated_from_distance_one": (
                bool(truth_from_d1_layer) if truth_arr is not None else None
            ),
        })

        frontier_records = next_frontier_records
        if truth_hit and config.stop_on_truth:
            break
        if not frontier_records and depth < config.max_search_depth:
            break

    selected_counts_by_depth: dict[str, int] = {}
    expanded_counts_by_depth: dict[str, int] = {}
    unexpanded_counts_by_depth: dict[str, int] = {}
    for depth in range(config.max_search_depth):
        selected_keys = {
            key for key, value in selected_frontier_depth_by_key.items() if value == depth
        }
        expanded_keys = {
            key for key, value in expanded_frontier_depth_by_key.items() if value == depth
        }
        selected_counts_by_depth[str(depth)] = int(len(selected_keys))
        expanded_counts_by_depth[str(depth)] = int(len(expanded_keys))
        unexpanded_counts_by_depth[str(depth)] = int(len(selected_keys - expanded_keys))

    minimum_archive_distance = None
    if truth_arr is not None and archive_map:
        minimum_archive_distance = min(
            parent_distance(tree, truth_arr) for tree in archive_map.values()
        )
    minimum_union_distance = None
    if truth_arr is not None:
        values = [value for value in (minimum_archive_distance, minimum_generated_distance) if value is not None]
        minimum_union_distance = min(values) if values else None

    elapsed = perf_counter() - started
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
                None if truth_first_hit_depth is None else f"layered_depth_{truth_first_hit_depth}"
            )
        ) if truth_arr is not None else None,
        "minimum_parent_distance_smc_archive": minimum_archive_distance,
        "minimum_parent_distance_generated": minimum_generated_distance,
        "minimum_parent_distance_union": minimum_union_distance,
        "oracle_distance_one_generated_count": (
            int(distance_one_generated) if truth_arr is not None else None
        ),
        "oracle_distance_one_exact_scored_count": (
            int(distance_one_exact) if truth_arr is not None else None
        ),
        "oracle_distance_one_selected_count": (
            int(distance_one_selected) if truth_arr is not None else None
        ),
        "oracle_distance_one_expanded_count": (
            int(distance_one_expanded) if truth_arr is not None else None
        ),
        "oracle_truth_generated_from_distance_one": (
            bool(truth_generated_from_distance_one) if truth_arr is not None else None
        ),
        "selected_frontier_count_by_depth": selected_counts_by_depth,
        "expanded_frontier_count_by_depth": expanded_counts_by_depth,
        "unexpanded_selected_frontier_count_by_depth": unexpanded_counts_by_depth,
        "frontier_expansion_invariant_holds": bool(
            all(value == 0 for value in unexpanded_counts_by_depth.values())
        ),
        "termination_reason": (
            "truth_hit_stop" if truth_hit and config.stop_on_truth
            else "frontier_exhausted" if not frontier_records and len(history) < config.max_search_depth
            else f"completed_depth_{len(history)}"
        ),
        "retained_generated_trees": bool(config.retain_generated_trees),
        "seconds": float(elapsed),
    }
    audit_state = {
        "generated_depth_by_key": generated_depth_by_key,
        "exact_depth_by_key": exact_depth_by_key,
        "selected_frontier_depth_by_key": selected_frontier_depth_by_key,
        "expanded_frontier_depth_by_key": expanded_frontier_depth_by_key,
    }
    return LayeredSearchResult(
        initial_frontier_trees=initial_trees,
        initial_frontier_sources=initial_sources,
        retained_generated_trees=retained,
        history=history,
        diagnostics=diagnostics,
        audit_state=audit_state,
    )


def _count_sources(records: Sequence[dict]) -> dict[str, int]:
    output: dict[str, int] = {}
    for record in records:
        source = str(record.get("source", "unknown"))
        output[source] = output.get(source, 0) + 1
    return output


def _count_labels(labels: Sequence[str]) -> dict[str, int]:
    output: dict[str, int] = {}
    for label in labels:
        output[str(label)] = output.get(str(label), 0) + 1
    return output


def bounded_multisource_legal_astar(
    seeds: Sequence[Array] | Array,
    truth: Array,
    *,
    max_depth: int = 3,
    max_states: int = 2_000_000,
) -> OracleLegalDistanceResult:
    """Find the exact shortest legal reattachment path within ``max_depth``.

    Parent-vector Hamming distance is an admissible and consistent heuristic:
    a legal reattachment changes exactly one parent entry.  This is an oracle
    diagnostic; the truth explicitly guides pruning and stopping.
    """
    started = perf_counter()
    truth_arr = np.asarray(truth, dtype=np.int64)
    truth_key = compact_tree_key(truth_arr)
    seed_map = _unique_tree_map(np.asarray(seeds, dtype=np.int64))
    if max_depth < 0 or max_states <= 0:
        raise ValueError("max_depth must be nonnegative and max_states positive")

    heap: list[tuple[int, int, int, bytes]] = []
    best_g: dict[bytes, int] = {}
    tree_by_key: dict[bytes, Array] = {}
    predecessor: dict[bytes, tuple[bytes | None, dict | None]] = {}
    source_by_key: dict[bytes, bytes] = {}
    serial = 0
    eligible_seed_count = 0
    minimum_hamming = None

    for key, tree in seed_map.items():
        h = parent_distance(tree, truth_arr)
        minimum_hamming = h if minimum_hamming is None else min(minimum_hamming, h)
        if h > max_depth:
            continue
        eligible_seed_count += 1
        if 0 < best_g.get(key, math.inf):
            best_g[key] = 0
            tree_by_key[key] = tree.copy()
            predecessor[key] = (None, None)
            source_by_key[key] = key
            heapq.heappush(heap, (h, 0, serial, key))
            serial += 1

    expanded = 0
    generated = 0
    pruned_by_bound = 0
    truncated = False
    found_key: bytes | None = None

    while heap:
        _, g, _, key = heapq.heappop(heap)
        if g != best_g.get(key):
            continue
        if key == truth_key:
            found_key = key
            break
        if g >= max_depth:
            continue
        tree = tree_by_key[key]
        expanded += 1
        for neighbour, child, old_parent, new_parent in reattachment_neighbors(
            tree, with_move=True
        ):
            generated += 1
            ng = g + 1
            h = parent_distance(neighbour, truth_arr)
            if ng + h > max_depth:
                pruned_by_bound += 1
                continue
            neighbour_key = compact_tree_key(neighbour)
            if ng >= best_g.get(neighbour_key, math.inf):
                continue
            if len(best_g) >= max_states and neighbour_key not in best_g:
                truncated = True
                heap.clear()
                break
            best_g[neighbour_key] = ng
            tree_by_key[neighbour_key] = np.asarray(neighbour, dtype=np.int64).copy()
            predecessor[neighbour_key] = (
                key,
                {
                    "child": int(child),
                    "old_parent": int(old_parent),
                    "new_parent": int(new_parent),
                },
            )
            source_by_key[neighbour_key] = source_by_key[key]
            heapq.heappush(heap, (ng + h, ng, serial, neighbour_key))
            serial += 1
        if truncated:
            break

    path: list[Array] = []
    moves: list[dict] = []
    distance: int | None = None
    if found_key is not None:
        reverse_keys: list[bytes] = []
        reverse_moves: list[dict] = []
        current: bytes | None = found_key
        while current is not None:
            reverse_keys.append(current)
            previous, move = predecessor[current]
            if move is not None:
                reverse_moves.append(move)
            current = previous
        reverse_keys.reverse()
        reverse_moves.reverse()
        path = [tree_by_key[key].copy() for key in reverse_keys]
        moves = reverse_moves
        distance = len(path) - 1

    diagnostics = {
        "max_depth": int(max_depth),
        "max_states": int(max_states),
        "seed_count": int(len(seed_map)),
        "eligible_seed_count": int(eligible_seed_count),
        "minimum_parent_hamming_distance": minimum_hamming,
        "expanded_state_count": int(expanded),
        "generated_transition_count": int(generated),
        "discovered_state_count": int(len(best_g)),
        "pruned_by_admissible_bound": int(pruned_by_bound),
        "truncated": bool(truncated),
        "complete_within_bound": bool(not truncated),
        "path_found": bool(found_key is not None),
        "source_seed": (
            [int(value) for value in tree_by_key[source_by_key[found_key]]]
            if found_key is not None else None
        ),
        "seconds": float(perf_counter() - started),
    }
    return OracleLegalDistanceResult(
        found=found_key is not None,
        distance=distance,
        path=path,
        moves=moves,
        diagnostics=diagnostics,
    )


def audit_oracle_path_ranks(
    oracle_result: OracleLegalDistanceResult,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    *,
    neural_weight: float = 1.0,
    containment_weight: float = 10.0,
) -> dict:
    """Rank each truth-guided next step among all legal neighbours.

    The function performs additional exact likelihood evaluations and is for
    post-hoc synthetic diagnostics only.
    """
    if not oracle_result.found or len(oracle_result.path) < 2:
        return {"path_step_count": 0, "steps": [], "exact_evaluations": 0}
    calls_start = int(likelihood_oracle.calls)
    containment_edges = None
    if isinstance(likelihood_oracle, ISALikelihoodOracle):
        containment_edges = _containment_edge_scores(likelihood_oracle.G)
    steps: list[dict] = []
    for step_index, (current, target) in enumerate(
        zip(oracle_result.path[:-1], oracle_result.path[1:]), start=1
    ):
        records = list(reattachment_neighbors(current, with_move=True))
        trees = np.asarray([record[0] for record in records], dtype=np.int64)
        target_key = compact_tree_key(target)
        target_indices = [
            index for index, record in enumerate(records)
            if compact_tree_key(record[0]) == target_key
        ]
        generated = bool(target_indices)
        if not generated:
            steps.append({
                "step": int(step_index),
                "generated": False,
                "candidate_count": int(len(records)),
                "cheap_rank": None,
                "exact_rank": None,
            })
            continue
        target_index = int(target_indices[0])
        neural_scores = np.asarray(log_q_function(trees), dtype=np.float64)
        containment_scores = (
            np.zeros(len(trees), dtype=np.float64)
            if containment_edges is None
            else _tree_containment_scores(trees, containment_edges)
        )
        cheap_scores = neural_weight * neural_scores + containment_weight * containment_scores
        exact_scores = np.asarray(likelihood_oracle.score_many(trees), dtype=np.float64)

        def rank(values: Array, index: int) -> int:
            order = np.argsort(-np.asarray(values, dtype=np.float64), kind="stable")
            positions = np.empty(len(order), dtype=np.int64)
            positions[order] = np.arange(1, len(order) + 1)
            return int(positions[index])

        _, child, old_parent, new_parent = records[target_index]
        steps.append({
            "step": int(step_index),
            "generated": True,
            "candidate_count": int(len(records)),
            "child": int(child),
            "old_parent": int(old_parent),
            "new_parent": int(new_parent),
            "cheap_rank": rank(cheap_scores, target_index),
            "exact_rank": rank(exact_scores, target_index),
            "cheap_score": float(cheap_scores[target_index]),
            "exact_score": float(exact_scores[target_index]),
        })
    return {
        "path_step_count": int(len(steps)),
        "steps": steps,
        "exact_evaluations": int(likelihood_oracle.calls) - calls_start,
    }


def annotate_oracle_path_with_layered_search(
    oracle_result: OracleLegalDistanceResult,
    search_result: LayeredSearchResult,
) -> dict:
    """Report where each oracle path node appeared in a completed search."""
    state = search_result.audit_state
    generated = state["generated_depth_by_key"]
    exact = state["exact_depth_by_key"]
    selected = state["selected_frontier_depth_by_key"]
    expanded = state["expanded_frontier_depth_by_key"]
    rows: list[dict] = []
    for index, tree in enumerate(oracle_result.path):
        key = compact_tree_key(tree)
        rows.append({
            "path_index": int(index),
            "generated_depth": generated.get(key),
            "exact_scored_depth": exact.get(key),
            "selected_frontier_depth": selected.get(key),
            "expanded_frontier_depth": expanded.get(key),
        })
    return {"path_nodes": rows}
