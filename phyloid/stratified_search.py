"""Parent-by-moved-child stratified layered search and oracle rank audit.

v0.3.5 addresses the two failure modes identified in v0.3.4:

* a bridge tree can be generated but never receive an exact ISA score because
  global cheap-score allocation is dominated by a few source parents;
* a locally optimal bridge tree can receive an exact score but fail to enter
  the next frontier because global tree scores dominate frontier selection.

The truth-independent search therefore allocates exact evaluations first to
``(source parent, moved child)`` champions and protects source-parent and
parent-by-child champions in the next frontier.  The truth-aware audit is a
separate post-hoc routine and cannot alter search ordering, budgets, or
stopping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np

from .anytime_search import (
    _containment_edge_scores,
    _tree_containment_scores,
    compact_tree_key,
    parent_distance,
)
from .layered_search import (
    OracleLegalDistanceResult,
    _budget_frontier_records,
    _compact_storage_dtype,
    _edge_quota_diverse_indices,
    _frontier_score,
    _top_indices_fast,
    _unique_tree_map,
    reattachment_degree,
    select_layered_initial_frontier,
    LayeredSearchConfig,
)
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .trees import reattachment_neighbors


Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


@dataclass(frozen=True)
class StratifiedSearchConfig:
    """Configuration for parent-by-moved-child layered search."""

    # The default top-1500 archive frontier covers every selected-seed oracle
    # rank observed in the seven v0.3.4 depth-two failures while keeping
    # roughly 1500 * 16 parent-child strata within a 25k exact budget.
    archive_top_seeds: int = 1500
    archive_diversity_seeds: int = 0
    diversity_pool_width: int = 15000
    initial_frontier_width: int = 1500

    layer_generated_budgets: tuple[int, ...] = (400_000, 600_000)
    layer_exact_budgets: tuple[int, ...] = (25_000, 25_000)
    layer_frontier_widths: tuple[int, ...] = (3000, 0)

    # Exact allocation: choose up to ``parent_child_top_k`` cheap-score
    # champions per (source parent, moved child), then fill unused budget with
    # global cheap-score leaders.  The fraction is a hard cap, not a promise:
    # unused stratified quota is always returned to global fill.
    parent_child_top_k: int = 1
    exact_parent_child_fraction: float = 0.96

    # Next-frontier quotas.  Fractions are converted to integer targets and
    # any unfilled quota is returned to global-score fill.
    frontier_global_fraction: float = 0.50
    frontier_parent_champion_fraction: float = 0.25
    frontier_parent_child_fraction: float = 0.1875
    frontier_edge_diversity_fraction: float = 0.0625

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
        if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
            raise ValueError("all layer budget tuples must have the same positive length")
        if self.layer_frontier_widths[-1] != 0:
            raise ValueError("the final layer frontier width must be zero")
        for name in (
            "archive_top_seeds",
            "archive_diversity_seeds",
            "diversity_pool_width",
            "initial_frontier_width",
            "parent_child_top_k",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.parent_child_top_k <= 0:
            raise ValueError("parent_child_top_k must be positive")
        for name in (
            "layer_generated_budgets",
            "layer_exact_budgets",
            "layer_frontier_widths",
        ):
            if any(int(value) < 0 for value in getattr(self, name)):
                raise ValueError(f"{name} cannot contain negative values")
        if not 0.0 <= self.exact_parent_child_fraction <= 1.0:
            raise ValueError("exact_parent_child_fraction must be in [0, 1]")
        frontier_fractions = (
            self.frontier_global_fraction,
            self.frontier_parent_champion_fraction,
            self.frontier_parent_child_fraction,
            self.frontier_edge_diversity_fraction,
        )
        if any(value < 0.0 for value in frontier_fractions):
            raise ValueError("frontier fractions cannot be negative")
        if sum(frontier_fractions) > 1.0 + 1e-12:
            raise ValueError("frontier fractions cannot sum to more than 1")

    @property
    def max_search_depth(self) -> int:
        return len(self.layer_generated_budgets)


@dataclass
class StratifiedSearchResult:
    """Result of :func:`run_stratified_layered_search`."""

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


def _rank(values: Array, index: int, *, mask: Array | None = None) -> int:
    scores = np.asarray(values, dtype=np.float64)
    if mask is None:
        indices = np.arange(len(scores), dtype=np.int64)
    else:
        indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    order = indices[np.argsort(-scores[indices], kind="stable")]
    positions = {int(candidate): rank for rank, candidate in enumerate(order, start=1)}
    return int(positions[int(index)])


def _group_top_k_indices(
    parent_sources: Array,
    child_nodes: Array,
    scores: Array,
    top_k: int,
) -> tuple[list[int], dict[int, int]]:
    """Return score-top-k candidates and their within-group rank."""
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    indices = np.arange(len(scores), dtype=np.int64)
    order = np.lexsort((indices, -scores, child_nodes, parent_sources))
    counts: dict[tuple[int, int], int] = {}
    selected: list[int] = []
    ranks: dict[int, int] = {}
    for raw_index in order:
        index = int(raw_index)
        key = (int(parent_sources[index]), int(child_nodes[index]))
        count = counts.get(key, 0)
        if count >= int(top_k):
            continue
        rank = count + 1
        selected.append(index)
        ranks[index] = rank
        counts[key] = rank
    return selected, ranks


def _fair_parent_round_robin(
    indices: Sequence[int],
    parent_sources: Array,
    scores: Array,
    count: int,
) -> list[int]:
    """Truncate candidates fairly across source parents under a hard quota."""
    target = min(max(0, int(count)), len(indices))
    if target == 0:
        return []
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    buckets: dict[int, list[int]] = {}
    for index in indices:
        buckets.setdefault(int(parent_sources[index]), []).append(int(index))
    for values in buckets.values():
        values.sort(key=lambda idx: (-float(scores[idx]), idx))
    parents = sorted(
        buckets,
        key=lambda parent: (-float(scores[buckets[parent][0]]), parent),
    )
    offsets = {parent: 0 for parent in parents}
    selected: list[int] = []
    while len(selected) < target:
        progressed = False
        for parent in parents:
            offset = offsets[parent]
            if offset >= len(buckets[parent]):
                continue
            selected.append(buckets[parent][offset])
            offsets[parent] = offset + 1
            progressed = True
            if len(selected) >= target:
                break
        if not progressed:
            break
    return selected


def select_stratified_exact_indices(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    *,
    exact_budget: int,
    parent_child_top_k: int,
    parent_child_fraction: float,
) -> tuple[list[int], list[str], dict]:
    """Allocate exact scores to parent-child strata, then global cheap top."""
    scores = np.asarray(cheap_scores, dtype=np.float64)
    budget = min(max(0, int(exact_budget)), len(scores))
    if budget == 0:
        return [], [], {
            "requested_budget": int(exact_budget),
            "selected_count": 0,
            "stratified_candidate_count": 0,
            "stratified_selected_count": 0,
            "global_fill_count": 0,
        }
    stratified_target = min(budget, int(round(budget * float(parent_child_fraction))))
    group_candidates, group_ranks = _group_top_k_indices(
        parent_sources,
        child_nodes,
        scores,
        int(parent_child_top_k),
    )
    stratified: list[int] = []
    for group_rank in range(1, int(parent_child_top_k) + 1):
        if len(stratified) >= stratified_target:
            break
        rank_candidates = [
            index for index in group_candidates if group_ranks[index] == group_rank
        ]
        selected_rank = _fair_parent_round_robin(
            rank_candidates,
            parent_sources,
            scores,
            stratified_target - len(stratified),
        )
        stratified.extend(selected_rank)
    selected = list(stratified)
    labels = ["parent_child_stratified"] * len(stratified)
    selected_set = set(selected)
    if len(selected) < budget:
        for index in _top_indices_fast(scores, len(scores)):
            if index in selected_set:
                continue
            selected.append(index)
            labels.append("global_cheap_fill")
            selected_set.add(index)
            if len(selected) >= budget:
                break
    unique_parents = len({int(parent_sources[index]) for index in selected})
    unique_groups = len({
        (int(parent_sources[index]), int(child_nodes[index])) for index in selected
    })
    return selected, labels, {
        "requested_budget": int(exact_budget),
        "selected_count": int(len(selected)),
        "stratified_target": int(stratified_target),
        "stratified_candidate_count": int(len(group_candidates)),
        "stratified_selected_count": int(len(stratified)),
        "global_fill_count": int(len(selected) - len(stratified)),
        "represented_parent_source_count": int(unique_parents),
        "represented_parent_child_group_count": int(unique_groups),
    }


def _best_by_group(
    indices: Sequence[int],
    group_keys: Sequence[tuple],
    scores: Array,
) -> list[int]:
    best: dict[tuple, int] = {}
    values = np.asarray(scores, dtype=np.float64)
    for index, key in zip(indices, group_keys):
        previous = best.get(key)
        if previous is None or (float(values[index]), -index) > (
            float(values[previous]), -previous
        ):
            best[key] = int(index)
    return list(best.values())


def select_protected_frontier_indices(
    parent_sources: Array,
    child_nodes: Array,
    new_parents: Array,
    frontier_scores: Array,
    isa_scores: Array,
    parent_isa_scores: Array,
    *,
    width: int,
    global_fraction: float,
    parent_champion_fraction: float,
    parent_child_fraction: float,
    edge_diversity_fraction: float,
) -> tuple[list[int], list[str], dict]:
    """Select a frontier with protected local champions and global fill."""
    scores = np.asarray(frontier_scores, dtype=np.float64)
    isa = np.asarray(isa_scores, dtype=np.float64)
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    new_parents = np.asarray(new_parents, dtype=np.int64)
    width = min(max(0, int(width)), len(scores))
    if width == 0:
        return [], [], {"requested_width": int(width), "selected_count": 0}

    targets = {
        "isa_global": int(round(width * float(global_fraction))),
        "source_parent_champion": int(round(width * float(parent_champion_fraction))),
        "parent_child_champion": int(round(width * float(parent_child_fraction))),
        "edge_diversity": int(round(width * float(edge_diversity_fraction))),
    }
    # Rounding residual is assigned to global fill.
    if sum(targets.values()) > width:
        overflow = sum(targets.values()) - width
        targets["isa_global"] = max(0, targets["isa_global"] - overflow)

    selected: list[int] = []
    labels: list[str] = []
    selected_set: set[int] = set()

    def add(candidates: Iterable[int], label: str, target: int) -> None:
        added = 0
        for raw_index in candidates:
            index = int(raw_index)
            if index in selected_set:
                continue
            selected.append(index)
            labels.append(label)
            selected_set.add(index)
            added += 1
            if added >= max(0, int(target)) or len(selected) >= width:
                break

    add(_top_indices_fast(isa, len(isa)), "isa_global", targets["isa_global"])

    parent_delta = isa - np.asarray(parent_isa_scores, dtype=np.float64)[parent_sources]
    source_champions = _best_by_group(
        range(len(scores)),
        [(int(value),) for value in parent_sources],
        parent_delta,
    )
    source_champions.sort(key=lambda idx: (-float(parent_delta[idx]), idx))
    add(
        source_champions,
        "source_parent_champion",
        targets["source_parent_champion"],
    )

    parent_child_champions = _best_by_group(
        range(len(scores)),
        [
            (int(parent_sources[index]), int(child_nodes[index]))
            for index in range(len(scores))
        ],
        parent_delta,
    )
    parent_child_champions.sort(key=lambda idx: (-float(parent_delta[idx]), idx))
    add(
        parent_child_champions,
        "parent_child_champion",
        targets["parent_child_champion"],
    )

    edge_candidates = _edge_quota_diverse_indices(
        child_nodes,
        new_parents,
        scores,
        len(scores),
        excluded=selected_set,
    )
    add(edge_candidates, "edge_diversity", targets["edge_diversity"])

    add(_top_indices_fast(scores, len(scores)), "score_fill", width - len(selected))
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return selected, labels, {
        "requested_width": int(width),
        "selected_count": int(len(selected)),
        "targets": {key: int(value) for key, value in targets.items()},
        "selection_source_counts": counts,
        "represented_parent_source_count": int(
            len({int(parent_sources[index]) for index in selected})
        ),
        "represented_parent_child_group_count": int(
            len({
                (int(parent_sources[index]), int(child_nodes[index]))
                for index in selected
            })
        ),
    }


def _count_labels(labels: Sequence[str]) -> dict[str, int]:
    output: dict[str, int] = {}
    for label in labels:
        output[str(label)] = output.get(str(label), 0) + 1
    return output


def _count_sources(records: Sequence[dict]) -> dict[str, int]:
    return _count_labels([str(record.get("source", "unknown")) for record in records])


def _parent_coverage_stats(parent_sources: Array, indices: Sequence[int]) -> dict:
    counts: dict[int, int] = {}
    values = np.asarray(parent_sources, dtype=np.int64)
    for index in indices:
        parent = int(values[int(index)])
        counts[parent] = counts.get(parent, 0) + 1
    if not counts:
        return {
            "represented_parent_source_count": 0,
            "minimum_candidates_per_parent": 0,
            "median_candidates_per_parent": 0.0,
            "maximum_candidates_per_parent": 0,
        }
    array = np.asarray(list(counts.values()), dtype=np.int64)
    return {
        "represented_parent_source_count": int(len(counts)),
        "minimum_candidates_per_parent": int(np.min(array)),
        "median_candidates_per_parent": float(np.median(array)),
        "maximum_candidates_per_parent": int(np.max(array)),
    }


def select_stratified_initial_frontier(
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
    config: StratifiedSearchConfig,
) -> tuple[list[Array], list[str], dict]:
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
    return select_layered_initial_frontier(smc_archive, likelihood_oracle, compatibility)


def run_stratified_layered_search(
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    config: StratifiedSearchConfig,
    *,
    truth: Array | None = None,
) -> StratifiedSearchResult:
    """Run truth-independent parent-by-child stratified layered search."""
    started = perf_counter()
    exact_start = int(likelihood_oracle.calls)
    archive_map = _unique_tree_map(np.asarray(smc_archive, dtype=np.int64))
    base_keys = set(archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else compact_tree_key(truth_arr)
    base_hit = bool(truth_key is not None and truth_key in base_keys)

    initial_trees, initial_sources, seed_diag = select_stratified_initial_frontier(
        list(archive_map.values()), likelihood_oracle, config
    )
    frontier_records = [
        {
            "tree": np.asarray(tree, dtype=np.int64).copy(),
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
        frontier_keys = [compact_tree_key(record["tree"]) for record in frontier_records]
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

        exact_indices, exact_sources, exact_diag = select_stratified_exact_indices(
            parent_sources,
            child_nodes,
            cheap_scores,
            exact_budget=int(config.layer_exact_budgets[layer_index]),
            parent_child_top_k=config.parent_child_top_k,
            parent_child_fraction=config.exact_parent_child_fraction,
        )
        exact_array = np.asarray(exact_indices, dtype=np.int64)
        exact_trees = trees[exact_array] if len(exact_array) else np.empty((0, n), dtype=dtype)
        isa_scores = (
            np.asarray(likelihood_oracle.score_many(exact_trees), dtype=np.float64)
            if len(exact_trees) else np.empty(0, dtype=np.float64)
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
        frontier_selection_diag = {
            "requested_width": 0,
            "selected_count": 0,
            "selection_source_counts": {},
        }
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
            exact_children = child_nodes[exact_array]
            exact_new_parents = new_parents[exact_array]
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
            parent_isa_unique = np.asarray(
                likelihood_oracle.score_many(
                    [np.asarray(record["tree"], dtype=np.int64) for record in frontier_records]
                ),
                dtype=np.float64,
            )
            selected_local, selected_labels, frontier_selection_diag = (
                select_protected_frontier_indices(
                    exact_parent_sources,
                    exact_children,
                    exact_new_parents,
                    frontier_scores,
                    isa_scores,
                    parent_isa_unique,
                    width=min(frontier_width_requested, len(exact_indices)),
                    global_fraction=config.frontier_global_fraction,
                    parent_champion_fraction=config.frontier_parent_champion_fraction,
                    parent_child_fraction=config.frontier_parent_child_fraction,
                    edge_diversity_fraction=config.frontier_edge_diversity_fraction,
                )
            )
            by_source: dict[str, list[dict]] = {}
            for local_index, label in zip(selected_local, selected_labels):
                global_index = int(exact_indices[local_index])
                tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                record = {
                    "tree": tree,
                    "source": str(label),
                    "score": float(frontier_scores[local_index]),
                    "degree": reattachment_degree(tree),
                    "child": int(child_nodes[global_index]),
                    "old_parent": int(old_parents[global_index]),
                    "new_parent": int(new_parents[global_index]),
                    "parent_source_index": int(parent_sources[global_index]),
                }
                by_source.setdefault(str(label), []).append(record)
            target_counts = dict(frontier_selection_diag.get("selection_source_counts", {}))
            next_budget = int(config.layer_generated_budgets[layer_index + 1])
            next_records, budget_diag = _budget_frontier_records(
                by_source,
                target_counts,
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
            "planned_generated_attempts": int(planned_attempts),
            "generated_attempts": int(layer_attempts),
            "generated_candidate_count": int(layer_unique),
            "generated_parent_source_count": int(len(set(int(v) for v in parent_sources))),
            "generated_parent_child_group_count": int(len({
                (int(parent_sources[index]), int(child_nodes[index]))
                for index in range(layer_unique)
            })),
            "exact_scored_count": int(len(exact_indices)),
            "exact_selection_source_counts": _count_labels(exact_sources),
            "exact_selection_diagnostics": exact_diag,
            "exact_parent_coverage": _parent_coverage_stats(parent_sources, exact_indices),
            "frontier_selection_diagnostics": frontier_selection_diag,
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
                None if truth_first_hit_depth is None else f"stratified_depth_{truth_first_hit_depth}"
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
    return StratifiedSearchResult(
        initial_frontier_trees=initial_trees,
        initial_frontier_sources=initial_sources,
        retained_generated_trees=retained,
        history=history,
        diagnostics=diagnostics,
        audit_state=audit_state,
    )


def audit_oracle_path_same_child_ranks(
    oracle_result: OracleLegalDistanceResult,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    *,
    neural_weight: float = 1.0,
    containment_weight: float = 10.0,
    search_result: StratifiedSearchResult | None = None,
) -> dict:
    """Audit oracle path steps globally and within the moved-child stratum.

    This routine performs extra exact evaluations and uses truth-guided path
    nodes.  It is strictly post-hoc and must never be called from the search.
    """
    if not oracle_result.found or len(oracle_result.path) < 2:
        return {"path_step_count": 0, "steps": [], "exact_evaluations": 0}
    calls_start = int(likelihood_oracle.calls)
    containment_edges = None
    if isinstance(likelihood_oracle, ISALikelihoodOracle):
        containment_edges = _containment_edge_scores(likelihood_oracle.G)
    steps: list[dict] = []
    state = {} if search_result is None else search_result.audit_state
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
        if not target_indices:
            steps.append({
                "step": int(step_index),
                "generated": False,
                "candidate_count": int(len(records)),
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
        children = np.asarray([record[1] for record in records], dtype=np.int64)
        new_parents = np.asarray([record[3] for record in records], dtype=np.int64)
        target_child = int(children[target_index])
        same_child = children == target_child
        edge_scores = (
            np.zeros(len(records), dtype=np.float64)
            if containment_edges is None
            else containment_edges[new_parents, children]
        )
        _, child, old_parent, new_parent = records[target_index]
        key = compact_tree_key(target)
        row = {
            "step": int(step_index),
            "generated": True,
            "candidate_count": int(len(records)),
            "child": int(child),
            "old_parent": int(old_parent),
            "new_parent": int(new_parent),
            "global_cheap_rank": _rank(cheap_scores, target_index),
            "global_exact_rank": _rank(exact_scores, target_index),
            "global_neural_rank": _rank(neural_scores, target_index),
            "global_containment_rank": _rank(containment_scores, target_index),
            "global_edge_reassignment_rank": _rank(edge_scores, target_index),
            "same_child_candidate_count": int(np.count_nonzero(same_child)),
            "same_child_cheap_rank": _rank(cheap_scores, target_index, mask=same_child),
            "same_child_exact_rank": _rank(exact_scores, target_index, mask=same_child),
            "same_child_neural_rank": _rank(neural_scores, target_index, mask=same_child),
            "same_child_containment_rank": _rank(containment_scores, target_index, mask=same_child),
            "same_child_edge_reassignment_rank": _rank(edge_scores, target_index, mask=same_child),
            "cheap_score": float(cheap_scores[target_index]),
            "exact_score": float(exact_scores[target_index]),
            "neural_score": float(neural_scores[target_index]),
            "containment_score": float(containment_scores[target_index]),
            "edge_reassignment_score": float(edge_scores[target_index]),
        }
        if search_result is not None:
            row.update({
                "search_generated_depth": state.get("generated_depth_by_key", {}).get(key),
                "search_exact_scored_depth": state.get("exact_depth_by_key", {}).get(key),
                "search_exact_selection_source": state.get("exact_source_by_key", {}).get(key),
                "search_selected_frontier_depth": state.get("selected_frontier_depth_by_key", {}).get(key),
                "search_frontier_selection_source": state.get("frontier_source_by_key", {}).get(key),
                "search_expanded_frontier_depth": state.get("expanded_frontier_depth_by_key", {}).get(key),
            })
        steps.append(row)
    return {
        "path_step_count": int(len(steps)),
        "steps": steps,
        "exact_evaluations": int(likelihood_oracle.calls) - calls_start,
    }
