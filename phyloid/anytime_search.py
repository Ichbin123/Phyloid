"""Budgeted hybrid-seeded anytime search for rooted mutation trees.

The search is deliberately separated from weighted SMC.  SMC produces a
weighted particle approximation and an all-visited archive; this module uses
those objects only as candidate-search seeds.  It never changes SMC particles,
weights, temperatures, or posterior diagnostics.

The implementation is intended for the diagnostic stage after v0.3.2:

* seed from final particles, ISA-ranked SMC archive trees, and structurally
  diverse archive trees;
* expand a global best-first queue rather than a fixed hop-by-hop beam;
* impose hard budgets on generated candidates, exact ISA evaluations, search
  depth, and expansions;
* keep truth-dependent quantities strictly diagnostic.  The truth is never
  used in seed selection, priority calculation, prescreening, or stopping
  unless ``stop_on_truth`` is explicitly requested for a smoke test.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np

from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .trees import children, reattachment_neighbors, tree_key, unique_trees


Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


@dataclass(frozen=True)
class AnytimeSearchConfig:
    """Configuration for budgeted best-first candidate search."""

    seed_source: str = "hybrid"  # final | archive_top | final_archive_top | hybrid
    archive_top_seeds: int = 5000
    archive_diversity_seeds: int = 1500
    diversity_pool_width: int = 15000

    max_generated_candidates: int = 1_000_000
    max_exact_evaluations: int = 50_000
    max_search_depth: int = 3
    max_expansions: int = 10_000
    per_expansion_exact_width: int = 32
    per_expansion_diversity_fraction: float = 0.25

    neural_weight: float = 1.0
    containment_weight: float = 10.0
    depth_penalty: float = 0.5

    retain_generated_trees: bool = False
    stop_on_truth: bool = False

    def __post_init__(self) -> None:
        if self.seed_source not in {
            "final",
            "archive_top",
            "final_archive_top",
            "hybrid",
        }:
            raise ValueError(
                "seed_source must be final, archive_top, "
                "final_archive_top or hybrid"
            )
        for name in (
            "archive_top_seeds",
            "archive_diversity_seeds",
            "diversity_pool_width",
            "max_generated_candidates",
            "max_exact_evaluations",
            "max_search_depth",
            "max_expansions",
            "per_expansion_exact_width",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.max_search_depth <= 0:
            raise ValueError("max_search_depth must be positive")
        if self.max_expansions <= 0:
            raise ValueError("max_expansions must be positive")
        if self.per_expansion_exact_width <= 0:
            raise ValueError("per_expansion_exact_width must be positive")
        if not 0.0 <= self.per_expansion_diversity_fraction < 1.0:
            raise ValueError(
                "per_expansion_diversity_fraction must be in [0, 1)"
            )


@dataclass
class AnytimeSearchResult:
    """Result of :func:`run_anytime_best_first_search`."""

    seed_trees: list[Array]
    seed_sources: list[str]
    retained_generated_trees: list[Array] | None
    history: list[dict]
    diagnostics: dict

    def to_summary_dict(self) -> dict:
        return {
            "seed_count": int(len(self.seed_trees)),
            "history": self.history,
            "diagnostics": self.diagnostics,
        }


def parent_distance(first: Array, second: Array) -> int:
    a = np.asarray(first, dtype=np.int64)
    b = np.asarray(second, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("parent vectors must have identical shapes")
    return int(np.count_nonzero(a != b))


def _compact_dtype(n: int) -> np.dtype:
    return np.dtype(np.uint8 if n <= np.iinfo(np.uint8).max else np.uint16)


def compact_tree_key(parent: Array) -> bytes:
    """Compact exact key used for million-scale in-memory deduplication."""
    arr = np.asarray(parent, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("parent must be one-dimensional")
    return arr.astype(_compact_dtype(len(arr)), copy=False).tobytes()


def _unique_tree_map(trees: Iterable[Array]) -> dict[bytes, Array]:
    output: dict[bytes, Array] = {}
    for tree in trees:
        arr = np.asarray(tree, dtype=np.int64)
        output.setdefault(compact_tree_key(arr), arr.copy())
    return output


def _tree_depths(parent: Array) -> tuple[int, ...]:
    arr = np.asarray(parent, dtype=np.int64)
    n = len(arr)
    depths = np.full(n, -1, dtype=np.int64)
    for node in range(n):
        if depths[node] >= 0:
            continue
        path: list[int] = []
        current = node
        seen: set[int] = set()
        while current != n and depths[current] < 0:
            if current in seen:
                raise ValueError("parent vector contains a cycle")
            seen.add(current)
            path.append(current)
            current = int(arr[current])
        base = 0 if current == n else int(depths[current])
        for item in reversed(path):
            base += 1
            depths[item] = base
    return tuple(int(value) for value in depths)


def structural_signature(parent: Array) -> tuple:
    """Low-dimensional topology signature for deterministic diversity buckets."""
    arr = np.asarray(parent, dtype=np.int64)
    n = len(arr)
    child_lists = children(arr)
    depths = _tree_depths(arr)
    depth_hist = tuple(
        int(np.count_nonzero(np.asarray(depths) == depth))
        for depth in range(1, max(depths) + 1)
    )
    out_degrees = tuple(sorted((len(child_lists[node]) for node in range(n)), reverse=True))
    root_children = tuple(sorted(child_lists[n]))
    return (len(root_children), depth_hist, out_degrees[:6], root_children)


def _containment_edge_scores(G: Array, smoothing: float = 0.5) -> Array:
    matrix = np.asarray(G, dtype=np.int8)
    if matrix.ndim != 2:
        raise ValueError("G must be a two-dimensional cells-by-mutations matrix")
    _, n = matrix.shape
    scores = np.full((n + 1, n), -np.inf, dtype=np.float64)
    for child in range(n):
        child_observed = matrix[:, child] >= 0
        child_positive = matrix[:, child] == 1
        observed_count = int(np.count_nonzero(child_observed))
        positive_count = int(np.count_nonzero(child_positive & child_observed))
        prevalence = (positive_count + smoothing) / (
            observed_count + 2.0 * smoothing
        )
        scores[n, child] = -(1.0 - prevalence)
        for parent in range(n):
            if parent == child:
                continue
            informative = child_positive & (matrix[:, parent] >= 0)
            denominator = int(np.count_nonzero(informative))
            violations = int(
                np.count_nonzero(informative & (matrix[:, parent] == 0))
            )
            scores[parent, child] = -(
                (violations + smoothing) / (denominator + 2.0 * smoothing)
            )
    return scores


def _tree_containment_scores(trees: Sequence[Array] | Array, edge_scores: Array) -> Array:
    parents = np.asarray(trees, dtype=np.int64)
    if parents.ndim == 1:
        parents = parents[None, :]
    children_index = np.arange(parents.shape[1], dtype=np.int64)
    return np.asarray(edge_scores, dtype=np.float64)[parents, children_index].sum(axis=1)


def _top_indices(values: Array, count: int) -> list[int]:
    count = min(max(0, int(count)), len(values))
    if count == 0:
        return []
    return [
        int(index)
        for index in np.argsort(-np.asarray(values, dtype=np.float64), kind="stable")[:count]
    ]


def _bucket_diverse_indices(
    trees: Sequence[Array],
    scores: Array,
    count: int,
) -> list[int]:
    """Round-robin exact-score selection across structural signatures."""
    count = min(max(0, int(count)), len(trees))
    if count == 0:
        return []
    buckets: dict[tuple, list[int]] = {}
    for index, tree in enumerate(trees):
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
            selected.append(buckets[signature][offset])
            offsets[signature] = offset + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def _edge_diverse_indices(records: Sequence[dict], scores: Array, count: int) -> list[int]:
    count = min(max(0, int(count)), len(records))
    if count == 0:
        return []
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, record in enumerate(records):
        bucket = (int(record["child"]), int(record["new_parent"]))
        buckets.setdefault(bucket, []).append(index)
    for indices in buckets.values():
        indices.sort(key=lambda idx: (-float(scores[idx]), idx))
    order = sorted(
        buckets,
        key=lambda bucket: (-float(scores[buckets[bucket][0]]), bucket),
    )
    offsets = {bucket: 0 for bucket in order}
    selected: list[int] = []
    while len(selected) < count:
        progressed = False
        for bucket in order:
            offset = offsets[bucket]
            if offset >= len(buckets[bucket]):
                continue
            selected.append(buckets[bucket][offset])
            offsets[bucket] = offset + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def _best_nearest_rank(trees: Sequence[Array], scores: Array, truth: Array) -> dict:
    if not trees:
        return {
            "minimum_parent_distance": None,
            "nearest_isa_rank": None,
            "nearest_tree_count": 0,
        }
    distances = np.asarray(
        [parent_distance(tree, truth) for tree in trees], dtype=np.int64
    )
    minimum = int(np.min(distances))
    nearest = np.flatnonzero(distances == minimum)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    best_index = min((int(index) for index in nearest), key=lambda idx: int(rank[idx]))
    return {
        "minimum_parent_distance": minimum,
        "nearest_isa_rank": int(rank[best_index]),
        "nearest_tree_count": int(len(nearest)),
        "nearest_tree_key": [int(value) for value in np.asarray(trees[best_index])],
    }


def select_search_seeds(
    final_particles: Sequence[Array] | Array,
    smc_archive: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
    config: AnytimeSearchConfig,
) -> tuple[list[Array], list[str], dict]:
    """Select deterministic search seeds without using the truth."""
    final_unique = list(_unique_tree_map(np.asarray(final_particles, dtype=np.int64)).values())
    archive_unique = list(_unique_tree_map(np.asarray(smc_archive, dtype=np.int64)).values())
    needs_archive_scores = config.seed_source in {
        "archive_top", "final_archive_top", "hybrid"
    }
    archive_scores = (
        np.asarray(
            likelihood_oracle.score_many(np.asarray(archive_unique, dtype=np.int64)),
            dtype=np.float64,
        )
        if needs_archive_scores and archive_unique
        else np.empty(0, dtype=np.float64)
    )

    selected: dict[bytes, tuple[Array, str]] = {}

    def add(tree: Array, source: str) -> None:
        key = compact_tree_key(tree)
        if key not in selected:
            selected[key] = (np.asarray(tree, dtype=np.int64).copy(), source)

    if config.seed_source in {"final", "final_archive_top", "hybrid"}:
        for tree in final_unique:
            add(tree, "final")

    if config.seed_source in {"archive_top", "final_archive_top", "hybrid"}:
        for index in _top_indices(archive_scores, config.archive_top_seeds):
            add(archive_unique[index], "archive_top")

    if config.seed_source == "hybrid" and config.archive_diversity_seeds > 0:
        pool_indices = _top_indices(
            archive_scores,
            min(config.diversity_pool_width, len(archive_unique)),
        )
        pool_trees = [archive_unique[index] for index in pool_indices]
        pool_scores = archive_scores[pool_indices]
        for local_index in _bucket_diverse_indices(
            pool_trees,
            pool_scores,
            config.archive_diversity_seeds,
        ):
            add(pool_trees[local_index], "archive_diversity")

    seed_trees = [item[0] for item in selected.values()]
    seed_sources = [item[1] for item in selected.values()]
    source_counts: dict[str, int] = {}
    for source in seed_sources:
        source_counts[source] = source_counts.get(source, 0) + 1

    diagnostics: dict = {
        "seed_source": config.seed_source,
        "final_unique_count": int(len(final_unique)),
        "smc_archive_unique_count": int(len(archive_unique)),
        "selected_seed_count": int(len(seed_trees)),
        "selected_seed_source_counts": source_counts,
    }
    return seed_trees, seed_sources, diagnostics


def compute_oracle_search_diagnostics(
    final_particles: Sequence[Array] | Array,
    smc_archive: Sequence[Array] | Array,
    selected_seeds: Sequence[Array] | Array,
    likelihood_oracle: ScoreOracle,
    truth: Array,
) -> dict:
    """Truth-aware diagnostics computed after search decisions are frozen.

    This function may evaluate additional ISA scores.  Callers should report
    those evaluations separately from the search budget.
    """
    truth_arr = np.asarray(truth, dtype=np.int64)
    final_unique = list(_unique_tree_map(np.asarray(final_particles, dtype=np.int64)).values())
    archive_unique = list(_unique_tree_map(np.asarray(smc_archive, dtype=np.int64)).values())
    seed_unique = list(_unique_tree_map(np.asarray(selected_seeds, dtype=np.int64)).values())

    def scores(trees: list[Array]) -> Array:
        if not trees:
            return np.empty(0, dtype=np.float64)
        return np.asarray(likelihood_oracle.score_many(trees), dtype=np.float64)

    output = {
        "final": _best_nearest_rank(final_unique, scores(final_unique), truth_arr),
        "smc_archive": _best_nearest_rank(archive_unique, scores(archive_unique), truth_arr),
        "selected_seeds": _best_nearest_rank(seed_unique, scores(seed_unique), truth_arr),
    }
    for label in ("final", "smc_archive", "selected_seeds"):
        distance = output[label]["minimum_parent_distance"]
        output[f"one_hop_truth_reachable_from_{label}"] = bool(
            distance is not None and distance <= 1
        )
    return output

def _priority(
    isa_score: float,
    neural_score: float,
    containment_score: float,
    depth: int,
    config: AnytimeSearchConfig,
) -> float:
    return float(
        isa_score
        + config.neural_weight * neural_score
        + config.containment_weight * containment_score
        - config.depth_penalty * depth
    )


def run_anytime_best_first_search(
    final_particles: Sequence[Array] | Array,
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    config: AnytimeSearchConfig,
    *,
    truth: Array | None = None,
    compute_oracle_diagnostics: bool = True,
) -> AnytimeSearchResult:
    """Run globally budgeted hybrid-seeded best-first search.

    Truth-dependent calculations update diagnostics only.  With
    ``stop_on_truth=False`` (the default), supplying ``truth`` cannot alter the
    selected seeds, generated candidate set, exact-score allocation, or queue
    expansion order.
    """
    started = perf_counter()
    exact_calls_start = int(likelihood_oracle.calls)
    base_archive_map = _unique_tree_map(np.asarray(smc_archive, dtype=np.int64))
    base_keys = set(base_archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_compact = None if truth_arr is None else compact_tree_key(truth_arr)
    base_hit = bool(truth_compact is not None and truth_compact in base_keys)

    seed_trees, seed_sources, seed_diagnostics = select_search_seeds(
        final_particles,
        list(base_archive_map.values()),
        likelihood_oracle,
        config,
    )
    containment_edges = None
    if isinstance(likelihood_oracle, ISALikelihoodOracle):
        containment_edges = _containment_edge_scores(likelihood_oracle.G)

    if seed_trees:
        seed_array = np.asarray(seed_trees, dtype=np.int64)
        seed_isa = np.asarray(likelihood_oracle.score_many(seed_array), dtype=np.float64)
        seed_neural = np.asarray(log_q_function(seed_array), dtype=np.float64)
        seed_containment = (
            np.zeros(len(seed_array), dtype=np.float64)
            if containment_edges is None
            else _tree_containment_scores(seed_array, containment_edges)
        )
    else:
        seed_isa = np.empty(0, dtype=np.float64)
        seed_neural = np.empty(0, dtype=np.float64)
        seed_containment = np.empty(0, dtype=np.float64)

    heap: list[tuple[float, int, int, bytes]] = []
    state_tree: dict[bytes, Array] = {}
    state_depth: dict[bytes, int] = {}
    serial = 0
    for index, tree in enumerate(seed_trees):
        key = compact_tree_key(tree)
        priority = _priority(
            float(seed_isa[index]),
            float(seed_neural[index]),
            float(seed_containment[index]),
            0,
            config,
        )
        state_tree[key] = np.asarray(tree, dtype=np.int64).copy()
        state_depth[key] = 0
        heapq.heappush(heap, (-priority, 0, serial, key))
        serial += 1

    generated_keys: set[bytes] = set()
    retained: list[Array] | None = [] if config.retain_generated_trees else None
    expanded_keys: set[bytes] = set()
    exact_scored_generated: set[bytes] = set()

    generated_count = 0
    generated_attempts = 0
    expansions = 0
    truth_hit = base_hit
    truth_first_hit_depth: int | None = 0 if base_hit else None
    minimum_generated_distance: int | None = None
    distance_one_generated = 0
    distance_one_exact_scored = 0
    distance_one_expanded = 0

    depth_stats: dict[int, dict] = {
        depth: {
            "depth": int(depth),
            "expansions": 0,
            "generated_attempts": 0,
            "new_candidates": 0,
            "exact_scored": 0,
            "minimum_parent_distance": None,
            "truth_hit": False,
        }
        for depth in range(1, config.max_search_depth + 1)
    }

    budget_reason = "queue_exhausted"
    while heap:
        exact_calls = int(likelihood_oracle.calls) - exact_calls_start
        if generated_count >= config.max_generated_candidates:
            budget_reason = "generated_candidate_budget"
            break
        if exact_calls >= config.max_exact_evaluations:
            budget_reason = "exact_evaluation_budget"
            break
        if expansions >= config.max_expansions:
            budget_reason = "expansion_budget"
            break
        _, depth, _, key = heapq.heappop(heap)
        if key in expanded_keys:
            continue
        if depth >= config.max_search_depth:
            continue
        tree = state_tree[key]
        expanded_keys.add(key)
        expansions += 1
        child_depth = depth + 1
        depth_stats[child_depth]["expansions"] += 1
        if truth_arr is not None and parent_distance(tree, truth_arr) == 1:
            distance_one_expanded += 1

        records: list[dict] = []
        for neighbour, child, old_parent, new_parent in reattachment_neighbors(
            tree, with_move=True
        ):
            generated_attempts += 1
            depth_stats[child_depth]["generated_attempts"] += 1
            neighbour_key = compact_tree_key(neighbour)
            if neighbour_key in base_keys or neighbour_key in generated_keys:
                continue
            generated_keys.add(neighbour_key)
            generated_count += 1
            depth_stats[child_depth]["new_candidates"] += 1
            arr = np.asarray(neighbour, dtype=np.int64).copy()
            if retained is not None:
                retained.append(arr)
            distance = None
            if truth_arr is not None:
                distance = parent_distance(arr, truth_arr)
                if (
                    minimum_generated_distance is None
                    or distance < minimum_generated_distance
                ):
                    minimum_generated_distance = int(distance)
                current = depth_stats[child_depth]["minimum_parent_distance"]
                if current is None or distance < current:
                    depth_stats[child_depth]["minimum_parent_distance"] = int(distance)
                if distance == 1:
                    distance_one_generated += 1
                if neighbour_key == truth_compact:
                    truth_hit = True
                    depth_stats[child_depth]["truth_hit"] = True
                    if truth_first_hit_depth is None:
                        truth_first_hit_depth = int(child_depth)
            records.append({
                "tree": arr,
                "key": neighbour_key,
                "child": int(child),
                "old_parent": int(old_parent),
                "new_parent": int(new_parent),
                "distance": distance,
            })
            if generated_count >= config.max_generated_candidates:
                break

        if truth_hit and config.stop_on_truth:
            budget_reason = "truth_hit_stop"
            break
        if not records or child_depth >= config.max_search_depth:
            continue

        remaining_exact = config.max_exact_evaluations - (
            int(likelihood_oracle.calls) - exact_calls_start
        )
        exact_width = min(
            config.per_expansion_exact_width,
            remaining_exact,
            len(records),
        )
        if exact_width <= 0:
            budget_reason = "exact_evaluation_budget"
            break

        trees = np.asarray([record["tree"] for record in records], dtype=np.int64)
        neural_scores = np.asarray(log_q_function(trees), dtype=np.float64)
        containment_scores = (
            np.zeros(len(trees), dtype=np.float64)
            if containment_edges is None
            else _tree_containment_scores(trees, containment_edges)
        )
        cheap_scores = (
            config.neural_weight * neural_scores
            + config.containment_weight * containment_scores
            - config.depth_penalty * child_depth
        )
        diverse_count = int(round(
            exact_width * config.per_expansion_diversity_fraction
        ))
        top_count = exact_width - diverse_count
        selected: list[int] = []
        selected_set: set[int] = set()
        for index in _top_indices(cheap_scores, top_count):
            selected.append(index)
            selected_set.add(index)
        for index in _edge_diverse_indices(records, cheap_scores, diverse_count):
            if len(selected) >= exact_width:
                break
            if index in selected_set:
                continue
            selected.append(index)
            selected_set.add(index)
        for index in _top_indices(cheap_scores, len(records)):
            if len(selected) >= exact_width:
                break
            if index in selected_set:
                continue
            selected.append(index)
            selected_set.add(index)

        selected_trees = trees[selected]
        isa_scores = np.asarray(
            likelihood_oracle.score_many(selected_trees), dtype=np.float64
        )
        depth_stats[child_depth]["exact_scored"] += int(len(selected))
        for local_index, record_index in enumerate(selected):
            record = records[record_index]
            neighbour_key = record["key"]
            exact_scored_generated.add(neighbour_key)
            if record["distance"] == 1:
                distance_one_exact_scored += 1
            priority = _priority(
                float(isa_scores[local_index]),
                float(neural_scores[record_index]),
                float(containment_scores[record_index]),
                child_depth,
                config,
            )
            previous_depth = state_depth.get(neighbour_key)
            if previous_depth is None or child_depth < previous_depth:
                state_tree[neighbour_key] = record["tree"]
                state_depth[neighbour_key] = int(child_depth)
            heapq.heappush(
                heap,
                (-priority, child_depth, serial, neighbour_key),
            )
            serial += 1

    search_exact_calls = int(likelihood_oracle.calls) - exact_calls_start
    oracle_diagnostics = None
    oracle_calls_start = int(likelihood_oracle.calls)
    if truth_arr is not None and compute_oracle_diagnostics:
        oracle_diagnostics = compute_oracle_search_diagnostics(
            final_particles,
            list(base_archive_map.values()),
            seed_trees,
            likelihood_oracle,
            truth_arr,
        )
    oracle_diagnostic_calls = int(likelihood_oracle.calls) - oracle_calls_start
    elapsed = perf_counter() - started
    history = [depth_stats[depth] for depth in sorted(depth_stats)]
    minimum_base_distance = None
    minimum_final_distance = None
    if truth_arr is not None:
        base_values = list(base_archive_map.values())
        minimum_base_distance = min(
            parent_distance(tree, truth_arr) for tree in base_values
        ) if base_values else None
        final_values = list(_unique_tree_map(np.asarray(final_particles)).values())
        minimum_final_distance = min(
            parent_distance(tree, truth_arr) for tree in final_values
        ) if final_values else None

    diagnostics = {
        "config": asdict(config),
        "base_smc_candidate_count": int(len(base_archive_map)),
        "base_smc_truth_hit": bool(base_hit),
        "seed_diagnostics": seed_diagnostics,
        "oracle_diagnostics": oracle_diagnostics,
        "generated_candidate_count": int(generated_count),
        "candidate_union_count": int(len(base_archive_map) + generated_count),
        "generated_attempts": int(generated_attempts),
        "exact_evaluations": int(search_exact_calls),
        "oracle_diagnostic_evaluations": int(oracle_diagnostic_calls),
        "expanded_tree_count": int(expansions),
        "queue_remaining": int(len(heap)),
        "termination_reason": budget_reason,
        "truth_hit": bool(truth_hit) if truth_arr is not None else None,
        "truth_first_hit_depth": truth_first_hit_depth,
        "truth_first_hit_source": (
            "smc" if base_hit else (
                None if truth_first_hit_depth is None
                else f"anytime_depth_{truth_first_hit_depth}"
            )
        ) if truth_arr is not None else None,
        "minimum_parent_distance_final_particles": minimum_final_distance,
        "minimum_parent_distance_smc_archive": minimum_base_distance,
        "minimum_parent_distance_generated": minimum_generated_distance,
        "minimum_parent_distance_union": (
            None
            if truth_arr is None
            else (
                min([
                    value
                    for value in (minimum_base_distance, minimum_generated_distance)
                    if value is not None
                ])
                if any(
                    value is not None
                    for value in (minimum_base_distance, minimum_generated_distance)
                )
                else None
            )
        ),
        "oracle_distance_one_generated_count": (
            int(distance_one_generated) if truth_arr is not None else None
        ),
        "oracle_distance_one_exact_scored_count": (
            int(distance_one_exact_scored) if truth_arr is not None else None
        ),
        "oracle_distance_one_expanded_count": (
            int(distance_one_expanded) if truth_arr is not None else None
        ),
        "retained_generated_trees": bool(config.retain_generated_trees),
        "seconds": float(elapsed),
    }
    return AnytimeSearchResult(
        seed_trees=seed_trees,
        seed_sources=seed_sources,
        retained_generated_trees=retained,
        history=history,
        diagnostics=diagnostics,
    )
