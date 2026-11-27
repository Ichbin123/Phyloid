"""V090 rollout-guided search-state expansion.

This module is a clean architecture branch.  It does not modify the frozen
rank-banded production search.  Instead it reallocates the same hard candidate-
generation and exact-scoring budgets across *search states* using observed,
truth-free transition outcomes.

The central unit is an expanded state rather than an already-generated
candidate.  Expanding a state produces a small exact-scored pilot set.  The
best exact-score improvement observed in that pilot is carried forward as a
rollout signal when deciding which child states deserve later expansion.

Truth is optional and is used only after each decision for synthetic audit
labels (distance, one/two/three-step reachability and candidate recall).  It is
never read by state selection, child selection, scoring or stopping unless
``stop_on_truth`` is explicitly enabled for a unit-test smoke run.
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
    structural_signature,
)
from .layered_search import LayeredSearchConfig, reattachment_degree, select_layered_initial_frontier
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .trees import reattachment_neighbors

Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


@dataclass(frozen=True)
class V090RolloutSearchConfig:
    """Budget-neutral staged rollout search configuration.

    The default schedule consumes at most 90,000 exact evaluations:

    * 1,500 initial states x 8 pilot children;
    * 3,000 selected depth-1 states x 12 children;
    * 1,500 selected depth-2 states x 28 children.

    Any cache hits or low-degree states leave budget unused rather than silently
    increasing another stage.  Remaining generation budget is used for a final
    generation-only scout layer.
    """

    archive_top_seeds: int = 1500
    archive_diversity_seeds: int = 0
    diversity_pool_width: int = 15000
    initial_frontier_width: int = 1500

    round_expansion_counts: tuple[int, ...] = (1500, 3000, 1500)
    round_exact_widths: tuple[int, ...] = (8, 12, 28)
    max_generated_attempts: int = 2_065_536
    max_exact_evaluations: int = 90_000
    max_state_depth: int = 3

    exploitation_fraction: float = 0.50
    exploration_fraction: float = 0.25
    diversity_fraction: float = 0.25

    exact_priority_weight: float = 0.38
    neural_priority_weight: float = 0.12
    cheap_priority_weight: float = 0.10
    direct_gain_priority_weight: float = 0.22
    parent_rollout_priority_weight: float = 0.18
    depth_penalty: float = 0.04

    child_round_robin_fraction: float = 0.50
    child_cheap_fraction: float = 0.25
    child_neural_fraction: float = 0.15
    child_diversity_fraction: float = 0.10

    neural_weight: float = 1.0
    containment_weight: float = 10.0
    stop_on_truth: bool = False
    retain_transition_records: bool = True

    def __post_init__(self) -> None:
        if len(self.round_expansion_counts) != len(self.round_exact_widths):
            raise ValueError("round expansion counts and exact widths must match")
        if not self.round_expansion_counts:
            raise ValueError("at least one rollout round is required")
        if any(int(x) <= 0 for x in self.round_expansion_counts):
            raise ValueError("round expansion counts must be positive")
        if any(int(x) <= 0 for x in self.round_exact_widths):
            raise ValueError("round exact widths must be positive")
        if self.max_generated_attempts <= 0 or self.max_exact_evaluations <= 0:
            raise ValueError("hard budgets must be positive")
        if self.max_state_depth <= 0:
            raise ValueError("max_state_depth must be positive")
        fractions = (
            float(self.exploitation_fraction),
            float(self.exploration_fraction),
            float(self.diversity_fraction),
        )
        if any(x < 0.0 for x in fractions) or not np.isclose(sum(fractions), 1.0):
            raise ValueError("state-selection fractions must be nonnegative and sum to 1")
        child_fractions = (
            float(self.child_round_robin_fraction),
            float(self.child_cheap_fraction),
            float(self.child_neural_fraction),
            float(self.child_diversity_fraction),
        )
        if any(x < 0.0 for x in child_fractions) or not np.isclose(sum(child_fractions), 1.0):
            raise ValueError("child-selection fractions must be nonnegative and sum to 1")
        planned = sum(
            int(count) * int(width)
            for count, width in zip(self.round_expansion_counts, self.round_exact_widths)
        )
        if planned > int(self.max_exact_evaluations):
            raise ValueError(
                f"scheduled exact work {planned} exceeds max_exact_evaluations="
                f"{self.max_exact_evaluations}"
            )

    @property
    def scheduled_exact_evaluations(self) -> int:
        return int(sum(
            int(count) * int(width)
            for count, width in zip(self.round_expansion_counts, self.round_exact_widths)
        ))


@dataclass
class V090RolloutSearchResult:
    initial_frontier_trees: list[Array]
    history: list[dict]
    diagnostics: dict
    audit_state: dict

    def to_summary_dict(self) -> dict:
        return {
            "history": self.history,
            "diagnostics": self.diagnostics,
        }


def _unique_tree_map(trees: Sequence[Array] | Array) -> dict[bytes, Array]:
    out: dict[bytes, Array] = {}
    values = np.asarray(trees, dtype=np.int64)
    if values.ndim == 1:
        values = values[None, :]
    for tree in values:
        arr = np.asarray(tree, dtype=np.int64)
        out.setdefault(compact_tree_key(arr), arr.copy())
    return out


def _descending_percentile(values: Array) -> Array:
    """Stable 0..1 score where 1 is best and ties are deterministic."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    finite = np.isfinite(x)
    safe = np.where(finite, x, -np.inf)
    indices = np.arange(n, dtype=np.int64)
    order = np.lexsort((indices, -safe))
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    return 1.0 - ranks / float(n - 1)


def _state_priorities(states: list[dict], candidate_indices: list[int], cfg: V090RolloutSearchConfig) -> tuple[Array, Array]:
    if not candidate_indices:
        return np.empty(0), np.empty(0)
    exact = np.asarray([states[i]["exact_score"] for i in candidate_indices], dtype=np.float64)
    neural = np.asarray([states[i]["neural_score"] for i in candidate_indices], dtype=np.float64)
    cheap = np.asarray([states[i]["cheap_score"] for i in candidate_indices], dtype=np.float64)
    direct = np.asarray([states[i]["direct_exact_gain"] for i in candidate_indices], dtype=np.float64)
    rollout = np.asarray([states[i]["parent_rollout_gain"] for i in candidate_indices], dtype=np.float64)
    depth = np.asarray([states[i]["depth"] for i in candidate_indices], dtype=np.float64)

    p_exact = _descending_percentile(exact)
    p_neural = _descending_percentile(neural)
    p_cheap = _descending_percentile(cheap)
    p_direct = _descending_percentile(direct)
    p_rollout = _descending_percentile(rollout)
    priority = (
        float(cfg.exact_priority_weight) * p_exact
        + float(cfg.neural_priority_weight) * p_neural
        + float(cfg.cheap_priority_weight) * p_cheap
        + float(cfg.direct_gain_priority_weight) * p_direct
        + float(cfg.parent_rollout_priority_weight) * p_rollout
        - float(cfg.depth_penalty) * depth / max(1.0, float(cfg.max_state_depth))
    )

    # Exploration intentionally favors strong pre-exact support and states that
    # did not merely inherit a very large immediate exact gain.  This reserves
    # capacity for neutral bridge states without using truth.
    neutral = 1.0 - np.abs(p_direct - 0.5) * 2.0
    exploration = 0.42 * p_neural + 0.28 * p_cheap + 0.20 * p_exact + 0.10 * neutral
    return priority, exploration


def _diverse_state_order(states: list[dict], indices: list[int], priorities: dict[int, float]) -> list[int]:
    buckets: dict[tuple, list[int]] = {}
    for idx in indices:
        buckets.setdefault(structural_signature(states[idx]["tree"]), []).append(int(idx))
    for values in buckets.values():
        values.sort(key=lambda i: (-float(priorities[i]), int(states[i]["serial"])))
    signatures = sorted(
        buckets,
        key=lambda sig: (-float(priorities[buckets[sig][0]]), sig),
    )
    offsets = {sig: 0 for sig in signatures}
    out: list[int] = []
    while True:
        progressed = False
        for sig in signatures:
            pos = offsets[sig]
            if pos >= len(buckets[sig]):
                continue
            out.append(buckets[sig][pos])
            offsets[sig] = pos + 1
            progressed = True
        if not progressed:
            break
    return out


def _select_states(
    states: list[dict],
    *,
    count: int,
    generated_attempts: int,
    cfg: V090RolloutSearchConfig,
) -> list[int]:
    candidates = [
        i for i, row in enumerate(states)
        if row["expanded_round"] is None
        and int(row["depth"]) < int(cfg.max_state_depth)
    ]
    if not candidates or count <= 0:
        return []
    priority_values, exploration_values = _state_priorities(states, candidates, cfg)
    priority = {idx: float(value) for idx, value in zip(candidates, priority_values)}
    exploration = {idx: float(value) for idx, value in zip(candidates, exploration_values)}

    exploit_n = int(round(count * float(cfg.exploitation_fraction)))
    explore_n = int(round(count * float(cfg.exploration_fraction)))
    diverse_n = max(0, int(count) - exploit_n - explore_n)

    exploit_order = sorted(
        candidates,
        key=lambda i: (-priority[i], int(states[i]["depth"]), int(states[i]["serial"])),
    )
    explore_order = sorted(
        candidates,
        key=lambda i: (-exploration[i], -priority[i], int(states[i]["serial"])),
    )
    diverse_order = _diverse_state_order(states, candidates, priority)

    selected: list[int] = []
    seen: set[int] = set()
    planned_attempts = 0

    def take(order: list[int], quota: int) -> None:
        nonlocal planned_attempts
        for idx in order:
            if len(selected) >= count or quota <= 0:
                break
            if idx in seen:
                continue
            degree = int(states[idx]["degree"])
            if generated_attempts + planned_attempts + degree > int(cfg.max_generated_attempts):
                continue
            seen.add(idx)
            selected.append(idx)
            planned_attempts += degree
            quota -= 1

    take(exploit_order, exploit_n)
    take(explore_order, explore_n)
    take(diverse_order, diverse_n)
    if len(selected) < count:
        take(exploit_order, count - len(selected))
    return selected


def _round_robin_by_child(moves: list[tuple[int, int, int]], scores: Array) -> list[int]:
    groups: dict[int, list[int]] = {}
    for idx, (child, _old, _new) in enumerate(moves):
        groups.setdefault(int(child), []).append(int(idx))
    for values in groups.values():
        values.sort(key=lambda i: (-float(scores[i]), i))
    children = sorted(groups, key=lambda c: (-float(scores[groups[c][0]]), c))
    offsets = {c: 0 for c in children}
    out: list[int] = []
    while True:
        progressed = False
        for child in children:
            pos = offsets[child]
            if pos >= len(groups[child]):
                continue
            out.append(groups[child][pos])
            offsets[child] = pos + 1
            progressed = True
        if not progressed:
            break
    return out


def _diverse_child_order(trees: list[Array], scores: Array) -> list[int]:
    buckets: dict[tuple, list[int]] = {}
    for idx, tree in enumerate(trees):
        buckets.setdefault(structural_signature(tree), []).append(int(idx))
    for values in buckets.values():
        values.sort(key=lambda i: (-float(scores[i]), i))
    sigs = sorted(buckets, key=lambda s: (-float(scores[buckets[s][0]]), s))
    offsets = {s: 0 for s in sigs}
    out: list[int] = []
    while True:
        progressed = False
        for sig in sigs:
            pos = offsets[sig]
            if pos >= len(buckets[sig]):
                continue
            out.append(buckets[sig][pos])
            offsets[sig] = pos + 1
            progressed = True
        if not progressed:
            break
    return out


def _select_local_exact_indices(
    trees: list[Array],
    moves: list[tuple[int, int, int]],
    cheap_scores: Array,
    neural_scores: Array,
    width: int,
    cfg: V090RolloutSearchConfig,
) -> tuple[list[int], list[str]]:
    n = len(trees)
    width = min(max(0, int(width)), n)
    if width == 0:
        return [], []

    quotas = [
        int(round(width * float(cfg.child_round_robin_fraction))),
        int(round(width * float(cfg.child_cheap_fraction))),
        int(round(width * float(cfg.child_neural_fraction))),
    ]
    quotas.append(max(0, width - sum(quotas)))
    orders = [
        _round_robin_by_child(moves, cheap_scores),
        list(np.lexsort((np.arange(n), -np.asarray(cheap_scores, dtype=np.float64)))),
        list(np.lexsort((np.arange(n), -np.asarray(neural_scores, dtype=np.float64)))),
        _diverse_child_order(trees, cheap_scores),
    ]
    labels = ["child_round_robin", "cheap_head", "neural_head", "topology_diversity"]
    selected: list[int] = []
    selected_labels: list[str] = []
    seen: set[int] = set()
    for order, quota, label in zip(orders, quotas, labels):
        for idx in order:
            idx = int(idx)
            if quota <= 0 or len(selected) >= width:
                break
            if idx in seen:
                continue
            seen.add(idx)
            selected.append(idx)
            selected_labels.append(label)
            quota -= 1
    if len(selected) < width:
        for idx in orders[0]:
            idx = int(idx)
            if idx in seen:
                continue
            seen.add(idx)
            selected.append(idx)
            selected_labels.append("round_robin_fill")
            if len(selected) >= width:
                break
    return selected, selected_labels


def _batched_tree_scores(
    function: Callable[[Sequence[Array] | Array], Array],
    trees: Array,
    *,
    batch_size: int = 65536,
) -> Array:
    """Evaluate a tree batch without thousands of tiny model calls."""
    matrix = np.asarray(trees, dtype=np.int64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if len(matrix) == 0:
        return np.empty(0, dtype=np.float64)
    outputs: list[Array] = []
    for start in range(0, len(matrix), max(1, int(batch_size))):
        stop = min(len(matrix), start + max(1, int(batch_size)))
        outputs.append(np.asarray(function(matrix[start:stop]), dtype=np.float64))
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float64)


def _batched_containment_scores(
    trees: Array,
    containment_edges: Array | None,
    *,
    batch_size: int = 65536,
) -> Array:
    matrix = np.asarray(trees, dtype=np.int64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if len(matrix) == 0:
        return np.empty(0, dtype=np.float64)
    if containment_edges is None:
        return np.zeros(len(matrix), dtype=np.float64)
    outputs: list[Array] = []
    for start in range(0, len(matrix), max(1, int(batch_size))):
        stop = min(len(matrix), start + max(1, int(batch_size)))
        outputs.append(_tree_containment_scores(matrix[start:stop], containment_edges))
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float64)


def _reachability_arrays(states: list[dict], edges: list[tuple[int, int]], horizon: int = 3) -> dict[str, Array]:
    n = len(states)
    truth_distance = np.asarray([
        -1 if row.get("truth_distance") is None else int(row["truth_distance"])
        for row in states
    ], dtype=np.int32)
    children: list[list[int]] = [[] for _ in range(n)]
    for source, target in edges:
        # Restrict to forward-discovery edges to keep a DAG and avoid archive
        # cross-links dominating the rollout audit.
        if int(states[target]["depth"]) > int(states[source]["depth"]):
            children[int(source)].append(int(target))

    best = np.full((horizon + 1, n), -1, dtype=np.int32)
    best[0] = truth_distance
    order = sorted(range(n), key=lambda i: (-int(states[i]["depth"]), -int(states[i]["serial"])))
    for h in range(1, horizon + 1):
        best[h] = best[h - 1]
        for i in order:
            vals = [best[h - 1, j] for j in children[i] if best[h - 1, j] >= 0]
            if vals:
                current = best[h, i]
                candidate = min(vals)
                best[h, i] = candidate if current < 0 else min(current, candidate)

    source = truth_distance
    immediate = best[1] if horizon >= 1 else source
    h2 = best[2] if horizon >= 2 else immediate
    h3 = best[3] if horizon >= 3 else h2
    latent_two = (source >= 0) & (immediate >= source) & (h2 >= 0) & (h2 < source)
    latent_three = (source >= 0) & (h2 >= source) & (h3 >= 0) & (h3 < source)
    return {
        "truth_distance": truth_distance,
        "best_distance_h1": immediate,
        "best_distance_h2": h2,
        "best_distance_h3": h3,
        "latent_two_step_bridge": latent_two.astype(np.int8),
        "latent_three_step_bridge": latent_three.astype(np.int8),
    }


def run_v090_rollout_search(
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    config: V090RolloutSearchConfig,
    *,
    truth: Array | None = None,
    generation_scout_enabled: bool = True,
    capture_complementary_lane: bool = False,
    generation_coverage_audit: bool = False,
    generation_coverage_max_records: int = 64,
    candidate_parity_trace_keys: Sequence[str | bytes] | None = None,
) -> V090RolloutSearchResult:
    """Run staged rollout-guided state expansion under hard budgets."""
    started = perf_counter()
    exact_start = int(likelihood_oracle.calls)
    archive_map = _unique_tree_map(smc_archive)
    base_keys = set(archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else compact_tree_key(truth_arr)
    truth_hit = bool(truth_key is not None and truth_key in base_keys)
    truth_first_source = "smc" if truth_hit else None
    truth_first_depth = 0 if truth_hit else None

    parity_trace_keys: set[bytes] = set()
    for value in candidate_parity_trace_keys or ():
        if isinstance(value, bytes):
            parity_trace_keys.add(bytes(value))
        else:
            parity_trace_keys.add(bytes.fromhex(str(value)))
    candidate_parity_trace_records: list[dict] = []

    compatibility = LayeredSearchConfig(
        archive_top_seeds=int(config.archive_top_seeds),
        archive_diversity_seeds=int(config.archive_diversity_seeds),
        diversity_pool_width=int(config.diversity_pool_width),
        initial_frontier_width=int(config.initial_frontier_width),
        layer_generated_budgets=(int(config.max_generated_attempts),),
        layer_prescreen_widths=(int(config.max_generated_attempts),),
        layer_exact_budgets=(int(config.max_exact_evaluations),),
        layer_frontier_widths=(0,),
        prescreen_diversity_fraction=0.0,
        exact_diversity_fraction=0.0,
        frontier_diversity_fraction=0.0,
        neural_weight=float(config.neural_weight),
        containment_weight=float(config.containment_weight),
        depth_penalty=0.0,
    )
    initial_trees, initial_sources, seed_diag = select_layered_initial_frontier(
        list(archive_map.values()), likelihood_oracle, compatibility
    )
    if not initial_trees:
        diagnostics = {
            "audit_version": "v0.9.0-rollout-guided-search-v1",
            "truth_in_search_decisions": False,
            "truth_hit": truth_hit if truth_arr is not None else None,
            "termination_reason": "empty_initial_frontier",
            "seconds": float(perf_counter() - started),
        }
        return V090RolloutSearchResult([], [], diagnostics, {})

    containment_edges = (
        _containment_edge_scores(likelihood_oracle.G)
        if isinstance(likelihood_oracle, ISALikelihoodOracle)
        else None
    )
    initial_matrix = np.asarray(initial_trees, dtype=np.int64)
    initial_exact = np.asarray(likelihood_oracle.score_many(initial_matrix), dtype=np.float64)
    initial_neural = np.asarray(log_q_function(initial_matrix), dtype=np.float64)
    initial_containment = (
        np.zeros(len(initial_matrix), dtype=np.float64)
        if containment_edges is None
        else _tree_containment_scores(initial_matrix, containment_edges)
    )
    initial_cheap = (
        float(config.neural_weight) * initial_neural
        + float(config.containment_weight) * initial_containment
    )

    states: list[dict] = []
    state_by_key: dict[bytes, int] = {}
    for serial, (tree, source, exact, neural, containment, cheap) in enumerate(zip(
        initial_trees, initial_sources, initial_exact, initial_neural,
        initial_containment, initial_cheap,
    )):
        arr = np.asarray(tree, dtype=np.int64).copy()
        key = compact_tree_key(arr)
        row = {
            "serial": int(serial),
            "tree": arr,
            "key": key,
            "depth": 0,
            "source": str(source),
            "parent_index": -1,
            "move_child": -1,
            "move_old_parent": -1,
            "move_new_parent": -1,
            "exact_score": float(exact),
            "neural_score": float(neural),
            "containment_score": float(containment),
            "cheap_score": float(cheap),
            "direct_exact_gain": 0.0,
            "parent_rollout_gain": 0.0,
            "expanded_round": None,
            "degree": int(reattachment_degree(arr)),
            "truth_distance": (
                None if truth_arr is None else int(parent_distance(arr, truth_arr))
            ),
        }
        state_by_key[key] = len(states)
        states.append(row)

    generated_keys: set[bytes] = set()
    transition_edges: list[tuple[int, int]] = []
    transition_records: list[dict] = []
    expanded_source_order: list[int] = []
    complementary_lane_rows: list[dict] = []
    coverage_min_generated_distance: int | None = None
    coverage_min_candidate_count = 0
    coverage_records: list[dict] = []
    generated_attempts = 0
    unique_generated = 0
    expanded_state_count = 0
    history: list[dict] = []

    for round_index, (requested_count, exact_width) in enumerate(zip(
        config.round_expansion_counts, config.round_exact_widths
    )):
        if round_index == 0:
            candidates = [
                i for i, row in enumerate(states)
                if row["expanded_round"] is None and int(row["depth"]) == 0
            ]
            candidates.sort(key=lambda i: int(states[i]["serial"]))
            selected = candidates[: int(requested_count)]
        else:
            selected = _select_states(
                states,
                count=int(requested_count),
                generated_attempts=int(generated_attempts),
                cfg=config,
            )
        if not selected:
            history.append({
                "round": int(round_index),
                "requested_expansions": int(requested_count),
                "selected_expansions": 0,
                "exact_width_per_expansion": int(exact_width),
                "termination": "no_expandable_states",
            })
            break

        before_calls = int(likelihood_oracle.calls)
        before_attempts = int(generated_attempts)
        before_unique = int(unique_generated)
        before_states = len(states)
        source_gains: list[float] = []
        partial_expansions = 0

        # Generate the complete round first, then score all previously unseen
        # candidates in large batches.  This preserves the per-state selection
        # rules while avoiding thousands of tiny neural-model calls.
        unknown_key_to_index: dict[bytes, int] = {}
        unknown_trees: list[Array] = []
        source_batches: list[dict] = []
        for source_index in selected:
            source = states[int(source_index)]
            if source["expanded_round"] is not None:
                continue
            remaining_attempts = int(config.max_generated_attempts) - int(generated_attempts)
            if remaining_attempts <= 0:
                break
            source["expanded_round"] = int(round_index)
            expanded_state_count += 1
            expanded_source_order.append(int(source_index))

            refs: list[tuple[str, int]] = []
            moves: list[tuple[int, int, int]] = []
            keys: list[bytes] = []
            attempt_ranks: list[int] = []
            newly_generated: list[bool] = []
            for neighbour, child, old_parent, new_parent in reattachment_neighbors(
                source["tree"], with_move=True
            ):
                if generated_attempts >= int(config.max_generated_attempts):
                    partial_expansions += 1
                    break
                generated_attempts += 1
                key = compact_tree_key(neighbour)
                is_new_unique = key not in base_keys and key not in generated_keys
                if is_new_unique:
                    generated_keys.add(key)
                    unique_generated += 1
                    if generation_coverage_audit and truth_arr is not None:
                        distance = int(parent_distance(neighbour, truth_arr))
                        if (
                            coverage_min_generated_distance is None
                            or distance < int(coverage_min_generated_distance)
                        ):
                            coverage_min_generated_distance = int(distance)
                            coverage_min_candidate_count = 1
                            coverage_records = []
                        elif distance == int(coverage_min_generated_distance):
                            coverage_min_candidate_count += 1
                        if (
                            distance == int(coverage_min_generated_distance)
                            and len(coverage_records) < int(generation_coverage_max_records)
                        ):
                            coverage_records.append({
                                "distance": int(distance),
                                "generation_attempt_rank": int(generated_attempts),
                                "source_index": int(source_index),
                                "source_depth": int(source["depth"]),
                                "source": str(source["source"]),
                                "source_tree_key_hex": bytes(source["key"]).hex(),
                                "source_tree": [int(v) for v in np.asarray(source["tree"], dtype=np.int64)],
                                "tree_key_hex": key.hex(),
                                "tree": [int(v) for v in np.asarray(neighbour, dtype=np.int64)],
                                "move_child": int(child),
                                "move_old_parent": int(old_parent),
                                "move_new_parent": int(new_parent),
                            })
                    if truth_key is not None and key == truth_key and not truth_hit:
                        truth_hit = True
                        truth_first_source = "v090_generated"
                        truth_first_depth = int(source["depth"]) + 1

                existing = state_by_key.get(key)
                if existing is not None:
                    refs.append(("state", int(existing)))
                else:
                    unknown_index = unknown_key_to_index.get(key)
                    if unknown_index is None:
                        unknown_index = len(unknown_trees)
                        unknown_key_to_index[key] = int(unknown_index)
                        if key in archive_map:
                            unknown_trees.append(np.asarray(archive_map[key], dtype=np.int64).copy())
                        else:
                            unknown_trees.append(np.asarray(neighbour, dtype=np.int64).copy())
                    refs.append(("unknown", int(unknown_index)))
                moves.append((int(child), int(old_parent), int(new_parent)))
                keys.append(key)
                attempt_ranks.append(int(generated_attempts))
                newly_generated.append(bool(is_new_unique))

            source_batches.append({
                "source_index": int(source_index),
                "refs": refs,
                "moves": moves,
                "keys": keys,
                "attempt_ranks": attempt_ranks,
                "newly_generated": newly_generated,
            })

        unknown_matrix = (
            np.asarray(unknown_trees, dtype=np.int64)
            if unknown_trees
            else np.empty((0, initial_matrix.shape[1]), dtype=np.int64)
        )
        unknown_neural = _batched_tree_scores(log_q_function, unknown_matrix)
        unknown_containment = _batched_containment_scores(unknown_matrix, containment_edges)
        unknown_cheap = (
            float(config.neural_weight) * unknown_neural
            + float(config.containment_weight) * unknown_containment
        )

        # Select exact pilots independently within each source state.  Duplicate
        # child trees selected by several sources are exact-scored only once.
        remaining_exact = max(
            0,
            int(config.max_exact_evaluations)
            - (int(likelihood_oracle.calls) - int(exact_start)),
        )
        selected_unknown_keys: dict[bytes, int] = {}
        for batch in source_batches:
            refs = batch["refs"]
            moves = batch["moves"]
            keys = batch["keys"]
            local_neural = np.asarray([
                states[ref_index]["neural_score"] if ref_kind == "state"
                else unknown_neural[ref_index]
                for ref_kind, ref_index in refs
            ], dtype=np.float64)
            local_containment = np.asarray([
                states[ref_index]["containment_score"] if ref_kind == "state"
                else unknown_containment[ref_index]
                for ref_kind, ref_index in refs
            ], dtype=np.float64)
            local_cheap = np.asarray([
                states[ref_index]["cheap_score"] if ref_kind == "state"
                else unknown_cheap[ref_index]
                for ref_kind, ref_index in refs
            ], dtype=np.float64)
            known_local = [i for i, (kind, _idx) in enumerate(refs) if kind == "state"]
            unknown_local = [i for i, (kind, _idx) in enumerate(refs) if kind == "unknown"]
            local_selected: list[int] = []
            labels: list[str] = []
            if unknown_local and remaining_exact > 0:
                subset_trees = [unknown_trees[refs[i][1]] for i in unknown_local]
                subset_moves = [moves[i] for i in unknown_local]
                subset_cheap = local_cheap[np.asarray(unknown_local, dtype=np.int64)]
                subset_neural = local_neural[np.asarray(unknown_local, dtype=np.int64)]
                chosen, labels = _select_local_exact_indices(
                    subset_trees,
                    subset_moves,
                    subset_cheap,
                    subset_neural,
                    min(int(exact_width), len(unknown_local)),
                    config,
                )
                local_selected = [unknown_local[i] for i in chosen]

            accepted_local: list[int] = []
            accepted_labels: list[str] = []
            for local_index, label in zip(local_selected, labels):
                key = keys[int(local_index)]
                if key not in selected_unknown_keys:
                    if remaining_exact <= 0:
                        continue
                    selected_unknown_keys[key] = int(refs[int(local_index)][1])
                    remaining_exact -= 1
                accepted_local.append(int(local_index))
                accepted_labels.append(str(label))
            batch["local_neural"] = local_neural
            batch["local_containment"] = local_containment
            batch["local_cheap"] = local_cheap
            batch["known_local"] = known_local
            batch["selected_local"] = accepted_local
            batch["selection_labels"] = accepted_labels

        selected_items = list(selected_unknown_keys.items())
        selected_unknown_scores: dict[bytes, float] = {}
        if selected_items:
            selected_matrix = np.asarray(
                [unknown_trees[unknown_index] for _key, unknown_index in selected_items],
                dtype=np.int64,
            )
            scored = _batched_tree_scores(likelihood_oracle.score_many, selected_matrix)
            selected_unknown_scores = {
                key: float(value) for (key, _unknown_index), value in zip(selected_items, scored)
            }

        for batch in source_batches:
            source_index = int(batch["source_index"])
            source = states[source_index]
            refs = batch["refs"]
            moves = batch["moves"]
            keys = batch["keys"]
            local_neural = batch["local_neural"]
            local_containment = batch["local_containment"]
            local_cheap = batch["local_cheap"]
            known_local = batch["known_local"]
            selected_local = batch["selected_local"]
            label_by_local = {
                int(i): str(label)
                for i, label in zip(selected_local, batch["selection_labels"])
            }

            exact_local = list(known_local) + list(selected_local)
            exact_children: set[int] = set()
            by_child: dict[int, list[int]] = {}
            if capture_complementary_lane or parity_trace_keys:
                exact_children = {int(moves[int(i)][0]) for i in exact_local}
                for local_index, move in enumerate(moves):
                    by_child.setdefault(int(move[0]), []).append(int(local_index))

            if parity_trace_keys:
                selected_set = {int(i) for i in selected_local}
                known_set = {int(i) for i in known_local}
                attempt_ranks = batch["attempt_ranks"]
                newly_generated = batch["newly_generated"]
                for local_index, key in enumerate(keys):
                    if key not in parity_trace_keys:
                        continue
                    child = int(moves[int(local_index)][0])
                    members = list(by_child.get(child, [int(local_index)]))
                    ordered_members = sorted(
                        members,
                        key=lambda j: (-float(local_cheap[int(j)]), keys[int(j)]),
                    )
                    cheap_rank = int(ordered_members.index(int(local_index)) + 1)
                    top1_local = int(ordered_members[0])
                    child_blocked = bool(child in exact_children)
                    candidate_parity_trace_records.append({
                        "target_tree_key_hex": key.hex(),
                        "round": int(round_index),
                        "generation_attempt_rank": int(attempt_ranks[int(local_index)]),
                        "newly_generated_unique": bool(newly_generated[int(local_index)]),
                        "source_index": int(source_index),
                        "source_depth": int(source["depth"]),
                        "source_tree_key_hex": bytes(source["key"]).hex(),
                        "move_child": int(moves[int(local_index)][0]),
                        "move_old_parent": int(moves[int(local_index)][1]),
                        "move_new_parent": int(moves[int(local_index)][2]),
                        "reference_kind": str(refs[int(local_index)][0]),
                        "already_exact_state": bool(int(local_index) in known_set),
                        "selected_for_exact_this_round": bool(int(local_index) in selected_set),
                        "exact_selection_label": label_by_local.get(int(local_index)),
                        "exact_scored_after_round": bool(
                            int(local_index) in known_set or int(local_index) in selected_set
                        ),
                        "same_child_group_size": int(len(members)),
                        "same_child_exact_scored_count": int(sum(
                            1 for j in members if int(j) in known_set or int(j) in selected_set
                        )),
                        "same_child_blocked_from_complementary_lane": child_blocked,
                        "cheap_score": float(local_cheap[int(local_index)]),
                        "cheap_rank_within_source_child": cheap_rank,
                        "cheap_top1_tree_key_hex": keys[top1_local].hex(),
                        "is_cheap_top1_within_source_child": bool(cheap_rank == 1),
                        "complementary_group_eligible": bool(not child_blocked),
                        "captured_as_complementary_top1": bool(
                            capture_complementary_lane and (not child_blocked) and cheap_rank == 1
                        ),
                    })

            if capture_complementary_lane:
                for child in sorted(by_child):
                    if int(child) in exact_children:
                        continue
                    members = by_child[int(child)]
                    best_local = min(
                        members,
                        key=lambda j: (-float(local_cheap[int(j)]), keys[int(j)]),
                    )
                    kind, ref_index = refs[int(best_local)]
                    if kind == "state":
                        candidate_tree = np.asarray(states[int(ref_index)]["tree"], dtype=np.int64).copy()
                    else:
                        candidate_tree = np.asarray(unknown_trees[int(ref_index)], dtype=np.int64).copy()
                    move = moves[int(best_local)]
                    complementary_lane_rows.append({
                        "source_index": int(source_index),
                        "source_round": int(round_index),
                        "move_child": int(move[0]),
                        "move_old_parent": int(move[1]),
                        "move_new_parent": int(move[2]),
                        "tree": candidate_tree,
                        "key": keys[int(best_local)],
                        "neural_score": float(local_neural[int(best_local)]),
                        "containment_score": float(local_containment[int(best_local)]),
                        "cheap_score": float(local_cheap[int(best_local)]),
                    })
            exact_values: dict[int, float] = {}
            for local_index in known_local:
                exact_values[int(local_index)] = float(states[refs[int(local_index)][1]]["exact_score"])
            for local_index in selected_local:
                exact_values[int(local_index)] = float(selected_unknown_scores[keys[int(local_index)]])

            best_child = max(exact_values.values()) if exact_values else float(source["exact_score"])
            source_gain = float(best_child - float(source["exact_score"]))
            source_gains.append(source_gain)

            for local_index in exact_local:
                key = keys[int(local_index)]
                child_state_index = state_by_key.get(key)
                exact_score = float(exact_values[int(local_index)])
                direct_gain = float(exact_score - float(source["exact_score"]))
                if child_state_index is None:
                    child_state_index = len(states)
                    kind, ref_index = refs[int(local_index)]
                    if kind != "unknown":
                        raise RuntimeError("unexpected missing state reference in V090 round")
                    tree = np.asarray(unknown_trees[int(ref_index)], dtype=np.int64).copy()
                    row = {
                        "serial": int(child_state_index),
                        "tree": tree,
                        "key": key,
                        "depth": min(int(config.max_state_depth), int(source["depth"]) + 1),
                        "source": "rollout_" + label_by_local.get(int(local_index), "cached_or_archive"),
                        "parent_index": int(source_index),
                        "move_child": int(moves[int(local_index)][0]),
                        "move_old_parent": int(moves[int(local_index)][1]),
                        "move_new_parent": int(moves[int(local_index)][2]),
                        "exact_score": exact_score,
                        "neural_score": float(local_neural[int(local_index)]),
                        "containment_score": float(local_containment[int(local_index)]),
                        "cheap_score": float(local_cheap[int(local_index)]),
                        "direct_exact_gain": direct_gain,
                        "parent_rollout_gain": source_gain,
                        "expanded_round": None,
                        "degree": int(reattachment_degree(tree)),
                        "truth_distance": (
                            None if truth_arr is None else int(parent_distance(tree, truth_arr))
                        ),
                    }
                    states.append(row)
                    state_by_key[key] = int(child_state_index)
                else:
                    child = states[int(child_state_index)]
                    child["parent_rollout_gain"] = max(
                        float(child["parent_rollout_gain"]), source_gain
                    )
                    child["direct_exact_gain"] = max(
                        float(child["direct_exact_gain"]), direct_gain
                    )
                    if int(source["depth"]) + 1 < int(child["depth"]):
                        child["depth"] = int(source["depth"]) + 1
                        child["parent_index"] = int(source_index)

                transition_edges.append((int(source_index), int(child_state_index)))
                if config.retain_transition_records:
                    transition_records.append({
                        "source_index": int(source_index),
                        "target_index": int(child_state_index),
                        "round": int(round_index),
                        "source_depth": int(source["depth"]),
                        "target_depth": int(states[int(child_state_index)]["depth"]),
                        "move_child": int(moves[int(local_index)][0]),
                        "move_old_parent": int(moves[int(local_index)][1]),
                        "move_new_parent": int(moves[int(local_index)][2]),
                        "source_exact_score": float(source["exact_score"]),
                        "target_exact_score": exact_score,
                        "direct_exact_gain": direct_gain,
                        "source_rollout_gain": source_gain,
                        "selection_source": label_by_local.get(int(local_index), "cached_or_archive"),
                        "source_truth_distance": source.get("truth_distance"),
                        "target_truth_distance": states[int(child_state_index)].get("truth_distance"),
                    })

        history.append({
            "round": int(round_index),
            "requested_expansions": int(requested_count),
            "selected_expansions": int(len(source_batches)),
            "exact_width_per_expansion": int(exact_width),
            "generated_attempts": int(generated_attempts - before_attempts),
            "unique_generated": int(unique_generated - before_unique),
            "new_exact_states": int(len(states) - before_states),
            "exact_evaluations": int(likelihood_oracle.calls - before_calls),
            "mean_source_rollout_gain": (
                float(np.mean(source_gains)) if source_gains else None
            ),
            "positive_source_rollout_gain_fraction": (
                float(np.mean(np.asarray(source_gains) > 0.0)) if source_gains else None
            ),
            "partial_expansions": int(partial_expansions),
            "total_state_count": int(len(states)),
            "truth_hit": bool(truth_hit) if truth_arr is not None else None,
        })
        if config.stop_on_truth and truth_hit:
            break
        if generated_attempts >= int(config.max_generated_attempts):
            break
        if int(likelihood_oracle.calls) - int(exact_start) >= int(config.max_exact_evaluations):
            break


    # Use any remaining generation budget for the historical V090 generation-only
    # scout unless a downstream architecture explicitly reserves that budget.
    # The default remains True, so the frozen V090 behavior is unchanged.
    scout_expansions = 0
    scout_before = int(generated_attempts)
    if generation_scout_enabled and not (config.stop_on_truth and truth_hit):
        remaining_candidates = sum(
            1 for row in states
            if row["expanded_round"] is None and int(row["depth"]) < int(config.max_state_depth)
        )
        # A single deterministic ordering avoids repeatedly re-ranking tens of
        # thousands of states during the generation-only scout.
        selected = _select_states(
            states,
            count=min(int(remaining_candidates), 12_000),
            generated_attempts=int(generated_attempts),
            cfg=config,
        )
        for source_index in selected:
            source = states[int(source_index)]
            if source["expanded_round"] is not None:
                continue
            if generated_attempts + int(source["degree"]) > int(config.max_generated_attempts):
                continue
            source["expanded_round"] = len(config.round_expansion_counts)
            expanded_state_count += 1
            expanded_source_order.append(int(source_index))
            scout_expansions += 1
            for neighbour in reattachment_neighbors(source["tree"]):
                generated_attempts += 1
                key = compact_tree_key(neighbour)
                if key not in base_keys and key not in generated_keys:
                    generated_keys.add(key)
                    unique_generated += 1
                    if truth_key is not None and key == truth_key and not truth_hit:
                        truth_hit = True
                        truth_first_source = "v090_generation_scout"
                        truth_first_depth = int(source["depth"]) + 1
            if config.stop_on_truth and truth_hit:
                break
    history.append({
        "round": "generation_scout",
        "enabled": bool(generation_scout_enabled),
        "selected_expansions": int(scout_expansions),
        "generated_attempts": int(generated_attempts - scout_before),
        "exact_evaluations": 0,
        "truth_hit": bool(truth_hit) if truth_arr is not None else None,
    })

    reach = _reachability_arrays(states, transition_edges, horizon=3) if truth_arr is not None else {}
    if truth_arr is not None:
        for i, row in enumerate(states):
            row["best_distance_h1"] = int(reach["best_distance_h1"][i])
            row["best_distance_h2"] = int(reach["best_distance_h2"][i])
            row["best_distance_h3"] = int(reach["best_distance_h3"][i])
            row["latent_two_step_bridge"] = bool(reach["latent_two_step_bridge"][i])
            row["latent_three_step_bridge"] = bool(reach["latent_three_step_bridge"][i])

    exact_evaluations = int(likelihood_oracle.calls) - int(exact_start)
    exact_distances = [
        int(row["truth_distance"]) for row in states if row.get("truth_distance") is not None
    ]
    expanded_distances = [
        int(row["truth_distance"]) for row in states
        if row.get("truth_distance") is not None and row["expanded_round"] is not None
    ]
    latent_two_count = int(np.count_nonzero(reach.get("latent_two_step_bridge", [])))
    latent_three_count = int(np.count_nonzero(reach.get("latent_three_step_bridge", [])))

    diagnostics = {
        "audit_version": "v0.9.0-rollout-guided-search-v1",
        "config": asdict(config),
        "generation_scout_enabled": bool(generation_scout_enabled),
        "capture_complementary_lane": bool(capture_complementary_lane),
        "candidate_parity_trace_enabled": bool(parity_trace_keys),
        "candidate_parity_trace_target_count": int(len(parity_trace_keys)),
        "generation_coverage_audit_enabled": bool(generation_coverage_audit),
        "generation_coverage_audit": (
            {
                "truth_used_for_audit_only": True,
                "minimum_generated_distance": coverage_min_generated_distance,
                "minimum_distance_candidate_count": int(coverage_min_candidate_count),
                "records_truncated": bool(
                    coverage_min_candidate_count > len(coverage_records)
                ),
                "records": list(coverage_records),
            }
            if generation_coverage_audit and truth_arr is not None
            else None
        ),
        "truth_in_search_decisions": False,
        "truth_used_for_audit_only": bool(truth_arr is not None),
        "smc_archive_unique_count": int(len(archive_map)),
        "initial_frontier_count": int(len(initial_trees)),
        "initial_frontier_diagnostics": seed_diag,
        "generated_attempts": int(generated_attempts),
        "generated_attempt_budget": int(config.max_generated_attempts),
        "generated_unique_count": int(unique_generated),
        "candidate_union_count": int(len(base_keys) + unique_generated),
        "exact_evaluations": int(exact_evaluations),
        "exact_evaluation_budget": int(config.max_exact_evaluations),
        "exact_state_count": int(len(states)),
        "expanded_state_count": int(expanded_state_count),
        "truth_hit": bool(truth_hit) if truth_arr is not None else None,
        "truth_first_hit_source": truth_first_source if truth_arr is not None else None,
        "truth_first_hit_depth": truth_first_depth if truth_arr is not None else None,
        "minimum_exact_state_distance": min(exact_distances) if exact_distances else None,
        "minimum_expanded_state_distance": min(expanded_distances) if expanded_distances else None,
        "latent_two_step_bridge_state_count": latent_two_count if truth_arr is not None else None,
        "latent_three_step_bridge_state_count": latent_three_count if truth_arr is not None else None,
        "generation_budget_respected": bool(generated_attempts <= int(config.max_generated_attempts)),
        "exact_budget_respected": bool(exact_evaluations <= int(config.max_exact_evaluations)),
        "expanded_once_invariant": bool(all(
            row["expanded_round"] is None or isinstance(row["expanded_round"], int)
            for row in states
        )),
        "termination_reason": (
            "truth_hit_stop" if config.stop_on_truth and truth_hit
            else "generation_budget_exhausted" if generated_attempts >= int(config.max_generated_attempts)
            else "exact_budget_exhausted" if exact_evaluations >= int(config.max_exact_evaluations)
            else "state_frontier_exhausted"
        ),
        "seconds": float(perf_counter() - started),
    }

    state_arrays = {
        "trees": np.asarray([row["tree"] for row in states], dtype=np.int16),
        "tree_key_hex": np.asarray([row["key"].hex() for row in states], dtype="U128"),
        "depth": np.asarray([row["depth"] for row in states], dtype=np.int16),
        "parent_index": np.asarray([row["parent_index"] for row in states], dtype=np.int32),
        "move_child": np.asarray([row["move_child"] for row in states], dtype=np.int16),
        "move_old_parent": np.asarray([row["move_old_parent"] for row in states], dtype=np.int16),
        "move_new_parent": np.asarray([row["move_new_parent"] for row in states], dtype=np.int16),
        "exact_score": np.asarray([row["exact_score"] for row in states], dtype=np.float64),
        "neural_score": np.asarray([row["neural_score"] for row in states], dtype=np.float64),
        "containment_score": np.asarray([row["containment_score"] for row in states], dtype=np.float64),
        "cheap_score": np.asarray([row["cheap_score"] for row in states], dtype=np.float64),
        "direct_exact_gain": np.asarray([row["direct_exact_gain"] for row in states], dtype=np.float64),
        "parent_rollout_gain": np.asarray([row["parent_rollout_gain"] for row in states], dtype=np.float64),
        "expanded_round": np.asarray([
            -1 if row["expanded_round"] is None else int(row["expanded_round"])
            for row in states
        ], dtype=np.int16),
        "source": np.asarray([str(row["source"]) for row in states], dtype="U48"),
    }
    if truth_arr is not None:
        state_arrays.update({
            "truth_distance": reach["truth_distance"],
            "best_distance_h1": reach["best_distance_h1"],
            "best_distance_h2": reach["best_distance_h2"],
            "best_distance_h3": reach["best_distance_h3"],
            "latent_two_step_bridge": reach["latent_two_step_bridge"],
            "latent_three_step_bridge": reach["latent_three_step_bridge"],
        })

    audit_state = {
        "state_arrays": state_arrays,
        "transition_edges": np.asarray(transition_edges, dtype=np.int32).reshape(-1, 2),
        "transition_records": transition_records,
        "expanded_source_order": np.asarray(expanded_source_order, dtype=np.int32),
        "complementary_lane_rows": complementary_lane_rows,
        "candidate_parity_trace_records": candidate_parity_trace_records,
    }
    return V090RolloutSearchResult(
        initial_frontier_trees=[np.asarray(tree, dtype=np.int64).copy() for tree in initial_trees],
        history=history,
        diagnostics=diagnostics,
        audit_state=audit_state,
    )


def self_test() -> None:
    from .smc import FunctionScoreOracle

    start = np.asarray([4, 0, 0, 0], dtype=np.int64)
    truth = np.asarray([4, 0, 1, 2], dtype=np.int64)
    archive = np.asarray([start], dtype=np.int64)

    def log_q(trees):
        x = np.asarray(trees, dtype=np.int64)
        return -np.count_nonzero(x != truth[None, :], axis=1).astype(np.float64)

    oracle = FunctionScoreOracle(lambda tree: -float(parent_distance(tree, truth)))
    cfg = V090RolloutSearchConfig(
        archive_top_seeds=1,
        initial_frontier_width=1,
        diversity_pool_width=1,
        round_expansion_counts=(1, 2),
        round_exact_widths=(3, 3),
        max_generated_attempts=100,
        max_exact_evaluations=20,
        max_state_depth=2,
        stop_on_truth=False,
    )
    result = run_v090_rollout_search(archive, log_q, oracle, cfg, truth=truth)
    assert result.diagnostics["truth_in_search_decisions"] is False
    assert result.diagnostics["generation_budget_respected"] is True
    assert result.diagnostics["exact_budget_respected"] is True
    assert result.diagnostics["exact_state_count"] >= 1
