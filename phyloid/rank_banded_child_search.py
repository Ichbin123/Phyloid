"""Provenance-aware rank-banded multi-child search with bounded audit layers.

A unique candidate tree may be generated from several source trees.  v0.3.9 keeps every such provenance while scoring the tree only once.  Exact allocation
and per-child frontier protection are triggered when *any* provenance is
eligible.  A source-parent ISA champion fallback additionally protects the
best exact-scored child of every source, including children not chosen by the
suspiciousness selector.

``truth`` is accepted only for synthetic diagnostics.  With the default
``stop_on_truth=False`` it cannot affect generation, scoring, frontier
selection, or stopping.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .observable_corridor import audit_observable_rankings
from .route_value_ranker import (
    ROUTE_FEATURE_NAMES,
    build_route_preexact_features,
    hard_negative_route_indices,
    load_route_ranker_cached,
    merge_fixed_budget_allocation,
    stratified_positive_route_indices,
)
from .candidate_mil_ranker import (
    CANDIDATE_FEATURE_NAMES,
    build_candidate_mil_features,
    hard_negative_candidate_indices,
    load_candidate_ranker_cached,
    merge_fixed_budget_candidate_allocation,
    stratified_positive_candidate_indices,
)
from .corridor_candidate_ranker import (
    CorridorCandidateRanker,
    corridor_candidate_classes,
    hard_distractor_indices,
    hard_non_descent_indices,
    load_corridor_ranker_cached,
    merge_fixed_budget_corridor_allocation,
    stratified_corridor_positive_indices,
)
from .state_value_ranker import (
    STATE_VALUE_FEATURE_NAMES,
    build_state_context,
    build_state_conditioned_features,
    dense_value_sample_indices,
    load_state_value_ranker_cached,
    merge_fixed_budget_state_value_allocation,
    mined_value_indices,
    truth_progress_targets,
)
from .advantage_ranker import (
    ADVANTAGE_FEATURE_NAMES,
    AdvantageRanker,
    advantage_sample_indices,
    load_advantage_ranker_cached,
    merge_fixed_budget_advantage_allocation,
    mined_advantage_indices,
    state_normalized_advantage,
)

from .anytime_search import (
    _containment_edge_scores,
    _tree_containment_scores,
    compact_tree_key,
    parent_distance,
)
from .child_first_search import (
    SELECTOR_LOW_CURRENT_NEURAL_EDGE,
    SELECTOR_NEURAL_GAIN_LOW_EDGE_MIN_RANK,
    VALID_CHILD_SELECTORS,
    ChildFirstSearchResult,
    _budget_records_in_order,
    _mean_neural_edges,
    select_child_first_initial_frontier,
    select_suspicious_children,
)
from .layered_search import (
    LayeredSearchConfig,
    _compact_storage_dtype,
    _frontier_score,
    _structurally_diverse_indices,
    _top_indices_fast,
    _unique_tree_map,
    reattachment_degree,
)
from .smc import FunctionScoreOracle, ISALikelihoodOracle
from .stratified_search import _count_labels, _count_sources, _parent_coverage_stats
from .trees import reattachment_neighbors

Array = np.ndarray
ScoreOracle = ISALikelihoodOracle | FunctionScoreOracle


def _maximin_spread_order(length: int) -> tuple[int, ...]:
    """Return a nested endpoint-inclusive spread order for ``range(length)``.

    Prefixes are deterministic and cover the full sorted stratum rather than
    only its best-scoring head.  The first two positions are the head and tail;
    subsequent positions maximize distance to all previously selected indices.
    Ties prefer the lower original rank.
    """
    size = int(length)
    if size <= 0:
        return ()
    order = [0]
    selected = {0}
    if size > 1:
        order.append(size - 1)
        selected.add(size - 1)
    while len(order) < size:
        candidate = max(
            (index for index in range(size) if index not in selected),
            key=lambda index: (
                min(abs(index - chosen) for chosen in selected),
                -index,
            ),
        )
        order.append(int(candidate))
        selected.add(int(candidate))
    return tuple(order)


def _archive_rank_band_index(
    archive_rank: int, cutoffs: Sequence[int]
) -> int:
    """Return the configured source-rank band index for ``archive_rank``."""
    for index, cutoff in enumerate(cutoffs):
        if int(archive_rank) <= int(cutoff):
            return int(index)
    return max(0, len(tuple(cutoffs)) - 1)


def _iter_archive_depth_stratified_exact_packets(
    candidates_by_group: dict[tuple[int, int], set[int]],
    selected_children: dict[int, list[int]],
    source_archive_ranks: Array,
    cheap_scores: Array,
    *,
    rank_cutoffs: Sequence[int],
    local_topk: int,
    band_round_robin: bool = False,
    geometric_shoulder_radius: int = 0,
    rank1_requested_depth_override: int = 0,
):
    """Yield unique exact-reserve candidates in bounded packet order.

    Defaults reproduce the v0.5.4 archive-band-priority order exactly.  The
    optional v0.5.7 development controls are budget-neutral:

    * ``band_round_robin`` interleaves packet rows across source-rank bands
      instead of exhausting the earliest band first.
    * ``geometric_shoulder_radius`` emits local-depth neighbours around each
      geometric packet depth immediately after the geometric candidate.

    These controls do not increase the exact budget or reserve width.  They
    only change which candidates occupy the frozen reserve slots.
    """
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    cheap_scores = np.asarray(cheap_scores, dtype=np.float64)
    topk = max(1, int(local_topk))
    shoulder_radius = max(0, int(geometric_shoulder_radius))
    rank1_depth = max(0, int(rank1_requested_depth_override))

    # band -> (archive rank, geometric depth) -> group records
    bands: dict[int, dict[tuple[int, int], list[dict]]] = {}
    for parent_index, children in selected_children.items():
        archive_rank = int(source_archive_ranks[int(parent_index)])
        band_index = _archive_rank_band_index(archive_rank, rank_cutoffs)
        for child_rank, child in enumerate(children, start=1):
            ordered = sorted(
                candidates_by_group.get((int(parent_index), int(child)), set()),
                key=lambda index: (-float(cheap_scores[index]), int(index)),
            )
            if not ordered:
                continue
            if int(child_rank) == 1 and rank1_depth > 0:
                requested_depth = min(topk, rank1_depth)
            else:
                requested_depth = min(topk, 2 ** min(int(child_rank), 30))
            actual_depth = min(int(requested_depth), len(ordered))
            deep_candidate = int(ordered[actual_depth - 1])
            champion = int(ordered[0])
            record = {
                "parent_index": int(parent_index),
                "child": int(child),
                "child_rank": int(child_rank),
                "archive_rank": int(archive_rank),
                "requested_depth": int(requested_depth),
                "actual_depth": int(actual_depth),
                "ordered_candidates": tuple(int(value) for value in ordered),
                "deep_candidate": int(deep_candidate),
                "champion_candidate": int(champion),
                "deep_score": float(cheap_scores[deep_candidate]),
                "champion_score": float(cheap_scores[champion]),
            }
            key = (int(archive_rank), int(requested_depth))
            bands.setdefault(int(band_index), {}).setdefault(key, []).append(record)

    def _metadata(
        *,
        band_index: int,
        archive_rank: int,
        requested_depth: int,
        row: dict,
        spread_index: int,
        local_rank: int,
        packet_phase: str,
        group_count: int,
    ) -> dict:
        return {
            "band_index": int(band_index),
            "archive_rank": int(archive_rank),
            "requested_local_rank": int(local_rank),
            "stratum_local_depth": int(requested_depth),
            "actual_local_rank": int(local_rank),
            "selected_child_rank": int(row["child_rank"]),
            "source_parent_index": int(row["parent_index"]),
            "selected_child": int(row["child"]),
            "stratum_group_count": int(group_count),
            "group_spread_rank": int(spread_index + 1),
            "packet_phase": str(packet_phase),
        }

    def _iter_band_rows(band_index: int):
        strata = bands[int(band_index)]
        ordered_strata: list[tuple[tuple[int, int], list[dict]]] = []
        for key in sorted(strata):
            groups = sorted(
                strata[key],
                key=lambda row: (
                    -float(row["deep_score"]),
                    -float(row["champion_score"]),
                    int(row["parent_index"]),
                    int(row["child"]),
                    int(row["child_rank"]),
                ),
            )
            spread = _maximin_spread_order(len(groups))
            ordered_strata.append((key, [groups[index] for index in spread]))

        maximum_group_count = max(
            (len(groups) for _, groups in ordered_strata), default=0
        )

        # Cover geometric packets and their bounded local-depth shoulders.
        # Shoulder candidates are adjacent to the deterministic geometric
        # position and are emitted before moving to the next spread group.
        for spread_index in range(maximum_group_count):
            for (archive_rank, requested_depth), groups in ordered_strata:
                if spread_index >= len(groups):
                    continue
                row = groups[spread_index]
                actual_depth = int(row["actual_depth"])
                group_count = len(groups)
                candidate = int(row["deep_candidate"])
                yield candidate, (
                    "exact_group_archive_depth_packet_"
                    f"childrank{row['child_rank']}_localrank{actual_depth}"
                ), _metadata(
                    band_index=band_index,
                    archive_rank=archive_rank,
                    requested_depth=requested_depth,
                    row=row,
                    spread_index=spread_index,
                    local_rank=actual_depth,
                    packet_phase="geometric_depth",
                    group_count=group_count,
                )

                ordered_candidates = row["ordered_candidates"]
                maximum_local_rank = min(topk, len(ordered_candidates))
                shoulder_ranks: list[int] = []
                for delta in range(1, shoulder_radius + 1):
                    for local_rank in (actual_depth - delta, actual_depth + delta):
                        if local_rank <= 1 or local_rank > maximum_local_rank:
                            continue
                        if local_rank == actual_depth or local_rank in shoulder_ranks:
                            continue
                        shoulder_ranks.append(int(local_rank))
                for local_rank in shoulder_ranks:
                    shoulder_candidate = int(ordered_candidates[local_rank - 1])
                    yield shoulder_candidate, (
                        "exact_group_archive_depth_packet_"
                        f"childrank{row['child_rank']}_localrank{local_rank}"
                    ), _metadata(
                        band_index=band_index,
                        archive_rank=archive_rank,
                        requested_depth=requested_depth,
                        row=row,
                        spread_index=spread_index,
                        local_rank=local_rank,
                        packet_phase="geometric_shoulder",
                        group_count=group_count,
                    )

        # Champion coverage remains the final fallback in each band.
        for spread_index in range(maximum_group_count):
            for (archive_rank, requested_depth), groups in ordered_strata:
                if spread_index >= len(groups):
                    continue
                row = groups[spread_index]
                candidate = int(row["champion_candidate"])
                yield candidate, (
                    "exact_group_archive_depth_packet_"
                    f"childrank{row['child_rank']}_localrank1"
                ), _metadata(
                    band_index=band_index,
                    archive_rank=archive_rank,
                    requested_depth=requested_depth,
                    row=row,
                    spread_index=spread_index,
                    local_rank=1,
                    packet_phase="group_champion",
                    group_count=len(groups),
                )

    seen_candidates: set[int] = set()
    band_indices = sorted(bands)
    if not bool(band_round_robin):
        for band_index in band_indices:
            for candidate, label, metadata in _iter_band_rows(band_index):
                candidate = int(candidate)
                if candidate in seen_candidates:
                    continue
                seen_candidates.add(candidate)
                yield candidate, label, metadata
        return

    iterators = {
        int(band_index): iter(_iter_band_rows(int(band_index)))
        for band_index in band_indices
    }
    active = list(band_indices)
    while active:
        next_active: list[int] = []
        for band_index in active:
            iterator = iterators[int(band_index)]
            try:
                candidate, label, metadata = next(iterator)
            except StopIteration:
                continue
            next_active.append(int(band_index))
            candidate = int(candidate)
            if candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)
            yield candidate, label, metadata
        active = next_active


def _iter_legacy_adaptive_exact_packets(
    candidates_by_group: dict[tuple[int, int], set[int]],
    selected_children: dict[int, list[int]],
    source_archive_ranks: Array,
    cheap_scores: Array,
    *,
    rank_cutoffs: Sequence[int],
    local_topk: int,
    adaptive_band_round_robin: bool,
    adaptive_geometric_shoulder_radius: int,
    adaptive_rank1_requested_depth: int = 0,
    legacy_adaptive_interleave: bool = False,
):
    """Yield the configured packet stream or a legacy/adaptive 1:1 merge.

    The hybrid mode is budget-neutral.  It alternates one unique candidate from
    the frozen v0.5.5 packet order with one unique candidate from the configured
    band/shoulder order.  Legacy is emitted first in every round, so a legacy
    candidate at rank ``r`` appears no later than hybrid rank ``2*r - 1``.
    Cross-stream duplicates consume no reserve slot.
    """
    adaptive_kwargs = dict(
        rank_cutoffs=rank_cutoffs,
        local_topk=local_topk,
        band_round_robin=adaptive_band_round_robin,
        geometric_shoulder_radius=adaptive_geometric_shoulder_radius,
        rank1_requested_depth_override=adaptive_rank1_requested_depth,
    )
    if not bool(legacy_adaptive_interleave) or (
        not bool(adaptive_band_round_robin)
        and int(adaptive_geometric_shoulder_radius) <= 0
    ):
        for candidate, label, metadata in (
            _iter_archive_depth_stratified_exact_packets(
                candidates_by_group,
                selected_children,
                source_archive_ranks,
                cheap_scores,
                **adaptive_kwargs,
            )
        ):
            yield candidate, label, {
                **metadata,
                "packet_stream": "adaptive",
            }
        return

    streams = [
        (
            "legacy",
            iter(_iter_archive_depth_stratified_exact_packets(
                candidates_by_group,
                selected_children,
                source_archive_ranks,
                cheap_scores,
                rank_cutoffs=rank_cutoffs,
                local_topk=local_topk,
                band_round_robin=False,
                geometric_shoulder_radius=0,
            )),
        ),
        (
            "adaptive",
            iter(_iter_archive_depth_stratified_exact_packets(
                candidates_by_group,
                selected_children,
                source_archive_ranks,
                cheap_scores,
                **adaptive_kwargs,
            )),
        ),
    ]
    seen_candidates: set[int] = set()
    active = list(streams)
    while active:
        next_active = []
        for stream_name, iterator in active:
            while True:
                try:
                    candidate, label, metadata = next(iterator)
                except StopIteration:
                    break
                candidate = int(candidate)
                if candidate in seen_candidates:
                    continue
                seen_candidates.add(candidate)
                next_active.append((stream_name, iterator))
                yield candidate, label, {
                    **metadata,
                    "packet_stream": str(stream_name),
                }
                break
        active = next_active


@dataclass(frozen=True)
class RankBandedChildSearchConfig:
    """Configuration for provenance-aware rank-banded child search."""

    archive_top_seeds: int = 1500
    archive_diversity_seeds: int = 0
    diversity_pool_width: int = 15000
    initial_frontier_width: int = 1500

    layer_generated_budgets: tuple[int, ...] = (400_000, 1_200_000)
    layer_exact_budgets: tuple[int, ...] = (50_000, 0)
    layer_frontier_widths: tuple[int, ...] = (6000, 0)

    child_selector: str = SELECTOR_NEURAL_GAIN_LOW_EDGE_MIN_RANK

    # Inclusive archive-rank cutoffs.  Sources ranked 1--500 select four
    # suspicious children, ranks 501--1000 select three, and ranks
    # 1001--1500 select one.
    selected_child_rank_cutoffs: tuple[int, ...] = (500, 1000, 1500)
    selected_children_per_band: tuple[int, ...] = (4, 3, 1)

    # Protect local ISA branches independently within each selected-child
    # group: ranks 1--100 keep top-6, 101--1000 top-3, 1001--1500 top-1.
    child_frontier_rank_cutoffs: tuple[int, ...] = (100, 1000, 1500)
    child_frontier_local_topk: tuple[int, ...] = (6, 3, 1)

    # Preserve the best exact-scored candidate from every source parent before
    # any broad local-rank allocation.  v0.4.0 appended these champions after
    # child protection, which allowed the protected set to consume the whole
    # frontier (Case 10).
    source_parent_champion: bool = True
    reserve_source_parent_champions: bool = True

    # Preserve one exact ISA champion for every selected (source, child) group.
    # This is the minimum coverage layer for the suspicious-child partition.
    reserve_selected_group_champions: bool = True

    # Rescue candidates just outside the hard local-rank band when multiple
    # provenance routes support them and their exact score is nearly tied with
    # the group champion.  The Case-30 signature has candidate-level minima
    # local rank 6, source-parent rank 24, gap 0.011, provenance count 5, but
    # those minima occur on different routes and therefore require fusion.
    adaptive_near_tie_rescue: bool = True

    # Fuse complementary support across all selected-child provenance routes.
    # A candidate may have its strongest local-rank, source-parent-rank, and
    # group-score-gap evidence on different generation routes.  Requiring all
    # three signals on one route recreates a first-provenance-style bottleneck.
    near_tie_cross_provenance_union: bool = True

    near_tie_max_local_rank: int = 8
    near_tie_max_source_parent_rank: int = 32
    near_tie_score_gap: float = 0.05
    near_tie_min_provenance: int = 2
    near_tie_max_candidates: int = 2500

    # v0.4.3/v0.4.4 structural-pool diagnostics.  v0.4.5 promotes the
    # non-overlapping incremental candidates into a bounded production rescue.
    # The baseline v0.4.2 policy is still evaluated first, so eligibility and
    # ranks remain truth-independent and directly comparable to the audits.
    structural_pool_audit: bool = True
    incremental_structural_pool_audit: bool = True
    incremental_structural_rescue: bool = True
    parent_beam_incremental_rescue_cap: int = 384
    global_structural_incremental_rescue_cap: int = 384
    parent_beam_max_source_parent_rank: int = 8
    parent_beam_max_local_rank: int = 5
    parent_beam_min_provenance: int = 2
    global_structural_max_global_rank: int = 3000
    global_structural_max_source_parent_rank: int = 16
    global_structural_max_local_rank: int = 8
    global_structural_min_provenance: int = 2

    neural_weight: float = 1.0
    containment_weight: float = 10.0
    depth_penalty: float = 0.5

    retain_generated_trees: bool = False
    stop_on_truth: bool = False

    # v0.4.7 truth-aware diagnostics.  These fields are audit-only: the
    # recorded distances, ranks, and rejection reasons are populated after or
    # alongside the normal selection decisions and are never read by the
    # production policy.  The record cap bounds JSON size and diagnostic work.
    failure_triage_audit: bool = False
    failure_triage_max_records_per_depth: int = 64

    # v0.4.9 precision probes.  Exact-capacity and descent-corridor audits are
    # truth-aware diagnostics and default off.  The post-rescue spillover is an
    # explicit experimental selector variant; zero preserves v0.4.8 behavior.
    exact_capacity_audit: bool = False
    exact_capacity_max_records_per_depth: int = 64
    descent_corridor_audit: bool = False
    descent_corridor_max_sources_per_depth: int = 16
    descent_corridor_max_neighbors_per_source: int = 64
    # v0.5.9 stage-2 truth-aware diagnostics.  These flags only enrich
    # audit output; they never participate in production selection.
    descent_corridor_exact_capacity_audit: bool = False
    descent_corridor_exact_capacity_max_records_per_depth: int = 64
    # v0.5.9 Stage-23 truth-aware audit.  Measure each corridor target's
    # rank in a hypothetical budget-neutral lane containing the local-rank-2
    # candidate from every non-primary (selected-child rank >= 2) group.
    # This is diagnostic only; it does not alter exact composition.
    descent_corridor_nonprimary_local2_audit: bool = False
    initial_archive_seed_audit: bool = False
    initial_archive_seed_audit_max_records: int = 64

    # v0.5.9 stage-10: decision-neutral per-layer rescue rank audit.  On
    # expandable layers, measure how far truth-relevant generated candidates
    # sit outside the current exact pool (cheap rank) or outside the actual
    # post-budget frontier (ISA/cheap rank).  Truth identifies records only;
    # no production selector consumes these values.
    layer_rescue_audit: bool = False
    layer_rescue_audit_max_records_per_depth: int = 64

    # Stage-25 decision-neutral cross-miss audit.  It ranks truth-identified
    # descent gateways under pre-registered observable rules, but no rule is
    # consumed by production selection.  Top-k controls measure whether the
    # same rule also promotes many ordinary candidates.
    observable_corridor_audit: bool = False
    observable_corridor_max_records_per_depth: int = 64
    observable_corridor_control_topk: int = 512

    # v0.6.1 route-conditional value-of-exact-evaluation ranking.  The model
    # operates on individual provenance routes, not candidate-level minima.
    # Truth and exact ISA can appear only in development supervision/audits.
    v061_route_dataset_audit: bool = False
    v061_route_dataset_max_positives_per_depth: int = 512
    v061_route_dataset_max_negatives_per_depth: int = 2048
    v061_ranker_audit: bool = False
    v061_ranker_control_topk: int = 512
    v061_ranker_model_path: str = ""
    v061_ranker_model_sha256: str = ""
    v061_exact_allocator_enabled: bool = False
    v061_exact_coverage_slots: int = 5000

    # v0.6.2 candidate-level multiple-instance retrieval.  Provenance routes
    # are pooled into a candidate representation before ranking.  A first-pass
    # dataset uses baseline-hard negatives; an optional mining pass exports the
    # model's full-pool top false positives for second-stage training.
    v062_candidate_dataset_audit: bool = False
    v062_candidate_dataset_max_positives_per_depth: int = 256
    v062_candidate_dataset_max_negatives_per_depth: int = 1024
    v062_ranker_audit: bool = False
    v062_ranker_control_topk: int = 512
    v062_ranker_model_path: str = ""
    v062_ranker_model_sha256: str = ""
    v062_mining_audit: bool = False
    v062_mining_max_positives_per_depth: int = 256
    v062_mining_max_negatives_per_depth: int = 2048
    v062_exact_allocator_enabled: bool = False
    v062_exact_coverage_slots: int = 5000

    # v0.6.3 corridor-conditional candidate ranking.  Supervision distinguishes
    # global-corridor positives (A), local-descent distractors (B), and
    # non-descent candidates (C).  Truth is development-only.
    v063_corridor_dataset_audit: bool = False
    v063_dataset_max_corridor_per_depth: int = 256
    v063_dataset_max_distractors_per_depth: int = 1024
    v063_dataset_max_non_descent_per_depth: int = 1024
    v063_ranker_audit: bool = False
    v063_ranker_control_topk: int = 512
    v063_ranker_model_path: str = ""
    v063_ranker_model_sha256: str = ""
    v063_mining_audit: bool = False
    v063_mining_max_corridor_per_depth: int = 256
    v063_mining_max_distractors_per_depth: int = 2048
    v063_mining_max_non_descent_per_depth: int = 2048
    v063_exact_allocator_enabled: bool = False
    v063_exact_coverage_slots: int = 5000

    # v0.6.4 state-conditioned dense value allocation. Synthetic truth provides
    # a signed progress teacher d_min(state)-d(candidate) for development only.
    # Deployment features are candidate observables plus truth-free state
    # summaries and the known exact budget.
    v064_value_dataset_audit: bool = False
    v064_dataset_max_candidates_per_depth: int = 4096
    v064_ranker_audit: bool = False
    v064_ranker_control_topk: int = 512
    v064_ranker_model_path: str = ""
    v064_ranker_model_sha256: str = ""
    v064_mining_audit: bool = False
    v064_mining_max_candidates_per_depth: int = 4096
    v064_exact_allocator_enabled: bool = False
    v064_exact_coverage_slots: int = 5000

    # v0.6.5 state-normalized advantage allocation. Truth-derived progress
    # is converted to a within-state 0..1 teacher for development only.
    # Deployment reuses the v0.6.4 truth-free candidate+state feature schema.
    v065_advantage_dataset_audit: bool = False
    v065_dataset_max_candidates_per_depth: int = 4096
    v065_ranker_audit: bool = False
    v065_ranker_control_topk: int = 512
    v065_ranker_model_path: str = ""
    v065_ranker_model_sha256: str = ""
    v065_mining_audit: bool = False
    v065_mining_max_candidates_per_depth: int = 4096
    v065_exact_allocator_enabled: bool = False
    v065_exact_coverage_slots: int = 5000

    # v0.5.9 stage-11 production A/B.  These bounded, truth-independent
    # rescues apply only to expandable layers.  Exact rescue swaps the tail of
    # the current exact pool for top-cheap outsiders; frontier rescue prioritizes
    # top-ISA and/or top-cheap exact outsiders ahead of the existing post-budget
    # frontier while preserving both frontier width and next-layer generation
    # attempt budget.  Empty/zero tuples preserve stage-9 behavior.
    layer_rescue_enabled: bool = False
    layer_exact_cheap_swap_slots: tuple[int, ...] = ()
    layer_frontier_isa_rescue_slots: tuple[int, ...] = ()
    layer_frontier_cheap_rescue_slots: tuple[int, ...] = ()

    # v0.5.9 stage-7 truth-aware terminal-closure audit.  This simulates
    # exact/frontier selection on the existing zero-exact terminal generation
    # layer without changing the production search trajectory.  It answers
    # whether a bounded one-hop closure could expand a distance-1 terminal
    # candidate while preserving all earlier handoff semantics.
    terminal_closure_audit: bool = False
    terminal_closure_audit_exact_budget: int = 20_000
    terminal_closure_audit_frontier_widths: tuple[int, ...] = (64, 128, 256, 512, 1024, 2000)
    terminal_closure_audit_max_records: int = 64

    # v0.5.9 stage-8: decision-neutral audit of budget-neutral terminal
    # rescue swaps.  Starting from the stage-7 closure pool, swap a bounded
    # number of current exact tail candidates for top-cheap candidates that
    # were not admitted, then measure how many ISA/cheap rescue slots would
    # be needed on top of a fixed structural terminal frontier.
    terminal_closure_rescue_audit: bool = False
    terminal_closure_rescue_exact_swap_slots: tuple[int, ...] = (0, 64, 128, 256, 512, 1024, 2048)
    terminal_closure_rescue_frontier_width: int = 256
    terminal_closure_rescue_max_records: int = 64

    # v0.5.9 stage-9 production candidate.  Defaults keep the frozen r4
    # trajectory unchanged.  When explicitly enabled, the already-generated
    # terminal layer receives one bounded exact/frontier closure and one final
    # generation-only expansion.  The exact pool keeps a fixed width by
    # replacing its tail with top-cheap outsiders before any ISA scoring; the
    # frontier similarly replaces its structural tail with top-ISA outsiders.
    # Earlier layer counts and handoff semantics are untouched.
    terminal_closure_enabled: bool = False
    terminal_closure_exact_budget: int = 20_000
    terminal_closure_exact_cheap_swap_slots: int = 1_024
    terminal_closure_frontier_width: int = 256
    terminal_closure_frontier_isa_rescue_slots: int = 1
    terminal_closure_generated_budget: int = 65_536

    post_rescue_adaptive_near_tie_spillover_slots: int = 0

    # v0.5.1 admission-correction admission experiments.  Every field defaults to
    # zero/off, so the v0.4.9 production selector is reproduced exactly unless
    # an explicit probe profile enables a lane.
    exact_group_round_robin_reserve_slots: int = 0
    exact_group_round_robin_local_topk: int = 8

    # v0.5.7 development-only packet coverage controls.  Defaults preserve
    # the validated v0.5.5 behavior.  The optional mode interleaves source-rank
    # bands and admits bounded local-depth shoulders without adding slots.
    exact_packet_band_round_robin: bool = False
    exact_packet_geometric_shoulder_radius: int = 0
    # v0.5.9 Stage-19 audit knob.  Zero preserves the frozen geometric mapping.
    # A positive value changes only the adaptive stream's child-rank-1 anchor;
    # the legacy stream remains at local depth 2 in hybrid mode.
    exact_packet_adaptive_rank1_depth: int = 0
    # Budget-neutral compatibility merge.  When enabled, alternate the frozen
    # legacy packet stream with the configured band/shoulder packet stream.
    # This preserves deep legacy ranks while retaining the Case40 coverage fix.
    exact_packet_legacy_adaptive_interleave: bool = False
    # Carry a bounded number of geometric-packet group champions into the
    # exact-score frontier.  This is active only in explicit v0.5.2 probes.
    exact_packet_frontier_slots: int = 0

    # v0.5.0 compatibility alias: protect a subset of candidates already in
    # the baseline frontier.  v0.5.1 supersedes this with a pre-frontier
    # admission lane because Case 89 was rejected before baseline selection.
    post_rescue_observable_proxy_slots: int = 0

    # Admit a bounded observable-proxy pool before the broad near-tie frontier
    # quota.  Zero preserves the v0.4.9/v0.5.0 production selector exactly.
    observable_proxy_frontier_slots: int = 0
    observable_proxy_min_local_rank: int = 6
    observable_proxy_max_local_rank: int = 8
    observable_proxy_min_source_parent_rank: int = 17
    observable_proxy_max_source_parent_rank: int = 32
    observable_proxy_max_selected_child_rank: int = 2
    observable_proxy_max_score_gap: float = 0.04
    observable_proxy_min_provenance: int = 3
    observable_proxy_min_exact_global_rank: int = 3001

    # Audit-only matched negative sampling and observable feature export for
    # descent-corridor records.  This is used to determine whether a deployable
    # proxy can distinguish legal distance-decreasing moves from other moves.
    corridor_proxy_audit: bool = False
    corridor_proxy_max_non_descending_per_source: int = 64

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
        if self.layer_exact_budgets[-1] != 0:
            raise ValueError("the terminal layer exact budget must be zero")
        if self.child_selector not in VALID_CHILD_SELECTORS:
            raise ValueError(f"unknown child selector: {self.child_selector}")
        self._validate_bands(
            self.selected_child_rank_cutoffs,
            self.selected_children_per_band,
            "selected-child",
        )
        self._validate_bands(
            self.child_frontier_rank_cutoffs,
            self.child_frontier_local_topk,
            "child-frontier",
        )
        for values in (
            self.layer_generated_budgets,
            self.layer_exact_budgets,
            self.layer_frontier_widths,
        ):
            if any(int(value) < 0 for value in values):
                raise ValueError("layer budgets cannot be negative")
        if int(self.near_tie_max_local_rank) <= 0:
            raise ValueError("near_tie_max_local_rank must be positive")
        if int(self.near_tie_max_source_parent_rank) <= 0:
            raise ValueError("near_tie_max_source_parent_rank must be positive")
        for name in (
            "parent_beam_max_source_parent_rank",
            "parent_beam_max_local_rank",
            "parent_beam_min_provenance",
            "global_structural_max_global_rank",
            "global_structural_max_source_parent_rank",
            "global_structural_max_local_rank",
            "global_structural_min_provenance",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "parent_beam_incremental_rescue_cap",
            "global_structural_incremental_rescue_cap",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        if float(self.near_tie_score_gap) < 0:
            raise ValueError("near_tie_score_gap cannot be negative")
        if int(self.near_tie_min_provenance) <= 0:
            raise ValueError("near_tie_min_provenance must be positive")
        if int(self.near_tie_max_candidates) < 0:
            raise ValueError("near_tie_max_candidates cannot be negative")
        for name in (
            "failure_triage_max_records_per_depth",
            "exact_capacity_max_records_per_depth",
            "descent_corridor_max_sources_per_depth",
            "descent_corridor_max_neighbors_per_source",
            "descent_corridor_exact_capacity_max_records_per_depth",
            "initial_archive_seed_audit_max_records",
            "layer_rescue_audit_max_records_per_depth",
            "observable_corridor_max_records_per_depth",
            "observable_corridor_control_topk",
            "v061_route_dataset_max_positives_per_depth",
            "v061_route_dataset_max_negatives_per_depth",
            "v061_ranker_control_topk",
            "v061_exact_coverage_slots",
            "v062_candidate_dataset_max_positives_per_depth",
            "v062_candidate_dataset_max_negatives_per_depth",
            "v062_ranker_control_topk",
            "v062_mining_max_positives_per_depth",
            "v062_mining_max_negatives_per_depth",
            "v062_exact_coverage_slots",
            "v063_dataset_max_corridor_per_depth",
            "v063_dataset_max_distractors_per_depth",
            "v063_dataset_max_non_descent_per_depth",
            "v063_ranker_control_topk",
            "v063_mining_max_corridor_per_depth",
            "v063_mining_max_distractors_per_depth",
            "v063_mining_max_non_descent_per_depth",
            "v063_exact_coverage_slots",
            "v064_dataset_max_candidates_per_depth",
            "v064_ranker_control_topk",
            "v064_mining_max_candidates_per_depth",
            "v064_exact_coverage_slots",
            "v065_dataset_max_candidates_per_depth",
            "v065_ranker_control_topk",
            "v065_mining_max_candidates_per_depth",
            "v065_exact_coverage_slots",
            "terminal_closure_audit_exact_budget",
            "terminal_closure_audit_max_records",
            "terminal_closure_rescue_frontier_width",
            "terminal_closure_rescue_max_records",
            "terminal_closure_exact_budget",
            "terminal_closure_exact_cheap_swap_slots",
            "terminal_closure_frontier_width",
            "terminal_closure_frontier_isa_rescue_slots",
            "terminal_closure_generated_budget",
            "post_rescue_adaptive_near_tie_spillover_slots",
            "exact_group_round_robin_reserve_slots",
            "exact_group_round_robin_local_topk",
            "exact_packet_geometric_shoulder_radius",
            "exact_packet_adaptive_rank1_depth",
            "exact_packet_frontier_slots",
            "post_rescue_observable_proxy_slots",
            "observable_proxy_frontier_slots",
            "observable_proxy_min_local_rank",
            "observable_proxy_max_local_rank",
            "observable_proxy_min_source_parent_rank",
            "observable_proxy_max_source_parent_rank",
            "observable_proxy_max_selected_child_rank",
            "observable_proxy_min_provenance",
            "observable_proxy_min_exact_global_rank",
            "corridor_proxy_max_non_descending_per_source",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in (
            "layer_exact_cheap_swap_slots",
            "layer_frontier_isa_rescue_slots",
            "layer_frontier_cheap_rescue_slots",
        ):
            if any(int(value) < 0 for value in getattr(self, name)):
                raise ValueError(f"{name} cannot contain negative values")
        if any(int(value) <= 0 for value in self.terminal_closure_audit_frontier_widths):
            raise ValueError("terminal_closure_audit_frontier_widths must be positive")
        if tuple(sorted(int(value) for value in self.terminal_closure_audit_frontier_widths)) != tuple(
            int(value) for value in self.terminal_closure_audit_frontier_widths
        ):
            raise ValueError("terminal_closure_audit_frontier_widths must be increasing")
        if any(int(value) < 0 for value in self.terminal_closure_rescue_exact_swap_slots):
            raise ValueError("terminal_closure_rescue_exact_swap_slots cannot be negative")
        if tuple(sorted(int(value) for value in self.terminal_closure_rescue_exact_swap_slots)) != tuple(
            int(value) for value in self.terminal_closure_rescue_exact_swap_slots
        ):
            raise ValueError("terminal_closure_rescue_exact_swap_slots must be increasing")
        if int(self.terminal_closure_rescue_frontier_width) <= 0:
            raise ValueError("terminal_closure_rescue_frontier_width must be positive")
        if bool(self.terminal_closure_enabled):
            if int(self.terminal_closure_exact_budget) <= 0:
                raise ValueError("enabled terminal_closure_exact_budget must be positive")
            if int(self.terminal_closure_frontier_width) <= 0:
                raise ValueError("enabled terminal_closure_frontier_width must be positive")
            if int(self.terminal_closure_generated_budget) <= 0:
                raise ValueError("enabled terminal_closure_generated_budget must be positive")
            if int(self.terminal_closure_exact_cheap_swap_slots) > int(
                self.terminal_closure_exact_budget
            ):
                raise ValueError(
                    "terminal_closure_exact_cheap_swap_slots cannot exceed exact budget"
                )
            if int(self.terminal_closure_frontier_isa_rescue_slots) > int(
                self.terminal_closure_frontier_width
            ):
                raise ValueError(
                    "terminal_closure_frontier_isa_rescue_slots cannot exceed frontier width"
                )
        if int(self.exact_group_round_robin_local_topk) <= 0:
            raise ValueError("exact_group_round_robin_local_topk must be positive")
        if bool(self.v061_exact_allocator_enabled) and bool(self.layer_rescue_enabled):
            raise ValueError(
                "v0.6.1 route-value exact allocation cannot be combined with legacy layer rescue"
            )
        if (
            bool(self.v061_exact_allocator_enabled) or bool(self.v061_ranker_audit)
        ) and not str(self.v061_ranker_model_path):
            raise ValueError("v0.6.1 route-ranker model path is required")
        if bool(self.v062_exact_allocator_enabled) and bool(self.layer_rescue_enabled):
            raise ValueError(
                "v0.6.2 candidate-MIL exact allocation cannot be combined with legacy layer rescue"
            )
        if (
            bool(self.v062_exact_allocator_enabled)
            or bool(self.v062_ranker_audit)
            or bool(self.v062_mining_audit)
        ) and not str(self.v062_ranker_model_path):
            raise ValueError("v0.6.2 candidate-MIL ranker model path is required")
        if bool(self.v063_exact_allocator_enabled) and bool(self.layer_rescue_enabled):
            raise ValueError(
                "v0.6.3 corridor exact allocation cannot be combined with legacy layer rescue"
            )
        if (
            bool(self.v063_exact_allocator_enabled)
            or bool(self.v063_ranker_audit)
            or bool(self.v063_mining_audit)
        ) and not str(self.v063_ranker_model_path):
            raise ValueError("v0.6.3 corridor ranker model path is required")
        if bool(self.v064_exact_allocator_enabled) and bool(self.layer_rescue_enabled):
            raise ValueError(
                "v0.6.4 state-value exact allocation cannot be combined with legacy layer rescue"
            )
        if (
            bool(self.v064_exact_allocator_enabled)
            or bool(self.v064_ranker_audit)
            or bool(self.v064_mining_audit)
        ) and not str(self.v064_ranker_model_path):
            raise ValueError("v0.6.4 state-value ranker model path is required")
        if bool(self.v065_exact_allocator_enabled) and bool(self.layer_rescue_enabled):
            raise ValueError(
                "v0.6.5 advantage exact allocation cannot be combined with legacy layer rescue"
            )
        if (
            bool(self.v065_exact_allocator_enabled)
            or bool(self.v065_ranker_audit)
            or bool(self.v065_mining_audit)
        ) and not str(self.v065_ranker_model_path):
            raise ValueError("v0.6.5 advantage ranker model path is required")
        if sum(bool(x) for x in (
            self.v061_exact_allocator_enabled, self.v062_exact_allocator_enabled,
            self.v063_exact_allocator_enabled, self.v064_exact_allocator_enabled,
            self.v065_exact_allocator_enabled,
        )) > 1:
            raise ValueError("v0.6.1-v0.6.5 exact allocators are mutually exclusive")
        if (
            int(self.post_rescue_observable_proxy_slots) > 0
            and int(self.observable_proxy_frontier_slots) > 0
            and int(self.post_rescue_observable_proxy_slots)
            != int(self.observable_proxy_frontier_slots)
        ):
            raise ValueError(
                "legacy and pre-frontier observable proxy slots conflict"
            )
        if int(self.observable_proxy_min_local_rank) <= 0:
            raise ValueError("observable_proxy_min_local_rank must be positive")
        if int(self.observable_proxy_max_local_rank) < int(
            self.observable_proxy_min_local_rank
        ):
            raise ValueError("observable proxy local-rank interval is invalid")
        if int(self.observable_proxy_min_source_parent_rank) <= 0:
            raise ValueError(
                "observable_proxy_min_source_parent_rank must be positive"
            )
        if int(self.observable_proxy_max_source_parent_rank) < int(
            self.observable_proxy_min_source_parent_rank
        ):
            raise ValueError("observable proxy source-parent interval is invalid")
        if int(self.observable_proxy_max_selected_child_rank) <= 0:
            raise ValueError(
                "observable_proxy_max_selected_child_rank must be positive"
            )
        if float(self.observable_proxy_max_score_gap) < 0:
            raise ValueError("observable_proxy_max_score_gap cannot be negative")

    @staticmethod
    def _validate_bands(
        cutoffs: Sequence[int], values: Sequence[int], label: str
    ) -> None:
        if len(cutoffs) != len(values) or not cutoffs:
            raise ValueError(f"{label} cutoffs and values must be non-empty and match")
        if tuple(sorted(int(value) for value in cutoffs)) != tuple(int(value) for value in cutoffs):
            raise ValueError(f"{label} cutoffs must be increasing")
        if any(int(value) <= 0 for value in cutoffs):
            raise ValueError(f"{label} cutoffs must be positive")
        if any(int(value) < 0 for value in values):
            raise ValueError(f"{label} values cannot be negative")

    @property
    def max_search_depth(self) -> int:
        return len(self.layer_generated_budgets)

    # Compatibility fields used by the shared initial-frontier selector.
    @property
    def frontier_rank_cutoffs(self) -> tuple[int, ...]:
        return self.child_frontier_rank_cutoffs

    @property
    def frontier_local_topk(self) -> tuple[int, ...]:
        return self.child_frontier_local_topk


def band_value_for_archive_rank(
    archive_rank: int, cutoffs: Sequence[int], values: Sequence[int]
) -> int:
    for cutoff, value in zip(cutoffs, values):
        if int(archive_rank) <= int(cutoff):
            return int(value)
    return int(values[-1])


def _band_label(archive_rank: int, cutoffs: Sequence[int]) -> str:
    lower = 1
    for cutoff in cutoffs:
        if int(archive_rank) <= int(cutoff):
            return f"{lower}-{int(cutoff)}"
        lower = int(cutoff) + 1
    return f">{int(cutoffs[-1])}"


def select_rank_banded_children(
    parent_sources: Array,
    child_nodes: Array,
    neural_scores: Array,
    source_trees: Sequence[Array],
    source_archive_ranks: Array,
    mean_neural_edges: Array,
    *,
    selector: str,
    rank_cutoffs: Sequence[int],
    children_per_band: Sequence[int],
) -> tuple[dict[int, list[int]], dict]:
    """Select a rank-dependent number of suspicious children per source."""
    max_count = max(int(value) for value in children_per_band)
    ordered, base_diag = select_suspicious_children(
        parent_sources,
        child_nodes,
        neural_scores,
        source_trees,
        mean_neural_edges,
        selector=selector,
        count=max(1, max_count),
    )
    selected: dict[int, list[int]] = {}
    rows: list[dict] = []
    count_by_band: dict[str, int] = {}
    parent_count_by_band: dict[str, int] = {}
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    detail = {
        (int(row["parent_source_index"]), int(row["child"])): row
        for row in base_diag.get("selected_children", [])
    }
    for parent_index in range(len(source_trees)):
        archive_rank = int(source_archive_ranks[parent_index])
        keep = band_value_for_archive_rank(
            archive_rank, rank_cutoffs, children_per_band
        )
        chosen = list(ordered.get(parent_index, []))[:keep]
        selected[parent_index] = chosen
        label = _band_label(archive_rank, rank_cutoffs)
        parent_count_by_band[label] = parent_count_by_band.get(label, 0) + 1
        count_by_band[label] = count_by_band.get(label, 0) + len(chosen)
        for child_rank, child in enumerate(chosen, start=1):
            row = dict(detail.get((parent_index, int(child)), {}))
            row.update({
                "parent_source_index": int(parent_index),
                "source_archive_rank": archive_rank,
                "archive_rank_band": label,
                "selected_child_rank": int(child_rank),
                "child": int(child),
            })
            rows.append(row)
    return selected, {
        "selector": selector,
        "rank_cutoffs": [int(value) for value in rank_cutoffs],
        "children_per_band": [int(value) for value in children_per_band],
        "selected_parent_count": int(sum(bool(value) for value in selected.values())),
        "selected_child_count": int(sum(len(value) for value in selected.values())),
        "selected_child_count_by_source_rank_band": count_by_band,
        "source_parent_count_by_rank_band": parent_count_by_band,
        "selected_children": rows,
    }


@dataclass(frozen=True)
class CandidateProvenanceTable:
    """Compact many-to-one mapping from generation events to unique trees."""

    candidate_indices: Array
    parent_sources: Array
    child_nodes: Array
    old_parents: Array
    new_parents: Array

    def __post_init__(self) -> None:
        arrays = {
            "candidate_indices": np.asarray(self.candidate_indices, dtype=np.int64),
            "parent_sources": np.asarray(self.parent_sources, dtype=np.int64),
            "child_nodes": np.asarray(self.child_nodes, dtype=np.int64),
            "old_parents": np.asarray(self.old_parents, dtype=np.int64),
            "new_parents": np.asarray(self.new_parents, dtype=np.int64),
        }
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            raise ValueError("all provenance arrays must have equal length")
        if np.any(arrays["candidate_indices"] < 0):
            raise ValueError("candidate provenance indices cannot be negative")
        if np.any(arrays["parent_sources"] < 0):
            raise ValueError("parent source indices cannot be negative")
        for name, value in arrays.items():
            object.__setattr__(self, name, value)

    @classmethod
    def identity(
        cls,
        parent_sources: Array,
        child_nodes: Array,
        *,
        old_parents: Array | None = None,
        new_parents: Array | None = None,
    ) -> "CandidateProvenanceTable":
        parent_sources = np.asarray(parent_sources, dtype=np.int64)
        child_nodes = np.asarray(child_nodes, dtype=np.int64)
        count = len(parent_sources)
        if len(child_nodes) != count:
            raise ValueError("parent_sources and child_nodes must have equal length")
        old = (
            np.full(count, -1, dtype=np.int64)
            if old_parents is None
            else np.asarray(old_parents, dtype=np.int64)
        )
        new = (
            np.full(count, -1, dtype=np.int64)
            if new_parents is None
            else np.asarray(new_parents, dtype=np.int64)
        )
        return cls(
            candidate_indices=np.arange(count, dtype=np.int64),
            parent_sources=parent_sources,
            child_nodes=child_nodes,
            old_parents=old,
            new_parents=new,
        )


@dataclass
class _ExactSelectionContext:
    selected_children: dict[int, list[int]]
    selected_child_rank_by_group: dict[tuple[int, int], int]
    provenance_selected_child_ranks: dict[int, list[int | None]]
    reserve_metadata_by_candidate: dict[int, dict]


@dataclass(frozen=True)
class _NearTieEvidence:
    mode: str
    local_rank: int
    source_parent_rank: int
    score_gap: float
    representative_parent: int
    representative_child: int
    local_rank_source_archive_rank: int
    local_rank_source_child: int
    source_parent_rank_source_archive_rank: int
    source_parent_rank_source_child: int
    score_gap_source_archive_rank: int
    score_gap_source_child: int


@dataclass(frozen=True)
class _StructuralAuditEvidence:
    min_source_parent_rank: int
    min_local_rank: int
    provenance_count: int
    min_source_parent_rank_source_archive_rank: int
    min_local_rank_source_archive_rank: int
    min_source_parent_rank_source_selected_child_rank: int | None
    min_local_rank_source_selected_child_rank: int | None
    min_source_parent_rank_source_child: int
    min_local_rank_source_child: int


@dataclass
class _FrontierSelectionContext:
    provenance_count_by_candidate: dict[int, int]
    provenance_source_archive_ranks_by_candidate: dict[int, list[int]]
    provenance_selected_child_ranks_by_candidate: dict[int, list[int | None]]
    provenance_same_child_exact_ranks_by_candidate: dict[int, list[int]]
    provenance_source_parent_exact_ranks_by_candidate: dict[int, list[int]]
    provenance_moved_child_exact_ranks_by_candidate: dict[int, list[int]]
    provenance_source_parent_score_gaps_by_candidate: dict[int, list[float]]
    provenance_parent_child_score_gaps_by_candidate: dict[int, list[float]]
    exact_global_rank_by_candidate: dict[int, int]
    hard_protected_pool_rank_by_candidate: dict[int, int]
    hard_protected_best_local_rank_by_candidate: dict[int, int]
    hard_protected_best_archive_rank_by_candidate: dict[int, int]
    protection_eligible_by_candidate: dict[int, bool]
    protected_by_any_provenance_by_candidate: dict[int, bool]
    protection_trigger_by_candidate: dict[int, tuple[int, int, int]]
    near_tie_eligible_by_candidate: dict[int, bool]
    near_tie_evidence_by_candidate: dict[int, _NearTieEvidence]
    parent_beam_eligible_by_candidate: dict[int, bool]
    parent_beam_pool_rank_by_candidate: dict[int, int]
    parent_beam_incremental_pool_rank_by_candidate: dict[int, int]
    parent_beam_stratum_key_by_candidate: dict[int, str]
    parent_beam_stratum_candidate_count_by_candidate: dict[int, int]
    parent_beam_stratum_pool_rank_by_candidate: dict[int, int]
    parent_beam_incremental_stratum_candidate_count_by_candidate: dict[int, int]
    parent_beam_incremental_stratum_pool_rank_by_candidate: dict[int, int]
    parent_beam_rejection_reason_by_candidate: dict[int, str | None]
    parent_beam_evidence_by_candidate: dict[int, _StructuralAuditEvidence]
    parent_beam_candidate_order: tuple[int, ...]
    global_structural_eligible_by_candidate: dict[int, bool]
    global_structural_pool_rank_by_candidate: dict[int, int]
    global_structural_incremental_pool_rank_by_candidate: dict[int, int]
    global_structural_rejection_reason_by_candidate: dict[int, str | None]
    global_structural_evidence_by_candidate: dict[int, _StructuralAuditEvidence]
    global_structural_candidate_order: tuple[int, ...]
    source_parent_champion_sources_by_candidate: dict[int, list[int]]
    prebudget_frontier_rank_by_candidate: dict[int, int]
    prebudget_frontier_source_by_candidate: dict[int, str]
    frontier_rejection_reason_by_candidate: dict[int, str | None]
    exact_packet_handoff_pool_rank_by_candidate: dict[int, int]
    exact_packet_handoff_stream_rank_by_candidate: dict[int, int]
    exact_packet_handoff_stream_by_candidate: dict[int, str]
    exact_packet_handoff_status_by_candidate: dict[int, str]
    exact_packet_handoff_prior_same_parent_stream_by_candidate: dict[int, str]
    exact_packet_handoff_prior_same_parent_candidate_by_candidate: dict[int, int]
    selected_provenance_by_candidate: dict[int, tuple[int, int, int, int]]
    post_rescue_spillover_protected_by_candidate: dict[int, bool]
    observable_proxy_protected_by_candidate: dict[int, bool]
    observable_proxy_eligible_by_candidate: dict[int, bool]
    observable_proxy_pool_rank_by_candidate: dict[int, int]
    observable_proxy_stratum_rank_by_candidate: dict[int, int]
    observable_proxy_spread_rank_by_candidate: dict[int, int]
    observable_proxy_selected_by_candidate: dict[int, bool]


def _normalize_provenance_table(
    candidate_count: int,
    parent_sources: Array,
    child_nodes: Array,
    provenance_table: CandidateProvenanceTable | None,
) -> CandidateProvenanceTable:
    table = (
        CandidateProvenanceTable.identity(parent_sources, child_nodes)
        if provenance_table is None
        else provenance_table
    )
    if len(table.candidate_indices):
        if int(np.max(table.candidate_indices)) >= int(candidate_count):
            raise ValueError("provenance candidate index is out of bounds")
    return table




def _round_robin_unique_candidate_order(
    group_candidates: dict[tuple, list[int]],
) -> tuple[int, ...]:
    """Return a deterministic unique-candidate round-robin over groups.

    Group order is lexical. Candidate order inside each group is supplied by
    the caller. A candidate exposed by several provenance groups is emitted
    only on its first occurrence. This helper is audit-only.
    """
    ordered_groups = sorted(group_candidates)
    positions = {key: 0 for key in ordered_groups}
    active = list(ordered_groups)
    emitted: set[int] = set()
    result: list[int] = []
    while active:
        next_active: list[tuple] = []
        for key in active:
            values = group_candidates[key]
            position = int(positions[key])
            emitted_here = False
            while position < len(values):
                candidate = int(values[position])
                position += 1
                if candidate in emitted:
                    continue
                emitted.add(candidate)
                result.append(candidate)
                emitted_here = True
                break
            positions[key] = int(position)
            if position < len(values):
                next_active.append(key)
            elif emitted_here:
                # Do not reactivate exhausted groups.
                pass
        active = next_active
    return tuple(result)


def _no_provenance_frontier_hypothetical_ranks(
    provenance_table: CandidateProvenanceTable,
    exact_sources: Sequence[str],
    source_archive_ranks: Array,
    isa_scores: Array,
    selected_children: dict[int, list[int]],
    *,
    archive_rank_cutoffs: Sequence[int],
) -> dict[int, dict]:
    """Audit bounded frontier ranks for exact global-fill/no-provenance rows.

    The hypothetical lane is restricted to exact-scored ``global_cheap_fill``
    candidates that have no route through a selected child. Ranks are computed
    with target-independent provenance round-robin orders and do not affect
    frontier selection.
    """
    table = provenance_table
    score = np.asarray(isa_scores, dtype=np.float64)
    selected_rank_by_group = _selected_rank_map(selected_children)
    routes_by_candidate: dict[int, list[tuple[int, int, int, int]]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        candidate = int(candidate)
        parent = int(parent)
        child = int(child)
        archive_rank = int(source_archive_ranks[parent])
        band = int(_archive_rank_band_index(archive_rank, archive_rank_cutoffs))
        routes_by_candidate.setdefault(candidate, []).append(
            (band, archive_rank, parent, child)
        )

    pool: list[int] = []
    for candidate, source in enumerate(exact_sources):
        if str(source) != "global_cheap_fill":
            continue
        routes = routes_by_candidate.get(int(candidate), [])
        if not routes:
            continue
        if any(
            selected_rank_by_group.get((int(parent), int(child))) is not None
            for _, _, parent, child in routes
        ):
            continue
        pool.append(int(candidate))

    def build(groupspec):
        groups: dict[tuple, set[int]] = {}
        for candidate in pool:
            for band, archive_rank, parent, child in routes_by_candidate[candidate]:
                key = tuple(groupspec(band, archive_rank, parent, child))
                groups.setdefault(key, set()).add(int(candidate))
        ordered: dict[tuple, list[int]] = {}
        for key, candidates in groups.items():
            ordered[key] = sorted(
                candidates,
                key=lambda index: (-float(score[index]), int(index)),
            )
        order = _round_robin_unique_candidate_order(ordered)
        return {int(candidate): int(rank) for rank, candidate in enumerate(order, 1)}

    parent_rank = build(lambda band, archive_rank, parent, child: (archive_rank, parent))
    child_parent_rank = build(
        lambda band, archive_rank, parent, child: (child, archive_rank, parent)
    )
    band_parent_rank = build(
        lambda band, archive_rank, parent, child: (band, archive_rank, parent)
    )
    band_child_parent_rank = build(
        lambda band, archive_rank, parent, child: (band, child, archive_rank, parent)
    )
    result: dict[int, dict] = {}
    for candidate in pool:
        result[int(candidate)] = {
            "no_provenance_global_cheap_pool_size": int(len(pool)),
            "no_provenance_parent_rr_rank": parent_rank.get(int(candidate)),
            "no_provenance_child_parent_rr_rank": child_parent_rank.get(int(candidate)),
            "no_provenance_band_parent_rr_rank": band_parent_rank.get(int(candidate)),
            "no_provenance_band_child_parent_rr_rank": (
                band_child_parent_rank.get(int(candidate))
            ),
        }
    return result


def _round_robin_packet_entries(
    entries: Sequence[tuple[int, str, dict]],
    key_function,
) -> tuple[tuple[int, str, dict], ...]:
    """Round-robin packet entries by an observable metadata key."""
    groups: dict[tuple, list[tuple[int, str, dict]]] = {}
    seen: set[int] = set()
    for candidate, label, metadata in entries:
        candidate = int(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        key = tuple(key_function(metadata))
        groups.setdefault(key, []).append((candidate, str(label), dict(metadata)))
    active = sorted(groups)
    positions = {key: 0 for key in active}
    result: list[tuple[int, str, dict]] = []
    while active:
        next_active: list[tuple] = []
        for key in active:
            position = positions[key]
            values = groups[key]
            if position >= len(values):
                continue
            result.append(values[position])
            position += 1
            positions[key] = position
            if position < len(values):
                next_active.append(key)
        active = next_active
    return tuple(result)


def _hybrid_packet_rank_map(
    legacy_entries: Sequence[tuple[int, str, dict]],
    adaptive_entries: Sequence[tuple[int, str, dict]],
) -> dict[int, int]:
    """Return exact 1:1 unique hybrid ranks for two supplied streams."""
    streams = [iter(legacy_entries), iter(adaptive_entries)]
    active = list(streams)
    seen: set[int] = set()
    result: dict[int, int] = {}
    rank = 0
    while active:
        next_active = []
        for iterator in active:
            while True:
                try:
                    candidate, _, _ = next(iterator)
                except StopIteration:
                    break
                candidate = int(candidate)
                if candidate in seen:
                    continue
                seen.add(candidate)
                rank += 1
                result[candidate] = int(rank)
                next_active.append(iterator)
                break
        active = next_active
    return result


def _exact_packet_fairness_target_metadata(
    candidates_by_group: dict[tuple[int, int], set[int]],
    selected_children: dict[int, list[int]],
    source_archive_ranks: Array,
    cheap_scores: Array,
    target_candidates: set[int],
    *,
    rank_cutoffs: Sequence[int],
    local_topk: int,
    adaptive_band_round_robin: bool,
    adaptive_geometric_shoulder_radius: int,
    adaptive_rank1_requested_depth: int = 0,
    legacy_adaptive_interleave: bool = False,
) -> dict[int, dict]:
    """Audit budget-neutral packet-fairness reorder ranks for targets."""
    targets = {int(value) for value in target_candidates}
    if not targets:
        return {}
    legacy = tuple(_iter_archive_depth_stratified_exact_packets(
        candidates_by_group, selected_children, source_archive_ranks, cheap_scores,
        rank_cutoffs=rank_cutoffs, local_topk=local_topk,
        band_round_robin=False, geometric_shoulder_radius=0,
    ))
    adaptive = tuple(_iter_archive_depth_stratified_exact_packets(
        candidates_by_group, selected_children, source_archive_ranks, cheap_scores,
        rank_cutoffs=rank_cutoffs, local_topk=local_topk,
        band_round_robin=adaptive_band_round_robin,
        geometric_shoulder_radius=adaptive_geometric_shoulder_radius,
        rank1_requested_depth_override=adaptive_rank1_requested_depth,
    ))
    phase_order = {
        "geometric_depth": 0,
        "geometric_shoulder": 1,
        "group_champion": 2,
    }
    policies = {
        "child_rr": lambda m: (int(m["selected_child_rank"]),),
        "band_child_rr": lambda m: (
            int(m["band_index"]), int(m["selected_child_rank"])
        ),
        "phase_child_rr": lambda m: (
            int(phase_order.get(str(m["packet_phase"]), 99)),
            int(m["selected_child_rank"]),
        ),
        "band_phase_child_rr": lambda m: (
            int(m["band_index"]),
            int(phase_order.get(str(m["packet_phase"]), 99)),
            int(m["selected_child_rank"]),
        ),
    }
    result = {candidate: {} for candidate in targets}
    for name, key_function in policies.items():
        reordered_legacy = _round_robin_packet_entries(legacy, key_function)
        if bool(legacy_adaptive_interleave):
            rank_map = _hybrid_packet_rank_map(reordered_legacy, adaptive)
        else:
            rank_map = {
                int(candidate): int(rank)
                for rank, (candidate, _, _) in enumerate(reordered_legacy, 1)
            }
        for candidate in targets:
            result[candidate][f"packet_fair_{name}_rank"] = rank_map.get(candidate)
    return result

def _selected_rank_map(
    selected_children: dict[int, list[int]],
) -> dict[tuple[int, int], int]:
    return {
        (int(parent), int(child)): int(rank)
        for parent, children in selected_children.items()
        for rank, child in enumerate(children, start=1)
    }


def _select_rank_banded_child_exact_indices_with_context(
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
    selected_child_rank_cutoffs: Sequence[int],
    selected_children_per_band: Sequence[int],
    exact_group_round_robin_reserve_slots: int = 0,
    exact_group_round_robin_local_topk: int = 8,
    exact_packet_band_round_robin: bool = False,
    exact_packet_geometric_shoulder_radius: int = 0,
    exact_packet_adaptive_rank1_depth: int = 0,
    exact_packet_legacy_adaptive_interleave: bool = False,
    provenance_table: CandidateProvenanceTable | None = None,
) -> tuple[list[int], list[str], dict, _ExactSelectionContext]:
    """Allocate unique candidates using every available provenance."""
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    cheap_scores = np.asarray(cheap_scores, dtype=np.float64)
    neural_scores = np.asarray(neural_scores, dtype=np.float64)
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    candidate_count = len(cheap_scores)
    if len(neural_scores) != candidate_count:
        raise ValueError("cheap_scores and neural_scores must have equal length")
    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    budget = min(max(0, int(exact_budget)), candidate_count)
    if budget == 0:
        counts = (
            np.bincount(table.candidate_indices, minlength=candidate_count)
            if candidate_count else np.empty(0, dtype=np.int64)
        )
        context = _ExactSelectionContext(
            selected_children={},
            selected_child_rank_by_group={},
            provenance_selected_child_ranks={},
            reserve_metadata_by_candidate={},
        )
        return [], [], {
            "requested_budget": int(exact_budget),
            "selected_count": 0,
            "terminal_layer_zero_exact": True,
            "exact_group_round_robin_reserve_slots": int(
                max(0, int(exact_group_round_robin_reserve_slots))
            ),
            "exact_group_round_robin_local_topk": int(
                max(1, int(exact_group_round_robin_local_topk))
            ),
            "exact_group_round_robin_selected_count": 0,
            "selection_source_counts": {},
            "provenance_event_count": int(len(table.candidate_indices)),
            "multi_provenance_candidate_count": int(np.count_nonzero(counts > 1)),
            "child_selection": {
                "selector": selector,
                "selected_parent_count": 0,
                "selected_child_count": 0,
                "selected_children": [],
            },
        }, context

    provenance_neural = neural_scores[table.candidate_indices]
    selected_children, child_diag = select_rank_banded_children(
        table.parent_sources,
        table.child_nodes,
        provenance_neural,
        source_trees,
        source_archive_ranks,
        mean_neural_edges,
        selector=selector,
        rank_cutoffs=selected_child_rank_cutoffs,
        children_per_band=selected_children_per_band,
    )
    selected_rank_by_group = _selected_rank_map(selected_children)
    provenance_selected_ranks: dict[int, list[int | None]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        provenance_selected_ranks.setdefault(int(candidate), []).append(
            selected_rank_by_group.get((int(parent), int(child)))
        )
    context = _ExactSelectionContext(
        selected_children=selected_children,
        selected_child_rank_by_group=selected_rank_by_group,
        provenance_selected_child_ranks=provenance_selected_ranks,
        reserve_metadata_by_candidate={},
    )

    # Build unique candidate lists for every (source parent, selected child).
    candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        group = (int(parent), int(child))
        if group not in selected_rank_by_group:
            continue
        candidates_by_group.setdefault(group, set()).add(int(candidate))

    parent_order = sorted(
        range(len(source_trees)),
        key=lambda index: (int(source_archive_ranks[index]), int(index)),
    )
    selected: list[int] = []
    labels: list[str] = []
    selected_set: set[int] = set()
    reserve_requested = min(
        budget, max(0, int(exact_group_round_robin_reserve_slots))
    )
    reserve_local_topk = max(1, int(exact_group_round_robin_local_topk))
    reserve_selected = 0
    exhaustive_parent_count = 0
    truncated_parent_count = 0
    eligible_candidate_count = 0
    exact_count_by_band: dict[str, int] = {}

    # v0.5.4: archive-rank/depth stratified exact coverage.  Descendant
    # source parents can share the same root archive rank; a linear parent
    # scan therefore skips whole regions even when the root rank is small.
    # The new order covers every (archive rank, geometric local depth) stratum
    # before taking additional head/tail/midpoint groups from that stratum.
    reserve_rank_quotas = {
        rank: 0 for rank in range(1, reserve_local_topk + 1)
    }
    reserve_rank_eligible_counts = {
        rank: 0 for rank in range(1, reserve_local_topk + 1)
    }
    reserve_rank_selected_counts = {
        rank: 0 for rank in range(1, reserve_local_topk + 1)
    }
    reserve_parent_indices: set[int] = set()
    reserve_groups: set[tuple[int, int]] = set()
    reserve_strata: set[tuple[int, int, int]] = set()
    reserve_packet_positions: dict[str, int] = {}
    reserve_phase_counts: dict[str, int] = {}
    reserve_stream_counts: dict[str, int] = {}
    reserve_group_spread_counts: dict[str, int] = {}
    reserve_band_counts: dict[str, int] = {}
    reserve_metadata_by_candidate: dict[int, dict] = {}
    if reserve_requested > 0:
        for pool_rank, (candidate, label, metadata) in enumerate(
            _iter_legacy_adaptive_exact_packets(
                candidates_by_group,
                selected_children,
                source_archive_ranks,
                cheap_scores,
                rank_cutoffs=selected_child_rank_cutoffs,
                local_topk=reserve_local_topk,
                adaptive_band_round_robin=(
                    exact_packet_band_round_robin
                ),
                adaptive_geometric_shoulder_radius=(
                    exact_packet_geometric_shoulder_radius
                ),
                adaptive_rank1_requested_depth=(
                    exact_packet_adaptive_rank1_depth
                ),
                legacy_adaptive_interleave=(
                    exact_packet_legacy_adaptive_interleave
                ),
            ),
            start=1,
        ):
            actual_rank = int(metadata["actual_local_rank"])
            if actual_rank in reserve_rank_eligible_counts:
                reserve_rank_eligible_counts[actual_rank] += 1
            if reserve_selected >= reserve_requested or len(selected) >= budget:
                break
            candidate = int(candidate)
            if candidate in selected_set:
                continue
            selected.append(candidate)
            labels.append(str(label))
            selected_set.add(candidate)
            reserve_selected += 1
            if actual_rank in reserve_rank_selected_counts:
                reserve_rank_selected_counts[actual_rank] += 1
                reserve_rank_quotas[actual_rank] += 1
            position_key = (
                f"childrank{metadata['selected_child_rank']}_"
                f"localrank{actual_rank}"
            )
            reserve_packet_positions[position_key] = (
                reserve_packet_positions.get(position_key, 0) + 1
            )
            phase = str(metadata["packet_phase"])
            reserve_phase_counts[phase] = reserve_phase_counts.get(phase, 0) + 1
            stream = str(metadata.get("packet_stream", "adaptive"))
            reserve_stream_counts[stream] = (
                reserve_stream_counts.get(stream, 0) + 1
            )
            spread_key = str(metadata["group_spread_rank"])
            reserve_group_spread_counts[spread_key] = (
                reserve_group_spread_counts.get(spread_key, 0) + 1
            )
            band_label = _band_label(
                int(metadata["archive_rank"]), selected_child_rank_cutoffs
            )
            reserve_band_counts[band_label] = (
                reserve_band_counts.get(band_label, 0) + 1
            )
            parent_index = int(metadata["source_parent_index"])
            child = int(metadata["selected_child"])
            reserve_parent_indices.add(parent_index)
            reserve_groups.add((parent_index, child))
            reserve_strata.add((
                int(metadata["band_index"]),
                int(metadata["archive_rank"]),
                int(metadata["stratum_local_depth"]),
            ))
            reserve_metadata_by_candidate[candidate] = {
                **metadata,
                "reserve_pool_rank": int(pool_rank),
                "reserve_selected": True,
                "reserve_selection_source": str(label),
            }
            exact_count_by_band[band_label] = (
                exact_count_by_band.get(band_label, 0) + 1
            )

    reserve_parent_count = len(reserve_parent_indices)
    reserve_group_count = len(reserve_groups)
    context.reserve_metadata_by_candidate = reserve_metadata_by_candidate

    for parent_index in parent_order:
        chosen_children = selected_children.get(parent_index, [])
        if not chosen_children:
            continue
        ordered_parent_candidates: list[tuple[int, int]] = []
        seen_parent: set[int] = set()
        for child_rank, child in enumerate(chosen_children, start=1):
            group_candidates = sorted(
                candidates_by_group.get((int(parent_index), int(child)), set()),
                key=lambda index: (-float(cheap_scores[index]), int(index)),
            )
            for candidate in group_candidates:
                if candidate in seen_parent:
                    continue
                seen_parent.add(candidate)
                ordered_parent_candidates.append((int(candidate), int(child_rank)))
        eligible_candidate_count += len(ordered_parent_candidates)
        new_candidates = [
            (candidate, rank)
            for candidate, rank in ordered_parent_candidates
            if candidate not in selected_set
        ]
        remaining = budget - len(selected)
        band = _band_label(
            int(source_archive_ranks[parent_index]), selected_child_rank_cutoffs
        )
        if len(new_candidates) <= remaining:
            exhaustive_parent_count += 1
            take = new_candidates
            suffix = "exhaustive"
        else:
            truncated_parent_count += 1
            take = new_candidates[:remaining]
            suffix = "truncated"
        for candidate, child_rank in take:
            selected.append(candidate)
            labels.append(f"rank_banded_child_rank{child_rank}_{suffix}")
            selected_set.add(candidate)
            exact_count_by_band[band] = exact_count_by_band.get(band, 0) + 1
        if len(selected) >= budget:
            break

    if len(selected) < budget:
        for index in _top_indices_fast(cheap_scores, candidate_count):
            index = int(index)
            if index in selected_set:
                continue
            selected.append(index)
            labels.append("global_cheap_fill")
            selected_set.add(index)
            if len(selected) >= budget:
                break

    return selected, labels, {
        "requested_budget": int(exact_budget),
        "selected_count": int(len(selected)),
        "terminal_layer_zero_exact": False,
        "rank_banded_child_candidate_count": int(eligible_candidate_count),
        "exact_group_round_robin_reserve_slots": int(reserve_requested),
        "exact_group_round_robin_local_topk": int(reserve_local_topk),
        "exact_packet_band_round_robin": bool(
            exact_packet_band_round_robin
        ),
        "exact_packet_geometric_shoulder_radius": int(
            max(0, int(exact_packet_geometric_shoulder_radius))
        ),
        "exact_packet_adaptive_rank1_depth": int(
            max(0, int(exact_packet_adaptive_rank1_depth))
        ),
        "exact_packet_legacy_adaptive_interleave": bool(
            exact_packet_legacy_adaptive_interleave
        ),
        "exact_group_round_robin_selected_count": int(reserve_selected),
        "exact_group_round_robin_rank_quotas": {
            str(key): int(value) for key, value in reserve_rank_quotas.items()
        },
        "exact_group_round_robin_rank_eligible_counts": {
            str(key): int(value)
            for key, value in reserve_rank_eligible_counts.items()
        },
        "exact_group_round_robin_rank_selected_counts": {
            str(key): int(value)
            for key, value in reserve_rank_selected_counts.items()
        },
        "exact_group_round_robin_method": (
            "archive_depth_stratified_maximin_packets_v054"
        ),
        "exact_group_round_robin_parent_count": int(reserve_parent_count),
        "exact_group_round_robin_group_count": int(reserve_group_count),
        "exact_group_round_robin_stratum_count": int(len(reserve_strata)),
        "exact_group_round_robin_packet_position_counts": {
            str(key): int(value)
            for key, value in sorted(reserve_packet_positions.items())
        },
        "exact_group_round_robin_phase_counts": {
            str(key): int(value)
            for key, value in sorted(reserve_phase_counts.items())
        },
        "exact_group_round_robin_stream_counts": {
            str(key): int(value)
            for key, value in sorted(reserve_stream_counts.items())
        },
        "exact_group_round_robin_group_spread_rank_counts": {
            str(key): int(value)
            for key, value in sorted(
                reserve_group_spread_counts.items(), key=lambda item: int(item[0])
            )
        },
        "exact_group_round_robin_selected_count_by_source_rank_band": {
            str(key): int(value)
            for key, value in sorted(reserve_band_counts.items())
        },
        "exhaustive_parent_count": int(exhaustive_parent_count),
        "truncated_parent_count": int(truncated_parent_count),
        "selection_source_counts": _count_labels(labels),
        "child_first_exact_count_by_source_rank_band": exact_count_by_band,
        "provenance_event_count": int(len(table.candidate_indices)),
        "multi_provenance_candidate_count": int(
            sum(len(rows) > 1 for rows in provenance_selected_ranks.values())
        ),
        "child_selection": child_diag,
    }, context


def _exact_full_order_target_metadata(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    source_trees: Sequence[Array],
    source_archive_ranks: Array,
    selected_children: dict[int, list[int]],
    target_candidates: set[int],
    *,
    provenance_table: CandidateProvenanceTable | None = None,
) -> tuple[dict[int, dict], int]:
    """Return each target's rank in the deterministic unlimited exact order.

    The normal exact allocator is a prefix of this order: selected-child groups
    are traversed by source archive rank and child rank, followed by global
    cheap-score fill.  Computing target ranks is audit-only and does not invoke
    the likelihood oracle.
    """
    candidate_count = len(cheap_scores)
    targets = {int(value) for value in target_candidates}
    if not targets or candidate_count == 0:
        return {}, 0
    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    selected_rank_by_group = _selected_rank_map(selected_children)
    candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        group = (int(parent), int(child))
        if group in selected_rank_by_group:
            candidates_by_group.setdefault(group, set()).add(int(candidate))

    parent_order = sorted(
        range(len(source_trees)),
        key=lambda index: (int(source_archive_ranks[index]), int(index)),
    )
    seen: set[int] = set()
    result: dict[int, dict] = {}
    rank = 0
    for parent_index in parent_order:
        seen_parent: set[int] = set()
        ordered_parent: list[tuple[int, int, int, int]] = []
        for child_rank, child in enumerate(
            selected_children.get(parent_index, []), start=1
        ):
            group_candidates = sorted(
                candidates_by_group.get((int(parent_index), int(child)), set()),
                key=lambda index: (-float(cheap_scores[index]), int(index)),
            )
            for local_rank, candidate in enumerate(group_candidates, start=1):
                if candidate in seen_parent:
                    continue
                seen_parent.add(candidate)
                ordered_parent.append((
                    int(candidate), int(child_rank), int(child), int(local_rank)
                ))
        for candidate, child_rank, child, local_rank in ordered_parent:
            if candidate in seen:
                continue
            seen.add(candidate)
            rank += 1
            if candidate in targets:
                result[candidate] = {
                    "minimum_exact_budget": int(rank),
                    "unlimited_exact_source": (
                        f"rank_banded_child_rank{child_rank}_unlimited"
                    ),
                    "unlimited_source_parent_index": int(parent_index),
                    "unlimited_source_archive_rank": int(
                        source_archive_ranks[parent_index]
                    ),
                    "unlimited_selected_child_rank": int(child_rank),
                    "unlimited_selected_child": int(child),
                    "unlimited_group_local_rank": int(local_rank),
                    "unlimited_source_parent_rank": int(local_rank),
                }

    rank_banded_unique_count = int(rank)
    for candidate in _top_indices_fast(cheap_scores, candidate_count):
        candidate = int(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        rank += 1
        if candidate in targets:
            result[candidate] = {
                "minimum_exact_budget": int(rank),
                "unlimited_exact_source": "global_cheap_fill_unlimited",
                "unlimited_source_parent_index": None,
                "unlimited_source_archive_rank": None,
                "unlimited_selected_child_rank": None,
                "unlimited_selected_child": None,
                "unlimited_group_local_rank": None,
                "unlimited_source_parent_rank": None,
            }
        if len(result) == len(targets):
            break
    return result, rank_banded_unique_count



def _exact_production_order_target_metadata(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    source_archive_ranks: Array,
    selected_children: dict[int, list[int]],
    target_candidates: set[int],
    *,
    selected_child_rank_cutoffs: Sequence[int],
    reserve_slots: int,
    local_topk: int,
    band_round_robin: bool = False,
    geometric_shoulder_radius: int = 0,
    adaptive_rank1_requested_depth: int = 0,
    legacy_adaptive_interleave: bool = False,
    provenance_table: CandidateProvenanceTable | None = None,
) -> dict[int, dict]:
    """Return target ranks in the actual pre-rescue production exact order.

    Unlike ``_exact_full_order_target_metadata``, this order includes the
    coverage reserve *before* the parent/archive traversal, exactly as the
    production exact allocator does.  This distinction matters whenever the
    reserve is non-zero: ``minimum_exact_budget`` is an unlimited structural
    diagnostic, not a production-composition rank.
    """
    candidate_count = len(cheap_scores)
    targets = {int(value) for value in target_candidates}
    if not targets or candidate_count == 0:
        return {}

    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    selected_rank_by_group = _selected_rank_map(selected_children)
    candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        group = (int(parent), int(child))
        if group in selected_rank_by_group:
            candidates_by_group.setdefault(group, set()).add(int(candidate))

    result: dict[int, dict] = {}
    selected_set: set[int] = set()
    rank = 0
    reserve_requested = min(
        candidate_count, max(0, int(reserve_slots))
    )
    reserve_selected = 0
    if reserve_requested > 0:
        for pool_rank, (candidate, label, metadata) in enumerate(
            _iter_legacy_adaptive_exact_packets(
                candidates_by_group,
                selected_children,
                source_archive_ranks,
                cheap_scores,
                rank_cutoffs=selected_child_rank_cutoffs,
                local_topk=max(1, int(local_topk)),
                adaptive_band_round_robin=band_round_robin,
                adaptive_geometric_shoulder_radius=geometric_shoulder_radius,
                adaptive_rank1_requested_depth=adaptive_rank1_requested_depth,
                legacy_adaptive_interleave=legacy_adaptive_interleave,
            ),
            start=1,
        ):
            if reserve_selected >= reserve_requested:
                break
            candidate = int(candidate)
            if candidate in selected_set:
                continue
            selected_set.add(candidate)
            reserve_selected += 1
            rank += 1
            if candidate in targets and candidate not in result:
                result[candidate] = {
                    "production_base_exact_rank": int(rank),
                    "production_base_exact_source": str(label),
                    "production_base_reserve_pool_rank": int(pool_rank),
                    "production_base_source_parent_index": int(
                        metadata["source_parent_index"]
                    ),
                    "production_base_source_archive_rank": int(
                        metadata["archive_rank"]
                    ),
                    "production_base_selected_child_rank": int(
                        metadata["selected_child_rank"]
                    ),
                    "production_base_group_local_rank": int(
                        metadata["actual_local_rank"]
                    ),
                    "production_base_packet_phase": str(
                        metadata["packet_phase"]
                    ),
                    "production_base_packet_stream": str(
                        metadata.get("packet_stream", "adaptive")
                    ),
                }
        if len(result) == len(targets):
            return result

    parent_order = sorted(
        range(len(source_archive_ranks)),
        key=lambda index: (int(source_archive_ranks[index]), int(index)),
    )
    for parent_index in parent_order:
        seen_parent: set[int] = set()
        ordered_parent: list[tuple[int, int, int, int]] = []
        for child_rank, child in enumerate(
            selected_children.get(parent_index, []), start=1
        ):
            group_candidates = sorted(
                candidates_by_group.get((int(parent_index), int(child)), set()),
                key=lambda index: (-float(cheap_scores[index]), int(index)),
            )
            for local_rank, candidate in enumerate(group_candidates, start=1):
                candidate = int(candidate)
                if candidate in seen_parent:
                    continue
                seen_parent.add(candidate)
                ordered_parent.append((
                    candidate, int(child_rank), int(child), int(local_rank)
                ))
        for candidate, child_rank, child, local_rank in ordered_parent:
            if candidate in selected_set:
                continue
            selected_set.add(candidate)
            rank += 1
            if candidate in targets and candidate not in result:
                result[candidate] = {
                    "production_base_exact_rank": int(rank),
                    "production_base_exact_source": (
                        f"rank_banded_child_rank{child_rank}_unlimited_after_reserve"
                    ),
                    "production_base_reserve_pool_rank": None,
                    "production_base_source_parent_index": int(parent_index),
                    "production_base_source_archive_rank": int(
                        source_archive_ranks[parent_index]
                    ),
                    "production_base_selected_child_rank": int(child_rank),
                    "production_base_selected_child": int(child),
                    "production_base_group_local_rank": int(local_rank),
                    "production_base_packet_phase": None,
                    "production_base_packet_stream": None,
                }
        if len(result) == len(targets):
            return result

    for candidate in _top_indices_fast(cheap_scores, candidate_count):
        candidate = int(candidate)
        if candidate in selected_set:
            continue
        selected_set.add(candidate)
        rank += 1
        if candidate in targets and candidate not in result:
            result[candidate] = {
                "production_base_exact_rank": int(rank),
                "production_base_exact_source": "global_cheap_fill_after_reserve",
                "production_base_reserve_pool_rank": None,
                "production_base_source_parent_index": None,
                "production_base_source_archive_rank": None,
                "production_base_selected_child_rank": None,
                "production_base_selected_child": None,
                "production_base_group_local_rank": None,
                "production_base_packet_phase": None,
                "production_base_packet_stream": None,
            }
        if len(result) == len(targets):
            break
    return result


def _exact_nonprimary_local2_lane_target_metadata(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    source_archive_ranks: Array,
    selected_children: dict[int, list[int]],
    target_candidates: set[int],
    *,
    selected_child_rank_cutoffs: Sequence[int],
    band_round_robin: bool = True,
    provenance_table: CandidateProvenanceTable | None = None,
) -> dict[int, dict]:
    """Audit a generic local-rank-2 lane for non-primary selected children.

    The current geometric reserve already covers local rank 2 for selected-child
    rank 1, but ranks >=2 jump to geometric depths 4/8 and therefore omit the
    near-champion local-2 position.  This audit constructs a deterministic,
    truth-independent lane containing only that missing local-2 position and
    reports target ranks without changing production selection.
    """
    candidate_count = len(cheap_scores)
    targets = {int(value) for value in target_candidates}
    if not targets or candidate_count == 0:
        return {}
    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    selected_rank_by_group = _selected_rank_map(selected_children)
    candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        group = (int(parent), int(child))
        if group in selected_rank_by_group:
            candidates_by_group.setdefault(group, set()).add(int(candidate))

    # band -> (archive rank, selected child rank) -> rows
    bands: dict[int, dict[tuple[int, int], list[dict]]] = {}
    eligible_group_count = 0
    for parent_index, children in selected_children.items():
        archive_rank = int(source_archive_ranks[int(parent_index)])
        band_index = _archive_rank_band_index(
            archive_rank, selected_child_rank_cutoffs
        )
        for child_rank, child in enumerate(children, start=1):
            if int(child_rank) < 2:
                continue
            ordered = sorted(
                candidates_by_group.get((int(parent_index), int(child)), set()),
                key=lambda index: (-float(cheap_scores[index]), int(index)),
            )
            if len(ordered) < 2:
                continue
            eligible_group_count += 1
            candidate = int(ordered[1])
            row = {
                "candidate": candidate,
                "parent_index": int(parent_index),
                "child": int(child),
                "selected_child_rank": int(child_rank),
                "archive_rank": archive_rank,
                "candidate_score": float(cheap_scores[candidate]),
            }
            key = (archive_rank, int(child_rank))
            bands.setdefault(band_index, {}).setdefault(key, []).append(row)

    def iter_band(band_index: int):
        strata = bands[int(band_index)]
        ordered_strata: list[tuple[tuple[int, int], list[dict]]] = []
        for key in sorted(strata):
            groups = sorted(
                strata[key],
                key=lambda row: (
                    -float(row["candidate_score"]),
                    int(row["parent_index"]),
                    int(row["child"]),
                ),
            )
            spread = _maximin_spread_order(len(groups))
            ordered_strata.append((key, [groups[i] for i in spread]))
        max_groups = max((len(groups) for _, groups in ordered_strata), default=0)
        for spread_index in range(max_groups):
            for (archive_rank, child_rank), groups in ordered_strata:
                if spread_index >= len(groups):
                    continue
                row = groups[spread_index]
                yield row, int(spread_index + 1)

    band_indices = sorted(bands)
    ordered_rows: list[tuple[dict, int, int]] = []
    if not bool(band_round_robin):
        for band_index in band_indices:
            for row, spread_rank in iter_band(int(band_index)):
                ordered_rows.append((row, int(band_index), spread_rank))
    else:
        iterators = {int(b): iter(iter_band(int(b))) for b in band_indices}
        active = list(band_indices)
        while active:
            next_active: list[int] = []
            for band_index in active:
                try:
                    row, spread_rank = next(iterators[int(band_index)])
                except StopIteration:
                    continue
                next_active.append(int(band_index))
                ordered_rows.append((row, int(band_index), int(spread_rank)))
            active = next_active

    result: dict[int, dict] = {}
    seen: set[int] = set()
    lane_rank = 0
    for row, band_index, spread_rank in ordered_rows:
        candidate = int(row["candidate"])
        if candidate in seen:
            continue
        seen.add(candidate)
        lane_rank += 1
        if candidate not in targets or candidate in result:
            continue
        result[candidate] = {
            "nonprimary_local2_lane_rank": int(lane_rank),
            "nonprimary_local2_lane_candidate_count": None,
            "nonprimary_local2_lane_eligible_group_count": int(
                eligible_group_count
            ),
            "nonprimary_local2_lane_band_index": int(band_index),
            "nonprimary_local2_lane_archive_rank": int(row["archive_rank"]),
            "nonprimary_local2_lane_selected_child_rank": int(
                row["selected_child_rank"]
            ),
            "nonprimary_local2_lane_group_spread_rank": int(spread_rank),
        }
    lane_count = int(lane_rank)
    for metadata in result.values():
        metadata["nonprimary_local2_lane_candidate_count"] = lane_count
    return result


def _exact_coverage_packet_target_metadata(
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    source_archive_ranks: Array,
    selected_children: dict[int, list[int]],
    target_candidates: set[int],
    *,
    selected_child_rank_cutoffs: Sequence[int],
    local_topk: int,
    band_round_robin: bool = False,
    geometric_shoulder_radius: int = 0,
    adaptive_rank1_requested_depth: int = 0,
    legacy_adaptive_interleave: bool = False,
    provenance_table: CandidateProvenanceTable | None = None,
) -> dict[int, dict]:
    """Return audit-only v0.5.4 reserve-pool ranks for target candidates."""
    candidate_count = len(cheap_scores)
    targets = {int(value) for value in target_candidates}
    if not targets or candidate_count == 0:
        return {}
    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    selected_rank_by_group = _selected_rank_map(selected_children)
    candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, parent, child in zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    ):
        group = (int(parent), int(child))
        if group in selected_rank_by_group:
            candidates_by_group.setdefault(group, set()).add(int(candidate))

    result: dict[int, dict] = {}
    for pool_rank, (candidate, label, metadata) in enumerate(
        _iter_legacy_adaptive_exact_packets(
            candidates_by_group,
            selected_children,
            source_archive_ranks,
            cheap_scores,
            rank_cutoffs=selected_child_rank_cutoffs,
            local_topk=local_topk,
            adaptive_band_round_robin=band_round_robin,
            adaptive_geometric_shoulder_radius=geometric_shoulder_radius,
            adaptive_rank1_requested_depth=adaptive_rank1_requested_depth,
            legacy_adaptive_interleave=legacy_adaptive_interleave,
        ),
        start=1,
    ):
        candidate = int(candidate)
        if candidate not in targets:
            continue
        result[candidate] = {
            "coverage_reserve_pool_rank": int(pool_rank),
            "coverage_reserve_selection_source": str(label),
            "coverage_reserve_band_index": int(metadata["band_index"]),
            "coverage_reserve_archive_rank": int(metadata["archive_rank"]),
            "coverage_reserve_requested_local_rank": int(
                metadata["requested_local_rank"]
            ),
            "coverage_reserve_stratum_local_depth": int(
                metadata["stratum_local_depth"]
            ),
            "coverage_reserve_actual_local_rank": int(
                metadata["actual_local_rank"]
            ),
            "coverage_reserve_selected_child_rank": int(
                metadata["selected_child_rank"]
            ),
            "coverage_reserve_source_parent_index": int(
                metadata["source_parent_index"]
            ),
            "coverage_reserve_stratum_group_count": int(
                metadata["stratum_group_count"]
            ),
            "coverage_reserve_group_spread_rank": int(
                metadata["group_spread_rank"]
            ),
            "coverage_reserve_packet_phase": str(metadata["packet_phase"]),
            "coverage_reserve_packet_stream": str(
                metadata.get("packet_stream", "adaptive")
            ),
        }
        if len(result) == len(targets):
            break
    fairness = _exact_packet_fairness_target_metadata(
        candidates_by_group,
        selected_children,
        source_archive_ranks,
        cheap_scores,
        targets,
        rank_cutoffs=selected_child_rank_cutoffs,
        local_topk=local_topk,
        adaptive_band_round_robin=band_round_robin,
        adaptive_geometric_shoulder_radius=geometric_shoulder_radius,
        adaptive_rank1_requested_depth=adaptive_rank1_requested_depth,
        legacy_adaptive_interleave=legacy_adaptive_interleave,
    )
    for candidate in targets:
        if candidate in fairness:
            result.setdefault(int(candidate), {}).update(fairness[candidate])
    return result


def select_rank_banded_child_exact_indices(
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
    selected_child_rank_cutoffs: Sequence[int],
    selected_children_per_band: Sequence[int],
    exact_group_round_robin_reserve_slots: int = 0,
    exact_group_round_robin_local_topk: int = 8,
    exact_packet_band_round_robin: bool = False,
    exact_packet_geometric_shoulder_radius: int = 0,
    exact_packet_adaptive_rank1_depth: int = 0,
    exact_packet_legacy_adaptive_interleave: bool = False,
    provenance_table: CandidateProvenanceTable | None = None,
) -> tuple[list[int], list[str], dict]:
    """Exhaustively exact-score eligible unique trees, then globally fill."""
    selected, labels, diagnostics, _ = (
        _select_rank_banded_child_exact_indices_with_context(
            parent_sources,
            child_nodes,
            cheap_scores,
            neural_scores,
            source_trees,
            source_archive_ranks,
            mean_neural_edges,
            exact_budget=exact_budget,
            selector=selector,
            selected_child_rank_cutoffs=selected_child_rank_cutoffs,
            selected_children_per_band=selected_children_per_band,
            exact_group_round_robin_reserve_slots=(
                exact_group_round_robin_reserve_slots
            ),
            exact_group_round_robin_local_topk=(
                exact_group_round_robin_local_topk
            ),
            exact_packet_band_round_robin=(
                exact_packet_band_round_robin
            ),
            exact_packet_geometric_shoulder_radius=(
                exact_packet_geometric_shoulder_radius
            ),
            exact_packet_adaptive_rank1_depth=(
                exact_packet_adaptive_rank1_depth
            ),
            exact_packet_legacy_adaptive_interleave=(
                exact_packet_legacy_adaptive_interleave
            ),
            provenance_table=provenance_table,
        )
    )
    return selected, labels, diagnostics


def _select_selected_child_frontier_indices_with_context(
    parent_sources: Array,
    child_nodes: Array,
    exact_sources: Sequence[str],
    source_archive_ranks: Array,
    isa_scores: Array,
    *,
    width: int,
    rank_cutoffs: Sequence[int],
    local_topk: Sequence[int],
    provenance_table: CandidateProvenanceTable | None = None,
    selected_children: dict[int, list[int]] | None = None,
    include_source_parent_champions: bool = False,
    reserve_source_parent_champions: bool = False,
    reserve_selected_group_champions: bool = False,
    adaptive_near_tie_rescue: bool = False,
    near_tie_cross_provenance_union: bool = False,
    near_tie_max_local_rank: int = 8,
    near_tie_max_source_parent_rank: int = 32,
    near_tie_score_gap: float = 0.05,
    near_tie_min_provenance: int = 2,
    near_tie_max_candidates: int = 2500,
    structural_pool_audit: bool = True,
    incremental_structural_pool_audit: bool = True,
    incremental_structural_rescue: bool = True,
    parent_beam_incremental_rescue_cap: int = 384,
    global_structural_incremental_rescue_cap: int = 384,
    structural_archive_rank_cutoffs: Sequence[int] = (500, 1000, 1500),
    parent_beam_max_source_parent_rank: int = 8,
    parent_beam_max_local_rank: int = 5,
    parent_beam_min_provenance: int = 2,
    global_structural_max_global_rank: int = 3000,
    global_structural_max_source_parent_rank: int = 16,
    global_structural_max_local_rank: int = 8,
    global_structural_min_provenance: int = 2,
    post_rescue_adaptive_near_tie_spillover_slots: int = 0,
    exact_packet_frontier_slots: int = 0,
    exact_reserve_metadata_by_candidate: dict[int, dict] | None = None,
    allow_exact_packet_substitution: bool = True,
    exact_packet_legacy_adaptive_interleave: bool = False,
    exact_packet_early_adaptive_substitution: bool = False,
    exact_packet_latent_same_group_all_streams: bool = False,
    post_rescue_observable_proxy_slots: int = 0,
    observable_proxy_frontier_slots: int = 0,
    observable_proxy_min_local_rank: int = 6,
    observable_proxy_max_local_rank: int = 8,
    observable_proxy_min_source_parent_rank: int = 17,
    observable_proxy_max_source_parent_rank: int = 32,
    observable_proxy_max_selected_child_rank: int = 2,
    observable_proxy_max_score_gap: float = 0.04,
    observable_proxy_min_provenance: int = 3,
    observable_proxy_min_exact_global_rank: int = 3001,
) -> tuple[list[int], list[str], dict, _FrontierSelectionContext]:
    """Select a coverage-first frontier with complete rank diagnostics.

    v0.4.2 uses four ordered coverage layers:

    1. one exact ISA champion per source parent;
    2. adaptive near-tie rescue outside the hard child-local band;
    3. one champion per selected (source parent, moved child) group;
    4. the remaining hard rank-banded candidates, followed by global ISA fill.

    The near-tie layer can fuse complementary evidence across all provenance
    routes of a unique candidate.  This matters when the best local rank, best
    source-parent rank, and smallest group score gap arise on different routes,
    as observed for diagnostic Case 30.

    v0.4.4 adds incremental and archive-band/selected-child stratum ranks.
    v0.4.5 first reproduces the complete v0.4.2 baseline frontier, then admits
    bounded candidates from the non-overlapping parent-beam and global-
    structural pools.  The frontier width and exact budget are unchanged.
    """
    parent_sources = np.asarray(parent_sources, dtype=np.int64)
    child_nodes = np.asarray(child_nodes, dtype=np.int64)
    source_archive_ranks = np.asarray(source_archive_ranks, dtype=np.int64)
    exact_sources = [str(value) for value in exact_sources]
    isa_scores = np.asarray(isa_scores, dtype=np.float64)
    candidate_count = len(isa_scores)
    table = _normalize_provenance_table(
        candidate_count, parent_sources, child_nodes, provenance_table
    )
    width = min(max(0, int(width)), candidate_count)
    proxy_frontier_requested = int(observable_proxy_frontier_slots)
    if proxy_frontier_requested <= 0:
        proxy_frontier_requested = int(post_rescue_observable_proxy_slots)
    proxy_frontier_requested = max(0, proxy_frontier_requested)

    if selected_children is None:
        selected_children = {}
        for index, (parent, child) in enumerate(zip(parent_sources, child_nodes)):
            if exact_sources[index].startswith("rank_banded_child"):
                selected_children.setdefault(int(parent), []).append(int(child))
        selected_children = {
            parent: list(dict.fromkeys(children))
            for parent, children in selected_children.items()
        }
    selected_rank_by_group = _selected_rank_map(selected_children)

    groups: dict[tuple[int, int], set[int]] = {}
    sources: dict[int, set[int]] = {}
    moved_children: dict[int, set[int]] = {}
    provenance_rows_by_candidate: dict[int, list[int]] = {}
    for row_index, (candidate, parent, child) in enumerate(zip(
        table.candidate_indices, table.parent_sources, table.child_nodes
    )):
        candidate = int(candidate)
        parent = int(parent)
        child = int(child)
        groups.setdefault((parent, child), set()).add(candidate)
        sources.setdefault(parent, set()).add(candidate)
        moved_children.setdefault(child, set()).add(candidate)
        provenance_rows_by_candidate.setdefault(candidate, []).append(row_index)

    def ordered_candidates(candidates: set[int]) -> list[int]:
        return sorted(
            candidates, key=lambda index: (-float(isa_scores[index]), int(index))
        )

    global_order = ordered_candidates(set(range(candidate_count)))
    exact_global_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(global_order, start=1)
    }

    rank_by_source_candidate: dict[tuple[int, int], int] = {}
    source_champion_score: dict[int, float] = {}
    for parent, candidates in sources.items():
        ordered = ordered_candidates(candidates)
        source_champion_score[parent] = (
            float(isa_scores[ordered[0]]) if ordered else float("-inf")
        )
        for rank, candidate in enumerate(ordered, start=1):
            rank_by_source_candidate[(parent, int(candidate))] = int(rank)

    rank_by_child_candidate: dict[tuple[int, int], int] = {}
    for child, candidates in moved_children.items():
        for rank, candidate in enumerate(ordered_candidates(candidates), start=1):
            rank_by_child_candidate[(child, int(candidate))] = int(rank)

    rank_by_group_candidate: dict[tuple[int, int, int], int] = {}
    group_champion_score: dict[tuple[int, int], float] = {}
    protected_triggers: dict[int, list[tuple[int, int, int, int]]] = {}
    group_champion_triggers: dict[int, list[tuple[int, int, int]]] = {}
    protected_count_by_band: dict[str, int] = {}
    for (parent, child), candidates in groups.items():
        ordered = ordered_candidates(candidates)
        group_champion_score[(parent, child)] = (
            float(isa_scores[ordered[0]]) if ordered else float("-inf")
        )
        archive_rank = int(source_archive_ranks[parent])
        keep = band_value_for_archive_rank(archive_rank, rank_cutoffs, local_topk)
        selected_rank = selected_rank_by_group.get((parent, child))
        for local_rank, candidate in enumerate(ordered, start=1):
            candidate = int(candidate)
            rank_by_group_candidate[(parent, child, candidate)] = int(local_rank)
            if selected_rank is not None and local_rank == 1:
                group_champion_triggers.setdefault(candidate, []).append(
                    (archive_rank, parent, child)
                )
            if selected_rank is not None and local_rank <= keep:
                protected_triggers.setdefault(candidate, []).append(
                    (int(local_rank), archive_rank, parent, child)
                )
                band = _band_label(archive_rank, rank_cutoffs)
                protected_count_by_band[band] = (
                    protected_count_by_band.get(band, 0) + 1
                )

    champion_sources_by_candidate: dict[int, list[int]] = {}
    champion_rows: list[tuple[int, float, int, int]] = []
    if include_source_parent_champions:
        for parent, candidates in sources.items():
            champion = ordered_candidates(candidates)[0]
            archive_rank = int(source_archive_ranks[parent])
            champion_sources_by_candidate.setdefault(int(champion), []).append(
                archive_rank
            )
            champion_rows.append(
                (archive_rank, -float(isa_scores[champion]), parent, int(champion))
            )
        champion_rows.sort()

    # Candidate-level provenance metadata.
    provenance_count_by_candidate: dict[int, int] = {}
    provenance_source_ranks: dict[int, list[int]] = {}
    provenance_selected_ranks: dict[int, list[int | None]] = {}
    provenance_same_child_ranks: dict[int, list[int]] = {}
    provenance_source_parent_ranks: dict[int, list[int]] = {}
    provenance_moved_child_ranks: dict[int, list[int]] = {}
    provenance_source_parent_gaps: dict[int, list[float]] = {}
    provenance_parent_child_gaps: dict[int, list[float]] = {}
    protection_eligible: dict[int, bool] = {}

    # Rows are (gap, local rank, source-parent rank, archive rank, parent, child).
    # Only selected-child provenance rows outside the hard local band enter this
    # table.  v0.4.2 may combine complementary evidence across these rows.
    outside_band_rows_by_candidate: dict[
        int, list[tuple[float, int, int, int, int, int]]
    ] = {}
    for candidate, rows in provenance_rows_by_candidate.items():
        provenance_count_by_candidate[candidate] = len(rows)
        source_ranks: list[int] = []
        selected_ranks: list[int | None] = []
        same_child_ranks: list[int] = []
        source_parent_ranks: list[int] = []
        moved_child_ranks: list[int] = []
        source_parent_gaps: list[float] = []
        parent_child_gaps: list[float] = []
        for row in rows:
            parent = int(table.parent_sources[row])
            child = int(table.child_nodes[row])
            archive_rank = int(source_archive_ranks[parent])
            selected_rank = selected_rank_by_group.get((parent, child))
            local_rank = rank_by_group_candidate[(parent, child, int(candidate))]
            source_parent_rank = rank_by_source_candidate[(parent, int(candidate))]
            group_gap = float(
                group_champion_score[(parent, child)] - isa_scores[candidate]
            )
            source_ranks.append(archive_rank)
            selected_ranks.append(selected_rank)
            same_child_ranks.append(local_rank)
            source_parent_ranks.append(source_parent_rank)
            moved_child_ranks.append(
                rank_by_child_candidate[(child, int(candidate))]
            )
            source_parent_gaps.append(
                float(source_champion_score[parent] - isa_scores[candidate])
            )
            parent_child_gaps.append(group_gap)

            keep = band_value_for_archive_rank(
                archive_rank, rank_cutoffs, local_topk
            )
            if (
                adaptive_near_tie_rescue
                and selected_rank is not None
                and local_rank > keep
            ):
                outside_band_rows_by_candidate.setdefault(candidate, []).append(
                    (
                        group_gap,
                        int(local_rank),
                        int(source_parent_rank),
                        archive_rank,
                        parent,
                        child,
                    )
                )
        provenance_source_ranks[candidate] = source_ranks
        provenance_selected_ranks[candidate] = selected_ranks
        provenance_same_child_ranks[candidate] = same_child_ranks
        provenance_source_parent_ranks[candidate] = source_parent_ranks
        provenance_moved_child_ranks[candidate] = moved_child_ranks
        provenance_source_parent_gaps[candidate] = source_parent_gaps
        provenance_parent_child_gaps[candidate] = parent_child_gaps
        protection_eligible[candidate] = any(rank is not None for rank in selected_ranks)

    near_tie_evidence: dict[int, _NearTieEvidence] = {}
    for candidate, evidence_rows in outside_band_rows_by_candidate.items():
        if (
            provenance_count_by_candidate[candidate]
            < int(near_tie_min_provenance)
        ):
            continue

        if near_tie_cross_provenance_union:
            local_row = min(
                evidence_rows,
                key=lambda row: (
                    row[1], row[0], row[2], row[3], row[4], row[5]
                ),
            )
            parent_rank_row = min(
                evidence_rows,
                key=lambda row: (
                    row[2], row[0], row[1], row[3], row[4], row[5]
                ),
            )
            gap_row = min(
                evidence_rows,
                key=lambda row: (
                    row[0], row[1], row[2], row[3], row[4], row[5]
                ),
            )
            if (
                local_row[1] > int(near_tie_max_local_rank)
                or parent_rank_row[2] > int(near_tie_max_source_parent_rank)
                or gap_row[0] > float(near_tie_score_gap)
            ):
                continue

            # Use the earliest selected-child provenance as the expansion
            # representative.  The candidate tree is identical across routes,
            # while the earlier archive rank preserves the broadest downstream
            # child-allocation band.
            representative = min(
                evidence_rows,
                key=lambda row: (
                    row[3], row[1], row[0], row[2], row[4], row[5]
                ),
            )
            evidence_routes = {
                (int(local_row[3]), int(local_row[5])),
                (int(parent_rank_row[3]), int(parent_rank_row[5])),
                (int(gap_row[3]), int(gap_row[5])),
            }
            near_tie_evidence[candidate] = _NearTieEvidence(
                mode=(
                    "cross_provenance_union"
                    if len(evidence_routes) > 1
                    else "same_provenance"
                ),
                local_rank=int(local_row[1]),
                source_parent_rank=int(parent_rank_row[2]),
                score_gap=float(gap_row[0]),
                representative_parent=int(representative[4]),
                representative_child=int(representative[5]),
                local_rank_source_archive_rank=int(local_row[3]),
                local_rank_source_child=int(local_row[5]),
                source_parent_rank_source_archive_rank=int(parent_rank_row[3]),
                source_parent_rank_source_child=int(parent_rank_row[5]),
                score_gap_source_archive_rank=int(gap_row[3]),
                score_gap_source_child=int(gap_row[5]),
            )
        else:
            qualifying = [
                row for row in evidence_rows
                if (
                    row[1] <= int(near_tie_max_local_rank)
                    and row[2] <= int(near_tie_max_source_parent_rank)
                    and row[0] <= float(near_tie_score_gap)
                )
            ]
            if not qualifying:
                continue
            best = min(
                qualifying,
                key=lambda row: (
                    row[0], row[1], row[2], row[3], row[4], row[5]
                ),
            )
            near_tie_evidence[candidate] = _NearTieEvidence(
                mode="same_provenance",
                local_rank=int(best[1]),
                source_parent_rank=int(best[2]),
                score_gap=float(best[0]),
                representative_parent=int(best[4]),
                representative_child=int(best[5]),
                local_rank_source_archive_rank=int(best[3]),
                local_rank_source_child=int(best[5]),
                source_parent_rank_source_archive_rank=int(best[3]),
                source_parent_rank_source_child=int(best[5]),
                score_gap_source_archive_rank=int(best[3]),
                score_gap_source_child=int(best[5]),
            )

    near_tie_eligible = {
        candidate: candidate in near_tie_evidence
        for candidate in range(candidate_count)
    }

    def structural_evidence(candidate: int) -> _StructuralAuditEvidence | None:
        selected_rows: list[tuple[int, int, int, int, int]] = []
        for row in provenance_rows_by_candidate.get(candidate, []):
            parent = int(table.parent_sources[row])
            child = int(table.child_nodes[row])
            selected_child_rank = selected_rank_by_group.get((parent, child))
            if selected_child_rank is None:
                continue
            archive_rank = int(source_archive_ranks[parent])
            selected_rows.append((
                int(rank_by_source_candidate[(parent, candidate)]),
                int(rank_by_group_candidate[(parent, child, candidate)]),
                archive_rank,
                int(selected_child_rank),
                child,
            ))
        if not selected_rows:
            return None
        parent_row = min(
            selected_rows, key=lambda row: (row[0], row[1], row[2], row[3], row[4])
        )
        local_row = min(
            selected_rows, key=lambda row: (row[1], row[0], row[2], row[3], row[4])
        )
        return _StructuralAuditEvidence(
            min_source_parent_rank=int(parent_row[0]),
            min_local_rank=int(local_row[1]),
            provenance_count=int(provenance_count_by_candidate[candidate]),
            min_source_parent_rank_source_archive_rank=int(parent_row[2]),
            min_local_rank_source_archive_rank=int(local_row[2]),
            min_source_parent_rank_source_selected_child_rank=int(parent_row[3]),
            min_local_rank_source_selected_child_rank=int(local_row[3]),
            min_source_parent_rank_source_child=int(parent_row[4]),
            min_local_rank_source_child=int(local_row[4]),
        )

    structural_evidence_by_candidate: dict[int, _StructuralAuditEvidence] = {}
    parent_beam_rejection: dict[int, str | None] = {}
    global_structural_rejection: dict[int, str | None] = {}
    parent_beam_candidates: list[int] = []
    global_structural_candidates: list[int] = []
    structural_pool_enabled = bool(
        structural_pool_audit
        or incremental_structural_rescue
        or proxy_frontier_requested > 0
    )
    if structural_pool_enabled:
        for candidate in range(candidate_count):
            evidence = structural_evidence(candidate)
            if evidence is not None:
                structural_evidence_by_candidate[candidate] = evidence
            if evidence is None:
                parent_beam_rejection[candidate] = "no_selected_child_provenance"
                global_structural_rejection[candidate] = "no_selected_child_provenance"
                continue
            if evidence.provenance_count < int(parent_beam_min_provenance):
                parent_beam_rejection[candidate] = "insufficient_provenance"
            elif evidence.min_source_parent_rank > int(parent_beam_max_source_parent_rank):
                parent_beam_rejection[candidate] = "source_parent_rank_above_threshold"
            elif evidence.min_local_rank > int(parent_beam_max_local_rank):
                parent_beam_rejection[candidate] = "local_rank_above_threshold"
            else:
                parent_beam_rejection[candidate] = None
                parent_beam_candidates.append(candidate)
            if evidence.provenance_count < int(global_structural_min_provenance):
                global_structural_rejection[candidate] = "insufficient_provenance"
            elif exact_global_rank[candidate] > int(global_structural_max_global_rank):
                global_structural_rejection[candidate] = "global_rank_above_threshold"
            elif evidence.min_source_parent_rank > int(global_structural_max_source_parent_rank):
                global_structural_rejection[candidate] = "source_parent_rank_above_threshold"
            elif evidence.min_local_rank > int(global_structural_max_local_rank):
                global_structural_rejection[candidate] = "local_rank_above_threshold"
            else:
                global_structural_rejection[candidate] = None
                global_structural_candidates.append(candidate)

    parent_beam_candidates.sort(key=lambda candidate: (
        structural_evidence_by_candidate[candidate].min_source_parent_rank,
        structural_evidence_by_candidate[candidate].min_local_rank,
        -structural_evidence_by_candidate[candidate].provenance_count,
        exact_global_rank[candidate], candidate,
    ))
    global_structural_candidates.sort(key=lambda candidate: (
        exact_global_rank[candidate],
        structural_evidence_by_candidate[candidate].min_source_parent_rank,
        structural_evidence_by_candidate[candidate].min_local_rank,
        -structural_evidence_by_candidate[candidate].provenance_count, candidate,
    ))
    parent_beam_pool_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(parent_beam_candidates, start=1)
    }
    global_structural_pool_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(global_structural_candidates, start=1)
    }

    parent_beam_stratum_key: dict[int, str] = {}
    parent_beam_stratum_candidates: dict[str, list[int]] = {}
    for candidate in parent_beam_candidates:
        evidence = structural_evidence_by_candidate[candidate]
        archive_band = _band_label(
            evidence.min_local_rank_source_archive_rank,
            structural_archive_rank_cutoffs,
        )
        selected_child_rank = evidence.min_local_rank_source_selected_child_rank
        stratum = (
            f"{archive_band}|selected_child_rank="
            f"{selected_child_rank if selected_child_rank is not None else 'none'}"
        )
        parent_beam_stratum_key[candidate] = stratum
        parent_beam_stratum_candidates.setdefault(stratum, []).append(candidate)
    parent_beam_stratum_pool_rank: dict[int, int] = {}
    parent_beam_stratum_candidate_count: dict[int, int] = {}
    for stratum_candidates in parent_beam_stratum_candidates.values():
        count = len(stratum_candidates)
        for rank, candidate in enumerate(stratum_candidates, start=1):
            parent_beam_stratum_pool_rank[int(candidate)] = int(rank)
            parent_beam_stratum_candidate_count[int(candidate)] = int(count)

    selected: list[int] = []
    labels: list[str] = []
    selected_set: set[int] = set()
    selected_provenance: dict[int, tuple[int, int, int, int]] = {}
    protection_trigger: dict[int, tuple[int, int, int]] = {}

    def add_candidate(
        candidate: int,
        label: str,
        parent: int,
        child: int,
        *,
        local_rank: int | None = None,
        near_tie: _NearTieEvidence | None = None,
    ) -> bool:
        candidate = int(candidate)
        if len(selected) >= width or candidate in selected_set:
            return False
        selected.append(candidate)
        labels.append(label)
        selected_set.add(candidate)
        rows = provenance_rows_by_candidate[candidate]
        row = next(
            row for row in rows
            if int(table.parent_sources[row]) == int(parent)
            and int(table.child_nodes[row]) == int(child)
        )
        selected_provenance[candidate] = (
            int(parent), int(child), int(table.old_parents[row]),
            int(table.new_parents[row]),
        )
        if local_rank is not None:
            protection_trigger[candidate] = (
                int(source_archive_ranks[parent]), int(child), int(local_rank)
            )
        return True

    # 1. Reserve every unique source-parent champion before broad protection.
    champion_selected = 0
    if include_source_parent_champions and reserve_source_parent_champions:
        for archive_rank, _, parent, candidate in champion_rows:
            if len(selected) >= width:
                break
            rows = provenance_rows_by_candidate[candidate]
            row = next(
                row for row in rows
                if int(table.parent_sources[row]) == int(parent)
            )
            if add_candidate(
                candidate,
                "source_parent_champion_reserved",
                parent,
                int(table.child_nodes[row]),
            ):
                champion_selected += 1

    # Precompute selected-group champions so the proxy/near-tie quotas never
    # consume slots required for minimum one-per-group coverage.
    group_champion_rows: list[tuple[int, float, int, int, int]] = []
    for candidate, triggers in group_champion_triggers.items():
        best = min(
            triggers,
            key=lambda row: (
                row[0], -float(isa_scores[candidate]), row[1], row[2]
            ),
        )
        archive_rank, parent, child = best
        group_champion_rows.append((
            archive_rank, -float(isa_scores[candidate]), parent, child, candidate
        ))
    group_champion_rows.sort()
    remaining_group_champions = len({
        int(row[4]) for row in group_champion_rows
        if int(row[4]) not in selected_set
    }) if reserve_selected_group_champions else 0

    # v0.5.2 exact-packet carryover.  Exact admission and frontier admission
    # are separate bottlenecks: Case 73 demonstrated that scoring a distance-1
    # candidate is insufficient when it is immediately discarded.  Preserve
    # at most one highest-ISA geometric-packet candidate per selected-child
    # group, ordered by observable archive/child ranks.  The lane is explicit,
    # bounded, and zero by default.
    exact_packet_frontier_requested = max(0, int(exact_packet_frontier_slots))
    exact_packet_candidates_by_group: dict[tuple[int, int], set[int]] = {}
    for candidate, source in enumerate(exact_sources):
        if not str(source).startswith((
            "exact_group_geometric_packet_",
            "exact_group_archive_depth_packet_",
        )):
            continue
        for row in provenance_rows_by_candidate.get(int(candidate), []):
            parent = int(table.parent_sources[row])
            child = int(table.child_nodes[row])
            if (parent, child) not in selected_rank_by_group:
                continue
            exact_packet_candidates_by_group.setdefault((parent, child), set()).add(
                int(candidate)
            )
    exact_packet_group_rows: list[tuple[int, int, float, int, int, int]] = []
    for (parent, child), candidates in exact_packet_candidates_by_group.items():
        champion = min(
            candidates,
            key=lambda candidate: (-float(isa_scores[candidate]), int(candidate)),
        )
        exact_packet_group_rows.append((
            int(source_archive_ranks[parent]),
            int(selected_rank_by_group[(parent, child)]),
            -float(isa_scores[champion]),
            int(parent),
            int(child),
            int(champion),
        ))
    exact_packet_group_rows.sort()
    exact_packet_frontier_selected_candidates: set[int] = set()
    exact_packet_frontier_effective_budget = min(
        exact_packet_frontier_requested,
        max(0, width - len(selected) - remaining_group_champions),
    )
    for _, _, _, parent, child, candidate in exact_packet_group_rows:
        if len(exact_packet_frontier_selected_candidates) >= (
            exact_packet_frontier_effective_budget
        ):
            break
        if add_candidate(
            candidate,
            "exact_packet_frontier_lane",
            parent,
            child,
        ):
            exact_packet_frontier_selected_candidates.add(int(candidate))

    # Build the complete observable proxy pool from near-tie evidence before
    # the baseline frontier quota is applied.  This is the v0.5.1 correction:
    # the Case-89 bridge was eligible but never appeared in ``baseline_selected``.
    observable_proxy_rows: list[tuple[int, float, int, int, int, int, int]] = []
    for candidate, near in near_tie_evidence.items():
        structural = structural_evidence_by_candidate.get(int(candidate))
        if structural is None:
            continue
        selected_ranks = [
            int(value)
            for value in provenance_selected_ranks.get(int(candidate), [])
            if value is not None
        ]
        if not selected_ranks:
            continue
        minimum_selected_rank = min(selected_ranks)
        if not (
            int(observable_proxy_min_local_rank)
            <= int(near.local_rank)
            <= int(observable_proxy_max_local_rank)
        ):
            continue
        if not (
            int(observable_proxy_min_source_parent_rank)
            <= int(near.source_parent_rank)
            <= int(observable_proxy_max_source_parent_rank)
        ):
            continue
        if minimum_selected_rank > int(observable_proxy_max_selected_child_rank):
            continue
        if float(near.score_gap) > float(observable_proxy_max_score_gap):
            continue
        if int(structural.provenance_count) < int(observable_proxy_min_provenance):
            continue
        if int(exact_global_rank[int(candidate)]) < int(
            observable_proxy_min_exact_global_rank
        ):
            continue
        observable_proxy_rows.append((
            int(minimum_selected_rank),
            float(near.score_gap),
            -int(structural.provenance_count),
            int(near.source_parent_rank),
            int(near.local_rank),
            int(exact_global_rank[int(candidate)]),
            int(candidate),
        ))
    # v0.5.3: first stratify by selected-child rank, then traverse each
    # stratum with a nested endpoint-inclusive maximin spread order.  The
    # v0.5.2 Case-89 bridge was rank 22/22 inside the selected-child-rank-2
    # stratum, so head-only round-robin still missed it.  This ordering gives
    # every stratum both head and boundary coverage before filling interiors,
    # without consulting truth labels.
    observable_proxy_rows_by_child_rank: dict[
        int, list[tuple[int, float, int, int, int, int, int]]
    ] = {}
    for row in observable_proxy_rows:
        observable_proxy_rows_by_child_rank.setdefault(int(row[0]), []).append(row)
    observable_proxy_stratum_rank: dict[int, int] = {}
    observable_proxy_spread_rank: dict[int, int] = {}
    observable_proxy_spread_rows_by_child_rank: dict[
        int, list[tuple[int, float, int, int, int, int, int]]
    ] = {}
    for selected_child_rank, rows in observable_proxy_rows_by_child_rank.items():
        rows.sort(key=lambda row: (
            float(row[1]), int(row[2]), int(row[3]), int(row[4]),
            int(row[5]), int(row[6]),
        ))
        for rank, row in enumerate(rows, start=1):
            observable_proxy_stratum_rank[int(row[-1])] = int(rank)
        spread_rows = [rows[index] for index in _maximin_spread_order(len(rows))]
        observable_proxy_spread_rows_by_child_rank[int(selected_child_rank)] = (
            spread_rows
        )
        for rank, row in enumerate(spread_rows, start=1):
            observable_proxy_spread_rank[int(row[-1])] = int(rank)

    observable_proxy_interleaved_rows: list[
        tuple[int, float, int, int, int, int, int]
    ] = []
    stratum_ranks = sorted(observable_proxy_spread_rows_by_child_rank)
    offset = 0
    while True:
        added = False
        for selected_child_rank in stratum_ranks:
            rows = observable_proxy_spread_rows_by_child_rank[selected_child_rank]
            if offset < len(rows):
                observable_proxy_interleaved_rows.append(rows[offset])
                added = True
        if not added:
            break
        offset += 1
    observable_proxy_rows = observable_proxy_interleaved_rows
    observable_proxy_pool_rank = {
        int(row[-1]): int(rank)
        for rank, row in enumerate(observable_proxy_rows, start=1)
    }
    observable_proxy_selected_candidates: set[int] = set()
    observable_proxy_selected_by_stratum = {
        int(rank): 0 for rank in stratum_ranks
    }
    observable_proxy_selected_original_ranks = {
        int(rank): [] for rank in stratum_ranks
    }
    proxy_effective_budget = min(
        proxy_frontier_requested,
        max(0, width - len(selected) - remaining_group_champions),
    )
    for row in observable_proxy_rows[:proxy_effective_budget]:
        candidate = int(row[-1])
        evidence = near_tie_evidence[candidate]
        if add_candidate(
            candidate,
            "observable_proxy_frontier_lane",
            evidence.representative_parent,
            evidence.representative_child,
            near_tie=evidence,
        ):
            observable_proxy_selected_candidates.add(candidate)
            selected_child_rank = int(row[0])
            observable_proxy_selected_by_stratum[selected_child_rank] += 1
            observable_proxy_selected_original_ranks[selected_child_rank].append(
                int(observable_proxy_stratum_rank[candidate])
            )

    effective_near_tie_budget = min(
        int(near_tie_max_candidates),
        max(0, width - len(selected) - remaining_group_champions),
    )

    # 2. Rescue strongly supported near-ties before broad rank-banded rows.
    near_tie_rows: list[tuple[int, float, int, int, int, int, int]] = []
    for candidate, evidence in near_tie_evidence.items():
        near_tie_rows.append((
            0 if evidence.mode == "cross_provenance_union" else 1,
            float(evidence.score_gap),
            -int(provenance_count_by_candidate[candidate]),
            int(evidence.source_parent_rank),
            int(evidence.local_rank),
            exact_global_rank[candidate],
            int(candidate),
        ))
    near_tie_rows.sort()
    near_tie_selected = 0
    for _, _, _, _, _, _, candidate in near_tie_rows:
        if len(selected) >= width or near_tie_selected >= effective_near_tie_budget:
            break
        evidence = near_tie_evidence[int(candidate)]
        label = (
            "cross_provenance_near_tie_rescue"
            if evidence.mode == "cross_provenance_union"
            else "adaptive_near_tie_rescue"
        )
        if add_candidate(
            candidate,
            label,
            evidence.representative_parent,
            evidence.representative_child,
            near_tie=evidence,
        ):
            near_tie_selected += 1

    # 3. Preserve one champion for every selected (source, child) group.
    group_champion_selected = 0
    if reserve_selected_group_champions:
        for _, _, parent, child, candidate in group_champion_rows:
            if len(selected) >= width:
                break
            if add_candidate(
                candidate, "selected_child_group_champion", parent, child,
                local_rank=1,
            ):
                group_champion_selected += 1

    # 4. Add the remaining hard rank-banded protection rows.
    protected_rows: list[tuple[int, int, float, int, int, int]] = []
    for candidate, triggers in protected_triggers.items():
        best = min(
            triggers,
            key=lambda row: (
                row[0], row[1], -float(isa_scores[candidate]), row[2], row[3]
            ),
        )
        local_rank, archive_rank, parent, child = best
        protected_rows.append((
            local_rank, archive_rank, -float(isa_scores[candidate]),
            parent, child, candidate,
        ))
    protected_rows.sort()
    hard_protected_pool_rank = {
        int(row[-1]): int(rank)
        for rank, row in enumerate(protected_rows, start=1)
    }
    hard_protected_best_local_rank = {
        int(row[-1]): int(row[0]) for row in protected_rows
    }
    hard_protected_best_archive_rank = {
        int(row[-1]): int(row[1]) for row in protected_rows
    }
    hard_protected_selected = 0
    for local_rank, archive_rank, _, parent, child, candidate in protected_rows:
        if len(selected) >= width:
            break
        keep = band_value_for_archive_rank(archive_rank, rank_cutoffs, local_topk)
        if add_candidate(
            candidate, f"selected_child_local_rank{local_rank}_top{keep}",
            parent, child, local_rank=local_rank,
        ):
            hard_protected_selected += 1

    # Backward-compatible champion phase when reservation is disabled.
    if include_source_parent_champions and not reserve_source_parent_champions:
        for _, _, parent, candidate in champion_rows:
            if len(selected) >= width:
                break
            rows = provenance_rows_by_candidate[candidate]
            row = next(row for row in rows if int(table.parent_sources[row]) == parent)
            if add_candidate(
                candidate, "source_parent_champion", parent,
                int(table.child_nodes[row]),
            ):
                champion_selected += 1

    for index in global_order:
        if len(selected) >= width:
            break
        index = int(index)
        if index in selected_set:
            continue
        row = provenance_rows_by_candidate[index][0]
        add_candidate(
            index, "global_isa_fill", int(table.parent_sources[row]),
            int(table.child_nodes[row]),
        )

    # v0.5.5 packet-to-frontier handoff correction.  In v0.5.4 the frontier
    # can be completely occupied by source-parent and selected-group champions,
    # leaving the nominal packet lane with zero effective capacity.  Worse, the
    # old lane retained the highest-ISA packet candidate per group, which can
    # discard the geometric-depth candidate that the exact reserve deliberately
    # admitted.  When exact reserve metadata is available, replace an already
    # selected coverage representative from the same group (preferred) or the
    # same source parent with the geometric packet candidate.  This is a
    # budget-neutral substitution: frontier width is unchanged and the source
    # parent remains represented.  The lane is still zero by default.
    exact_packet_frontier_replacement_count = 0
    exact_packet_frontier_replacement_victim_source_counts: dict[str, int] = {}
    exact_packet_frontier_selected_reserve_pool_ranks: list[int] = []
    exact_packet_frontier_replacement_records: list[dict[str, int | str]] = []
    exact_packet_handoff_pool_rank_by_candidate: dict[int, int] = {}
    exact_packet_handoff_stream_rank_by_candidate: dict[int, int] = {}
    exact_packet_handoff_stream_by_candidate: dict[int, str] = {}
    exact_packet_handoff_status_by_candidate: dict[int, str] = {}
    exact_packet_handoff_prior_same_parent_stream_by_candidate: dict[int, str] = {}
    exact_packet_handoff_prior_same_parent_candidate_by_candidate: dict[int, int] = {}
    substitution_mode = "disabled"
    if (
        exact_packet_frontier_requested > 0
        and exact_reserve_metadata_by_candidate
    ):
        packet_rows: list[
            tuple[int, int, int, int, int, float, int, int, int, str]
        ] = []
        for raw_candidate, raw_metadata in (
            exact_reserve_metadata_by_candidate.items()
        ):
            candidate = int(raw_candidate)
            metadata = dict(raw_metadata)
            if candidate < 0 or candidate >= candidate_count:
                continue
            if str(metadata.get("packet_phase")) not in {
                "geometric_depth",
                "geometric_shoulder",
            }:
                exact_packet_handoff_status_by_candidate[candidate] = (
                    "packet_phase_not_handoff_eligible"
                )
                continue
            parent = int(metadata.get("source_parent_index", -1))
            child = int(metadata.get("selected_child", -1))
            if (parent, child) not in selected_rank_by_group:
                exact_packet_handoff_status_by_candidate[candidate] = (
                    "selected_child_group_missing"
                )
                continue
            packet_rows.append((
                int(metadata.get("archive_rank", source_archive_ranks[parent])),
                int(metadata.get(
                    "selected_child_rank", selected_rank_by_group[(parent, child)]
                )),
                int(metadata.get("group_spread_rank", 10**9)),
                int(metadata.get("stratum_local_depth", 10**9)),
                int(metadata.get("reserve_pool_rank", 10**9)),
                -float(isa_scores[candidate]),
                candidate,
                parent,
                child,
                str(metadata.get("packet_stream", "adaptive")),
            ))
        # Keep the v0.5.5 execution order bit-for-bit compatible.  The
        # stream label is audit-only and deliberately excluded from sorting.
        packet_rows.sort(key=lambda row: row[:9])
        stream_counts: dict[str, int] = {}
        for pool_rank, row in enumerate(packet_rows, start=1):
            candidate = int(row[6])
            stream = str(row[9])
            stream_counts[stream] = stream_counts.get(stream, 0) + 1
            exact_packet_handoff_pool_rank_by_candidate[candidate] = int(pool_rank)
            exact_packet_handoff_stream_rank_by_candidate[candidate] = int(
                stream_counts[stream]
            )
            exact_packet_handoff_stream_by_candidate[candidate] = stream

        if bool(allow_exact_packet_substitution):
            substitution_rows = list(packet_rows)
            substitution_mode = "all_streams"
        elif (
            bool(exact_packet_legacy_adaptive_interleave)
            and bool(exact_packet_early_adaptive_substitution)
        ):
            # v0.5.9 development-only A/B: keep the production horizon and
            # budgets fixed, but permit the adaptive packet stream to use the
            # same budget-neutral replacement mechanism on earlier expandable
            # layers.  Disabled by default and not part of the production
            # config fingerprint.
            substitution_rows = list(packet_rows)
            substitution_mode = "all_streams_early_dev"
        elif bool(exact_packet_legacy_adaptive_interleave):
            # Hybrid compatibility: earlier layers keep adaptive substitution
            # disabled, but legacy packets may reclaim a same-parent coverage
            # slot.  This preserves the v0.5.5 legacy bridge path without
            # opening the new adaptive stream before the terminal handoff.
            substitution_rows = [
                row for row in packet_rows if str(row[9]) == "legacy"
            ]
            substitution_mode = "legacy_only"
            for row in packet_rows:
                if str(row[9]) != "legacy":
                    candidate = int(row[6])
                    exact_packet_handoff_status_by_candidate.setdefault(
                        candidate, "substitution_disabled_for_layer"
                    )
        else:
            substitution_rows = []
            substitution_mode = "disabled"
            for row in packet_rows:
                candidate = int(row[6])
                exact_packet_handoff_status_by_candidate.setdefault(
                    candidate, "substitution_disabled_for_layer"
                )

        if substitution_rows:
            replacement_budget = max(
                0,
                exact_packet_frontier_requested
                - len(exact_packet_frontier_selected_candidates),
            )

            def _victim_priority(
                index: int, *, parent: int, child: int
            ) -> tuple[int, int, float, int] | None:
                victim = int(selected[index])
                label = str(labels[index])
                if label in {
                    "exact_packet_frontier_lane",
                    "observable_proxy_frontier_lane",
                }:
                    return None
                route = selected_provenance.get(victim)
                if route is None:
                    return None
                route_parent, route_child = int(route[0]), int(route[1])
                same_group = route_parent == parent and route_child == child
                same_parent = route_parent == parent
                if not same_parent:
                    return None
                if same_group and label == "selected_child_group_champion":
                    tier = 0
                elif same_group and label.startswith("source_parent_champion"):
                    tier = 1
                elif same_group:
                    tier = 2
                elif label.startswith("source_parent_champion"):
                    tier = 3
                elif label == "selected_child_group_champion":
                    tier = 4
                else:
                    return None
                return (tier, -index, float(isa_scores[victim]), victim)

            replacement_by_parent: dict[int, tuple[str, int]] = {}
            for (
                _archive_rank,
                _selected_child_rank,
                _spread_rank,
                _local_depth,
                reserve_pool_rank,
                _negative_isa,
                candidate,
                parent,
                child,
                packet_stream,
            ) in substitution_rows:
                if exact_packet_frontier_replacement_count >= replacement_budget:
                    break
                if candidate in selected_set:
                    exact_packet_handoff_status_by_candidate[candidate] = (
                        "already_selected_before_substitution"
                    )
                    continue
                victim_options = [
                    (priority, index)
                    for index in range(len(selected))
                    if (
                        priority := _victim_priority(
                            index, parent=parent, child=child
                        )
                    ) is not None
                ]
                latent_same_group_victim = False
                legacy_r4_latent_fallback = bool(
                    bool(exact_packet_legacy_adaptive_interleave)
                    and not bool(allow_exact_packet_substitution)
                    and str(packet_stream) == "legacy"
                    and int(candidate) in protected_triggers
                )
                all_streams_dev_latent_fallback = bool(
                    bool(exact_packet_legacy_adaptive_interleave)
                    and bool(exact_packet_latent_same_group_all_streams)
                    and str(packet_stream) in {"legacy", "adaptive"}
                )
                if (
                    not victim_options
                    and (
                        legacy_r4_latent_fallback
                        or all_streams_dev_latent_fallback
                    )
                ):
                    # v0.5.8 r4 hybrid compatibility.  Candidate topology
                    # de-duplication can cause a source/group champion to be
                    # stored with a representative route from a different
                    # parent even though the same selected topology also has
                    # provenance in this exact (parent, child) group.  The
                    # ordinary victim search then reports
                    # ``no_same_parent_victim``.  For an early-layer protected
                    # legacy packet only, recover that latent *same-group*
                    # provenance and exchange champion-for-packet in place.
                    # This remains width- and handoff-budget neutral.
                    latent_options: list[
                        tuple[tuple[int, int, float, int], int]
                    ] = []
                    for index in range(len(selected)):
                        victim = int(selected[index])
                        label = str(labels[index])
                        if label == "selected_child_group_champion":
                            tier = 0
                        elif label.startswith("source_parent_champion"):
                            tier = 1
                        else:
                            continue
                        has_same_group_provenance = any(
                            int(table.parent_sources[row]) == int(parent)
                            and int(table.child_nodes[row]) == int(child)
                            for row in provenance_rows_by_candidate.get(victim, [])
                        )
                        if not has_same_group_provenance:
                            continue
                        latent_options.append((
                            (
                                int(tier),
                                -int(index),
                                float(isa_scores[victim]),
                                int(victim),
                            ),
                            int(index),
                        ))
                    if latent_options:
                        victim_options = latent_options
                        latent_same_group_victim = True
                if not victim_options:
                    exact_packet_handoff_status_by_candidate[candidate] = (
                        "no_same_parent_victim"
                    )
                    prior = replacement_by_parent.get(int(parent))
                    if prior is not None:
                        exact_packet_handoff_prior_same_parent_stream_by_candidate[
                            candidate
                        ] = str(prior[0])
                        exact_packet_handoff_prior_same_parent_candidate_by_candidate[
                            candidate
                        ] = int(prior[1])
                    continue
                _, victim_index = min(victim_options)
                victim = int(selected[victim_index])
                victim_label = str(labels[victim_index])
                if latent_same_group_victim:
                    exact_packet_handoff_prior_same_parent_candidate_by_candidate[
                        candidate
                    ] = int(victim)
                rows = provenance_rows_by_candidate[candidate]
                route_row = next(
                    (
                        row for row in rows
                        if int(table.parent_sources[row]) == int(parent)
                        and int(table.child_nodes[row]) == int(child)
                    ),
                    None,
                )
                if route_row is None:
                    exact_packet_handoff_status_by_candidate[candidate] = "missing_route"
                    continue
                selected_set.remove(victim)
                selected_set.add(candidate)
                selected[victim_index] = candidate
                labels[victim_index] = "exact_packet_frontier_lane"
                selected_provenance.pop(victim, None)
                protection_trigger.pop(victim, None)
                selected_provenance[candidate] = (
                    int(parent),
                    int(child),
                    int(table.old_parents[route_row]),
                    int(table.new_parents[route_row]),
                )
                exact_packet_frontier_selected_candidates.add(candidate)
                exact_packet_frontier_replacement_count += 1
                exact_packet_handoff_status_by_candidate[candidate] = "selected_replacement"
                replacement_by_parent[int(parent)] = (str(packet_stream), int(candidate))
                exact_packet_frontier_replacement_victim_source_counts[
                    victim_label
                ] = (
                    exact_packet_frontier_replacement_victim_source_counts.get(
                        victim_label, 0
                    )
                    + 1
                )
                exact_packet_frontier_selected_reserve_pool_ranks.append(
                    int(reserve_pool_rank)
                )
                if len(exact_packet_frontier_replacement_records) < 64:
                    exact_packet_frontier_replacement_records.append({
                        "candidate_index": int(candidate),
                        "victim_index": int(victim),
                        "victim_source": str(victim_label),
                        "source_parent_index": int(parent),
                        "selected_child": int(child),
                        "archive_rank": int(_archive_rank),
                        "selected_child_rank": int(_selected_child_rank),
                        "group_spread_rank": int(_spread_rank),
                        "stratum_local_depth": int(_local_depth),
                        "reserve_pool_rank": int(reserve_pool_rank),
                        "packet_stream": str(packet_stream),
                    })
            if exact_packet_frontier_replacement_count >= replacement_budget:
                for row in substitution_rows:
                    candidate = int(row[6])
                    exact_packet_handoff_status_by_candidate.setdefault(
                        candidate, "replacement_budget_exhausted"
                    )
        else:
            substitution_mode = "disabled"

    # Freeze the complete v0.4.2 baseline before computing incremental pools.
    baseline_selected = list(selected)
    baseline_labels = list(labels)
    baseline_selected_set = set(selected_set)
    baseline_selected_provenance = dict(selected_provenance)
    baseline_protection_trigger = dict(protection_trigger)

    if structural_pool_enabled and (
        incremental_structural_pool_audit or incremental_structural_rescue
    ):
        parent_beam_incremental_candidates = [
            candidate for candidate in parent_beam_candidates
            if candidate not in baseline_selected_set
        ]
        global_structural_incremental_candidates = [
            candidate for candidate in global_structural_candidates
            if candidate not in baseline_selected_set
        ]
    else:
        parent_beam_incremental_candidates = []
        global_structural_incremental_candidates = []
    parent_beam_incremental_pool_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(parent_beam_incremental_candidates, start=1)
    }
    global_structural_incremental_pool_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(global_structural_incremental_candidates, start=1)
    }
    parent_beam_incremental_stratum_candidates: dict[str, list[int]] = {}
    for candidate in parent_beam_incremental_candidates:
        stratum = parent_beam_stratum_key[candidate]
        parent_beam_incremental_stratum_candidates.setdefault(stratum, []).append(candidate)
    parent_beam_incremental_stratum_pool_rank: dict[int, int] = {}
    parent_beam_incremental_stratum_candidate_count: dict[int, int] = {}
    for stratum_candidates in parent_beam_incremental_stratum_candidates.values():
        count = len(stratum_candidates)
        for rank, candidate in enumerate(stratum_candidates, start=1):
            parent_beam_incremental_stratum_pool_rank[int(candidate)] = int(rank)
            parent_beam_incremental_stratum_candidate_count[int(candidate)] = int(count)

    def structural_route(candidate: int) -> tuple[int, int, int, int]:
        """Choose the strongest local selected-child provenance deterministically."""
        rows: list[tuple[int, int, int, int, int]] = []
        for row in provenance_rows_by_candidate[int(candidate)]:
            parent = int(table.parent_sources[row])
            child = int(table.child_nodes[row])
            selected_child_rank = selected_rank_by_group.get((parent, child))
            if selected_child_rank is None:
                continue
            rows.append((
                int(rank_by_group_candidate[(parent, child, int(candidate))]),
                int(rank_by_source_candidate[(parent, int(candidate))]),
                int(source_archive_ranks[parent]),
                int(selected_child_rank),
                int(row),
            ))
        if not rows:  # pragma: no cover - structural eligibility guarantees a row
            raise RuntimeError("structural rescue candidate lacks selected-child provenance")
        row = min(rows)[-1]
        return (
            int(table.parent_sources[row]),
            int(table.child_nodes[row]),
            int(table.old_parents[row]),
            int(table.new_parents[row]),
        )

    parent_rescue_candidates: list[int] = []
    global_rescue_candidates: list[int] = []
    rescue_evicted_indices: list[int] = []
    rescue_evicted_source_counts: dict[str, int] = {}
    spillover_protected_indices: set[int] = set()
    observable_proxy_protected_indices: set[int] = set()
    structural_overlap_protected_indices: set[int] = set()
    if incremental_structural_rescue and width > 0:
        parent_rescue_candidates = list(
            parent_beam_incremental_candidates[
                : max(0, int(parent_beam_incremental_rescue_cap))
            ]
        )
        parent_rescue_set = set(parent_rescue_candidates)
        global_rescue_candidates = []
        for candidate in global_structural_incremental_candidates:
            if candidate in parent_rescue_set:
                continue
            global_rescue_candidates.append(int(candidate))
            if len(global_rescue_candidates) >= max(
                0, int(global_structural_incremental_rescue_cap)
            ):
                break

        requested_rescues = parent_rescue_candidates + global_rescue_candidates
        # Keep source-parent and selected-group champions immutable.  Make room
        # from the least essential baseline tail: global fill, same-route near
        # ties, cross-provenance near ties, then broad hard-protection rows.
        def eviction_class(label: str) -> int | None:
            if label == "global_isa_fill":
                return 0
            if label == "adaptive_near_tie_rescue":
                return 1
            if label == "cross_provenance_near_tie_rescue":
                return 2
            if label.startswith("selected_child_local_rank"):
                return 3
            if label == "source_parent_champion":
                return 4
            return None

        spillover_requested = max(
            0, int(post_rescue_adaptive_near_tie_spillover_slots)
        )
        adaptive_indices = [
            index for index, label in enumerate(baseline_labels)
            if str(label) == "adaptive_near_tie_rescue"
        ]
        spillover_protected_indices = set(adaptive_indices[:spillover_requested])

        # v0.5.1 proxy candidates were admitted before baseline truncation.
        # Keep those bounded lane rows immutable during structural-rescue
        # replacement; broad post-rescue spillover remains a separate control.
        hybrid_legacy_packet_core_indices = {
            int(index)
            for index, candidate in enumerate(baseline_selected)
            if (
                bool(exact_packet_legacy_adaptive_interleave)
                and exact_packet_handoff_stream_by_candidate.get(int(candidate))
                == "legacy"
                and exact_packet_handoff_status_by_candidate.get(int(candidate))
                in {
                    "selected_replacement",
                    "already_selected_before_substitution",
                }
            )
        }
        observable_proxy_protected_indices = {
            int(index)
            for index, label in enumerate(baseline_labels)
            if str(label) in {
                "observable_proxy_frontier_lane",
                "exact_packet_frontier_lane",
            }
        } | hybrid_legacy_packet_core_indices

        # v0.5.6 narrow overlap retention. A high-provenance near-tie that
        # already belongs to the global structural pool is itself structural
        # evidence. Do not evict it merely to admit another structural rescue.
        # The rule is budget-neutral and intentionally excludes broad hard-
        # protection rows and low-provenance near ties.
        structural_overlap_protected_indices = {
            int(index)
            for index, (candidate, label) in enumerate(
                zip(baseline_selected, baseline_labels)
            )
            if (
                str(label) in {
                    "adaptive_near_tie_rescue",
                    "cross_provenance_near_tie_rescue",
                }
                and int(candidate) in global_structural_pool_rank
                and int(provenance_count_by_candidate.get(int(candidate), 0)) >= 4
            )
        }

        protected_from_eviction = (
            spillover_protected_indices
            | observable_proxy_protected_indices
            | structural_overlap_protected_indices
        )

        evictable: list[tuple[int, int]] = []
        for index, label in enumerate(baseline_labels):
            if index in protected_from_eviction:
                continue
            category = eviction_class(str(label))
            if category is not None:
                evictable.append((category, -int(index)))
        evictable.sort()
        available = min(len(requested_rescues), len(evictable))
        requested_rescues = requested_rescues[:available]
        parent_count = min(len(parent_rescue_candidates), available)
        parent_rescue_candidates = requested_rescues[:parent_count]
        global_rescue_candidates = requested_rescues[parent_count:]
        rescue_evicted_indices = sorted(
            {-neg_index for _, neg_index in evictable[:available]}
        )
        evicted_set = set(rescue_evicted_indices)
        for index in rescue_evicted_indices:
            label = str(baseline_labels[index])
            rescue_evicted_source_counts[label] = (
                rescue_evicted_source_counts.get(label, 0) + 1
            )

        # Reorder the retained baseline so all immutable coverage champions and
        # the structural rescues precede optional rows in attempt-budget packing.
        core_indices = [
            index for index, label in enumerate(baseline_labels)
            if index not in evicted_set and (
                label in {
                    "source_parent_champion_reserved",
                    "selected_child_group_champion",
                }
                or index in hybrid_legacy_packet_core_indices
            )
        ]
        optional_indices = [
            index for index in range(len(baseline_selected))
            if index not in evicted_set and index not in set(core_indices)
        ]
        selected = [baseline_selected[index] for index in core_indices]
        labels = [baseline_labels[index] for index in core_indices]
        selected_provenance = {
            int(candidate): baseline_selected_provenance[int(candidate)]
            for candidate in selected
        }
        protection_trigger = {
            int(candidate): baseline_protection_trigger[int(candidate)]
            for candidate in selected
            if int(candidate) in baseline_protection_trigger
        }
        for candidate in parent_rescue_candidates:
            selected.append(int(candidate))
            labels.append("incremental_parent_beam_rescue")
            selected_provenance[int(candidate)] = structural_route(int(candidate))
        for candidate in global_rescue_candidates:
            selected.append(int(candidate))
            labels.append("incremental_global_structural_rescue")
            selected_provenance[int(candidate)] = structural_route(int(candidate))
        for index in optional_indices:
            candidate = int(baseline_selected[index])
            selected.append(candidate)
            labels.append(
                "post_rescue_adaptive_near_tie_spillover"
                if index in spillover_protected_indices
                else str(baseline_labels[index])
            )
            selected_provenance[candidate] = baseline_selected_provenance[candidate]
            if candidate in baseline_protection_trigger:
                protection_trigger[candidate] = baseline_protection_trigger[candidate]
        selected_set = set(int(candidate) for candidate in selected)

    # Counters below describe the final production frontier, while the
    # incremental pool ranks above remain relative to the frozen baseline.
    final_selection_counts = _count_labels(labels)
    champion_selected = int(
        final_selection_counts.get("source_parent_champion_reserved", 0)
        + final_selection_counts.get("source_parent_champion", 0)
    )
    group_champion_selected = int(
        final_selection_counts.get("selected_child_group_champion", 0)
    )
    near_tie_selected = int(
        final_selection_counts.get("adaptive_near_tie_rescue", 0)
        + final_selection_counts.get("cross_provenance_near_tie_rescue", 0)
        + final_selection_counts.get(
            "post_rescue_adaptive_near_tie_spillover", 0
        )
        + final_selection_counts.get("observable_proxy_frontier_lane", 0)
    )
    hard_protected_selected = int(sum(
        count for label, count in final_selection_counts.items()
        if str(label).startswith("selected_child_local_rank")
    ))

    prebudget_rank = {
        int(candidate): int(rank)
        for rank, candidate in enumerate(selected, start=1)
    }
    prebudget_source = {
        int(candidate): str(label)
        for candidate, label in zip(selected, labels)
    }
    rejection_reason: dict[int, str | None] = {}
    for candidate in range(candidate_count):
        if candidate in selected_set:
            rejection_reason[candidate] = None
        elif candidate in champion_sources_by_candidate:
            rejection_reason[candidate] = "source_parent_champion_frontier_full"
        elif near_tie_eligible.get(candidate, False):
            evidence = near_tie_evidence[candidate]
            rejection_reason[candidate] = (
                "cross_provenance_near_tie_frontier_full"
                if evidence.mode == "cross_provenance_union"
                else "adaptive_near_tie_frontier_full"
            )
        elif candidate in protected_triggers:
            rejection_reason[candidate] = "protected_candidate_frontier_full"
        elif protection_eligible.get(candidate, False):
            rejection_reason[candidate] = "selected_child_local_rank_above_band"
        else:
            rejection_reason[candidate] = "no_selected_child_provenance"

    context = _FrontierSelectionContext(
        provenance_count_by_candidate=provenance_count_by_candidate,
        provenance_source_archive_ranks_by_candidate=provenance_source_ranks,
        provenance_selected_child_ranks_by_candidate=provenance_selected_ranks,
        provenance_same_child_exact_ranks_by_candidate=provenance_same_child_ranks,
        provenance_source_parent_exact_ranks_by_candidate=provenance_source_parent_ranks,
        provenance_moved_child_exact_ranks_by_candidate=provenance_moved_child_ranks,
        provenance_source_parent_score_gaps_by_candidate=provenance_source_parent_gaps,
        provenance_parent_child_score_gaps_by_candidate=provenance_parent_child_gaps,
        exact_global_rank_by_candidate=exact_global_rank,
        hard_protected_pool_rank_by_candidate=hard_protected_pool_rank,
        hard_protected_best_local_rank_by_candidate=(
            hard_protected_best_local_rank
        ),
        hard_protected_best_archive_rank_by_candidate=(
            hard_protected_best_archive_rank
        ),
        protection_eligible_by_candidate=protection_eligible,
        protected_by_any_provenance_by_candidate={
            candidate: candidate in protected_triggers
            for candidate in range(candidate_count)
        },
        protection_trigger_by_candidate=protection_trigger,
        near_tie_eligible_by_candidate=near_tie_eligible,
        near_tie_evidence_by_candidate=near_tie_evidence,
        parent_beam_eligible_by_candidate={
            candidate: candidate in parent_beam_pool_rank
            for candidate in range(candidate_count)
        },
        parent_beam_pool_rank_by_candidate=parent_beam_pool_rank,
        parent_beam_incremental_pool_rank_by_candidate=(
            parent_beam_incremental_pool_rank
        ),
        parent_beam_stratum_key_by_candidate=parent_beam_stratum_key,
        parent_beam_stratum_candidate_count_by_candidate=(
            parent_beam_stratum_candidate_count
        ),
        parent_beam_stratum_pool_rank_by_candidate=parent_beam_stratum_pool_rank,
        parent_beam_incremental_stratum_candidate_count_by_candidate=(
            parent_beam_incremental_stratum_candidate_count
        ),
        parent_beam_incremental_stratum_pool_rank_by_candidate=(
            parent_beam_incremental_stratum_pool_rank
        ),
        parent_beam_rejection_reason_by_candidate=parent_beam_rejection,
        parent_beam_evidence_by_candidate=structural_evidence_by_candidate,
        parent_beam_candidate_order=tuple(int(value) for value in parent_beam_candidates),
        global_structural_eligible_by_candidate={
            candidate: candidate in global_structural_pool_rank
            for candidate in range(candidate_count)
        },
        global_structural_pool_rank_by_candidate=global_structural_pool_rank,
        global_structural_incremental_pool_rank_by_candidate=(
            global_structural_incremental_pool_rank
        ),
        global_structural_rejection_reason_by_candidate=global_structural_rejection,
        global_structural_evidence_by_candidate=structural_evidence_by_candidate,
        global_structural_candidate_order=tuple(
            int(value) for value in global_structural_candidates
        ),
        source_parent_champion_sources_by_candidate={
            candidate: sorted(set(ranks))
            for candidate, ranks in champion_sources_by_candidate.items()
        },
        prebudget_frontier_rank_by_candidate=prebudget_rank,
        prebudget_frontier_source_by_candidate=prebudget_source,
        frontier_rejection_reason_by_candidate=rejection_reason,
        exact_packet_handoff_pool_rank_by_candidate=(
            exact_packet_handoff_pool_rank_by_candidate
        ),
        exact_packet_handoff_stream_rank_by_candidate=(
            exact_packet_handoff_stream_rank_by_candidate
        ),
        exact_packet_handoff_stream_by_candidate=(
            exact_packet_handoff_stream_by_candidate
        ),
        exact_packet_handoff_status_by_candidate=(
            exact_packet_handoff_status_by_candidate
        ),
        exact_packet_handoff_prior_same_parent_stream_by_candidate=(
            exact_packet_handoff_prior_same_parent_stream_by_candidate
        ),
        exact_packet_handoff_prior_same_parent_candidate_by_candidate=(
            exact_packet_handoff_prior_same_parent_candidate_by_candidate
        ),
        selected_provenance_by_candidate=selected_provenance,
        post_rescue_spillover_protected_by_candidate={
            int(baseline_selected[index]): True
            for index in spillover_protected_indices
            if index < len(baseline_selected)
        },
        observable_proxy_protected_by_candidate={
            int(baseline_selected[index]): True
            for index in observable_proxy_protected_indices
            if index < len(baseline_selected)
        },
        observable_proxy_eligible_by_candidate={
            candidate: candidate in observable_proxy_pool_rank
            for candidate in range(candidate_count)
        },
        observable_proxy_pool_rank_by_candidate=observable_proxy_pool_rank,
        observable_proxy_stratum_rank_by_candidate=observable_proxy_stratum_rank,
        observable_proxy_spread_rank_by_candidate=observable_proxy_spread_rank,
        observable_proxy_selected_by_candidate={
            candidate: candidate in observable_proxy_selected_candidates
            for candidate in range(candidate_count)
        },
    )
    selection_counts = _count_labels(labels)
    return selected, labels, {
        "requested_width": int(width),
        "selected_count": int(len(selected)),
        "protected_candidate_count": int(len(protected_triggers)),
        "protected_trigger_count": int(sum(map(len, protected_triggers.values()))),
        "protected_selected_count": int(sum(
            label.startswith("selected_child_local_rank")
            or label == "selected_child_group_champion"
            for label in labels
        )),
        "hard_protected_selected_count": int(hard_protected_selected),
        "selected_group_champion_candidate_count": int(len(group_champion_rows)),
        "selected_group_champion_selected_count": int(group_champion_selected),
        "adaptive_near_tie_candidate_count": int(sum(near_tie_eligible.values())),
        "adaptive_near_tie_selected_count": int(near_tie_selected),
        "cross_provenance_near_tie_candidate_count": int(sum(
            evidence.mode == "cross_provenance_union"
            for evidence in near_tie_evidence.values()
        )),
        "cross_provenance_near_tie_selected_count": int(sum(
            label == "cross_provenance_near_tie_rescue"
            for label in labels
        )),
        "source_parent_champion_candidate_count": int(len(champion_rows)),
        "source_parent_champion_unique_candidate_count": int(
            len(champion_sources_by_candidate)
        ),
        "source_parent_champion_selected_count": int(champion_selected),
        "global_fill_count": int(selection_counts.get("global_isa_fill", 0)),
        "selection_source_counts": selection_counts,
        "protected_frontier_count_by_child_rank_band": protected_count_by_band,
        "unique_parent_child_groups": int(sum(
            group in selected_rank_by_group for group in groups
        )),
        "all_provenance_parent_child_groups": int(len(groups)),
        "protected_input_candidate_count": int(sum(
            selected_rank_by_group.get((int(parent), int(child))) is not None
            for parent, child in zip(table.parent_sources, table.child_nodes)
        )),
        "provenance_event_count": int(len(table.candidate_indices)),
        "multi_provenance_candidate_count": int(sum(
            count > 1 for count in provenance_count_by_candidate.values()
        )),
        "rank_cutoffs": [int(value) for value in rank_cutoffs],
        "local_topk": [int(value) for value in local_topk],
        "source_parent_champion_enabled": bool(include_source_parent_champions),
        "reserve_source_parent_champions": bool(reserve_source_parent_champions),
        "reserve_selected_group_champions": bool(reserve_selected_group_champions),
        "adaptive_near_tie_rescue": bool(adaptive_near_tie_rescue),
        "near_tie_cross_provenance_union": bool(
            near_tie_cross_provenance_union
        ),
        "near_tie_evidence_mode": (
            "cross_provenance_union"
            if near_tie_cross_provenance_union
            else "same_provenance"
        ),
        "near_tie_max_local_rank": int(near_tie_max_local_rank),
        "near_tie_max_source_parent_rank": int(near_tie_max_source_parent_rank),
        "near_tie_score_gap": float(near_tie_score_gap),
        "near_tie_min_provenance": int(near_tie_min_provenance),
        "near_tie_max_candidates": int(near_tie_max_candidates),
        "near_tie_effective_budget": int(effective_near_tie_budget),
        "structural_pool_audit": bool(structural_pool_audit),
        "incremental_structural_pool_audit": bool(
            incremental_structural_pool_audit
        ),
        "incremental_structural_rescue": bool(incremental_structural_rescue),
        "parent_beam_incremental_rescue_cap": int(
            parent_beam_incremental_rescue_cap
        ),
        "global_structural_incremental_rescue_cap": int(
            global_structural_incremental_rescue_cap
        ),
        "parent_beam_incremental_rescue_selected_count": int(
            len(parent_rescue_candidates)
        ),
        "global_structural_incremental_rescue_selected_count": int(
            len(global_rescue_candidates)
        ),
        "post_rescue_adaptive_near_tie_spillover_slots": int(
            post_rescue_adaptive_near_tie_spillover_slots
        ),
        "post_rescue_adaptive_near_tie_spillover_protected_count": int(
            len(spillover_protected_indices)
        ),
        "exact_packet_frontier_slots": int(exact_packet_frontier_requested),
        "exact_packet_frontier_effective_budget": int(
            exact_packet_frontier_effective_budget
        ),
        "exact_packet_frontier_eligible_group_count": int(
            len(exact_packet_group_rows)
        ),
        "exact_packet_frontier_selected_count": int(
            len(exact_packet_frontier_selected_candidates)
        ),
        "exact_packet_frontier_replacement_count": int(
            exact_packet_frontier_replacement_count
        ),
        "exact_packet_frontier_replacement_victim_source_counts": {
            str(key): int(value)
            for key, value in sorted(
                exact_packet_frontier_replacement_victim_source_counts.items()
            )
        },
        "exact_packet_frontier_selected_reserve_pool_ranks": [
            int(value)
            for value in exact_packet_frontier_selected_reserve_pool_ranks
        ],
        "exact_packet_frontier_replacement_records": list(
            exact_packet_frontier_replacement_records
        ),
        "exact_packet_frontier_substitution_enabled": bool(
            allow_exact_packet_substitution
        ),
        "exact_packet_frontier_substitution_mode": str(
            substitution_mode if exact_reserve_metadata_by_candidate else "disabled"
        ),
        "exact_packet_frontier_ordering": (
            "terminal_archive_rank_child_rank_spread_substitution_v055"
            if exact_reserve_metadata_by_candidate
            and substitution_mode == "all_streams"
            else (
                "hybrid_early_legacy_archive_rank_child_rank_spread_substitution_v059"
                if exact_reserve_metadata_by_candidate
                and substitution_mode == "legacy_only"
                else "group_champion_additive_v052"
            )
        ),
        "post_rescue_observable_proxy_slots": int(
            post_rescue_observable_proxy_slots
        ),
        "post_rescue_observable_proxy_protected_count": int(
            len(observable_proxy_protected_indices)
        ),
        "observable_proxy_frontier_slots": int(proxy_frontier_requested),
        "observable_proxy_frontier_effective_budget": int(proxy_effective_budget),
        "observable_proxy_eligible_count": int(len(observable_proxy_rows)),
        "observable_proxy_selected_count": int(
            len(observable_proxy_selected_candidates)
        ),
        "observable_proxy_ordering": (
            "selected_child_rank_round_robin_maximin_spread_v053"
        ),
        "observable_proxy_stratum_eligible_counts": {
            str(rank): int(len(rows))
            for rank, rows in sorted(observable_proxy_rows_by_child_rank.items())
        },
        "observable_proxy_stratum_selected_counts": {
            str(rank): int(count)
            for rank, count in sorted(observable_proxy_selected_by_stratum.items())
        },
        "observable_proxy_stratum_selected_original_ranks": {
            str(rank): [int(value) for value in values]
            for rank, values in sorted(
                observable_proxy_selected_original_ranks.items()
            )
        },
        "observable_proxy_thresholds": {
            "min_local_rank": int(observable_proxy_min_local_rank),
            "max_local_rank": int(observable_proxy_max_local_rank),
            "min_source_parent_rank": int(
                observable_proxy_min_source_parent_rank
            ),
            "max_source_parent_rank": int(
                observable_proxy_max_source_parent_rank
            ),
            "max_selected_child_rank": int(
                observable_proxy_max_selected_child_rank
            ),
            "max_score_gap": float(observable_proxy_max_score_gap),
            "min_provenance": int(observable_proxy_min_provenance),
            "min_exact_global_rank": int(
                observable_proxy_min_exact_global_rank
            ),
        },
        "incremental_structural_rescue_evicted_count": int(
            len(rescue_evicted_indices)
        ),
        "incremental_structural_overlap_protected_count": int(
            len(structural_overlap_protected_indices)
        ),
        "incremental_structural_rescue_evicted_source_counts": {
            str(key): int(value)
            for key, value in sorted(rescue_evicted_source_counts.items())
        },
        "baseline_selection_source_counts": _count_labels(baseline_labels),
        "structural_archive_rank_cutoffs": [
            int(value) for value in structural_archive_rank_cutoffs
        ],
        "parent_beam_candidate_count": int(len(parent_beam_candidates)),
        "parent_beam_prebudget_overlap_count": int(
            len(parent_beam_candidates) - len(parent_beam_incremental_candidates)
        ),
        "parent_beam_incremental_candidate_count": int(
            len(parent_beam_incremental_candidates)
        ),
        "parent_beam_stratum_candidate_counts": {
            str(key): int(len(values))
            for key, values in sorted(parent_beam_stratum_candidates.items())
        },
        "parent_beam_incremental_stratum_candidate_counts": {
            str(key): int(len(values))
            for key, values in sorted(
                parent_beam_incremental_stratum_candidates.items()
            )
        },
        "parent_beam_max_source_parent_rank": int(parent_beam_max_source_parent_rank),
        "parent_beam_max_local_rank": int(parent_beam_max_local_rank),
        "parent_beam_min_provenance": int(parent_beam_min_provenance),
        "global_structural_candidate_count": int(len(global_structural_candidates)),
        "global_structural_prebudget_overlap_count": int(
            len(global_structural_candidates)
            - len(global_structural_incremental_candidates)
        ),
        "global_structural_incremental_candidate_count": int(
            len(global_structural_incremental_candidates)
        ),
        "global_structural_max_global_rank": int(global_structural_max_global_rank),
        "global_structural_max_source_parent_rank": int(global_structural_max_source_parent_rank),
        "global_structural_max_local_rank": int(global_structural_max_local_rank),
        "global_structural_min_provenance": int(global_structural_min_provenance),
        "audit_version": "v0.4.5-production-incremental-structural-rescue",
    }, context

def select_selected_child_frontier_indices(
    parent_sources: Array,
    child_nodes: Array,
    exact_sources: Sequence[str],
    source_archive_ranks: Array,
    isa_scores: Array,
    *,
    width: int,
    rank_cutoffs: Sequence[int],
    local_topk: Sequence[int],
    provenance_table: CandidateProvenanceTable | None = None,
    selected_children: dict[int, list[int]] | None = None,
    include_source_parent_champions: bool = False,
    reserve_source_parent_champions: bool = False,
    reserve_selected_group_champions: bool = False,
    adaptive_near_tie_rescue: bool = False,
    near_tie_cross_provenance_union: bool = False,
    near_tie_max_local_rank: int = 8,
    near_tie_max_source_parent_rank: int = 32,
    near_tie_score_gap: float = 0.05,
    near_tie_min_provenance: int = 2,
    near_tie_max_candidates: int = 2500,
    structural_pool_audit: bool = True,
    incremental_structural_pool_audit: bool = True,
    incremental_structural_rescue: bool = True,
    parent_beam_incremental_rescue_cap: int = 384,
    global_structural_incremental_rescue_cap: int = 384,
    structural_archive_rank_cutoffs: Sequence[int] = (500, 1000, 1500),
    parent_beam_max_source_parent_rank: int = 8,
    parent_beam_max_local_rank: int = 5,
    parent_beam_min_provenance: int = 2,
    global_structural_max_global_rank: int = 3000,
    global_structural_max_source_parent_rank: int = 16,
    global_structural_max_local_rank: int = 8,
    global_structural_min_provenance: int = 2,
    post_rescue_adaptive_near_tie_spillover_slots: int = 0,
    exact_packet_frontier_slots: int = 0,
    exact_reserve_metadata_by_candidate: dict[int, dict] | None = None,
    allow_exact_packet_substitution: bool = True,
    exact_packet_legacy_adaptive_interleave: bool = False,
    exact_packet_early_adaptive_substitution: bool = False,
    exact_packet_latent_same_group_all_streams: bool = False,
    post_rescue_observable_proxy_slots: int = 0,
    observable_proxy_frontier_slots: int = 0,
    observable_proxy_min_local_rank: int = 6,
    observable_proxy_max_local_rank: int = 8,
    observable_proxy_min_source_parent_rank: int = 17,
    observable_proxy_max_source_parent_rank: int = 32,
    observable_proxy_max_selected_child_rank: int = 2,
    observable_proxy_max_score_gap: float = 0.04,
    observable_proxy_min_provenance: int = 3,
    observable_proxy_min_exact_global_rank: int = 3001,
) -> tuple[list[int], list[str], dict]:
    selected, labels, diagnostics, _ = (
        _select_selected_child_frontier_indices_with_context(
            parent_sources,
            child_nodes,
            exact_sources,
            source_archive_ranks,
            isa_scores,
            width=width,
            rank_cutoffs=rank_cutoffs,
            local_topk=local_topk,
            provenance_table=provenance_table,
            selected_children=selected_children,
            include_source_parent_champions=include_source_parent_champions,
            reserve_source_parent_champions=reserve_source_parent_champions,
            reserve_selected_group_champions=reserve_selected_group_champions,
            adaptive_near_tie_rescue=adaptive_near_tie_rescue,
            near_tie_cross_provenance_union=near_tie_cross_provenance_union,
            near_tie_max_local_rank=near_tie_max_local_rank,
            near_tie_max_source_parent_rank=near_tie_max_source_parent_rank,
            near_tie_score_gap=near_tie_score_gap,
            near_tie_min_provenance=near_tie_min_provenance,
            near_tie_max_candidates=near_tie_max_candidates,
            structural_pool_audit=structural_pool_audit,
            incremental_structural_pool_audit=incremental_structural_pool_audit,
            incremental_structural_rescue=incremental_structural_rescue,
            parent_beam_incremental_rescue_cap=parent_beam_incremental_rescue_cap,
            global_structural_incremental_rescue_cap=global_structural_incremental_rescue_cap,
            structural_archive_rank_cutoffs=structural_archive_rank_cutoffs,
            parent_beam_max_source_parent_rank=parent_beam_max_source_parent_rank,
            parent_beam_max_local_rank=parent_beam_max_local_rank,
            parent_beam_min_provenance=parent_beam_min_provenance,
            global_structural_max_global_rank=global_structural_max_global_rank,
            global_structural_max_source_parent_rank=global_structural_max_source_parent_rank,
            global_structural_max_local_rank=global_structural_max_local_rank,
            global_structural_min_provenance=global_structural_min_provenance,
            post_rescue_adaptive_near_tie_spillover_slots=(
                post_rescue_adaptive_near_tie_spillover_slots
            ),
            exact_packet_frontier_slots=exact_packet_frontier_slots,
            exact_reserve_metadata_by_candidate=(
                exact_reserve_metadata_by_candidate
            ),
            allow_exact_packet_substitution=bool(
                allow_exact_packet_substitution
            ),
            exact_packet_legacy_adaptive_interleave=bool(
                exact_packet_legacy_adaptive_interleave
            ),
            exact_packet_early_adaptive_substitution=bool(
                exact_packet_early_adaptive_substitution
            ),
            exact_packet_latent_same_group_all_streams=bool(
                exact_packet_latent_same_group_all_streams
            ),
            post_rescue_observable_proxy_slots=(
                post_rescue_observable_proxy_slots
            ),
            observable_proxy_frontier_slots=observable_proxy_frontier_slots,
            observable_proxy_min_local_rank=observable_proxy_min_local_rank,
            observable_proxy_max_local_rank=observable_proxy_max_local_rank,
            observable_proxy_min_source_parent_rank=(
                observable_proxy_min_source_parent_rank
            ),
            observable_proxy_max_source_parent_rank=(
                observable_proxy_max_source_parent_rank
            ),
            observable_proxy_max_selected_child_rank=(
                observable_proxy_max_selected_child_rank
            ),
            observable_proxy_max_score_gap=observable_proxy_max_score_gap,
            observable_proxy_min_provenance=observable_proxy_min_provenance,
            observable_proxy_min_exact_global_rank=(
                observable_proxy_min_exact_global_rank
            ),
        )
    )
    return selected, labels, diagnostics


def _failure_triage_distance_bucket(distance: int) -> str:
    """Return a compact near-target histogram bucket."""
    value = int(distance)
    return str(value) if value <= 5 else "6+"


def _failure_triage_neighbor_profile(tree: Array, truth: Array) -> dict:
    """Summarize whether one legal move lowers a candidate's oracle distance."""
    distance = int(parent_distance(tree, truth))
    neighbour_count = 0
    minimum: int | None = None
    lower_count = 0
    distance_one_count = 0
    truth_is_neighbour = False
    truth_key = compact_tree_key(truth)
    for neighbour in reattachment_neighbors(tree):
        neighbour_count += 1
        neighbour_distance = int(parent_distance(neighbour, truth))
        if minimum is None or neighbour_distance < minimum:
            minimum = neighbour_distance
        if neighbour_distance < distance:
            lower_count += 1
        if neighbour_distance == 1:
            distance_one_count += 1
        if compact_tree_key(neighbour) == truth_key:
            truth_is_neighbour = True
    return {
        "legal_neighbour_count": int(neighbour_count),
        "minimum_neighbour_distance": minimum,
        "lower_distance_neighbour_count": int(lower_count),
        "distance_one_neighbour_count": int(distance_one_count),
        "truth_is_legal_neighbour": bool(truth_is_neighbour),
    }


def _failure_triage_rank(scores: Array, index: int) -> int:
    """Return the deterministic descending score rank used by global fill."""
    array = np.asarray(scores, dtype=np.float64)
    candidate_index = int(index)
    value = float(array[candidate_index])
    indices = np.arange(len(array), dtype=np.int64)
    better = np.count_nonzero(array > value)
    earlier_ties = np.count_nonzero((array == value) & (indices < candidate_index))
    return int(better + earlier_ties + 1)


def _initial_archive_seed_audit(
    archive_trees: Sequence[Array],
    initial_trees: Sequence[Array],
    initial_sources: Sequence[str],
    likelihood_oracle: ScoreOracle,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    truth: Array,
    config: "RankBandedChildSearchConfig",
    *,
    max_records: int,
) -> dict:
    """Audit truth-minimum SMC archive rows against observable seed ranks."""
    arrays = [np.asarray(tree, dtype=np.int64) for tree in archive_trees]
    if not arrays:
        return {
            "archive_count": 0,
            "minimum_archive_distance": None,
            "minimum_distance_candidate_count": 0,
            "records_truncated": False,
            "records": [],
        }
    matrix = np.asarray(arrays, dtype=np.int64)
    # Initial frontier selection has already scored the unique archive, so this
    # call is cache-only for the standard likelihood oracle.
    isa_scores = np.asarray(likelihood_oracle.score_many(matrix), dtype=np.float64)
    neural_scores = np.asarray(log_q_function(matrix), dtype=np.float64)
    containment_scores = (
        _tree_containment_scores(matrix, _containment_edge_scores(likelihood_oracle.G))
        if isinstance(likelihood_oracle, ISALikelihoodOracle)
        else np.zeros(len(matrix), dtype=np.float64)
    )
    cheap_scores = (
        float(config.neural_weight) * neural_scores
        + float(config.containment_weight) * containment_scores
    )
    isa_order = np.argsort(-isa_scores, kind="stable")
    isa_rank = np.empty(len(matrix), dtype=np.int64)
    isa_rank[isa_order] = np.arange(1, len(matrix) + 1, dtype=np.int64)
    neural_order = np.argsort(-neural_scores, kind="stable")
    neural_rank = np.empty(len(matrix), dtype=np.int64)
    neural_rank[neural_order] = np.arange(1, len(matrix) + 1, dtype=np.int64)
    cheap_order = np.argsort(-cheap_scores, kind="stable")
    cheap_rank = np.empty(len(matrix), dtype=np.int64)
    cheap_rank[cheap_order] = np.arange(1, len(matrix) + 1, dtype=np.int64)

    # v0.5.9 stage-3 audit: measure whether truth-minimum archive rows are
    # locally strong inside geometric ISA-rank bands, rather than globally
    # strong under cheap/neural ranking.  This is audit-only and does not
    # participate in initial frontier selection.
    seed_band_width = max(1, int(config.archive_top_seeds))
    isa_band_index = (isa_rank - 1) // seed_band_width
    cheap_rank_within_isa_band = np.empty(len(matrix), dtype=np.int64)
    neural_rank_within_isa_band = np.empty(len(matrix), dtype=np.int64)
    for band in np.unique(isa_band_index):
        members = np.flatnonzero(isa_band_index == band)
        cheap_local_order = members[
            np.argsort(-cheap_scores[members], kind="stable")
        ]
        neural_local_order = members[
            np.argsort(-neural_scores[members], kind="stable")
        ]
        cheap_rank_within_isa_band[cheap_local_order] = np.arange(
            1, len(members) + 1, dtype=np.int64
        )
        neural_rank_within_isa_band[neural_local_order] = np.arange(
            1, len(members) + 1, dtype=np.int64
        )

    # Two target-independent hybrid archive rankings.  Lower is better.
    # Borda rewards candidates that are moderately good in both ISA and cheap
    # rank; minimax penalizes candidates that are very poor in either view.
    isa_cheap_borda = isa_rank + cheap_rank
    isa_cheap_borda_order = np.argsort(isa_cheap_borda, kind="stable")
    isa_cheap_borda_rank = np.empty(len(matrix), dtype=np.int64)
    isa_cheap_borda_rank[isa_cheap_borda_order] = np.arange(
        1, len(matrix) + 1, dtype=np.int64
    )
    isa_cheap_minimax = np.maximum(isa_rank, cheap_rank)
    isa_cheap_minimax_order = np.argsort(isa_cheap_minimax, kind="stable")
    isa_cheap_minimax_rank = np.empty(len(matrix), dtype=np.int64)
    isa_cheap_minimax_rank[isa_cheap_minimax_order] = np.arange(
        1, len(matrix) + 1, dtype=np.int64
    )

    # v0.5.9 stage-4 audit: rank archive candidates only against rows that
    # were *not* selected into the current initial frontier.  This directly
    # measures how many budget-neutral cheap/neural rescue swaps would be
    # needed to admit a truth-minimum archive row, while keeping the policy
    # itself target-independent.
    selected_initial_keys = {
        compact_tree_key(np.asarray(tree, dtype=np.int64))
        for tree in initial_trees
    }
    unselected_indices = np.asarray(
        [
            index
            for index, tree in enumerate(matrix)
            if compact_tree_key(tree) not in selected_initial_keys
        ],
        dtype=np.int64,
    )
    cheap_rank_among_unselected = np.zeros(len(matrix), dtype=np.int64)
    neural_rank_among_unselected = np.zeros(len(matrix), dtype=np.int64)
    if len(unselected_indices):
        cheap_unselected_order = unselected_indices[
            np.argsort(-cheap_scores[unselected_indices], kind="stable")
        ]
        neural_unselected_order = unselected_indices[
            np.argsort(-neural_scores[unselected_indices], kind="stable")
        ]
        cheap_rank_among_unselected[cheap_unselected_order] = np.arange(
            1, len(cheap_unselected_order) + 1, dtype=np.int64
        )
        neural_rank_among_unselected[neural_unselected_order] = np.arange(
            1, len(neural_unselected_order) + 1, dtype=np.int64
        )

    # Also compute ranks outside the frozen ISA-top request, independent of
    # any attempt-budget effects in the actual initial selector.
    isa_excluded_indices = np.flatnonzero(
        isa_rank > int(config.archive_top_seeds)
    )
    cheap_rank_outside_isa_top = np.zeros(len(matrix), dtype=np.int64)
    neural_rank_outside_isa_top = np.zeros(len(matrix), dtype=np.int64)
    if len(isa_excluded_indices):
        cheap_excluded_order = isa_excluded_indices[
            np.argsort(-cheap_scores[isa_excluded_indices], kind="stable")
        ]
        neural_excluded_order = isa_excluded_indices[
            np.argsort(-neural_scores[isa_excluded_indices], kind="stable")
        ]
        cheap_rank_outside_isa_top[cheap_excluded_order] = np.arange(
            1, len(cheap_excluded_order) + 1, dtype=np.int64
        )
        neural_rank_outside_isa_top[neural_excluded_order] = np.arange(
            1, len(neural_excluded_order) + 1, dtype=np.int64
        )

    # v0.5.9 stage-5 audit: simulate the *existing* archive-diversity
    # mechanism at several budget-neutral slot allocations.  For each K, the
    # hypothetical policy uses (initial_frontier_width-K) ISA-top seeds and K
    # structural-signature round-robin seeds, matching
    # select_layered_initial_frontier semantics before attempt-budget packing.
    diversity_slot_options = (32, 64, 128, 256, 512)
    diversity_policy_by_index: dict[int, list[dict]] = {
        int(index): [] for index in range(len(matrix))
    }
    pool_count = min(int(config.diversity_pool_width), len(matrix))
    pool_indices = [int(value) for value in isa_order[:pool_count]]
    pool_trees = [matrix[index] for index in pool_indices]
    pool_scores = np.asarray([isa_scores[index] for index in pool_indices], dtype=np.float64)
    pool_local_by_global = {
        int(global_index): int(local_index)
        for local_index, global_index in enumerate(pool_indices)
    }
    for rescue_slots in diversity_slot_options:
        slots = min(max(0, int(rescue_slots)), int(config.initial_frontier_width))
        top_target = max(0, int(config.initial_frontier_width) - slots)
        top_global = set(int(value) for value in isa_order[:top_target])
        pool_excluded = {
            int(local_index)
            for local_index, global_index in enumerate(pool_indices)
            if int(global_index) in top_global
        }
        diverse_local_order = _structurally_diverse_indices(
            pool_trees,
            pool_scores,
            len(pool_trees),
            excluded=pool_excluded,
        )
        diversity_rank_by_global = {
            int(pool_indices[int(local_index)]): int(rank)
            for rank, local_index in enumerate(diverse_local_order, start=1)
        }
        for index in range(len(matrix)):
            index = int(index)
            diversity_rank = diversity_rank_by_global.get(index)
            selected_as_top = index in top_global
            selected_as_diverse = bool(
                diversity_rank is not None and int(diversity_rank) <= slots
            )
            diversity_policy_by_index[index].append({
                "diversity_slots": int(slots),
                "isa_top_slots": int(top_target),
                "diversity_rank": (
                    int(diversity_rank) if diversity_rank is not None else None
                ),
                "selected_as_isa_top": bool(selected_as_top),
                "selected_as_diversity": bool(selected_as_diverse),
                "selected_hypothetical": bool(
                    selected_as_top or selected_as_diverse
                ),
            })

    distances = np.asarray(
        [parent_distance(tree, truth) for tree in arrays], dtype=np.int64
    )
    minimum = int(np.min(distances))
    candidates = [
        int(index) for index in range(len(matrix)) if int(distances[index]) == minimum
    ]
    candidates.sort(key=lambda index: (int(isa_rank[index]), int(index)))
    selected_source_by_key = {
        compact_tree_key(np.asarray(tree, dtype=np.int64)): str(source)
        for tree, source in zip(initial_trees, initial_sources)
    }
    records: list[dict] = []
    for index in candidates[: max(0, int(max_records))]:
        tree = matrix[index]
        key = compact_tree_key(tree)
        profile = _failure_triage_neighbor_profile(tree, truth)
        records.append({
            "tree_key_hex": key.hex(),
            "tree": [int(value) for value in tree],
            "distance": int(distances[index]),
            "archive_isa_rank": int(isa_rank[index]),
            "archive_isa_score": float(isa_scores[index]),
            "archive_neural_rank": int(neural_rank[index]),
            "archive_neural_score": float(neural_scores[index]),
            "archive_cheap_rank": int(cheap_rank[index]),
            "archive_cheap_score": float(cheap_scores[index]),
            "archive_isa_band_index": int(isa_band_index[index]),
            "archive_isa_band_lower_rank": int(
                int(isa_band_index[index]) * seed_band_width + 1
            ),
            "archive_isa_band_upper_rank": int(
                min(
                    len(matrix),
                    (int(isa_band_index[index]) + 1) * seed_band_width,
                )
            ),
            "archive_cheap_rank_within_isa_band": int(
                cheap_rank_within_isa_band[index]
            ),
            "archive_neural_rank_within_isa_band": int(
                neural_rank_within_isa_band[index]
            ),
            "archive_isa_cheap_borda_rank": int(
                isa_cheap_borda_rank[index]
            ),
            "archive_isa_cheap_minimax_rank": int(
                isa_cheap_minimax_rank[index]
            ),
            "archive_cheap_rank_among_unselected_initial": (
                int(cheap_rank_among_unselected[index])
                if int(cheap_rank_among_unselected[index]) > 0
                else None
            ),
            "archive_neural_rank_among_unselected_initial": (
                int(neural_rank_among_unselected[index])
                if int(neural_rank_among_unselected[index]) > 0
                else None
            ),
            "archive_cheap_rank_outside_isa_top": (
                int(cheap_rank_outside_isa_top[index])
                if int(cheap_rank_outside_isa_top[index]) > 0
                else None
            ),
            "archive_neural_rank_outside_isa_top": (
                int(neural_rank_outside_isa_top[index])
                if int(neural_rank_outside_isa_top[index]) > 0
                else None
            ),
            "archive_diversity_hypothetical_policies": list(
                diversity_policy_by_index.get(int(index), [])
            ),
            "degree": int(reattachment_degree(tree)),
            "selected_initial": bool(key in selected_source_by_key),
            "selected_initial_source": selected_source_by_key.get(key),
            "in_archive_top_pool": bool(
                int(isa_rank[index]) <= int(config.archive_top_seeds)
            ),
            "in_diversity_pool": bool(
                int(isa_rank[index]) <= int(config.diversity_pool_width)
            ),
            **profile,
        })
    return {
        "audit_version": "v0.5.9-stage4",
        "truth_used_for_diagnostics_only": True,
        "archive_count": int(len(matrix)),
        "archive_top_seeds": int(config.archive_top_seeds),
        "archive_diversity_seeds": int(config.archive_diversity_seeds),
        "diversity_pool_width": int(config.diversity_pool_width),
        "initial_frontier_width": int(config.initial_frontier_width),
        "minimum_archive_distance": int(minimum),
        "minimum_distance_candidate_count": int(len(candidates)),
        "records_truncated": bool(len(candidates) > len(records)),
        "records": records,
    }


def _failure_triage_initial_frontier(
    trees: Sequence[Array],
    sources: Sequence[str],
    archive_ranks: Sequence[int],
    truth: Array,
    *,
    max_records: int,
) -> dict:
    distances = [int(parent_distance(tree, truth)) for tree in trees]
    histogram: dict[str, int] = {}
    for distance in distances:
        bucket = _failure_triage_distance_bucket(distance)
        histogram[bucket] = histogram.get(bucket, 0) + 1
    minimum = min(distances) if distances else None
    candidate_count = sum(distance == minimum for distance in distances)
    records: list[dict] = []
    if minimum is not None and max_records > 0:
        for tree, source, archive_rank, distance in zip(
            trees, sources, archive_ranks, distances
        ):
            if distance != minimum:
                continue
            array = np.asarray(tree, dtype=np.int64)
            records.append({
                "tree": [int(value) for value in array],
                "tree_key_hex": compact_tree_key(array).hex(),
                "distance": int(distance),
                "frontier_source": str(source),
                "root_archive_rank": int(archive_rank),
                "selected_frontier_depth": 0,
                "expanded_frontier_depth": 0,
                **_failure_triage_neighbor_profile(array, truth),
            })
            if len(records) >= max_records:
                break
    return {
        "frontier_count": int(len(trees)),
        "distance_histogram": histogram,
        "minimum_distance": minimum,
        "minimum_distance_candidate_count": int(candidate_count),
        "records_truncated": bool(candidate_count > len(records)),
        "records": records,
    }



def _select_terminal_closure_production(
    trees: Array,
    parent_sources: Array,
    child_nodes: Array,
    cheap_scores: Array,
    neural_scores: Array,
    source_trees: Sequence[Array],
    source_archive_ranks: Array,
    mean_neural_edges: Array,
    provenance_table: CandidateProvenanceTable,
    likelihood_oracle: ScoreOracle,
    config: RankBandedChildSearchConfig,
) -> dict:
    """Select the bounded stage-9 terminal closure without using truth."""
    layer_unique = int(len(trees))
    exact_budget = min(
        max(0, int(config.terminal_closure_exact_budget)), layer_unique
    )
    if exact_budget <= 0:
        return {
            "exact_indices": [],
            "exact_sources": [],
            "isa_scores": np.empty(0, dtype=np.float64),
            "selected_global_indices": [],
            "selected_labels": [],
            "selected_provenance": [],
            "diagnostics": {
                "enabled": True,
                "exact_budget": 0,
                "exact_selected_count": 0,
                "exact_cheap_swap_slots": 0,
                "frontier_width": 0,
                "structural_frontier_count": 0,
                "frontier_isa_rescue_slots": 0,
                "frontier_selected_count": 0,
            },
        }

    base_indices, base_sources, base_diag, base_context = (
        _select_rank_banded_child_exact_indices_with_context(
            parent_sources,
            child_nodes,
            cheap_scores,
            neural_scores,
            source_trees,
            source_archive_ranks,
            mean_neural_edges,
            exact_budget=exact_budget,
            selector=config.child_selector,
            selected_child_rank_cutoffs=config.selected_child_rank_cutoffs,
            selected_children_per_band=config.selected_children_per_band,
            exact_group_round_robin_reserve_slots=(
                config.exact_group_round_robin_reserve_slots
            ),
            exact_group_round_robin_local_topk=(
                config.exact_group_round_robin_local_topk
            ),
            exact_packet_band_round_robin=config.exact_packet_band_round_robin,
            exact_packet_geometric_shoulder_radius=(
                config.exact_packet_geometric_shoulder_radius
            ),
            exact_packet_adaptive_rank1_depth=(
                config.exact_packet_adaptive_rank1_depth
            ),
            exact_packet_legacy_adaptive_interleave=(
                config.exact_packet_legacy_adaptive_interleave
            ),
            provenance_table=provenance_table,
        )
    )
    base_globals = [int(value) for value in base_indices]
    base_set = set(base_globals)
    cheap_order = [
        int(value) for value in _top_indices_fast(cheap_scores, layer_unique)
    ]
    cheap_outsiders = [value for value in cheap_order if value not in base_set]
    swap = min(
        max(0, int(config.terminal_closure_exact_cheap_swap_slots)),
        exact_budget,
        len(cheap_outsiders),
    )
    keep = max(0, exact_budget - swap)
    exact_globals = base_globals[:keep] + cheap_outsiders[:swap]
    exact_sources = (
        [str(value) for value in base_sources[:keep]]
        + ["terminal_global_cheap_swap"] * swap
    )
    exact_array = np.asarray(exact_globals, dtype=np.int64)
    exact_trees = (
        trees[exact_array]
        if len(exact_array)
        else np.empty((0, trees.shape[1]), dtype=trees.dtype)
    )
    isa_scores = (
        np.asarray(likelihood_oracle.score_many(exact_trees), dtype=np.float64)
        if len(exact_trees)
        else np.empty(0, dtype=np.float64)
    )

    if not exact_globals:
        return {
            "exact_indices": [],
            "exact_sources": [],
            "isa_scores": isa_scores,
            "selected_global_indices": [],
            "selected_labels": [],
            "selected_provenance": [],
            "diagnostics": {
                "enabled": True,
                "exact_budget": int(exact_budget),
                "exact_selected_count": 0,
                "exact_cheap_swap_slots": int(swap),
                "frontier_width": 0,
                "structural_frontier_count": 0,
                "frontier_isa_rescue_slots": 0,
                "frontier_selected_count": 0,
            },
        }

    global_to_exact = np.full(layer_unique, -1, dtype=np.int64)
    global_to_exact[exact_array] = np.arange(len(exact_array), dtype=np.int64)
    exact_candidate_for_event = global_to_exact[provenance_table.candidate_indices]
    event_mask = exact_candidate_for_event >= 0
    exact_provenance = CandidateProvenanceTable(
        candidate_indices=exact_candidate_for_event[event_mask],
        parent_sources=provenance_table.parent_sources[event_mask],
        child_nodes=provenance_table.child_nodes[event_mask],
        old_parents=provenance_table.old_parents[event_mask],
        new_parents=provenance_table.new_parents[event_mask],
    )
    first_rows = np.full(len(exact_globals), -1, dtype=np.int64)
    for row, candidate in enumerate(exact_provenance.candidate_indices):
        if first_rows[int(candidate)] < 0:
            first_rows[int(candidate)] = int(row)
    if np.any(first_rows < 0):
        raise RuntimeError("terminal closure exact candidate missing provenance")
    exact_parent_sources = exact_provenance.parent_sources[first_rows]
    exact_child_nodes = exact_provenance.child_nodes[first_rows]
    reserve_metadata = {
        int(local_index): dict(metadata)
        for local_index, global_index in enumerate(exact_globals)
        if (
            metadata := base_context.reserve_metadata_by_candidate.get(
                int(global_index)
            )
        ) is not None
    }
    frontier_width = min(
        max(0, int(config.terminal_closure_frontier_width)), len(exact_globals)
    )
    if frontier_width > 0:
        selected_local, selected_labels, frontier_diag, frontier_context = (
            _select_selected_child_frontier_indices_with_context(
                exact_parent_sources,
                exact_child_nodes,
                exact_sources,
                source_archive_ranks,
                isa_scores,
                width=frontier_width,
                rank_cutoffs=config.child_frontier_rank_cutoffs,
                local_topk=config.child_frontier_local_topk,
                provenance_table=exact_provenance,
                selected_children=base_context.selected_children,
                include_source_parent_champions=config.source_parent_champion,
                reserve_source_parent_champions=config.reserve_source_parent_champions,
                reserve_selected_group_champions=config.reserve_selected_group_champions,
                adaptive_near_tie_rescue=config.adaptive_near_tie_rescue,
                near_tie_cross_provenance_union=config.near_tie_cross_provenance_union,
                near_tie_max_local_rank=config.near_tie_max_local_rank,
                near_tie_max_source_parent_rank=config.near_tie_max_source_parent_rank,
                near_tie_score_gap=config.near_tie_score_gap,
                near_tie_min_provenance=config.near_tie_min_provenance,
                near_tie_max_candidates=config.near_tie_max_candidates,
                structural_pool_audit=config.structural_pool_audit,
                incremental_structural_pool_audit=config.incremental_structural_pool_audit,
                incremental_structural_rescue=config.incremental_structural_rescue,
                parent_beam_incremental_rescue_cap=config.parent_beam_incremental_rescue_cap,
                global_structural_incremental_rescue_cap=config.global_structural_incremental_rescue_cap,
                structural_archive_rank_cutoffs=config.selected_child_rank_cutoffs,
                parent_beam_max_source_parent_rank=config.parent_beam_max_source_parent_rank,
                parent_beam_max_local_rank=config.parent_beam_max_local_rank,
                parent_beam_min_provenance=config.parent_beam_min_provenance,
                global_structural_max_global_rank=config.global_structural_max_global_rank,
                global_structural_max_source_parent_rank=config.global_structural_max_source_parent_rank,
                global_structural_max_local_rank=config.global_structural_max_local_rank,
                global_structural_min_provenance=config.global_structural_min_provenance,
                post_rescue_adaptive_near_tie_spillover_slots=config.post_rescue_adaptive_near_tie_spillover_slots,
                exact_packet_frontier_slots=config.exact_packet_frontier_slots,
                exact_reserve_metadata_by_candidate=reserve_metadata,
                allow_exact_packet_substitution=True,
                exact_packet_legacy_adaptive_interleave=config.exact_packet_legacy_adaptive_interleave,
                exact_packet_early_adaptive_substitution=False,
                exact_packet_latent_same_group_all_streams=False,
                post_rescue_observable_proxy_slots=config.post_rescue_observable_proxy_slots,
                observable_proxy_frontier_slots=config.observable_proxy_frontier_slots,
                observable_proxy_min_local_rank=config.observable_proxy_min_local_rank,
                observable_proxy_max_local_rank=config.observable_proxy_max_local_rank,
                observable_proxy_min_source_parent_rank=config.observable_proxy_min_source_parent_rank,
                observable_proxy_max_source_parent_rank=config.observable_proxy_max_source_parent_rank,
                observable_proxy_max_selected_child_rank=config.observable_proxy_max_selected_child_rank,
                observable_proxy_max_score_gap=config.observable_proxy_max_score_gap,
                observable_proxy_min_provenance=config.observable_proxy_min_provenance,
                observable_proxy_min_exact_global_rank=config.observable_proxy_min_exact_global_rank,
            )
        )
    else:
        selected_local = []
        selected_labels = []
        frontier_diag = {"requested_width": 0, "selected_count": 0}
        frontier_context = None

    structural_count = len(selected_local)
    selected_set = set(int(value) for value in selected_local)
    unselected = [
        int(local_index) for local_index in range(len(exact_globals))
        if int(local_index) not in selected_set
    ]
    unselected.sort(key=lambda local_index: (-float(isa_scores[local_index]), local_index))
    rescue_slots = min(
        max(0, int(config.terminal_closure_frontier_isa_rescue_slots)),
        frontier_width,
        len(unselected),
    )
    rescue_local = unselected[:rescue_slots]
    keep_structural = max(0, frontier_width - len(rescue_local))
    final_local = [int(value) for value in selected_local[:keep_structural]] + rescue_local
    final_labels = [str(value) for value in selected_labels[:keep_structural]] + [
        "terminal_isa_rescue"
    ] * len(rescue_local)

    selected_provenance: list[tuple[int, int, int, int]] = []
    for local_index in final_local:
        provenance = None
        if frontier_context is not None:
            provenance = frontier_context.selected_provenance_by_candidate.get(
                int(local_index)
            )
        if provenance is None:
            row = int(first_rows[int(local_index)])
            provenance = (
                int(exact_provenance.parent_sources[row]),
                int(exact_provenance.child_nodes[row]),
                int(exact_provenance.old_parents[row]),
                int(exact_provenance.new_parents[row]),
            )
        selected_provenance.append(tuple(int(value) for value in provenance))

    selected_globals = [int(exact_globals[index]) for index in final_local]
    return {
        "exact_indices": exact_globals,
        "exact_sources": exact_sources,
        "isa_scores": isa_scores,
        "selected_global_indices": selected_globals,
        "selected_labels": final_labels,
        "selected_provenance": selected_provenance,
        "diagnostics": {
            "enabled": True,
            "exact_budget": int(exact_budget),
            "base_exact_selection_source_counts": dict(
                base_diag.get("selection_source_counts", {})
            ),
            "exact_selected_count": int(len(exact_globals)),
            "exact_cheap_swap_slots": int(swap),
            "frontier_width": int(frontier_width),
            "structural_frontier_count": int(structural_count),
            "frontier_isa_rescue_slots": int(len(rescue_local)),
            "frontier_selected_count": int(len(selected_globals)),
            "frontier_selection_source_counts": _count_labels(final_labels),
            "structural_frontier_diagnostics": frontier_diag,
        },
    }



def _layer_rescue_slot(values: Sequence[int], layer_index: int) -> int:
    """Return a nonnegative stage-11 rescue slot count for one layer."""
    index = int(layer_index)
    if index < 0 or index >= len(values):
        return 0
    return max(0, int(values[index]))



def run_rank_banded_child_search(
    smc_archive: Sequence[Array] | Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ScoreOracle,
    neural_edge_scores: Sequence[Array] | Array,
    config: RankBandedChildSearchConfig,
    *,
    truth: Array | None = None,
    development_packet_policy: dict[str, bool] | None = None,
) -> ChildFirstSearchResult:
    """Run truth-independent provenance-aware layered search."""
    development_packet_policy = dict(development_packet_policy or {})
    dev_early_adaptive_substitution = bool(
        development_packet_policy.get("early_adaptive_substitution", False)
    )
    dev_latent_same_group_all_streams = bool(
        development_packet_policy.get("latent_same_group_all_streams", False)
    )
    started = perf_counter()
    exact_start = int(likelihood_oracle.calls)
    archive_map = _unique_tree_map(np.asarray(smc_archive, dtype=np.int64))
    base_keys = set(archive_map)
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else compact_tree_key(truth_arr)
    base_hit = bool(truth_key is not None and truth_key in base_keys)

    initial_trees, initial_sources, initial_ranks, seed_diag = (
        select_child_first_initial_frontier(
            list(archive_map.values()), likelihood_oracle, config
        )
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
    initial_archive_seed_audit_enabled = bool(
        config.initial_archive_seed_audit and truth_arr is not None
    )
    initial_archive_seed_audit = (
        _initial_archive_seed_audit(
            list(archive_map.values()),
            initial_trees,
            initial_sources,
            likelihood_oracle,
            log_q_function,
            truth_arr,
            config,
            max_records=int(config.initial_archive_seed_audit_max_records),
        )
        if initial_archive_seed_audit_enabled and truth_arr is not None
        else None
    )
    terminal_closure_audit_enabled = bool(
        config.terminal_closure_audit and truth_arr is not None
    )
    terminal_closure_audit: dict | None = None
    terminal_closure_audit_exact_calls = 0
    terminal_closure_rescue_audit_enabled = bool(
        config.terminal_closure_rescue_audit and truth_arr is not None
    )
    terminal_closure_rescue_audit: dict | None = None
    terminal_closure_rescue_audit_exact_calls = 0
    terminal_closure_production: dict | None = None
    layer_rescue_audit_enabled = bool(
        config.layer_rescue_audit and truth_arr is not None
    )
    layer_rescue_audit_layers: list[dict] = []
    observable_corridor_enabled = bool(
        config.observable_corridor_audit and truth_arr is not None
    )
    observable_corridor_layers: list[dict] = []
    v061_route_dataset_enabled = bool(
        config.v061_route_dataset_audit and truth_arr is not None
    )
    v061_route_dataset_layers: list[dict] = []
    v061_ranker_audit_enabled = bool(
        config.v061_ranker_audit and truth_arr is not None
    )
    v061_ranker_audit_layers: list[dict] = []
    v062_candidate_dataset_enabled = bool(
        config.v062_candidate_dataset_audit and truth_arr is not None
    )
    v062_candidate_dataset_layers: list[dict] = []
    v062_ranker_audit_enabled = bool(
        config.v062_ranker_audit and truth_arr is not None
    )
    v062_ranker_audit_layers: list[dict] = []
    v062_mining_audit_enabled = bool(
        config.v062_mining_audit and truth_arr is not None
    )
    v062_mining_dataset_layers: list[dict] = []

    v063_corridor_dataset_enabled = bool(
        config.v063_corridor_dataset_audit and truth_arr is not None
    )
    v063_corridor_dataset_layers: list[dict] = []
    v063_ranker_audit_enabled = bool(
        config.v063_ranker_audit and truth_arr is not None
    )
    v063_ranker_audit_layers: list[dict] = []
    v063_mining_audit_enabled = bool(
        config.v063_mining_audit and truth_arr is not None
    )
    v063_mining_dataset_layers: list[dict] = []

    v064_value_dataset_enabled = bool(
        config.v064_value_dataset_audit and truth_arr is not None
    )
    v064_value_dataset_layers: list[dict] = []
    v064_ranker_audit_enabled = bool(
        config.v064_ranker_audit and truth_arr is not None
    )
    v064_ranker_audit_layers: list[dict] = []
    v064_mining_audit_enabled = bool(
        config.v064_mining_audit and truth_arr is not None
    )
    v064_mining_dataset_layers: list[dict] = []

    v065_advantage_dataset_enabled = bool(
        config.v065_advantage_dataset_audit and truth_arr is not None
    )
    v065_advantage_dataset_layers: list[dict] = []
    v065_ranker_audit_enabled = bool(
        config.v065_ranker_audit and truth_arr is not None
    )
    v065_ranker_audit_layers: list[dict] = []
    v065_mining_audit_enabled = bool(
        config.v065_mining_audit and truth_arr is not None
    )
    v065_mining_dataset_layers: list[dict] = []

    failure_triage_enabled = bool(
        config.failure_triage_audit and truth_arr is not None
    )
    failure_triage_max_records = int(
        config.failure_triage_max_records_per_depth
    )
    failure_triage_initial = (
        _failure_triage_initial_frontier(
            initial_trees,
            initial_sources,
            initial_ranks,
            truth_arr,
            max_records=failure_triage_max_records,
        )
        if failure_triage_enabled and truth_arr is not None
        else None
    )
    failure_triage_layers: list[dict] = []
    exact_capacity_enabled = bool(
        config.exact_capacity_audit and truth_arr is not None
    )
    exact_capacity_layers: list[dict] = []
    descent_corridor_enabled = bool(
        config.descent_corridor_audit and truth_arr is not None
    )
    corridor_exact_capacity_enabled = bool(
        descent_corridor_enabled
        and config.descent_corridor_exact_capacity_audit
        and truth_arr is not None
    )
    corridor_proxy_enabled = bool(
        descent_corridor_enabled and config.corridor_proxy_audit
    )
    descent_corridor_layers: list[dict] = []
    mean_neural_edges = _mean_neural_edges(neural_edge_scores)
    containment_edges = (
        _containment_edge_scores(likelihood_oracle.G)
        if isinstance(likelihood_oracle, ISALikelihoodOracle)
        else None
    )

    generated_depth_by_key: dict[bytes, int] = {}
    exact_depth_by_key: dict[bytes, int] = {}
    exact_source_by_key: dict[bytes, str] = {}
    selected_child_rank_by_key: dict[bytes, int] = {}
    selected_frontier_depth_by_key: dict[bytes, int] = {
        compact_tree_key(record["tree"]): 0 for record in frontier_records
    }
    same_child_exact_rank_by_key: dict[bytes, int] = {}
    frontier_source_by_key: dict[bytes, str] = {
        compact_tree_key(record["tree"]): str(record["source"])
        for record in frontier_records
    }
    expanded_frontier_depth_by_key: dict[bytes, int] = {}

    provenance_count_by_key: dict[bytes, int] = {}
    provenance_source_archive_ranks_by_key: dict[bytes, list[int]] = {}
    provenance_selected_child_ranks_by_key: dict[bytes, list[int | None]] = {}
    provenance_same_child_exact_ranks_by_key: dict[bytes, list[int]] = {}
    provenance_source_parent_exact_ranks_by_key: dict[bytes, list[int]] = {}
    provenance_moved_child_exact_ranks_by_key: dict[bytes, list[int]] = {}
    provenance_source_parent_score_gaps_by_key: dict[bytes, list[float]] = {}
    provenance_parent_child_score_gaps_by_key: dict[bytes, list[float]] = {}
    exact_global_rank_by_key: dict[bytes, int] = {}
    protection_eligible_by_key: dict[bytes, bool] = {}
    protected_by_any_provenance_by_key: dict[bytes, bool] = {}
    protection_trigger_source_rank_by_key: dict[bytes, int] = {}
    protection_trigger_child_by_key: dict[bytes, int] = {}
    protection_trigger_local_rank_by_key: dict[bytes, int] = {}
    source_parent_champion_sources_by_key: dict[bytes, list[int]] = {}
    frontier_prebudget_rank_by_key: dict[bytes, int] = {}
    frontier_prebudget_source_by_key: dict[bytes, str] = {}
    frontier_rejection_reason_by_key: dict[bytes, str | None] = {}
    no_provenance_frontier_audit_by_key: dict[bytes, dict] = {}
    exact_packet_handoff_pool_rank_by_key: dict[bytes, int] = {}
    exact_packet_handoff_stream_rank_by_key: dict[bytes, int] = {}
    exact_packet_handoff_stream_by_key: dict[bytes, str] = {}
    exact_packet_handoff_status_by_key: dict[bytes, str] = {}
    exact_packet_handoff_prior_same_parent_stream_by_key: dict[bytes, str] = {}
    exact_packet_handoff_prior_same_parent_candidate_by_key: dict[bytes, int] = {}
    frontier_budget_dropped_by_key: dict[bytes, bool] = {}
    near_tie_evidence_mode_by_key: dict[bytes, str] = {}
    near_tie_local_rank_by_key: dict[bytes, int] = {}
    near_tie_source_parent_rank_by_key: dict[bytes, int] = {}
    near_tie_score_gap_by_key: dict[bytes, float] = {}
    near_tie_local_rank_source_archive_rank_by_key: dict[bytes, int] = {}
    near_tie_parent_rank_source_archive_rank_by_key: dict[bytes, int] = {}
    near_tie_score_gap_source_archive_rank_by_key: dict[bytes, int] = {}
    observable_proxy_eligible_by_key: dict[bytes, bool] = {}
    observable_proxy_pool_rank_by_key: dict[bytes, int] = {}
    observable_proxy_stratum_rank_by_key: dict[bytes, int] = {}
    observable_proxy_spread_rank_by_key: dict[bytes, int] = {}
    observable_proxy_selected_by_key: dict[bytes, bool] = {}
    parent_beam_eligible_by_key: dict[bytes, bool] = {}
    parent_beam_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_incremental_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_postbudget_incremental_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_stratum_key_by_key: dict[bytes, str] = {}
    parent_beam_stratum_candidate_count_by_key: dict[bytes, int] = {}
    parent_beam_stratum_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_incremental_stratum_candidate_count_by_key: dict[bytes, int] = {}
    parent_beam_incremental_stratum_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_postbudget_incremental_stratum_candidate_count_by_key: dict[bytes, int] = {}
    parent_beam_postbudget_incremental_stratum_pool_rank_by_key: dict[bytes, int] = {}
    parent_beam_rejection_reason_by_key: dict[bytes, str | None] = {}
    parent_beam_min_source_parent_rank_by_key: dict[bytes, int] = {}
    parent_beam_min_local_rank_by_key: dict[bytes, int] = {}
    parent_beam_parent_rank_source_archive_rank_by_key: dict[bytes, int] = {}
    parent_beam_local_rank_source_archive_rank_by_key: dict[bytes, int] = {}
    parent_beam_parent_rank_source_selected_child_rank_by_key: dict[bytes, int] = {}
    parent_beam_local_rank_source_selected_child_rank_by_key: dict[bytes, int] = {}
    parent_beam_parent_rank_source_child_by_key: dict[bytes, int] = {}
    parent_beam_local_rank_source_child_by_key: dict[bytes, int] = {}
    global_structural_eligible_by_key: dict[bytes, bool] = {}
    global_structural_pool_rank_by_key: dict[bytes, int] = {}
    global_structural_incremental_pool_rank_by_key: dict[bytes, int] = {}
    global_structural_postbudget_incremental_pool_rank_by_key: dict[bytes, int] = {}
    global_structural_rejection_reason_by_key: dict[bytes, str | None] = {}
    global_structural_min_source_parent_rank_by_key: dict[bytes, int] = {}
    global_structural_min_local_rank_by_key: dict[bytes, int] = {}
    global_structural_parent_rank_source_archive_rank_by_key: dict[bytes, int] = {}
    global_structural_local_rank_source_archive_rank_by_key: dict[bytes, int] = {}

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
    total_provenance_events = 0
    total_exact_selected = 0
    total_multi_provenance_candidates = 0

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

        provenance_candidate_buffer = np.empty(generated_budget, dtype=np.int32)
        provenance_child_buffer = np.empty(generated_budget, dtype=np.int16)
        provenance_old_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        provenance_new_parent_buffer = np.empty(generated_budget, dtype=np.int16)
        provenance_parent_source_buffer = np.empty(generated_budget, dtype=np.int32)

        planned_attempts = sum(int(record["degree"]) for record in frontier_records)
        if planned_attempts > generated_budget:
            raise RuntimeError("frontier budget planning failed")

        layer_attempts = 0
        layer_unique = 0
        provenance_count = 0
        layer_index_by_key: dict[bytes, int] = {}
        truth_hit_this_layer = False
        d1_generated_layer = 0
        d1_exact_layer = 0
        d1_selected_layer = 0
        truth_from_d1_layer = False
        triage_layer: dict | None = None
        if failure_triage_enabled:
            triage_layer = {
                "depth": int(depth),
                "distance_histogram": {},
                "minimum_generated_distance": None,
                "minimum_distance_candidate_count": 0,
                "records_truncated": False,
                "records": [],
            }

        corridor_layer: dict | None = None
        if descent_corridor_enabled and truth_arr is not None:
            source_distances = [
                int(parent_distance(record["tree"], truth_arr))
                for record in frontier_records
            ]
            minimum_source_distance = (
                min(source_distances) if source_distances else None
            )
            source_indices = [
                index for index, value in enumerate(source_distances)
                if value == minimum_source_distance
            ][: int(config.descent_corridor_max_sources_per_depth)]
            corridor_records: list[dict] = []
            for parent_index in source_indices:
                source_record = frontier_records[parent_index]
                source_tree = np.asarray(source_record["tree"], dtype=np.int64)
                source_distance = int(source_distances[parent_index])
                descending: list[tuple[int, bytes, Array, int, int, int]] = []
                non_descending: list[
                    tuple[int, bytes, Array, int, int, int]
                ] = []
                for neighbour, child, old_parent, new_parent in reattachment_neighbors(
                    source_tree, with_move=True
                ):
                    neighbour_distance = int(parent_distance(neighbour, truth_arr))
                    key = compact_tree_key(neighbour)
                    row = (
                        neighbour_distance,
                        key,
                        np.asarray(neighbour, dtype=np.int64).copy(),
                        int(child), int(old_parent), int(new_parent),
                    )
                    if neighbour_distance < source_distance:
                        descending.append(row)
                    elif corridor_proxy_enabled:
                        non_descending.append(row)
                descending.sort(key=lambda row: (row[0], row[1]))
                non_descending.sort(key=lambda row: (row[0], row[1]))
                positive_limit = int(
                    config.descent_corridor_max_neighbors_per_source
                )
                negative_limit = int(
                    config.corridor_proxy_max_non_descending_per_source
                )
                audited_rows = [
                    (True, row) for row in descending[:positive_limit]
                ]
                if corridor_proxy_enabled:
                    audited_rows.extend(
                        (False, row)
                        for row in non_descending[:negative_limit]
                    )
                for is_decreasing, row in audited_rows:
                    (
                        neighbour_distance,
                        key,
                        neighbour,
                        child,
                        old_parent,
                        new_parent,
                    ) = row
                    corridor_records.append({
                        "_key": key,
                        "is_distance_decreasing": bool(is_decreasing),
                        "source_parent_index": int(parent_index),
                        "source_frontier_source": str(source_record["source"]),
                        "source_root_archive_rank": int(source_record["root_archive_rank"]),
                        "source_distance": int(source_distance),
                        "neighbor_distance": int(neighbour_distance),
                        "distance_drop": int(source_distance - neighbour_distance),
                        "tree_key_hex": key.hex(),
                        "tree": [int(value) for value in neighbour],
                        "move_child": int(child),
                        "move_old_parent": int(old_parent),
                        "move_new_parent": int(new_parent),
                        "already_in_smc_archive": bool(key in base_keys),
                        "prior_generated_depth": generated_depth_by_key.get(key),
                    })
            corridor_layer = {
                "depth": int(depth),
                "input_frontier_count": int(len(frontier_records)),
                "minimum_input_frontier_distance": minimum_source_distance,
                "minimum_distance_source_count": int(len(source_indices)),
                "proxy_negative_records_enabled": bool(corridor_proxy_enabled),
                "records": corridor_records,
            }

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
                if key in base_keys:
                    if parent_is_d1 and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                    continue
                prior_depth = generated_depth_by_key.get(key)
                if prior_depth is not None and prior_depth != depth:
                    if parent_is_d1 and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                    continue

                if prior_depth is None:
                    if layer_unique >= generated_budget:
                        raise RuntimeError("unique candidates exceeded generated budget")
                    candidate_index = layer_unique
                    generated_depth_by_key[key] = depth
                    layer_index_by_key[key] = candidate_index
                    tree_buffer[candidate_index] = np.asarray(neighbour, dtype=dtype)
                    child_buffer[candidate_index] = int(child)
                    old_parent_buffer[candidate_index] = int(old_parent)
                    new_parent_buffer[candidate_index] = int(new_parent)
                    parent_source_buffer[candidate_index] = int(parent_index)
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
                        if triage_layer is not None:
                            bucket = _failure_triage_distance_bucket(int(distance))
                            histogram = triage_layer["distance_histogram"]
                            histogram[bucket] = int(histogram.get(bucket, 0) + 1)
                            layer_minimum = triage_layer["minimum_generated_distance"]
                            if layer_minimum is None or int(distance) < int(layer_minimum):
                                triage_layer["minimum_generated_distance"] = int(distance)
                                triage_layer["minimum_distance_candidate_count"] = 1
                                triage_layer["records"] = []
                                triage_layer["records_truncated"] = False
                            elif int(distance) == int(layer_minimum):
                                triage_layer["minimum_distance_candidate_count"] = int(
                                    triage_layer["minimum_distance_candidate_count"] + 1
                                )
                            if int(distance) == int(
                                triage_layer["minimum_generated_distance"]
                            ):
                                if len(triage_layer["records"]) < failure_triage_max_records:
                                    source_record = frontier_records[parent_index]
                                    triage_layer["records"].append({
                                        "_key": key,
                                        "_candidate_index": int(candidate_index),
                                        "tree": [int(value) for value in np.asarray(neighbour, dtype=np.int64)],
                                        "tree_key_hex": key.hex(),
                                        "distance": int(distance),
                                        "first_source_parent_index": int(parent_index),
                                        "first_source_parent_distance": int(
                                            parent_distance(tree, truth_arr)
                                        ),
                                        "first_source_tree_key_hex": compact_tree_key(tree).hex(),
                                        "first_source_tree": [
                                            int(value) for value in np.asarray(tree, dtype=np.int64)
                                        ],
                                        "first_generation_attempt_rank_layer": int(layer_attempts),
                                        "first_generation_attempt_rank_total": int(total_generated_attempts),
                                        "first_source_frontier_source": str(
                                            source_record["source"]
                                        ),
                                        "first_source_root_archive_rank": int(
                                            source_record["root_archive_rank"]
                                        ),
                                        "move_child": int(child),
                                        "move_old_parent": int(old_parent),
                                        "move_new_parent": int(new_parent),
                                    })
                                else:
                                    triage_layer["records_truncated"] = True
                    layer_unique += 1
                    total_generated_unique += 1
                else:
                    candidate_index = layer_index_by_key[key]

                if provenance_count >= generated_budget:
                    raise RuntimeError("provenance events exceeded generation attempts")
                provenance_candidate_buffer[provenance_count] = int(candidate_index)
                provenance_parent_source_buffer[provenance_count] = int(parent_index)
                provenance_child_buffer[provenance_count] = int(child)
                provenance_old_parent_buffer[provenance_count] = int(old_parent)
                provenance_new_parent_buffer[provenance_count] = int(new_parent)
                provenance_count += 1
                total_provenance_events += 1
                if parent_is_d1 and truth_key is not None and key == truth_key:
                    truth_generated_from_distance_one = True
                    truth_from_d1_layer = True

        trees = tree_buffer[:layer_unique]
        child_nodes = child_buffer[:layer_unique]
        old_parents = old_parent_buffer[:layer_unique]
        new_parents = new_parent_buffer[:layer_unique]
        parent_sources = parent_source_buffer[:layer_unique]
        source_trees = [
            np.asarray(record["tree"], dtype=np.int64) for record in frontier_records
        ]
        source_archive_ranks = np.asarray(
            [int(record["root_archive_rank"]) for record in frontier_records],
            dtype=np.int64,
        )
        provenance_table = CandidateProvenanceTable(
            candidate_indices=provenance_candidate_buffer[:provenance_count],
            parent_sources=provenance_parent_source_buffer[:provenance_count],
            child_nodes=provenance_child_buffer[:provenance_count],
            old_parents=provenance_old_parent_buffer[:provenance_count],
            new_parents=provenance_new_parent_buffer[:provenance_count],
        )
        counts = np.bincount(
            provenance_table.candidate_indices, minlength=layer_unique
        ) if layer_unique else np.empty(0, dtype=np.int64)
        layer_multi_provenance = int(np.count_nonzero(counts > 1))
        total_multi_provenance_candidates += layer_multi_provenance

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

        if (
            terminal_closure_audit_enabled
            and truth_arr is not None
            and layer_index == config.max_search_depth - 1
        ):
            closure_budget = min(
                max(0, int(config.terminal_closure_audit_exact_budget)),
                int(layer_unique),
            )
            closure_indices, closure_sources, closure_exact_diag, closure_exact_context = (
                _select_rank_banded_child_exact_indices_with_context(
                    parent_sources,
                    child_nodes,
                    cheap_scores,
                    neural_scores,
                    source_trees,
                    source_archive_ranks,
                    mean_neural_edges,
                    exact_budget=closure_budget,
                    selector=config.child_selector,
                    selected_child_rank_cutoffs=config.selected_child_rank_cutoffs,
                    selected_children_per_band=config.selected_children_per_band,
                    exact_group_round_robin_reserve_slots=(
                        config.exact_group_round_robin_reserve_slots
                    ),
                    exact_group_round_robin_local_topk=(
                        config.exact_group_round_robin_local_topk
                    ),
                    exact_packet_band_round_robin=(
                        config.exact_packet_band_round_robin
                    ),
                    exact_packet_geometric_shoulder_radius=(
                        config.exact_packet_geometric_shoulder_radius
                    ),
                    exact_packet_adaptive_rank1_depth=(
                        config.exact_packet_adaptive_rank1_depth
                    ),
                    exact_packet_legacy_adaptive_interleave=(
                        config.exact_packet_legacy_adaptive_interleave
                    ),
                    provenance_table=provenance_table,
                )
            )
            closure_array = np.asarray(closure_indices, dtype=np.int64)
            closure_trees = (
                trees[closure_array]
                if len(closure_array)
                else np.empty((0, n), dtype=dtype)
            )
            closure_calls_before = int(likelihood_oracle.calls)
            closure_isa_scores = (
                np.asarray(
                    likelihood_oracle.score_many(closure_trees), dtype=np.float64
                )
                if len(closure_trees)
                else np.empty(0, dtype=np.float64)
            )
            terminal_closure_audit_exact_calls += (
                int(likelihood_oracle.calls) - closure_calls_before
            )

            closure_d1_local = [
                int(local_index)
                for local_index, global_index in enumerate(closure_indices)
                if parent_distance(trees[int(global_index)], truth_arr) == 1
            ]
            closure_d1_set = set(closure_d1_local)

            closure_exact_provenance = None
            closure_parent_sources = np.empty(0, dtype=np.int64)
            closure_child_nodes = np.empty(0, dtype=np.int64)
            if len(closure_indices):
                global_to_closure = np.full(layer_unique, -1, dtype=np.int64)
                global_to_closure[closure_array] = np.arange(
                    len(closure_array), dtype=np.int64
                )
                closure_candidate_for_event = global_to_closure[
                    provenance_table.candidate_indices
                ]
                closure_event_mask = closure_candidate_for_event >= 0
                closure_exact_provenance = CandidateProvenanceTable(
                    candidate_indices=closure_candidate_for_event[closure_event_mask],
                    parent_sources=provenance_table.parent_sources[closure_event_mask],
                    child_nodes=provenance_table.child_nodes[closure_event_mask],
                    old_parents=provenance_table.old_parents[closure_event_mask],
                    new_parents=provenance_table.new_parents[closure_event_mask],
                )
                closure_first_rows = np.full(
                    len(closure_indices), -1, dtype=np.int64
                )
                for row, candidate in enumerate(
                    closure_exact_provenance.candidate_indices
                ):
                    if closure_first_rows[int(candidate)] < 0:
                        closure_first_rows[int(candidate)] = int(row)
                closure_parent_sources = closure_exact_provenance.parent_sources[
                    closure_first_rows
                ]
                closure_child_nodes = closure_exact_provenance.child_nodes[
                    closure_first_rows
                ]

            width_rows: list[dict] = []
            selected_by_width: dict[int, set[int]] = {}
            for requested_width in config.terminal_closure_audit_frontier_widths:
                width = min(int(requested_width), len(closure_indices))
                if width <= 0 or closure_exact_provenance is None:
                    selected_local = []
                    closure_frontier_diag = {
                        "requested_width": int(requested_width),
                        "selected_count": 0,
                    }
                else:
                    selected_local, _, closure_frontier_diag, _ = (
                        _select_selected_child_frontier_indices_with_context(
                            closure_parent_sources,
                            closure_child_nodes,
                            closure_sources,
                            source_archive_ranks,
                            closure_isa_scores,
                            width=width,
                            rank_cutoffs=config.child_frontier_rank_cutoffs,
                            local_topk=config.child_frontier_local_topk,
                            provenance_table=closure_exact_provenance,
                            selected_children=closure_exact_context.selected_children,
                            include_source_parent_champions=config.source_parent_champion,
                            reserve_source_parent_champions=config.reserve_source_parent_champions,
                            reserve_selected_group_champions=config.reserve_selected_group_champions,
                            adaptive_near_tie_rescue=config.adaptive_near_tie_rescue,
                            near_tie_cross_provenance_union=config.near_tie_cross_provenance_union,
                            near_tie_max_local_rank=config.near_tie_max_local_rank,
                            near_tie_max_source_parent_rank=config.near_tie_max_source_parent_rank,
                            near_tie_score_gap=config.near_tie_score_gap,
                            near_tie_min_provenance=config.near_tie_min_provenance,
                            near_tie_max_candidates=config.near_tie_max_candidates,
                            structural_pool_audit=config.structural_pool_audit,
                            incremental_structural_pool_audit=config.incremental_structural_pool_audit,
                            incremental_structural_rescue=config.incremental_structural_rescue,
                            parent_beam_incremental_rescue_cap=config.parent_beam_incremental_rescue_cap,
                            global_structural_incremental_rescue_cap=config.global_structural_incremental_rescue_cap,
                            structural_archive_rank_cutoffs=config.selected_child_rank_cutoffs,
                            parent_beam_max_source_parent_rank=config.parent_beam_max_source_parent_rank,
                            parent_beam_max_local_rank=config.parent_beam_max_local_rank,
                            parent_beam_min_provenance=config.parent_beam_min_provenance,
                            global_structural_max_global_rank=config.global_structural_max_global_rank,
                            global_structural_max_source_parent_rank=config.global_structural_max_source_parent_rank,
                            global_structural_max_local_rank=config.global_structural_max_local_rank,
                            global_structural_min_provenance=config.global_structural_min_provenance,
                            post_rescue_adaptive_near_tie_spillover_slots=config.post_rescue_adaptive_near_tie_spillover_slots,
                            exact_packet_frontier_slots=config.exact_packet_frontier_slots,
                            exact_reserve_metadata_by_candidate={
                                int(local_index): dict(metadata)
                                for local_index, global_index in enumerate(closure_indices)
                                if (
                                    metadata := closure_exact_context.reserve_metadata_by_candidate.get(
                                        int(global_index)
                                    )
                                ) is not None
                            },
                            # The hypothetical closure is itself the terminal
                            # handoff into one final generation-only expansion.
                            allow_exact_packet_substitution=True,
                            exact_packet_legacy_adaptive_interleave=config.exact_packet_legacy_adaptive_interleave,
                            exact_packet_early_adaptive_substitution=False,
                            exact_packet_latent_same_group_all_streams=False,
                            post_rescue_observable_proxy_slots=config.post_rescue_observable_proxy_slots,
                            observable_proxy_frontier_slots=config.observable_proxy_frontier_slots,
                            observable_proxy_min_local_rank=config.observable_proxy_min_local_rank,
                            observable_proxy_max_local_rank=config.observable_proxy_max_local_rank,
                            observable_proxy_min_source_parent_rank=config.observable_proxy_min_source_parent_rank,
                            observable_proxy_max_source_parent_rank=config.observable_proxy_max_source_parent_rank,
                            observable_proxy_max_selected_child_rank=config.observable_proxy_max_selected_child_rank,
                            observable_proxy_max_score_gap=config.observable_proxy_max_score_gap,
                            observable_proxy_min_provenance=config.observable_proxy_min_provenance,
                            observable_proxy_min_exact_global_rank=config.observable_proxy_min_exact_global_rank,
                        )
                    )
                selected_set = set(int(value) for value in selected_local)
                selected_by_width[int(requested_width)] = selected_set
                d1_selected = sorted(closure_d1_set & selected_set)
                truth_reachable = 0
                for local_index in d1_selected:
                    global_index = int(closure_indices[int(local_index)])
                    profile = _failure_triage_neighbor_profile(
                        np.asarray(trees[global_index], dtype=np.int64), truth_arr
                    )
                    if bool(profile["truth_is_legal_neighbour"]):
                        truth_reachable += 1
                width_rows.append({
                    "frontier_width": int(requested_width),
                    "frontier_selected_count": int(len(selected_local)),
                    "distance_one_selected_count": int(len(d1_selected)),
                    "truth_reachable_selected_count": int(truth_reachable),
                    "would_generate_truth": bool(truth_reachable > 0),
                    "selection_source_counts": dict(
                        closure_frontier_diag.get("selection_source_counts", {})
                    ),
                })

            d1_records: list[dict] = []
            max_records = int(config.terminal_closure_audit_max_records)
            for local_index in closure_d1_local[:max_records]:
                global_index = int(closure_indices[int(local_index)])
                selected_widths = [
                    int(width)
                    for width, selected in selected_by_width.items()
                    if int(local_index) in selected
                ]
                reserve_metadata = closure_exact_context.reserve_metadata_by_candidate.get(
                    global_index
                )
                d1_records.append({
                    "tree_key_hex": compact_tree_key(trees[global_index]).hex(),
                    "global_cheap_rank": int(
                        _failure_triage_rank(cheap_scores, global_index)
                    ),
                    "exact_selection_source": str(closure_sources[int(local_index)]),
                    "exact_local_index": int(local_index),
                    "coverage_reserve_pool_rank": (
                        None if reserve_metadata is None
                        else int(reserve_metadata["reserve_pool_rank"])
                    ),
                    "coverage_reserve_packet_stream": (
                        None if reserve_metadata is None
                        else str(reserve_metadata.get("packet_stream"))
                    ),
                    "selected_frontier_widths": selected_widths,
                    **_failure_triage_neighbor_profile(
                        np.asarray(trees[global_index], dtype=np.int64), truth_arr
                    ),
                })

            terminal_closure_audit = {
                "audit_version": "v0.5.9-stage7",
                "truth_used_for_diagnostics_only": True,
                "terminal_depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "distance_one_generated_count": int(d1_generated_layer),
                "hypothetical_exact_budget": int(closure_budget),
                "hypothetical_exact_selected_count": int(len(closure_indices)),
                "distance_one_exact_selected_count": int(len(closure_d1_local)),
                "hypothetical_exact_selection_source_counts": dict(
                    closure_exact_diag.get("selection_source_counts", {})
                ),
                "frontier_width_results": width_rows,
                "records_truncated": bool(len(closure_d1_local) > len(d1_records)),
                "distance_one_records": d1_records,
                "production_search_unchanged": True,
            }

            if terminal_closure_rescue_audit_enabled:
                base_exact_globals = [int(value) for value in closure_indices]
                base_exact_set = set(base_exact_globals)
                base_score_by_global = {
                    int(global_index): float(closure_isa_scores[local_index])
                    for local_index, global_index in enumerate(base_exact_globals)
                }
                cheap_order = [
                    int(value)
                    for value in _top_indices_fast(cheap_scores, int(layer_unique))
                ]
                cheap_outsiders = [
                    int(value) for value in cheap_order
                    if int(value) not in base_exact_set
                ]
                requested_swaps = tuple(
                    int(value)
                    for value in config.terminal_closure_rescue_exact_swap_slots
                )
                max_swap = min(
                    max(requested_swaps, default=0),
                    len(cheap_outsiders),
                    int(closure_budget),
                )
                scored_outsiders = cheap_outsiders[:max_swap]
                outsider_score_by_global: dict[int, float] = {}
                if scored_outsiders:
                    rescue_calls_before = int(likelihood_oracle.calls)
                    rescue_scores = np.asarray(
                        likelihood_oracle.score_many(
                            trees[np.asarray(scored_outsiders, dtype=np.int64)]
                        ),
                        dtype=np.float64,
                    )
                    terminal_closure_rescue_audit_exact_calls += (
                        int(likelihood_oracle.calls) - rescue_calls_before
                    )
                    outsider_score_by_global = {
                        int(global_index): float(rescue_scores[local_index])
                        for local_index, global_index in enumerate(scored_outsiders)
                    }

                generated_d1_globals = [
                    int(index) for index in range(int(layer_unique))
                    if parent_distance(trees[index], truth_arr) == 1
                ]
                cheap_outsider_rank = {
                    int(global_index): int(rank)
                    for rank, global_index in enumerate(cheap_outsiders, start=1)
                }
                neural_order = [
                    int(value)
                    for value in _top_indices_fast(
                        neural_scores, int(layer_unique)
                    )
                ]
                neural_outsiders = [
                    int(value) for value in neural_order
                    if int(value) not in base_exact_set
                ]
                neural_outsider_rank = {
                    int(global_index): int(rank)
                    for rank, global_index in enumerate(neural_outsiders, start=1)
                }

                # Stage-14 diagnostic: rank every generated d1 relative to the
                # actual production terminal exact pool (base structural exact
                # with the configured cheap tail swap already applied).  This
                # is decision-neutral and lets us test whether a small neural
                # or parent-local lane could rescue the terminal candidate.
                production_swap = min(
                    max(0, int(config.terminal_closure_exact_cheap_swap_slots)),
                    int(closure_budget),
                    len(cheap_outsiders),
                )
                production_keep = max(0, int(closure_budget) - production_swap)
                production_exact_globals = (
                    base_exact_globals[:production_keep]
                    + cheap_outsiders[:production_swap]
                )
                production_exact_set = set(
                    int(value) for value in production_exact_globals
                )
                neural_outside_production = [
                    int(value) for value in neural_order
                    if int(value) not in production_exact_set
                ]
                neural_outside_production_rank = {
                    int(global_index): int(rank)
                    for rank, global_index in enumerate(
                        neural_outside_production, start=1
                    )
                }
                cheap_outside_production = [
                    int(value) for value in cheap_order
                    if int(value) not in production_exact_set
                ]
                cheap_outside_production_rank = {
                    int(global_index): int(rank)
                    for rank, global_index in enumerate(
                        cheap_outside_production, start=1
                    )
                }

                swap_rows: list[dict] = []
                max_records = int(config.terminal_closure_rescue_max_records)
                audited_d1_globals = generated_d1_globals[:max_records]
                wanted_d1 = set(int(value) for value in audited_d1_globals)
                provenance_rows_by_d1: dict[int, list[int]] = {
                    int(value): [] for value in audited_d1_globals
                }
                for row_index, candidate_index in enumerate(
                    provenance_table.candidate_indices
                ):
                    candidate_value = int(candidate_index)
                    if candidate_value in wanted_d1:
                        provenance_rows_by_d1[candidate_value].append(
                            int(row_index)
                        )
                parent_member_cache: dict[int, np.ndarray] = {}

                for requested_swap in requested_swaps:
                    swap = min(
                        max(0, int(requested_swap)),
                        len(cheap_outsiders),
                        int(closure_budget),
                    )
                    keep = max(0, int(closure_budget) - swap)
                    alt_globals = (
                        base_exact_globals[:keep]
                        + cheap_outsiders[:swap]
                    )
                    alt_sources = (
                        [str(value) for value in closure_sources[:keep]]
                        + ["terminal_global_cheap_swap"] * swap
                    )
                    alt_array = np.asarray(alt_globals, dtype=np.int64)
                    alt_scores = np.asarray([
                        (
                            base_score_by_global[int(global_index)]
                            if int(global_index) in base_score_by_global
                            else outsider_score_by_global[int(global_index)]
                        )
                        for global_index in alt_globals
                    ], dtype=np.float64)

                    global_to_alt = np.full(layer_unique, -1, dtype=np.int64)
                    if len(alt_array):
                        global_to_alt[alt_array] = np.arange(
                            len(alt_array), dtype=np.int64
                        )
                    alt_candidate_for_event = global_to_alt[
                        provenance_table.candidate_indices
                    ]
                    alt_event_mask = alt_candidate_for_event >= 0
                    alt_provenance = CandidateProvenanceTable(
                        candidate_indices=alt_candidate_for_event[alt_event_mask],
                        parent_sources=provenance_table.parent_sources[alt_event_mask],
                        child_nodes=provenance_table.child_nodes[alt_event_mask],
                        old_parents=provenance_table.old_parents[alt_event_mask],
                        new_parents=provenance_table.new_parents[alt_event_mask],
                    )
                    alt_first_rows = np.full(len(alt_globals), -1, dtype=np.int64)
                    for row, candidate in enumerate(alt_provenance.candidate_indices):
                        if alt_first_rows[int(candidate)] < 0:
                            alt_first_rows[int(candidate)] = int(row)
                    alt_parent_sources = alt_provenance.parent_sources[alt_first_rows]
                    alt_child_nodes = alt_provenance.child_nodes[alt_first_rows]
                    alt_reserve_metadata = {
                        int(local_index): dict(metadata)
                        for local_index, global_index in enumerate(alt_globals)
                        if (
                            metadata := closure_exact_context.reserve_metadata_by_candidate.get(
                                int(global_index)
                            )
                        ) is not None
                    }
                    frontier_width = min(
                        int(config.terminal_closure_rescue_frontier_width),
                        len(alt_globals),
                    )
                    if frontier_width > 0:
                        alt_selected, _, _, _ = (
                            _select_selected_child_frontier_indices_with_context(
                                alt_parent_sources,
                                alt_child_nodes,
                                alt_sources,
                                source_archive_ranks,
                                alt_scores,
                                width=frontier_width,
                                rank_cutoffs=config.child_frontier_rank_cutoffs,
                                local_topk=config.child_frontier_local_topk,
                                provenance_table=alt_provenance,
                                selected_children=closure_exact_context.selected_children,
                                include_source_parent_champions=config.source_parent_champion,
                                reserve_source_parent_champions=config.reserve_source_parent_champions,
                                reserve_selected_group_champions=config.reserve_selected_group_champions,
                                adaptive_near_tie_rescue=config.adaptive_near_tie_rescue,
                                near_tie_cross_provenance_union=config.near_tie_cross_provenance_union,
                                near_tie_max_local_rank=config.near_tie_max_local_rank,
                                near_tie_max_source_parent_rank=config.near_tie_max_source_parent_rank,
                                near_tie_score_gap=config.near_tie_score_gap,
                                near_tie_min_provenance=config.near_tie_min_provenance,
                                near_tie_max_candidates=config.near_tie_max_candidates,
                                structural_pool_audit=config.structural_pool_audit,
                                incremental_structural_pool_audit=config.incremental_structural_pool_audit,
                                incremental_structural_rescue=config.incremental_structural_rescue,
                                parent_beam_incremental_rescue_cap=config.parent_beam_incremental_rescue_cap,
                                global_structural_incremental_rescue_cap=config.global_structural_incremental_rescue_cap,
                                structural_archive_rank_cutoffs=config.selected_child_rank_cutoffs,
                                parent_beam_max_source_parent_rank=config.parent_beam_max_source_parent_rank,
                                parent_beam_max_local_rank=config.parent_beam_max_local_rank,
                                parent_beam_min_provenance=config.parent_beam_min_provenance,
                                global_structural_max_global_rank=config.global_structural_max_global_rank,
                                global_structural_max_source_parent_rank=config.global_structural_max_source_parent_rank,
                                global_structural_max_local_rank=config.global_structural_max_local_rank,
                                global_structural_min_provenance=config.global_structural_min_provenance,
                                post_rescue_adaptive_near_tie_spillover_slots=config.post_rescue_adaptive_near_tie_spillover_slots,
                                exact_packet_frontier_slots=config.exact_packet_frontier_slots,
                                exact_reserve_metadata_by_candidate=alt_reserve_metadata,
                                allow_exact_packet_substitution=True,
                                exact_packet_legacy_adaptive_interleave=config.exact_packet_legacy_adaptive_interleave,
                                exact_packet_early_adaptive_substitution=False,
                                exact_packet_latent_same_group_all_streams=False,
                                post_rescue_observable_proxy_slots=config.post_rescue_observable_proxy_slots,
                                observable_proxy_frontier_slots=config.observable_proxy_frontier_slots,
                                observable_proxy_min_local_rank=config.observable_proxy_min_local_rank,
                                observable_proxy_max_local_rank=config.observable_proxy_max_local_rank,
                                observable_proxy_min_source_parent_rank=config.observable_proxy_min_source_parent_rank,
                                observable_proxy_max_source_parent_rank=config.observable_proxy_max_source_parent_rank,
                                observable_proxy_max_selected_child_rank=config.observable_proxy_max_selected_child_rank,
                                observable_proxy_max_score_gap=config.observable_proxy_max_score_gap,
                                observable_proxy_min_provenance=config.observable_proxy_min_provenance,
                                observable_proxy_min_exact_global_rank=config.observable_proxy_min_exact_global_rank,
                            )
                        )
                    else:
                        alt_selected = []
                    selected_global = {
                        int(alt_globals[int(local_index)])
                        for local_index in alt_selected
                    }
                    unselected_local = [
                        int(local_index)
                        for local_index, global_index in enumerate(alt_globals)
                        if int(global_index) not in selected_global
                    ]
                    unselected_isa_order = sorted(
                        unselected_local,
                        key=lambda local_index: (
                            -float(alt_scores[local_index]),
                            int(local_index),
                        ),
                    )
                    unselected_cheap_order = sorted(
                        unselected_local,
                        key=lambda local_index: (
                            -float(cheap_scores[int(alt_globals[local_index])]),
                            int(local_index),
                        ),
                    )
                    isa_rescue_rank = {
                        int(alt_globals[local_index]): int(rank)
                        for rank, local_index in enumerate(
                            unselected_isa_order, start=1
                        )
                    }
                    cheap_rescue_rank = {
                        int(alt_globals[local_index]): int(rank)
                        for rank, local_index in enumerate(
                            unselected_cheap_order, start=1
                        )
                    }
                    target_rows: list[dict] = []
                    alt_set = set(int(value) for value in alt_globals)
                    for global_index in audited_d1_globals:
                        global_index = int(global_index)
                        in_exact = global_index in alt_set
                        in_frontier = global_index in selected_global
                        profile = _failure_triage_neighbor_profile(
                            np.asarray(trees[global_index], dtype=np.int64),
                            truth_arr,
                        )

                        routes: list[dict] = []
                        selected_ranks: list[int] = []
                        source_archive_ranks_for_candidate: list[int] = []
                        parent_local_neural_ranks: list[int] = []
                        parent_local_cheap_ranks: list[int] = []
                        selected_group_local_neural_ranks: list[int] = []
                        selected_group_local_cheap_ranks: list[int] = []
                        parent_indices: set[int] = set()
                        for row_index in provenance_rows_by_d1.get(
                            global_index, []
                        ):
                            parent_index = int(
                                provenance_table.parent_sources[row_index]
                            )
                            child_node = int(
                                provenance_table.child_nodes[row_index]
                            )
                            parent_indices.add(parent_index)
                            selected_rank = (
                                closure_exact_context.selected_child_rank_by_group.get(
                                    (parent_index, child_node)
                                )
                            )
                            if selected_rank is not None:
                                selected_ranks.append(int(selected_rank))
                                group_rows = np.flatnonzero(
                                    (provenance_table.parent_sources == int(parent_index))
                                    & (provenance_table.child_nodes == int(child_node))
                                )
                                group_candidates = np.unique(
                                    provenance_table.candidate_indices[group_rows]
                                ).astype(np.int64, copy=False)
                                if len(group_candidates):
                                    target_neural = float(neural_scores[global_index])
                                    target_cheap = float(cheap_scores[global_index])
                                    selected_group_local_neural_ranks.append(
                                        1 + int(np.sum(
                                            (neural_scores[group_candidates] > target_neural)
                                            | (
                                                (neural_scores[group_candidates] == target_neural)
                                                & (group_candidates < global_index)
                                            )
                                        ))
                                    )
                                    selected_group_local_cheap_ranks.append(
                                        1 + int(np.sum(
                                            (cheap_scores[group_candidates] > target_cheap)
                                            | (
                                                (cheap_scores[group_candidates] == target_cheap)
                                                & (group_candidates < global_index)
                                            )
                                        ))
                                    )
                            archive_rank = int(
                                source_archive_ranks[parent_index]
                            )
                            source_archive_ranks_for_candidate.append(archive_rank)
                            routes.append({
                                "source_parent_index": parent_index,
                                "source_archive_rank": archive_rank,
                                "child": child_node,
                                "selected_child_rank": (
                                    None
                                    if selected_rank is None
                                    else int(selected_rank)
                                ),
                                "old_parent": int(
                                    provenance_table.old_parents[row_index]
                                ),
                                "new_parent": int(
                                    provenance_table.new_parents[row_index]
                                ),
                            })

                        for parent_index in sorted(parent_indices):
                            if parent_index not in parent_member_cache:
                                member_rows = np.flatnonzero(
                                    provenance_table.parent_sources
                                    == int(parent_index)
                                )
                                parent_member_cache[parent_index] = np.unique(
                                    provenance_table.candidate_indices[member_rows]
                                ).astype(np.int64, copy=False)
                            member_candidates = parent_member_cache[parent_index]
                            target_neural = float(neural_scores[global_index])
                            target_cheap = float(cheap_scores[global_index])
                            parent_local_neural_ranks.append(
                                1 + int(np.sum(
                                    (neural_scores[member_candidates] > target_neural)
                                    | (
                                        (
                                            neural_scores[member_candidates]
                                            == target_neural
                                        )
                                        & (member_candidates < global_index)
                                    )
                                ))
                            )
                            parent_local_cheap_ranks.append(
                                1 + int(np.sum(
                                    (cheap_scores[member_candidates] > target_cheap)
                                    | (
                                        (
                                            cheap_scores[member_candidates]
                                            == target_cheap
                                        )
                                        & (member_candidates < global_index)
                                    )
                                ))
                            )

                        target_rows.append({
                            "tree_key_hex": compact_tree_key(
                                trees[global_index]
                            ).hex(),
                            "global_cheap_rank": int(
                                _failure_triage_rank(
                                    cheap_scores, global_index
                                )
                            ),
                            "global_neural_rank": int(
                                _failure_triage_rank(
                                    neural_scores, global_index
                                )
                            ),
                            "cheap_rank_outside_base_exact": (
                                cheap_outsider_rank.get(global_index)
                            ),
                            "neural_rank_outside_base_exact": (
                                neural_outsider_rank.get(global_index)
                            ),
                            "selected_in_production_exact": bool(
                                global_index in production_exact_set
                            ),
                            "cheap_rank_outside_production_exact": (
                                None
                                if global_index in production_exact_set
                                else cheap_outside_production_rank.get(
                                    global_index
                                )
                            ),
                            "neural_rank_outside_production_exact": (
                                None
                                if global_index in production_exact_set
                                else neural_outside_production_rank.get(
                                    global_index
                                )
                            ),
                            "provenance_count": int(len(routes)),
                            "minimum_source_archive_rank": (
                                min(source_archive_ranks_for_candidate)
                                if source_archive_ranks_for_candidate else None
                            ),
                            "minimum_selected_child_rank": (
                                min(selected_ranks) if selected_ranks else None
                            ),
                            "selected_child_eligible_route_count": int(
                                len(selected_ranks)
                            ),
                            "minimum_parent_local_neural_rank": (
                                min(parent_local_neural_ranks)
                                if parent_local_neural_ranks else None
                            ),
                            "minimum_parent_local_cheap_rank": (
                                min(parent_local_cheap_ranks)
                                if parent_local_cheap_ranks else None
                            ),
                            "minimum_selected_group_local_neural_rank": (
                                min(selected_group_local_neural_ranks)
                                if selected_group_local_neural_ranks else None
                            ),
                            "minimum_selected_group_local_cheap_rank": (
                                min(selected_group_local_cheap_ranks)
                                if selected_group_local_cheap_ranks else None
                            ),
                            "provenance_routes": routes,
                            "selected_in_hypothetical_exact": bool(in_exact),
                            "selected_in_structural_frontier": bool(in_frontier),
                            "isa_rescue_rank_after_frontier": (
                                None if not in_exact or in_frontier
                                else isa_rescue_rank.get(global_index)
                            ),
                            "cheap_rescue_rank_after_frontier": (
                                None if not in_exact or in_frontier
                                else cheap_rescue_rank.get(global_index)
                            ),
                            "truth_is_legal_neighbour": bool(
                                profile["truth_is_legal_neighbour"]
                            ),
                        })
                    truth_reachable_exact = [
                        row for row in target_rows
                        if row["selected_in_hypothetical_exact"]
                        and row["truth_is_legal_neighbour"]
                    ]
                    truth_reachable_frontier = [
                        row for row in truth_reachable_exact
                        if row["selected_in_structural_frontier"]
                    ]
                    isa_ranks = [
                        int(row["isa_rescue_rank_after_frontier"])
                        for row in truth_reachable_exact
                        if row["isa_rescue_rank_after_frontier"] is not None
                    ]
                    cheap_ranks = [
                        int(row["cheap_rescue_rank_after_frontier"])
                        for row in truth_reachable_exact
                        if row["cheap_rescue_rank_after_frontier"] is not None
                    ]
                    swap_rows.append({
                        "requested_exact_swap_slots": int(requested_swap),
                        "exact_swap_slots": int(swap),
                        "frontier_width": int(frontier_width),
                        "distance_one_exact_count": int(sum(
                            row["selected_in_hypothetical_exact"]
                            for row in target_rows
                        )),
                        "truth_reachable_exact_count": int(
                            len(truth_reachable_exact)
                        ),
                        "truth_reachable_structural_frontier_count": int(
                            len(truth_reachable_frontier)
                        ),
                        "would_generate_truth_without_frontier_rescue": bool(
                            truth_reachable_frontier
                        ),
                        "minimum_isa_rescue_slots": (
                            min(isa_ranks) if isa_ranks else None
                        ),
                        "minimum_cheap_rescue_slots": (
                            min(cheap_ranks) if cheap_ranks else None
                        ),
                        "distance_one_records": target_rows,
                    })

                terminal_closure_rescue_audit = {
                    "audit_version": "v0.5.9-stage8",
                    "truth_used_for_diagnostics_only": True,
                    "terminal_depth": int(depth),
                    "base_exact_budget": int(closure_budget),
                    "base_frontier_width": int(
                        config.terminal_closure_rescue_frontier_width
                    ),
                    "production_exact_cheap_swap_slots": int(
                        production_swap
                    ),
                    "production_exact_selected_count": int(
                        len(production_exact_globals)
                    ),
                    "exact_swap_policy": (
                        "replace_current_exact_tail_with_top_cheap_candidates_"
                        "outside_base_exact"
                    ),
                    "frontier_rescue_policy": (
                        "replace_structural_frontier_tail_with_top_unselected_"
                        "isa_or_cheap_candidates"
                    ),
                    "swap_results": swap_rows,
                    "records_truncated": bool(
                        len(generated_d1_globals) > max_records
                    ),
                    "production_search_unchanged": True,
                }

        if (
            bool(config.terminal_closure_enabled)
            and layer_index == config.max_search_depth - 1
        ):
            closure = _select_terminal_closure_production(
                trees,
                parent_sources,
                child_nodes,
                cheap_scores,
                neural_scores,
                source_trees,
                source_archive_ranks,
                mean_neural_edges,
                provenance_table,
                likelihood_oracle,
                config,
            )
            closure_exact_indices = [
                int(value) for value in closure["exact_indices"]
            ]
            closure_exact_sources = [
                str(value) for value in closure["exact_sources"]
            ]
            closure_isa_scores = np.asarray(
                closure["isa_scores"], dtype=np.float64
            )
            closure_global_to_local = {
                int(global_index): int(local_index)
                for local_index, global_index in enumerate(closure_exact_indices)
            }
            total_exact_selected += len(closure_exact_indices)
            for global_index, source in zip(
                closure_exact_indices, closure_exact_sources
            ):
                key = compact_tree_key(trees[int(global_index)])
                exact_depth_by_key.setdefault(key, int(depth))
                exact_source_by_key.setdefault(key, str(source))
                if truth_arr is not None and parent_distance(
                    trees[int(global_index)], truth_arr
                ) == 1:
                    distance_one_exact += 1
                    d1_exact_layer += 1

            closure_records: list[dict] = []
            for global_index, label, provenance in zip(
                closure["selected_global_indices"],
                closure["selected_labels"],
                closure["selected_provenance"],
            ):
                global_index = int(global_index)
                parent_index, child, old_parent, new_parent = (
                    int(value) for value in provenance
                )
                local_index = closure_global_to_local[global_index]
                tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                closure_records.append({
                    "tree": tree,
                    "source": str(label),
                    "score": float(closure_isa_scores[local_index]),
                    "degree": reattachment_degree(tree),
                    "child": int(child),
                    "old_parent": int(old_parent),
                    "new_parent": int(new_parent),
                    "parent_source_index": int(parent_index),
                    "root_archive_rank": int(source_archive_ranks[parent_index]),
                })

            closure_expand_records, closure_budget_diag = _budget_records_in_order(
                closure_records,
                max_width=int(config.terminal_closure_frontier_width),
                attempt_budget=int(config.terminal_closure_generated_budget),
            )
            closure_attempts = 0
            closure_unique = 0
            closure_depth = int(depth + 1)
            closure_truth_hit = False
            for record in closure_expand_records:
                seed = np.asarray(record["tree"], dtype=np.int64)
                seed_key = compact_tree_key(seed)
                selected_frontier_depth_by_key[seed_key] = int(depth)
                frontier_source_by_key[seed_key] = str(record["source"])
                expanded_frontier_depth_by_key[seed_key] = int(depth)
                parent_is_d1 = bool(
                    truth_arr is not None and parent_distance(seed, truth_arr) == 1
                )
                if parent_is_d1:
                    distance_one_selected += 1
                    d1_selected_layer += 1
                    distance_one_expanded += 1

                for neighbour, _child, _old_parent, _new_parent in reattachment_neighbors(
                    seed, with_move=True
                ):
                    closure_attempts += 1
                    total_generated_attempts += 1
                    key = compact_tree_key(neighbour)
                    if parent_is_d1 and truth_key is not None and key == truth_key:
                        truth_generated_from_distance_one = True
                        truth_from_d1_layer = True
                    if key in base_keys:
                        continue
                    prior_depth = generated_depth_by_key.get(key)
                    if prior_depth is not None:
                        continue
                    generated_depth_by_key[key] = closure_depth
                    total_generated_unique += 1
                    closure_unique += 1
                    if retained is not None:
                        retained.append(
                            np.asarray(neighbour, dtype=np.int64).copy()
                        )
                    if truth_arr is not None:
                        distance = int(parent_distance(neighbour, truth_arr))
                        if (
                            minimum_generated_distance is None
                            or distance < minimum_generated_distance
                        ):
                            minimum_generated_distance = int(distance)
                        if distance == 1:
                            distance_one_generated += 1
                        if truth_key is not None and key == truth_key:
                            truth_hit = True
                            closure_truth_hit = True
                            if truth_first_hit_depth is None:
                                truth_first_hit_depth = closure_depth

            terminal_closure_production = {
                **dict(closure["diagnostics"]),
                "closure_generated_budget": int(
                    config.terminal_closure_generated_budget
                ),
                "closure_selected_for_expansion_count": int(
                    len(closure_expand_records)
                ),
                "closure_budget_planning": closure_budget_diag,
                "closure_generated_attempts": int(closure_attempts),
                "closure_generated_unique_count": int(closure_unique),
                "closure_depth": int(closure_depth),
                "truth_hit": (
                    bool(closure_truth_hit) if truth_arr is not None else None
                ),
                "production_search_changed": True,
            }

        exact_indices, exact_sources, exact_diag, exact_context = (
            _select_rank_banded_child_exact_indices_with_context(
                parent_sources,
                child_nodes,
                cheap_scores,
                neural_scores,
                source_trees,
                source_archive_ranks,
                mean_neural_edges,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                selector=config.child_selector,
                selected_child_rank_cutoffs=config.selected_child_rank_cutoffs,
                selected_children_per_band=config.selected_children_per_band,
                exact_group_round_robin_reserve_slots=(
                    config.exact_group_round_robin_reserve_slots
                ),
                exact_group_round_robin_local_topk=(
                    config.exact_group_round_robin_local_topk
                ),
                exact_packet_band_round_robin=(
                    config.exact_packet_band_round_robin
                ),
                exact_packet_geometric_shoulder_radius=(
                    config.exact_packet_geometric_shoulder_radius
                ),
                exact_packet_adaptive_rank1_depth=(
                    config.exact_packet_adaptive_rank1_depth
                ),
                exact_packet_legacy_adaptive_interleave=(
                    config.exact_packet_legacy_adaptive_interleave
                ),
                provenance_table=provenance_table,
            )
        )

        v061_route_feature_matrix = None
        v061_route_feature_diag = None
        v061_candidate_scores = None
        v061_candidate_score_diag = None
        v062_candidate_feature_matrix = None
        v062_candidate_feature_diag = None
        v062_candidate_scores = None
        v062_candidate_score_diag = None
        v063_candidate_scores = None
        v063_candidate_score_diag = None
        v064_feature_matrix = None
        v064_state_context = None
        v064_candidate_scores = None
        v064_candidate_score_diag = None
        v065_feature_matrix = None
        v065_state_context = None
        v065_candidate_scores = None
        v065_candidate_score_diag = None
        if (
            bool(config.v061_exact_allocator_enabled)
            or v061_route_dataset_enabled
            or v061_ranker_audit_enabled
            or bool(config.v062_exact_allocator_enabled)
            or v062_candidate_dataset_enabled
            or v062_ranker_audit_enabled
            or v062_mining_audit_enabled
            or bool(config.v063_exact_allocator_enabled)
            or v063_corridor_dataset_enabled
            or v063_ranker_audit_enabled
            or v063_mining_audit_enabled
            or bool(config.v064_exact_allocator_enabled)
            or v064_value_dataset_enabled
            or v064_ranker_audit_enabled
            or v064_mining_audit_enabled
            or bool(config.v065_exact_allocator_enabled)
            or v065_advantage_dataset_enabled
            or v065_ranker_audit_enabled
            or v065_mining_audit_enabled
        ) and layer_unique > 0:
            v061_route_feature_matrix, v061_route_feature_diag = build_route_preexact_features(
                neural_scores=neural_scores,
                cheap_scores=cheap_scores,
                provenance_candidates=provenance_table.candidate_indices,
                provenance_parents=provenance_table.parent_sources,
                provenance_children=provenance_table.child_nodes,
                source_archive_ranks=source_archive_ranks,
                selected_child_rank_by_group=exact_context.selected_child_rank_by_group,
            )
            if (
                bool(config.v062_exact_allocator_enabled)
                or v062_candidate_dataset_enabled
                or v062_ranker_audit_enabled
                or v062_mining_audit_enabled
                or bool(config.v063_exact_allocator_enabled)
                or v063_corridor_dataset_enabled
                or v063_ranker_audit_enabled
                or v063_mining_audit_enabled
                or bool(config.v064_exact_allocator_enabled)
                or v064_value_dataset_enabled
                or v064_ranker_audit_enabled
                or v064_mining_audit_enabled
                or bool(config.v065_exact_allocator_enabled)
                or v065_advantage_dataset_enabled
                or v065_ranker_audit_enabled
                or v065_mining_audit_enabled
            ):
                v062_candidate_feature_matrix, v062_candidate_feature_diag = build_candidate_mil_features(
                    v061_route_feature_matrix,
                    v061_route_feature_diag["route_candidate"],
                    layer_unique,
                )
                if (
                    bool(config.v064_exact_allocator_enabled)
                    or v064_value_dataset_enabled
                    or v064_ranker_audit_enabled
                    or v064_mining_audit_enabled
                    or bool(config.v065_exact_allocator_enabled)
                    or v065_advantage_dataset_enabled
                    or v065_ranker_audit_enabled
                    or v065_mining_audit_enabled
                ):
                    v064_state_context = build_state_context(
                        candidate_features=v062_candidate_feature_matrix,
                        neural_scores=neural_scores,
                        cheap_scores=cheap_scores,
                        depth=int(depth),
                        source_count=int(len(source_trees)),
                        exact_budget=int(config.layer_exact_budgets[layer_index]),
                    )
                    v064_feature_matrix = build_state_conditioned_features(
                        v062_candidate_feature_matrix, v064_state_context
                    )
                    # v0.6.5 intentionally reuses the exact same truth-free
                    # deployment feature matrix; only the teacher/objective changes.
                    v065_state_context = v064_state_context
                    v065_feature_matrix = v064_feature_matrix

        if bool(config.v061_exact_allocator_enabled) and layer_unique > 0:
            route_ranker = load_route_ranker_cached(
                str(config.v061_ranker_model_path),
                str(config.v061_ranker_model_sha256),
            )
            v061_candidate_scores, v061_candidate_score_diag = route_ranker.score_candidates(
                v061_route_feature_matrix,
                v061_route_feature_diag["route_candidate"],
                layer_unique,
            )
            exact_indices, exact_sources, v061_alloc_diag = merge_fixed_budget_allocation(
                baseline_indices=exact_indices,
                baseline_sources=exact_sources,
                learned_scores=v061_candidate_scores,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                coverage_slots=int(config.v061_exact_coverage_slots),
            )
            exact_diag["v061_route_value_allocator"] = {
                **v061_alloc_diag,
                "ranker_sha256": str(config.v061_ranker_model_sha256),
                "feature_names": list(ROUTE_FEATURE_NAMES),
                "route_count": int(len(v061_route_feature_matrix)),
            }
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        if bool(config.v062_exact_allocator_enabled) and layer_unique > 0:
            candidate_ranker = load_candidate_ranker_cached(
                str(config.v062_ranker_model_path),
                str(config.v062_ranker_model_sha256),
            )
            v062_candidate_scores, v062_candidate_score_diag = candidate_ranker.score_candidates(
                v062_candidate_feature_matrix,
            )
            exact_indices, exact_sources, v062_alloc_diag = merge_fixed_budget_candidate_allocation(
                baseline_indices=exact_indices,
                baseline_sources=exact_sources,
                learned_scores=v062_candidate_scores,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                coverage_slots=int(config.v062_exact_coverage_slots),
            )
            exact_diag["v062_candidate_mil_allocator"] = {
                **v062_alloc_diag,
                "ranker_sha256": str(config.v062_ranker_model_sha256),
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "candidate_count": int(layer_unique),
            }
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        if bool(config.v063_exact_allocator_enabled) and layer_unique > 0:
            corridor_ranker = load_corridor_ranker_cached(
                str(config.v063_ranker_model_path),
                str(config.v063_ranker_model_sha256),
            )
            v063_candidate_scores, v063_candidate_score_diag = corridor_ranker.score_candidates(
                v062_candidate_feature_matrix,
            )
            exact_indices, exact_sources, v063_alloc_diag = merge_fixed_budget_corridor_allocation(
                baseline_indices=exact_indices,
                baseline_sources=exact_sources,
                learned_scores=v063_candidate_scores,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                coverage_slots=int(config.v063_exact_coverage_slots),
            )
            exact_diag["v063_corridor_allocator"] = {
                **v063_alloc_diag,
                "ranker_sha256": str(config.v063_ranker_model_sha256),
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "candidate_count": int(layer_unique),
            }
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        if bool(config.v064_exact_allocator_enabled) and layer_unique > 0:
            value_ranker = load_state_value_ranker_cached(
                str(config.v064_ranker_model_path),
                str(config.v064_ranker_model_sha256),
            )
            v064_candidate_scores, v064_candidate_score_diag = value_ranker.score_candidates(
                v064_feature_matrix,
            )
            exact_indices, exact_sources, v064_alloc_diag = merge_fixed_budget_state_value_allocation(
                baseline_indices=exact_indices,
                baseline_sources=exact_sources,
                learned_scores=v064_candidate_scores,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                coverage_slots=int(config.v064_exact_coverage_slots),
            )
            exact_diag["v064_state_value_allocator"] = {
                **v064_alloc_diag,
                "ranker_sha256": str(config.v064_ranker_model_sha256),
                "feature_names": list(STATE_VALUE_FEATURE_NAMES),
                "candidate_count": int(layer_unique),
            }
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        if bool(config.v065_exact_allocator_enabled) and layer_unique > 0:
            advantage_ranker = load_advantage_ranker_cached(
                str(config.v065_ranker_model_path),
                str(config.v065_ranker_model_sha256),
            )
            v065_candidate_scores, v065_candidate_score_diag = advantage_ranker.score_candidates(
                v065_feature_matrix,
            )
            exact_indices, exact_sources, v065_alloc_diag = merge_fixed_budget_advantage_allocation(
                baseline_indices=exact_indices,
                baseline_sources=exact_sources,
                learned_scores=v065_candidate_scores,
                exact_budget=int(config.layer_exact_budgets[layer_index]),
                coverage_slots=int(config.v065_exact_coverage_slots),
            )
            exact_diag["v065_advantage_allocator"] = {
                **v065_alloc_diag,
                "ranker_sha256": str(config.v065_ranker_model_sha256),
                "feature_names": list(ADVANTAGE_FEATURE_NAMES),
                "candidate_count": int(layer_unique),
            }
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        layer_exact_rescue_requested = 0
        layer_exact_rescue_effective = 0
        if (
            bool(config.layer_rescue_enabled)
            and layer_index < config.max_search_depth - 1
        ):
            layer_exact_rescue_requested = _layer_rescue_slot(
                config.layer_exact_cheap_swap_slots, layer_index
            )
            if layer_exact_rescue_requested > 0 and exact_indices:
                base_exact_indices = [int(value) for value in exact_indices]
                base_exact_sources = [str(value) for value in exact_sources]
                base_exact_set = set(base_exact_indices)
                cheap_order = [
                    int(value)
                    for value in _top_indices_fast(
                        cheap_scores, int(layer_unique)
                    )
                ]
                cheap_outsiders = [
                    value for value in cheap_order
                    if value not in base_exact_set
                ]
                layer_exact_rescue_effective = min(
                    int(layer_exact_rescue_requested),
                    len(base_exact_indices),
                    len(cheap_outsiders),
                )
                if layer_exact_rescue_effective > 0:
                    keep = (
                        len(base_exact_indices)
                        - int(layer_exact_rescue_effective)
                    )
                    exact_indices = (
                        base_exact_indices[:keep]
                        + cheap_outsiders[:layer_exact_rescue_effective]
                    )
                    exact_sources = (
                        base_exact_sources[:keep]
                        + ["layer_global_cheap_swap"]
                        * int(layer_exact_rescue_effective)
                    )
            exact_diag["layer_rescue_enabled"] = True
            exact_diag["layer_exact_cheap_swap_slots_requested"] = int(
                layer_exact_rescue_requested
            )
            exact_diag["layer_exact_cheap_swap_slots_effective"] = int(
                layer_exact_rescue_effective
            )
            exact_diag["selection_source_counts"] = _count_labels(exact_sources)

        exact_array = np.asarray(exact_indices, dtype=np.int64)

        v061_dataset_pending: dict | None = None
        v062_dataset_pending: dict | None = None
        v063_dataset_pending: dict | None = None
        v064_dataset_pending: dict | None = None
        v065_dataset_pending: dict | None = None

        # v0.6.1 development export: supervision is route-conditional.  A
        # route (source parent -> candidate) is positive iff that exact move
        # decreases truth distance relative to *that source parent*.  Positive
        # sampling is stratified over baseline neural-rank quartiles so neural
        # tail positives are never systematically discarded.
        if (
            v061_route_dataset_enabled
            and truth_arr is not None
            and v061_route_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            candidate_distance = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix = np.asarray(source_trees, dtype=np.int64)
            source_distance = (
                np.count_nonzero(source_matrix != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix) else np.empty(0, dtype=np.int16)
            )
            route_candidate = np.asarray(
                v061_route_feature_diag["route_candidate"], dtype=np.int64
            )
            route_parent = np.asarray(
                v061_route_feature_diag["route_parent"], dtype=np.int64
            )
            route_child = np.asarray(
                v061_route_feature_diag["route_child"], dtype=np.int64
            )
            route_label = (
                candidate_distance[route_candidate] < source_distance[route_parent]
            ).astype(np.int8)
            positive_routes, positive_bins = stratified_positive_route_indices(
                route_labels=route_label,
                route_candidates=route_candidate,
                candidate_neural_rank=v061_route_feature_diag["candidate_neural_rank"],
                candidate_count=layer_unique,
                max_count=int(config.v061_route_dataset_max_positives_per_depth),
            )
            negative_routes = hard_negative_route_indices(
                route_labels=route_label,
                route_candidates=route_candidate,
                candidate_neural_rank=v061_route_feature_diag["candidate_neural_rank"],
                candidate_cheap_rank=v061_route_feature_diag["candidate_cheap_rank"],
                route_parent_neural_rank=v061_route_feature_diag["route_parent_neural_rank"],
                max_count=int(config.v061_route_dataset_max_negatives_per_depth),
            )
            sampled_routes = np.concatenate((positive_routes, negative_routes)).astype(
                np.int64, copy=False
            )
            exact_set_v061 = set(int(x) for x in exact_indices)
            records: list[dict] = []
            neural_rank_raw = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            cheap_rank_raw = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            parent_neural_rank_raw = np.asarray(
                v061_route_feature_diag["route_parent_neural_rank"], dtype=np.int32
            )
            parent_cheap_rank_raw = np.asarray(
                v061_route_feature_diag["route_parent_cheap_rank"], dtype=np.int32
            )
            selected_child_rank_raw = np.asarray(
                v061_route_feature_diag["route_selected_child_rank"], dtype=np.int32
            )
            for route_index in sampled_routes.tolist():
                route_index = int(route_index)
                candidate = int(route_candidate[route_index])
                parent = int(route_parent[route_index])
                frac = float(neural_rank_raw[candidate]) / max(1, int(layer_unique))
                difficulty = (
                    "easy" if frac <= 0.25 else
                    "medium" if frac <= 0.50 else
                    "hard" if frac <= 0.75 else
                    "very_hard"
                )
                records.append({
                    "route_index": route_index,
                    "candidate_index": candidate,
                    "source_parent_index": parent,
                    "child": int(route_child[route_index]),
                    "label": int(route_label[route_index]),
                    "candidate_distance": int(candidate_distance[candidate]),
                    "source_distance": int(source_distance[parent]),
                    "candidate_neural_rank": int(neural_rank_raw[candidate]),
                    "candidate_cheap_rank": int(cheap_rank_raw[candidate]),
                    "parent_neural_rank": int(parent_neural_rank_raw[route_index]),
                    "parent_cheap_rank": int(parent_cheap_rank_raw[route_index]),
                    "selected_child_rank": int(selected_child_rank_raw[route_index]),
                    "difficulty_bin": difficulty,
                    "exact_selected": bool(candidate in exact_set_v061),
                    "isa_teacher_available": False,
                    "isa_teacher_z": None,
                    "feature_vector": [
                        float(x) for x in v061_route_feature_matrix[route_index]
                    ],
                })
            v061_dataset_pending = {
                "depth": int(depth),
                "feature_names": list(ROUTE_FEATURE_NAMES),
                "generated_candidate_count": int(layer_unique),
                "generated_route_count": int(len(route_candidate)),
                "positive_route_count": int(np.count_nonzero(route_label == 1)),
                "negative_route_count": int(np.count_nonzero(route_label == 0)),
                "sampled_positive_count": int(len(positive_routes)),
                "sampled_negative_count": int(len(negative_routes)),
                "sampled_positive_difficulty": positive_bins,
                "records": records,
            }

        # v0.6.2 candidate-level development export.  Labels are candidate
        # descent events (any provenance route descends), while features are
        # full provenance-bag summaries available before exact scoring.
        if (
            v062_candidate_dataset_enabled
            and truth_arr is not None
            and v062_candidate_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            candidate_distance_v062 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v062 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v062 = (
                np.count_nonzero(source_matrix_v062 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v062) else np.empty(0, dtype=np.int16)
            )
            route_candidate_v062 = np.asarray(
                v061_route_feature_diag["route_candidate"], dtype=np.int64
            )
            route_parent_v062 = np.asarray(
                v061_route_feature_diag["route_parent"], dtype=np.int64
            )
            route_descent_v062 = (
                candidate_distance_v062[route_candidate_v062] < source_distance_v062[route_parent_v062]
            ) if len(route_candidate_v062) else np.empty(0, dtype=bool)
            candidate_descent_v062 = np.zeros(layer_unique, dtype=np.int8)
            if len(route_candidate_v062):
                np.logical_or.at(candidate_descent_v062, route_candidate_v062, route_descent_v062)
            neural_rank_v062 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            cheap_rank_v062 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            pos_candidates_v062, pos_bins_v062 = stratified_positive_candidate_indices(
                candidate_labels=candidate_descent_v062,
                candidate_neural_rank=neural_rank_v062,
                candidate_count=layer_unique,
                max_count=int(config.v062_candidate_dataset_max_positives_per_depth),
            )
            neg_candidates_v062 = hard_negative_candidate_indices(
                candidate_labels=candidate_descent_v062,
                candidate_neural_rank=neural_rank_v062,
                candidate_cheap_rank=cheap_rank_v062,
                candidate_features=v062_candidate_feature_matrix,
                max_count=int(config.v062_candidate_dataset_max_negatives_per_depth),
            )
            sampled_candidates_v062 = np.concatenate((
                pos_candidates_v062, neg_candidates_v062
            )).astype(np.int64, copy=False)
            exact_set_v062 = set(int(x) for x in exact_indices)
            records_v062: list[dict] = []
            for candidate in sampled_candidates_v062.tolist():
                candidate = int(candidate)
                frac = float(neural_rank_v062[candidate]) / max(1, int(layer_unique))
                difficulty_name = (
                    "easy" if frac <= 0.25 else
                    "medium" if frac <= 0.50 else
                    "hard" if frac <= 0.75 else "very_hard"
                )
                records_v062.append({
                    "candidate_index": candidate,
                    "label": int(candidate_descent_v062[candidate]),
                    "candidate_neural_rank": int(neural_rank_v062[candidate]),
                    "candidate_cheap_rank": int(cheap_rank_v062[candidate]),
                    "difficulty_bin": difficulty_name,
                    "exact_selected": bool(candidate in exact_set_v062),
                    "isa_teacher_available": False,
                    "feature_vector": [float(x) for x in v062_candidate_feature_matrix[candidate]],
                })
            v062_dataset_pending = {
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "positive_candidate_count": int(np.count_nonzero(candidate_descent_v062)),
                "sampled_positive_count": int(len(pos_candidates_v062)),
                "sampled_negative_count": int(len(neg_candidates_v062)),
                "sampled_positive_difficulty": pos_bins_v062,
                "records": records_v062,
            }

        # v0.6.3 corridor-conditional candidate export.  The global minimum
        # source distance is used only to create development labels; features
        # remain the same pre-exact observable candidate representation.
        if (
            v063_corridor_dataset_enabled
            and truth_arr is not None
            and v062_candidate_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            candidate_distance_v063 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v063 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v063 = (
                np.count_nonzero(source_matrix_v063 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v063) else np.empty(0, dtype=np.int16)
            )
            route_candidate_v063 = np.asarray(
                v061_route_feature_diag["route_candidate"], dtype=np.int64
            )
            route_parent_v063 = np.asarray(
                v061_route_feature_diag["route_parent"], dtype=np.int64
            )
            classes_v063, class_diag_v063 = corridor_candidate_classes(
                candidate_distance=candidate_distance_v063,
                source_distance=source_distance_v063,
                route_candidate=route_candidate_v063,
                route_parent=route_parent_v063,
            )
            neural_rank_v063 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            cheap_rank_v063 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            corridor_idx_v063, corridor_bins_v063 = stratified_corridor_positive_indices(
                classes=classes_v063,
                candidate_neural_rank=neural_rank_v063,
                candidate_count=layer_unique,
                max_count=int(config.v063_dataset_max_corridor_per_depth),
            )
            distractor_idx_v063 = hard_distractor_indices(
                classes=classes_v063,
                candidate_neural_rank=neural_rank_v063,
                candidate_cheap_rank=cheap_rank_v063,
                candidate_features=v062_candidate_feature_matrix,
                max_count=int(config.v063_dataset_max_distractors_per_depth),
            )
            nondesc_idx_v063 = hard_non_descent_indices(
                classes=classes_v063,
                candidate_neural_rank=neural_rank_v063,
                candidate_cheap_rank=cheap_rank_v063,
                candidate_features=v062_candidate_feature_matrix,
                max_count=int(config.v063_dataset_max_non_descent_per_depth),
            )
            sampled_v063 = np.concatenate((corridor_idx_v063, distractor_idx_v063, nondesc_idx_v063)).astype(np.int64, copy=False)
            exact_set_v063 = set(int(x) for x in exact_indices)
            records_v063: list[dict] = []
            dmin_v063 = int(class_diag_v063["global_min_source_distance"])
            for candidate in sampled_v063.tolist():
                candidate = int(candidate)
                frac = float(neural_rank_v063[candidate]) / max(1, int(layer_unique))
                difficulty_name = (
                    "easy" if frac <= 0.25 else "medium" if frac <= 0.50 else
                    "hard" if frac <= 0.75 else "very_hard"
                )
                cls = int(classes_v063[candidate])
                records_v063.append({
                    "candidate_index": candidate,
                    "class_label": cls,
                    "corridor_label": int(cls == 2),
                    "local_descent_label": int(cls >= 1),
                    "candidate_distance": int(candidate_distance_v063[candidate]),
                    "global_min_source_distance": dmin_v063,
                    "candidate_neural_rank": int(neural_rank_v063[candidate]),
                    "candidate_cheap_rank": int(cheap_rank_v063[candidate]),
                    "difficulty_bin": difficulty_name,
                    "exact_selected": bool(candidate in exact_set_v063),
                    "isa_teacher_available": False,
                    "feature_vector": [float(x) for x in v062_candidate_feature_matrix[candidate]],
                })
            v063_dataset_pending = {
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "global_min_source_distance": dmin_v063,
                "corridor_positive_count": int(np.count_nonzero(classes_v063 == 2)),
                "local_distractor_count": int(np.count_nonzero(classes_v063 == 1)),
                "non_descent_count": int(np.count_nonzero(classes_v063 == 0)),
                "sampled_corridor_count": int(len(corridor_idx_v063)),
                "sampled_distractor_count": int(len(distractor_idx_v063)),
                "sampled_non_descent_count": int(len(nondesc_idx_v063)),
                "sampled_corridor_difficulty": corridor_bins_v063,
                "records": records_v063,
            }

        # v0.6.4 dense state-value export. Every retained candidate carries a
        # signed progress teacher relative to the current best source distance;
        # the feature vector remains entirely pre-exact and truth-free.
        if (
            v064_value_dataset_enabled
            and truth_arr is not None
            and v064_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            candidate_distance_v064 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v064 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v064 = (
                np.count_nonzero(source_matrix_v064 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v064) else np.empty(0, dtype=np.int16)
            )
            progress_v064, dmin_v064 = truth_progress_targets(
                candidate_distance=candidate_distance_v064, source_distance=source_distance_v064
            )
            neural_rank_v064 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            cheap_rank_v064 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            sampled_v064, sampling_diag_v064 = dense_value_sample_indices(
                progress=progress_v064,
                neural_rank=neural_rank_v064,
                cheap_rank=cheap_rank_v064,
                max_count=int(config.v064_dataset_max_candidates_per_depth),
            )
            exact_set_v064 = set(int(x) for x in exact_indices)
            records_v064: list[dict] = []
            for candidate in sampled_v064.tolist():
                candidate = int(candidate)
                records_v064.append({
                    "candidate_index": candidate,
                    "progress": int(progress_v064[candidate]),
                    "candidate_distance": int(candidate_distance_v064[candidate]),
                    "global_min_source_distance": int(dmin_v064),
                    "candidate_neural_rank": int(neural_rank_v064[candidate]),
                    "candidate_cheap_rank": int(cheap_rank_v064[candidate]),
                    "exact_selected": bool(candidate in exact_set_v064),
                    "feature_vector": [float(x) for x in v064_feature_matrix[candidate]],
                })
            v064_value_dataset_layers.append({
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "source_count": int(len(source_trees)),
                "exact_budget": int(config.layer_exact_budgets[layer_index]),
                "global_min_source_distance": int(dmin_v064),
                "positive_progress_count": int(np.count_nonzero(progress_v064 > 0)),
                "zero_progress_count": int(np.count_nonzero(progress_v064 == 0)),
                "negative_progress_count": int(np.count_nonzero(progress_v064 < 0)),
                "max_progress": int(np.max(progress_v064)) if len(progress_v064) else None,
                "min_progress": int(np.min(progress_v064)) if len(progress_v064) else None,
                "unique_progress_levels": int(len(np.unique(progress_v064))),
                "sampling": sampling_diag_v064,
                "state_context": [float(x) for x in v064_state_context],
                "records": records_v064,
            })

        # v0.6.5 state-normalized advantage export. The full truth-progress
        # state is mapped to a 0..1 within-state level rank before sampling.
        if (
            v065_advantage_dataset_enabled
            and truth_arr is not None
            and v065_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            candidate_distance_v065 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v065 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v065 = (
                np.count_nonzero(source_matrix_v065 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v065) else np.empty(0, dtype=np.int16)
            )
            progress_v065, dmin_v065 = truth_progress_targets(
                candidate_distance=candidate_distance_v065, source_distance=source_distance_v065
            )
            advantage_v065 = state_normalized_advantage(progress_v065)
            neural_rank_v065 = np.asarray(v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32)
            cheap_rank_v065 = np.asarray(v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32)
            sampled_v065, sampling_diag_v065 = advantage_sample_indices(
                progress=progress_v065, neural_rank=neural_rank_v065, cheap_rank=cheap_rank_v065,
                max_count=int(config.v065_dataset_max_candidates_per_depth),
            )
            exact_set_v065 = set(int(x) for x in exact_indices)
            records_v065: list[dict] = []
            for candidate in sampled_v065.tolist():
                candidate = int(candidate)
                records_v065.append({
                    "candidate_index": candidate,
                    "progress": int(progress_v065[candidate]),
                    "advantage": float(advantage_v065[candidate]),
                    "candidate_distance": int(candidate_distance_v065[candidate]),
                    "global_min_source_distance": int(dmin_v065),
                    "candidate_neural_rank": int(neural_rank_v065[candidate]),
                    "candidate_cheap_rank": int(cheap_rank_v065[candidate]),
                    "exact_selected": bool(candidate in exact_set_v065),
                    "feature_vector": [float(x) for x in v065_feature_matrix[candidate]],
                })
            v065_advantage_dataset_layers.append({
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "source_count": int(len(source_trees)),
                "exact_budget": int(config.layer_exact_budgets[layer_index]),
                "global_min_source_distance": int(dmin_v065),
                "positive_progress_count": int(np.count_nonzero(progress_v065 > 0)),
                "zero_progress_count": int(np.count_nonzero(progress_v065 == 0)),
                "negative_progress_count": int(np.count_nonzero(progress_v065 < 0)),
                "unique_progress_levels": int(len(np.unique(progress_v065))),
                "sampling": sampling_diag_v065,
                "state_context": [float(x) for x in v065_state_context],
                "records": records_v065,
            })

        exact_trees = (
            trees[exact_array] if len(exact_array) else np.empty((0, n), dtype=dtype)
        )
        isa_scores = (
            np.asarray(likelihood_oracle.score_many(exact_trees), dtype=np.float64)
            if len(exact_trees)
            else np.empty(0, dtype=np.float64)
        )

        if v061_dataset_pending is not None:
            if len(isa_scores):
                isa_mean = float(np.mean(isa_scores))
                isa_std = float(np.std(isa_scores))
                if not np.isfinite(isa_std) or isa_std < 1e-12:
                    isa_std = 1.0
                isa_z = (isa_scores - isa_mean) / isa_std
                isa_z_by_candidate = {
                    int(global_index): float(isa_z[local_index])
                    for local_index, global_index in enumerate(exact_indices)
                }
            else:
                isa_mean = None
                isa_std = None
                isa_z_by_candidate = {}
            teacher_count = 0
            for record in v061_dataset_pending["records"]:
                candidate = int(record["candidate_index"])
                if candidate in isa_z_by_candidate:
                    record["isa_teacher_available"] = True
                    record["isa_teacher_z"] = float(isa_z_by_candidate[candidate])
                    teacher_count += 1
            v061_dataset_pending["isa_teacher_count"] = int(teacher_count)
            v061_dataset_pending["isa_teacher_exact_mean"] = isa_mean
            v061_dataset_pending["isa_teacher_exact_std"] = isa_std
            v061_route_dataset_layers.append(v061_dataset_pending)
        if v062_dataset_pending is not None:
            if len(isa_scores):
                isa_mean_v062 = float(np.mean(isa_scores))
                isa_std_v062 = float(np.std(isa_scores))
                if not np.isfinite(isa_std_v062) or isa_std_v062 < 1e-12:
                    isa_std_v062 = 1.0
                isa_z_v062 = (isa_scores - isa_mean_v062) / isa_std_v062
                isa_z_by_candidate_v062 = {
                    int(global_index): float(isa_z_v062[local_index])
                    for local_index, global_index in enumerate(exact_indices)
                }
            else:
                isa_mean_v062 = None; isa_std_v062 = None; isa_z_by_candidate_v062 = {}
            teacher_count_v062 = 0
            for record in v062_dataset_pending["records"]:
                candidate = int(record["candidate_index"])
                if candidate in isa_z_by_candidate_v062:
                    record["isa_teacher_available"] = True
                    record["isa_teacher_z"] = float(isa_z_by_candidate_v062[candidate])
                    teacher_count_v062 += 1
            v062_dataset_pending["isa_teacher_count"] = int(teacher_count_v062)
            v062_dataset_pending["isa_teacher_exact_mean"] = isa_mean_v062
            v062_dataset_pending["isa_teacher_exact_std"] = isa_std_v062
            v062_candidate_dataset_layers.append(v062_dataset_pending)
        if v063_dataset_pending is not None:
            if len(isa_scores):
                isa_mean_v063 = float(np.mean(isa_scores))
                isa_std_v063 = float(np.std(isa_scores))
                if not np.isfinite(isa_std_v063) or isa_std_v063 < 1e-12:
                    isa_std_v063 = 1.0
                isa_z_v063 = (isa_scores - isa_mean_v063) / isa_std_v063
                isa_z_by_candidate_v063 = {
                    int(global_index): float(isa_z_v063[local_index])
                    for local_index, global_index in enumerate(exact_indices)
                }
            else:
                isa_mean_v063 = None; isa_std_v063 = None; isa_z_by_candidate_v063 = {}
            teacher_count_v063 = 0
            for record in v063_dataset_pending["records"]:
                candidate = int(record["candidate_index"])
                if candidate in isa_z_by_candidate_v063:
                    record["isa_teacher_available"] = True
                    record["isa_teacher_z"] = float(isa_z_by_candidate_v063[candidate])
                    teacher_count_v063 += 1
            v063_dataset_pending["isa_teacher_count"] = int(teacher_count_v063)
            v063_dataset_pending["isa_teacher_exact_mean"] = isa_mean_v063
            v063_dataset_pending["isa_teacher_exact_std"] = isa_std_v063
            v063_corridor_dataset_layers.append(v063_dataset_pending)
        total_exact_selected += len(exact_indices)
        for local_index, global_index in enumerate(exact_indices):
            key = compact_tree_key(trees[global_index])
            exact_depth_by_key[key] = depth
            exact_label = str(exact_sources[local_index])
            exact_source_by_key[key] = exact_label
            ranks = [
                rank for rank in exact_context.provenance_selected_child_ranks.get(
                    int(global_index), []
                ) if rank is not None
            ]
            if ranks:
                selected_child_rank_by_key[key] = int(min(ranks))
            if truth_arr is not None and parent_distance(trees[global_index], truth_arr) == 1:
                distance_one_exact += 1
                d1_exact_layer += 1

        corridor_capacity_metadata_by_candidate: dict[int, dict] = {}
        if (
            corridor_exact_capacity_enabled
            and corridor_layer is not None
            and truth_arr is not None
        ):
            target_candidates: list[int] = []
            seen_targets: set[int] = set()
            for corridor_record in corridor_layer["records"]:
                if int(corridor_record["neighbor_distance"]) != max(
                    0, int(corridor_record["source_distance"]) - 1
                ):
                    continue
                candidate = layer_index_by_key.get(corridor_record["_key"])
                if candidate is None:
                    continue
                candidate = int(candidate)
                if candidate in seen_targets:
                    continue
                seen_targets.add(candidate)
                target_candidates.append(candidate)
                if len(target_candidates) >= int(
                    config.descent_corridor_exact_capacity_max_records_per_depth
                ):
                    break
            target_set = set(target_candidates)
            if target_set:
                full_metadata, _ = _exact_full_order_target_metadata(
                    parent_sources,
                    child_nodes,
                    cheap_scores,
                    source_trees,
                    source_archive_ranks,
                    exact_context.selected_children,
                    target_set,
                    provenance_table=provenance_table,
                )
                coverage_metadata = _exact_coverage_packet_target_metadata(
                    parent_sources,
                    child_nodes,
                    cheap_scores,
                    source_archive_ranks,
                    exact_context.selected_children,
                    target_set,
                    selected_child_rank_cutoffs=(
                        config.selected_child_rank_cutoffs
                    ),
                    local_topk=config.exact_group_round_robin_local_topk,
                    band_round_robin=config.exact_packet_band_round_robin,
                    geometric_shoulder_radius=(
                        config.exact_packet_geometric_shoulder_radius
                    ),
                    adaptive_rank1_requested_depth=(
                        config.exact_packet_adaptive_rank1_depth
                    ),
                    legacy_adaptive_interleave=(
                        config.exact_packet_legacy_adaptive_interleave
                    ),
                    provenance_table=provenance_table,
                )
                nonprimary_local2_metadata = {}
                if bool(config.descent_corridor_nonprimary_local2_audit):
                    nonprimary_local2_metadata = (
                        _exact_nonprimary_local2_lane_target_metadata(
                            parent_sources,
                            child_nodes,
                            cheap_scores,
                            source_archive_ranks,
                            exact_context.selected_children,
                            target_set,
                            selected_child_rank_cutoffs=(
                                config.selected_child_rank_cutoffs
                            ),
                            band_round_robin=(
                                config.exact_packet_band_round_robin
                            ),
                            provenance_table=provenance_table,
                        )
                    )
                production_order_metadata = (
                    _exact_production_order_target_metadata(
                        parent_sources,
                        child_nodes,
                        cheap_scores,
                        source_archive_ranks,
                        exact_context.selected_children,
                        target_set,
                        selected_child_rank_cutoffs=(
                            config.selected_child_rank_cutoffs
                        ),
                        reserve_slots=(
                            config.exact_group_round_robin_reserve_slots
                        ),
                        local_topk=(
                            config.exact_group_round_robin_local_topk
                        ),
                        band_round_robin=(
                            config.exact_packet_band_round_robin
                        ),
                        geometric_shoulder_radius=(
                            config.exact_packet_geometric_shoulder_radius
                        ),
                        adaptive_rank1_requested_depth=(
                            config.exact_packet_adaptive_rank1_depth
                        ),
                        legacy_adaptive_interleave=(
                            config.exact_packet_legacy_adaptive_interleave
                        ),
                        provenance_table=provenance_table,
                    )
                )
                exact_label_by_index_for_corridor = {
                    int(global_index): str(exact_sources[local_index])
                    for local_index, global_index in enumerate(exact_indices)
                }
                current_budget = int(config.layer_exact_budgets[layer_index])
                for candidate in target_candidates:
                    item = dict(full_metadata.get(candidate, {}))
                    item.update(coverage_metadata.get(candidate, {}))
                    item.update(nonprimary_local2_metadata.get(candidate, {}))
                    item.update(production_order_metadata.get(candidate, {}))
                    selected_reserve = (
                        exact_context.reserve_metadata_by_candidate.get(candidate)
                    )
                    item["coverage_reserve_selected"] = bool(
                        selected_reserve is not None
                    )
                    item["coverage_reserve_selected_pool_rank"] = (
                        None
                        if selected_reserve is None
                        else int(selected_reserve["reserve_pool_rank"])
                    )
                    minimum_budget = item.get("minimum_exact_budget")
                    production_rank = item.get("production_base_exact_rank")
                    structural_cutoff_after_rescue = max(
                        0,
                        int(current_budget) - int(layer_exact_rescue_effective),
                    )
                    item.update({
                        "current_exact_budget": int(current_budget),
                        "current_exact_selected": bool(
                            candidate in exact_label_by_index_for_corridor
                        ),
                        "current_exact_selection_source": (
                            exact_label_by_index_for_corridor.get(candidate)
                        ),
                        "additional_exact_budget_needed": (
                            None if minimum_budget is None
                            else max(0, int(minimum_budget) - current_budget)
                        ),
                        "production_base_exact_rank_delta_vs_unlimited": (
                            None
                            if production_rank is None or minimum_budget is None
                            else int(production_rank) - int(minimum_budget)
                        ),
                        "production_base_selected_before_rescue": (
                            None if production_rank is None
                            else int(production_rank) <= int(current_budget)
                        ),
                        "layer_exact_cheap_swap_slots_requested": int(
                            layer_exact_rescue_requested
                        ),
                        "layer_exact_cheap_swap_slots_effective": int(
                            layer_exact_rescue_effective
                        ),
                        "production_structural_cutoff_after_rescue": int(
                            structural_cutoff_after_rescue
                        ),
                        "production_base_survives_structural_cutoff": (
                            None if production_rank is None
                            else int(production_rank)
                            <= int(structural_cutoff_after_rescue)
                        ),
                    })
                    corridor_capacity_metadata_by_candidate[candidate] = item

        if (
            observable_corridor_enabled
            and corridor_layer is not None
            and truth_arr is not None
            and layer_unique > 0
        ):
            target_candidates: list[int] = []
            target_meta: dict[int, dict] = {}
            for corridor_record in corridor_layer.get("records", []):
                if int(corridor_record["neighbor_distance"]) != max(
                    0, int(corridor_record["source_distance"]) - 1
                ):
                    continue
                candidate = layer_index_by_key.get(corridor_record["_key"])
                if candidate is None:
                    continue
                candidate = int(candidate)
                if candidate not in target_meta:
                    target_candidates.append(candidate)
                    target_meta[candidate] = {
                        "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                        "source_distance": int(corridor_record["source_distance"]),
                        "neighbor_distance": int(corridor_record["neighbor_distance"]),
                    }
                if len(target_candidates) >= int(
                    config.observable_corridor_max_records_per_depth
                ):
                    break

            if target_candidates:
                observable_result = audit_observable_rankings(
                    neural_scores=neural_scores,
                    cheap_scores=cheap_scores,
                    exact_indices=exact_array,
                    isa_scores=isa_scores,
                    provenance_candidates=provenance_table.candidate_indices,
                    provenance_parents=provenance_table.parent_sources,
                    provenance_children=provenance_table.child_nodes,
                    source_archive_ranks=source_archive_ranks,
                    selected_child_rank_by_group=(
                        exact_context.selected_child_rank_by_group
                    ),
                    target_candidates=target_candidates,
                    archive_rank_cutoffs=config.selected_child_rank_cutoffs,
                    topk=int(config.observable_corridor_control_topk),
                )
                exact_label_by_global_for_observable = {
                    int(global_index): str(exact_sources[local_index])
                    for local_index, global_index in enumerate(exact_indices)
                }
                for row in observable_result.target_rows:
                    candidate = int(row.pop("candidate_index"))
                    row.update(target_meta.get(candidate, {}))
                    row["distance"] = int(
                        parent_distance(trees[candidate], truth_arr)
                    )
                    row["exact_selected"] = bool(
                        candidate in exact_label_by_global_for_observable
                    )
                    row["exact_source"] = (
                        exact_label_by_global_for_observable.get(candidate)
                    )

                profile_cache: dict[int, dict] = {}
                controls: dict[str, dict] = {}
                requested_topk = int(config.observable_corridor_control_topk)
                for rule, ordered in observable_result.top_indices_by_rule.items():
                    row = {}
                    for k in (128, 256, 512):
                        if k > requested_topk:
                            continue
                        selected = [int(x) for x in ordered[:k]]
                        continuable = 0
                        distance_one = 0
                        for candidate in selected:
                            profile = profile_cache.get(candidate)
                            if profile is None:
                                profile = _failure_triage_neighbor_profile(
                                    np.asarray(trees[candidate], dtype=np.int64),
                                    truth_arr,
                                )
                                profile_cache[candidate] = profile
                            distance = int(parent_distance(trees[candidate], truth_arr))
                            minimum = profile.get("minimum_neighbour_distance")
                            if minimum is not None and int(minimum) < distance:
                                continuable += 1
                            if distance == 1:
                                distance_one += 1
                        row[f"top{k}"] = {
                            "selected_count": int(len(selected)),
                            "truth_continuable_count": int(continuable),
                            "distance_one_count": int(distance_one),
                            "truth_continuable_fraction": (
                                float(continuable / len(selected))
                                if selected else None
                            ),
                        }
                    controls[str(rule)] = row

                observable_corridor_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "exact_scored_count": int(len(exact_indices)),
                    "target_count": int(len(target_candidates)),
                    "records": observable_result.target_rows,
                    "control_topk": controls,
                })

        if (
            v061_ranker_audit_enabled
            and corridor_layer is not None
            and truth_arr is not None
            and v061_route_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            if v061_candidate_scores is None:
                route_ranker = load_route_ranker_cached(
                    str(config.v061_ranker_model_path),
                    str(config.v061_ranker_model_sha256),
                )
                v061_candidate_scores, v061_candidate_score_diag = route_ranker.score_candidates(
                    v061_route_feature_matrix,
                    v061_route_feature_diag["route_candidate"],
                    layer_unique,
                )
            learned_order = np.argsort(-v061_candidate_scores, kind="stable")
            learned_rank = np.empty(layer_unique, dtype=np.int32)
            learned_rank[learned_order] = np.arange(
                1, layer_unique + 1, dtype=np.int32
            )
            route_candidate = np.asarray(
                v061_route_feature_diag["route_candidate"], dtype=np.int64
            )
            route_parent = np.asarray(
                v061_route_feature_diag["route_parent"], dtype=np.int64
            )
            candidate_neural_rank = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            route_scores = np.asarray(
                v061_candidate_score_diag["route_scores"], dtype=np.float64
            )
            route_pred_isa = np.asarray(
                v061_candidate_score_diag["route_predicted_isa"], dtype=np.float64
            )
            order_by_candidate = (
                np.argsort(route_candidate, kind="stable")
                if len(route_candidate) else np.empty(0, dtype=np.int64)
            )
            sorted_candidate = (
                route_candidate[order_by_candidate]
                if len(route_candidate) else np.empty(0, dtype=np.int64)
            )

            target_rows: list[dict] = []
            seen_target: set[int] = set()
            for corridor_record in corridor_layer.get("records", []):
                if int(corridor_record["neighbor_distance"]) != max(
                    0, int(corridor_record["source_distance"]) - 1
                ):
                    continue
                candidate = layer_index_by_key.get(corridor_record["_key"])
                if candidate is None:
                    continue
                candidate = int(candidate)
                if candidate in seen_target:
                    continue
                seen_target.add(candidate)
                if len(sorted_candidate):
                    left = int(np.searchsorted(sorted_candidate, candidate, side="left"))
                    right = int(np.searchsorted(sorted_candidate, candidate, side="right"))
                    positions = order_by_candidate[left:right]
                else:
                    positions = np.empty(0, dtype=np.int64)
                if len(positions):
                    best_pos = int(positions[np.argmax(route_scores[positions])])
                    best_parent = int(route_parent[best_pos])
                    best_pred_isa = float(route_pred_isa[best_pos])
                    best_route_score = float(route_scores[best_pos])
                else:
                    best_parent = None
                    best_pred_isa = None
                    best_route_score = None
                target_rows.append({
                    "candidate_index": candidate,
                    "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                    "source_distance": int(corridor_record["source_distance"]),
                    "neighbor_distance": int(corridor_record["neighbor_distance"]),
                    "v061_rank": int(learned_rank[candidate]),
                    "v061_score": float(v061_candidate_scores[candidate]),
                    "baseline_neural_rank": int(candidate_neural_rank[candidate]),
                    "best_route_parent": best_parent,
                    "best_route_score": best_route_score,
                    "best_route_predicted_isa": best_pred_isa,
                    "exact_selected": bool(candidate in set(int(x) for x in exact_indices)),
                })
                if len(target_rows) >= int(config.observable_corridor_max_records_per_depth):
                    break

            candidate_distance = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix = np.asarray(source_trees, dtype=np.int64)
            source_distance = (
                np.count_nonzero(source_matrix != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix) else np.empty(0, dtype=np.int16)
            )
            route_descent = (
                candidate_distance[route_candidate] < source_distance[route_parent]
            ) if len(route_candidate) else np.empty(0, dtype=bool)
            candidate_descent = np.zeros(layer_unique, dtype=bool)
            if len(route_candidate):
                np.logical_or.at(candidate_descent, route_candidate, route_descent)
            requested_topk = int(config.v061_ranker_control_topk)
            controls = {}
            for k in (128, 256, 512):
                if k > requested_topk:
                    continue
                chosen = learned_order[: min(k, len(learned_order))]
                count = int(np.count_nonzero(candidate_descent[chosen]))
                tail_mask = candidate_descent & (candidate_neural_rank > 1000)
                tail_total = int(np.count_nonzero(tail_mask))
                tail_recovered = int(np.count_nonzero(tail_mask[chosen]))
                controls[f"top{k}"] = {
                    "selected_count": int(len(chosen)),
                    "truth_descent_count": count,
                    "truth_descent_fraction": (
                        float(count / len(chosen)) if len(chosen) else None
                    ),
                    "tail_positive_total": tail_total,
                    "tail_positive_recovered": tail_recovered,
                    "tail_positive_recall": (
                        float(tail_recovered / tail_total) if tail_total else None
                    ),
                }
            v061_ranker_audit_layers.append({
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "generated_route_count": int(len(route_candidate)),
                "target_count": int(len(target_rows)),
                "records": target_rows,
                "control_topk": controls,
                "ranker_sha256": str(config.v061_ranker_model_sha256),
            })

        if (
            (v062_ranker_audit_enabled or v062_mining_audit_enabled)
            and truth_arr is not None
            and v062_candidate_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            if v062_candidate_scores is None:
                candidate_ranker = load_candidate_ranker_cached(
                    str(config.v062_ranker_model_path),
                    str(config.v062_ranker_model_sha256),
                )
                v062_candidate_scores, v062_candidate_score_diag = candidate_ranker.score_candidates(
                    v062_candidate_feature_matrix,
                )
            learned_order_v062 = np.argsort(-v062_candidate_scores, kind="stable")
            learned_rank_v062 = np.empty(layer_unique, dtype=np.int32)
            learned_rank_v062[learned_order_v062] = np.arange(1, layer_unique + 1, dtype=np.int32)
            candidate_neural_rank_v062 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            candidate_cheap_rank_v062 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            candidate_distance_v062 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v062 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v062 = (
                np.count_nonzero(source_matrix_v062 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v062) else np.empty(0, dtype=np.int16)
            )
            route_candidate_v062 = np.asarray(
                v061_route_feature_diag["route_candidate"], dtype=np.int64
            )
            route_parent_v062 = np.asarray(
                v061_route_feature_diag["route_parent"], dtype=np.int64
            )
            route_descent_v062 = (
                candidate_distance_v062[route_candidate_v062] < source_distance_v062[route_parent_v062]
            ) if len(route_candidate_v062) else np.empty(0, dtype=bool)
            candidate_descent_v062 = np.zeros(layer_unique, dtype=bool)
            if len(route_candidate_v062):
                np.logical_or.at(candidate_descent_v062, route_candidate_v062, route_descent_v062)
            ranked_truth_v062 = candidate_descent_v062[learned_order_v062].astype(np.int8)
            positive_total_v062 = int(np.count_nonzero(ranked_truth_v062))
            if positive_total_v062:
                positive_positions_v062 = np.flatnonzero(ranked_truth_v062) + 1
                precision_at_positive_v062 = np.cumsum(ranked_truth_v062)[positive_positions_v062 - 1] / positive_positions_v062
                average_precision_v062 = float(np.mean(precision_at_positive_v062))
                mrr_v062 = float(1.0 / int(positive_positions_v062[0]))
                k_ndcg_v062 = min(512, len(ranked_truth_v062))
                gains_v062 = ranked_truth_v062[:k_ndcg_v062].astype(np.float64)
                discounts_v062 = 1.0 / np.log2(np.arange(2, k_ndcg_v062 + 2, dtype=np.float64))
                dcg_v062 = float(np.sum(gains_v062 * discounts_v062))
                ideal_count_v062 = min(positive_total_v062, k_ndcg_v062)
                idcg_v062 = float(np.sum(discounts_v062[:ideal_count_v062]))
                ndcg512_v062 = float(dcg_v062 / idcg_v062) if idcg_v062 > 0 else None
            else:
                average_precision_v062 = None; mrr_v062 = None; ndcg512_v062 = None

            if v062_ranker_audit_enabled and corridor_layer is not None:
                target_rows_v062: list[dict] = []
                seen_target_v062: set[int] = set()
                for corridor_record in corridor_layer.get("records", []):
                    if int(corridor_record["neighbor_distance"]) != max(
                        0, int(corridor_record["source_distance"]) - 1
                    ):
                        continue
                    candidate = layer_index_by_key.get(corridor_record["_key"])
                    if candidate is None:
                        continue
                    candidate = int(candidate)
                    if candidate in seen_target_v062:
                        continue
                    seen_target_v062.add(candidate)
                    target_rows_v062.append({
                        "candidate_index": candidate,
                        "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                        "source_distance": int(corridor_record["source_distance"]),
                        "neighbor_distance": int(corridor_record["neighbor_distance"]),
                        "v062_rank": int(learned_rank_v062[candidate]),
                        "v062_score": float(v062_candidate_scores[candidate]),
                        "baseline_neural_rank": int(candidate_neural_rank_v062[candidate]),
                        "candidate_predicted_isa": float(
                            v062_candidate_score_diag["candidate_predicted_isa"][candidate]
                        ),
                        "exact_selected": bool(candidate in set(int(x) for x in exact_indices)),
                    })
                    if len(target_rows_v062) >= int(config.observable_corridor_max_records_per_depth):
                        break
                requested_topk_v062 = int(config.v062_ranker_control_topk)
                controls_v062 = {}
                for k in (128, 256, 512):
                    if k > requested_topk_v062:
                        continue
                    chosen = learned_order_v062[: min(k, len(learned_order_v062))]
                    count = int(np.count_nonzero(candidate_descent_v062[chosen]))
                    tail_mask = candidate_descent_v062 & (candidate_neural_rank_v062 > 1000)
                    tail_total = int(np.count_nonzero(tail_mask))
                    tail_recovered = int(np.count_nonzero(tail_mask[chosen]))
                    controls_v062[f"top{k}"] = {
                        "selected_count": int(len(chosen)),
                        "truth_descent_count": count,
                        "truth_descent_fraction": float(count / len(chosen)) if len(chosen) else None,
                        "tail_positive_total": tail_total,
                        "tail_positive_recovered": tail_recovered,
                        "tail_positive_recall": float(tail_recovered / tail_total) if tail_total else None,
                    }
                v062_ranker_audit_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "positive_candidate_count": positive_total_v062,
                    "candidate_average_precision": average_precision_v062,
                    "candidate_mrr": mrr_v062,
                    "candidate_ndcg_at512": ndcg512_v062,
                    "target_count": int(len(target_rows_v062)),
                    "records": target_rows_v062,
                    "control_topk": controls_v062,
                    "ranker_sha256": str(config.v062_ranker_model_sha256),
                })

            if v062_mining_audit_enabled:
                pos_idx_v062, pos_bins_mine = stratified_positive_candidate_indices(
                    candidate_labels=candidate_descent_v062.astype(np.int8),
                    candidate_neural_rank=candidate_neural_rank_v062,
                    candidate_count=layer_unique,
                    max_count=int(config.v062_mining_max_positives_per_depth),
                )
                false_order = [
                    int(i) for i in learned_order_v062.tolist()
                    if not bool(candidate_descent_v062[int(i)])
                ]
                neg_idx_v062 = np.asarray(
                    false_order[: int(config.v062_mining_max_negatives_per_depth)],
                    dtype=np.int64,
                )
                mined = np.concatenate((pos_idx_v062, neg_idx_v062)).astype(np.int64, copy=False)
                mining_records: list[dict] = []
                for candidate in mined.tolist():
                    candidate = int(candidate)
                    frac = float(candidate_neural_rank_v062[candidate]) / max(1, int(layer_unique))
                    difficulty_name = (
                        "easy" if frac <= 0.25 else "medium" if frac <= 0.50 else
                        "hard" if frac <= 0.75 else "very_hard"
                    )
                    mining_records.append({
                        "candidate_index": candidate,
                        "label": int(candidate_descent_v062[candidate]),
                        "candidate_neural_rank": int(candidate_neural_rank_v062[candidate]),
                        "candidate_cheap_rank": int(candidate_cheap_rank_v062[candidate]),
                        "difficulty_bin": difficulty_name,
                        "stage1_score": float(v062_candidate_scores[candidate]),
                        "mined_false_positive": bool(not candidate_descent_v062[candidate]),
                        "isa_teacher_available": False,
                        "feature_vector": [float(x) for x in v062_candidate_feature_matrix[candidate]],
                    })
                v062_mining_dataset_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "positive_candidate_count": int(np.count_nonzero(candidate_descent_v062)),
                    "sampled_positive_count": int(len(pos_idx_v062)),
                    "sampled_negative_count": int(len(neg_idx_v062)),
                    "sampled_positive_difficulty": pos_bins_mine,
                    "records": mining_records,
                })

        if (
            (v063_ranker_audit_enabled or v063_mining_audit_enabled)
            and truth_arr is not None
            and v062_candidate_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            if v063_candidate_scores is None:
                corridor_ranker = load_corridor_ranker_cached(
                    str(config.v063_ranker_model_path),
                    str(config.v063_ranker_model_sha256),
                )
                v063_candidate_scores, v063_candidate_score_diag = corridor_ranker.score_candidates(
                    v062_candidate_feature_matrix,
                )
            learned_order_v063 = np.argsort(-v063_candidate_scores, kind="stable")
            learned_rank_v063 = np.empty(layer_unique, dtype=np.int32)
            learned_rank_v063[learned_order_v063] = np.arange(1, layer_unique + 1, dtype=np.int32)
            candidate_neural_rank_v063 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            candidate_cheap_rank_v063 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            candidate_distance_v063 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v063 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v063 = (
                np.count_nonzero(source_matrix_v063 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v063) else np.empty(0, dtype=np.int16)
            )
            route_candidate_v063 = np.asarray(v061_route_feature_diag["route_candidate"], dtype=np.int64)
            route_parent_v063 = np.asarray(v061_route_feature_diag["route_parent"], dtype=np.int64)
            classes_v063, class_diag_v063 = corridor_candidate_classes(
                candidate_distance=candidate_distance_v063,
                source_distance=source_distance_v063,
                route_candidate=route_candidate_v063,
                route_parent=route_parent_v063,
            )
            corridor_mask_v063 = classes_v063 == 2
            distractor_mask_v063 = classes_v063 == 1
            ranked_corridor_v063 = corridor_mask_v063[learned_order_v063].astype(np.int8)
            corridor_total_v063 = int(np.count_nonzero(ranked_corridor_v063))
            if corridor_total_v063:
                positive_positions_v063 = np.flatnonzero(ranked_corridor_v063) + 1
                precision_at_positive_v063 = np.cumsum(ranked_corridor_v063)[positive_positions_v063 - 1] / positive_positions_v063
                average_precision_v063 = float(np.mean(precision_at_positive_v063))
                mrr_v063 = float(1.0 / int(positive_positions_v063[0]))
                k_ndcg_v063 = min(512, len(ranked_corridor_v063))
                gains_v063 = ranked_corridor_v063[:k_ndcg_v063].astype(np.float64)
                discounts_v063 = 1.0 / np.log2(np.arange(2, k_ndcg_v063 + 2, dtype=np.float64))
                dcg_v063 = float(np.sum(gains_v063 * discounts_v063))
                ideal_count_v063 = min(corridor_total_v063, k_ndcg_v063)
                idcg_v063 = float(np.sum(discounts_v063[:ideal_count_v063]))
                ndcg512_v063 = float(dcg_v063 / idcg_v063) if idcg_v063 > 0 else None
            else:
                average_precision_v063 = None; mrr_v063 = None; ndcg512_v063 = None

            if v063_ranker_audit_enabled and corridor_layer is not None:
                target_rows_v063: list[dict] = []
                seen_target_v063: set[int] = set()
                for corridor_record in corridor_layer.get("records", []):
                    if int(corridor_record["neighbor_distance"]) != max(
                        0, int(corridor_record["source_distance"]) - 1
                    ):
                        continue
                    candidate = layer_index_by_key.get(corridor_record["_key"])
                    if candidate is None:
                        continue
                    candidate = int(candidate)
                    if candidate in seen_target_v063:
                        continue
                    seen_target_v063.add(candidate)
                    target_rows_v063.append({
                        "candidate_index": candidate,
                        "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                        "source_distance": int(corridor_record["source_distance"]),
                        "neighbor_distance": int(corridor_record["neighbor_distance"]),
                        "v063_rank": int(learned_rank_v063[candidate]),
                        "v063_score": float(v063_candidate_scores[candidate]),
                        "baseline_neural_rank": int(candidate_neural_rank_v063[candidate]),
                        "candidate_class": int(classes_v063[candidate]),
                        "candidate_corridor_logit": float(
                            v063_candidate_score_diag["candidate_corridor_logit"][candidate]
                        ),
                        "candidate_local_logit": float(
                            v063_candidate_score_diag["candidate_local_logit"][candidate]
                        ),
                        "candidate_predicted_isa": float(
                            v063_candidate_score_diag["candidate_predicted_isa"][candidate]
                        ),
                        "exact_selected": bool(candidate in set(int(x) for x in exact_indices)),
                    })
                    if len(target_rows_v063) >= int(config.observable_corridor_max_records_per_depth):
                        break
                requested_topk_v063 = int(config.v063_ranker_control_topk)
                controls_v063 = {}
                for k in (128, 256, 512):
                    if k > requested_topk_v063:
                        continue
                    chosen = learned_order_v063[: min(k, len(learned_order_v063))]
                    corridor_count = int(np.count_nonzero(corridor_mask_v063[chosen]))
                    distractor_count = int(np.count_nonzero(distractor_mask_v063[chosen]))
                    tail_mask = corridor_mask_v063 & (candidate_neural_rank_v063 > 1000)
                    tail_total = int(np.count_nonzero(tail_mask))
                    tail_recovered = int(np.count_nonzero(tail_mask[chosen]))
                    controls_v063[f"top{k}"] = {
                        "selected_count": int(len(chosen)),
                        "corridor_positive_count": corridor_count,
                        "local_distractor_count": distractor_count,
                        "corridor_positive_fraction": float(corridor_count / len(chosen)) if len(chosen) else None,
                        "tail_corridor_total": tail_total,
                        "tail_corridor_recovered": tail_recovered,
                        "tail_corridor_recall": float(tail_recovered / tail_total) if tail_total else None,
                    }
                v063_ranker_audit_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "global_min_source_distance": int(class_diag_v063["global_min_source_distance"]),
                    "corridor_positive_count": corridor_total_v063,
                    "local_distractor_count": int(np.count_nonzero(distractor_mask_v063)),
                    "corridor_average_precision": average_precision_v063,
                    "corridor_mrr": mrr_v063,
                    "corridor_ndcg_at512": ndcg512_v063,
                    "target_count": int(len(target_rows_v063)),
                    "records": target_rows_v063,
                    "control_topk": controls_v063,
                    "ranker_sha256": str(config.v063_ranker_model_sha256),
                })

            if v063_mining_audit_enabled:
                corridor_idx_v063, corridor_bins_mine_v063 = stratified_corridor_positive_indices(
                    classes=classes_v063,
                    candidate_neural_rank=candidate_neural_rank_v063,
                    candidate_count=layer_unique,
                    max_count=int(config.v063_mining_max_corridor_per_depth),
                )
                distractor_order_v063 = [
                    int(i) for i in learned_order_v063.tolist() if int(classes_v063[int(i)]) == 1
                ]
                nondesc_order_v063 = [
                    int(i) for i in learned_order_v063.tolist() if int(classes_v063[int(i)]) == 0
                ]
                distractor_idx_v063 = np.asarray(
                    distractor_order_v063[: int(config.v063_mining_max_distractors_per_depth)], dtype=np.int64
                )
                nondesc_idx_v063 = np.asarray(
                    nondesc_order_v063[: int(config.v063_mining_max_non_descent_per_depth)], dtype=np.int64
                )
                mined_v063 = np.concatenate((corridor_idx_v063, distractor_idx_v063, nondesc_idx_v063)).astype(np.int64, copy=False)
                mining_records_v063: list[dict] = []
                dmin_v063 = int(class_diag_v063["global_min_source_distance"])
                for candidate in mined_v063.tolist():
                    candidate = int(candidate)
                    frac = float(candidate_neural_rank_v063[candidate]) / max(1, int(layer_unique))
                    difficulty_name = (
                        "easy" if frac <= 0.25 else "medium" if frac <= 0.50 else
                        "hard" if frac <= 0.75 else "very_hard"
                    )
                    cls = int(classes_v063[candidate])
                    mining_records_v063.append({
                        "candidate_index": candidate,
                        "class_label": cls,
                        "corridor_label": int(cls == 2),
                        "local_descent_label": int(cls >= 1),
                        "candidate_distance": int(candidate_distance_v063[candidate]),
                        "global_min_source_distance": dmin_v063,
                        "candidate_neural_rank": int(candidate_neural_rank_v063[candidate]),
                        "candidate_cheap_rank": int(candidate_cheap_rank_v063[candidate]),
                        "difficulty_bin": difficulty_name,
                        "stage1_score": float(v063_candidate_scores[candidate]),
                        "mined_hard_example": bool(cls != 2),
                        "isa_teacher_available": False,
                        "feature_vector": [float(x) for x in v062_candidate_feature_matrix[candidate]],
                    })
                v063_mining_dataset_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "global_min_source_distance": dmin_v063,
                    "corridor_positive_count": int(np.count_nonzero(classes_v063 == 2)),
                    "local_distractor_count": int(np.count_nonzero(classes_v063 == 1)),
                    "non_descent_count": int(np.count_nonzero(classes_v063 == 0)),
                    "sampled_corridor_count": int(len(corridor_idx_v063)),
                    "sampled_distractor_count": int(len(distractor_idx_v063)),
                    "sampled_non_descent_count": int(len(nondesc_idx_v063)),
                    "sampled_corridor_difficulty": corridor_bins_mine_v063,
                    "records": mining_records_v063,
                })

        if (
            (v064_ranker_audit_enabled or v064_mining_audit_enabled)
            and truth_arr is not None
            and v064_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            if v064_candidate_scores is None:
                value_ranker = load_state_value_ranker_cached(
                    str(config.v064_ranker_model_path),
                    str(config.v064_ranker_model_sha256),
                )
                v064_candidate_scores, v064_candidate_score_diag = value_ranker.score_candidates(
                    v064_feature_matrix,
                )
            learned_order_v064 = np.argsort(-v064_candidate_scores, kind="stable")
            learned_rank_v064 = np.empty(layer_unique, dtype=np.int32)
            learned_rank_v064[learned_order_v064] = np.arange(1, layer_unique + 1, dtype=np.int32)
            candidate_neural_rank_v064 = np.asarray(
                v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32
            )
            candidate_cheap_rank_v064 = np.asarray(
                v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32
            )
            candidate_distance_v064 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v064 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v064 = (
                np.count_nonzero(source_matrix_v064 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v064) else np.empty(0, dtype=np.int16)
            )
            progress_v064, dmin_v064 = truth_progress_targets(
                candidate_distance=candidate_distance_v064, source_distance=source_distance_v064
            )
            corridor_mask_v064 = progress_v064 > 0
            ranked_corridor_v064 = corridor_mask_v064[learned_order_v064].astype(np.int8)
            corridor_total_v064 = int(np.count_nonzero(ranked_corridor_v064))
            if corridor_total_v064:
                positive_positions_v064 = np.flatnonzero(ranked_corridor_v064) + 1
                precision_at_positive_v064 = np.cumsum(ranked_corridor_v064)[positive_positions_v064 - 1] / positive_positions_v064
                average_precision_v064 = float(np.mean(precision_at_positive_v064))
                mrr_v064 = float(1.0 / int(positive_positions_v064[0]))
                k_ndcg_v064 = min(512, len(ranked_corridor_v064))
                gains_v064 = ranked_corridor_v064[:k_ndcg_v064].astype(np.float64)
                discounts_v064 = 1.0 / np.log2(np.arange(2, k_ndcg_v064 + 2, dtype=np.float64))
                dcg_v064 = float(np.sum(gains_v064 * discounts_v064))
                ideal_count_v064 = min(corridor_total_v064, k_ndcg_v064)
                idcg_v064 = float(np.sum(discounts_v064[:ideal_count_v064]))
                ndcg512_v064 = float(dcg_v064 / idcg_v064) if idcg_v064 > 0 else None
            else:
                average_precision_v064 = None; mrr_v064 = None; ndcg512_v064 = None
            if layer_unique > 1 and len(np.unique(progress_v064)) > 1:
                true_order_v064 = np.argsort(-progress_v064, kind="stable")
                true_rank_v064 = np.empty(layer_unique, dtype=np.float64)
                true_rank_v064[true_order_v064] = np.arange(layer_unique, dtype=np.float64)
                pred_rank_v064 = learned_rank_v064.astype(np.float64) - 1.0
                dense_rank_corr_v064 = float(np.corrcoef(true_rank_v064, pred_rank_v064)[0, 1])
            else:
                dense_rank_corr_v064 = None

            if v064_ranker_audit_enabled and corridor_layer is not None:
                target_rows_v064: list[dict] = []
                seen_target_v064: set[int] = set()
                for corridor_record in corridor_layer.get("records", []):
                    if int(corridor_record["neighbor_distance"]) != max(
                        0, int(corridor_record["source_distance"]) - 1
                    ):
                        continue
                    candidate = layer_index_by_key.get(corridor_record["_key"])
                    if candidate is None:
                        continue
                    candidate = int(candidate)
                    if candidate in seen_target_v064:
                        continue
                    seen_target_v064.add(candidate)
                    target_rows_v064.append({
                        "candidate_index": candidate,
                        "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                        "source_distance": int(corridor_record["source_distance"]),
                        "neighbor_distance": int(corridor_record["neighbor_distance"]),
                        "true_progress": int(progress_v064[candidate]),
                        "v064_rank": int(learned_rank_v064[candidate]),
                        "v064_score": float(v064_candidate_scores[candidate]),
                        "predicted_progress": float(v064_candidate_score_diag["predicted_progress"][candidate]),
                        "baseline_neural_rank": int(candidate_neural_rank_v064[candidate]),
                    })
                    if len(target_rows_v064) >= int(config.observable_corridor_max_records_per_depth):
                        break
                requested_topk_v064 = int(config.v064_ranker_control_topk)
                controls_v064 = {}
                tail_mask_v064 = corridor_mask_v064 & (candidate_neural_rank_v064 > 1000)
                tail_total_v064 = int(np.count_nonzero(tail_mask_v064))
                for k in (128, 256, 512):
                    if k > requested_topk_v064:
                        continue
                    chosen = learned_order_v064[: min(k, len(learned_order_v064))]
                    corridor_count = int(np.count_nonzero(corridor_mask_v064[chosen]))
                    tail_recovered = int(np.count_nonzero(tail_mask_v064[chosen]))
                    controls_v064[f"top{k}"] = {
                        "selected_count": int(len(chosen)),
                        "corridor_positive_count": corridor_count,
                        "tail_corridor_total": tail_total_v064,
                        "tail_corridor_recovered": tail_recovered,
                        "tail_corridor_recall": float(tail_recovered / tail_total_v064) if tail_total_v064 else None,
                        "max_true_progress": int(np.max(progress_v064[chosen])) if len(chosen) else None,
                        "mean_true_progress": float(np.mean(progress_v064[chosen])) if len(chosen) else None,
                    }
                v064_ranker_audit_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "global_min_source_distance": int(dmin_v064),
                    "positive_progress_count": int(np.count_nonzero(progress_v064 > 0)),
                    "unique_progress_levels": int(len(np.unique(progress_v064))),
                    "dense_rank_correlation": dense_rank_corr_v064,
                    "corridor_average_precision": average_precision_v064,
                    "corridor_mrr": mrr_v064,
                    "corridor_ndcg_at512": ndcg512_v064,
                    "target_count": int(len(target_rows_v064)),
                    "records": target_rows_v064,
                    "control_topk": controls_v064,
                    "ranker_sha256": str(config.v064_ranker_model_sha256),
                })

            if v064_mining_audit_enabled:
                mined_idx_v064, mining_diag_v064 = mined_value_indices(
                    progress=progress_v064,
                    predicted_score=v064_candidate_scores,
                    neural_rank=candidate_neural_rank_v064,
                    max_count=int(config.v064_mining_max_candidates_per_depth),
                )
                mining_records_v064: list[dict] = []
                for candidate in mined_idx_v064.tolist():
                    candidate = int(candidate)
                    mining_records_v064.append({
                        "candidate_index": candidate,
                        "progress": int(progress_v064[candidate]),
                        "candidate_distance": int(candidate_distance_v064[candidate]),
                        "global_min_source_distance": int(dmin_v064),
                        "candidate_neural_rank": int(candidate_neural_rank_v064[candidate]),
                        "candidate_cheap_rank": int(candidate_cheap_rank_v064[candidate]),
                        "stage1_score": float(v064_candidate_scores[candidate]),
                        "predicted_progress": float(v064_candidate_score_diag["predicted_progress"][candidate]),
                        "feature_vector": [float(x) for x in v064_feature_matrix[candidate]],
                    })
                v064_mining_dataset_layers.append({
                    "depth": int(depth),
                    "generated_candidate_count": int(layer_unique),
                    "source_count": int(len(source_trees)),
                    "exact_budget": int(config.layer_exact_budgets[layer_index]),
                    "global_min_source_distance": int(dmin_v064),
                    "positive_progress_count": int(np.count_nonzero(progress_v064 > 0)),
                    "unique_progress_levels": int(len(np.unique(progress_v064))),
                    "mining": mining_diag_v064,
                    "state_context": [float(x) for x in v064_state_context],
                    "records": mining_records_v064,
                })

        if (
            (v065_ranker_audit_enabled or v065_mining_audit_enabled)
            and truth_arr is not None
            and v065_feature_matrix is not None
            and v061_route_feature_diag is not None
            and layer_unique > 0
        ):
            if v065_candidate_scores is None:
                advantage_ranker = load_advantage_ranker_cached(
                    str(config.v065_ranker_model_path), str(config.v065_ranker_model_sha256)
                )
                v065_candidate_scores, v065_candidate_score_diag = advantage_ranker.score_candidates(
                    v065_feature_matrix
                )
            learned_order_v065 = np.argsort(-v065_candidate_scores, kind="stable")
            learned_rank_v065 = np.empty(layer_unique, dtype=np.int32)
            learned_rank_v065[learned_order_v065] = np.arange(1, layer_unique + 1, dtype=np.int32)
            candidate_neural_rank_v065 = np.asarray(v061_route_feature_diag["candidate_neural_rank"], dtype=np.int32)
            candidate_cheap_rank_v065 = np.asarray(v061_route_feature_diag["candidate_cheap_rank"], dtype=np.int32)
            candidate_distance_v065 = np.count_nonzero(
                np.asarray(trees, dtype=np.int64) != truth_arr[None, :], axis=1
            ).astype(np.int16)
            source_matrix_v065 = np.asarray(source_trees, dtype=np.int64)
            source_distance_v065 = (
                np.count_nonzero(source_matrix_v065 != truth_arr[None, :], axis=1).astype(np.int16)
                if len(source_matrix_v065) else np.empty(0, dtype=np.int16)
            )
            progress_v065, dmin_v065 = truth_progress_targets(
                candidate_distance=candidate_distance_v065, source_distance=source_distance_v065
            )
            advantage_v065 = state_normalized_advantage(progress_v065).astype(np.float64)
            corridor_mask_v065 = progress_v065 > 0
            ranked_corridor_v065 = corridor_mask_v065[learned_order_v065].astype(np.int8)
            corridor_total_v065 = int(np.count_nonzero(ranked_corridor_v065))
            if corridor_total_v065:
                positive_positions_v065 = np.flatnonzero(ranked_corridor_v065) + 1
                best_positive_rank_v065 = int(positive_positions_v065[0])
                precision_at_positive_v065 = np.cumsum(ranked_corridor_v065)[positive_positions_v065 - 1] / positive_positions_v065
                average_precision_v065 = float(np.mean(precision_at_positive_v065))
                mrr_v065 = float(1.0 / best_positive_rank_v065)
                positive_recall_v065 = {
                    int(k): float(np.count_nonzero(ranked_corridor_v065[: min(int(k), len(ranked_corridor_v065))]) / corridor_total_v065)
                    for k in (128, 256, 512)
                }
                k_ndcg_v065 = min(512, len(ranked_corridor_v065))
                gains_v065 = ranked_corridor_v065[:k_ndcg_v065].astype(np.float64)
                discounts_v065 = 1.0 / np.log2(np.arange(2, k_ndcg_v065 + 2, dtype=np.float64))
                dcg_v065 = float(np.sum(gains_v065 * discounts_v065))
                ideal_count_v065 = min(corridor_total_v065, k_ndcg_v065)
                idcg_v065 = float(np.sum(discounts_v065[:ideal_count_v065]))
                ndcg512_v065 = float(dcg_v065 / idcg_v065) if idcg_v065 > 0 else None
            else:
                best_positive_rank_v065 = None
                positive_recall_v065 = {128: None, 256: None, 512: None}
                average_precision_v065 = None; mrr_v065 = None; ndcg512_v065 = None
            if layer_unique > 1 and len(np.unique(advantage_v065)) > 1:
                true_order_v065 = np.argsort(-advantage_v065, kind="stable")
                true_rank_v065 = np.empty(layer_unique, dtype=np.float64)
                true_rank_v065[true_order_v065] = np.arange(layer_unique, dtype=np.float64)
                pred_rank_v065 = learned_rank_v065.astype(np.float64) - 1.0
                advantage_rank_corr_v065 = float(np.corrcoef(true_rank_v065, pred_rank_v065)[0, 1])
            else:
                advantage_rank_corr_v065 = None

            if v065_ranker_audit_enabled and corridor_layer is not None:
                target_rows_v065: list[dict] = []; seen_target_v065: set[int] = set()
                for corridor_record in corridor_layer.get("records", []):
                    if int(corridor_record["neighbor_distance"]) != max(0, int(corridor_record["source_distance"]) - 1):
                        continue
                    candidate = layer_index_by_key.get(corridor_record["_key"])
                    if candidate is None:
                        continue
                    candidate = int(candidate)
                    if candidate in seen_target_v065:
                        continue
                    seen_target_v065.add(candidate)
                    target_rows_v065.append({
                        "candidate_index": candidate,
                        "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                        "source_distance": int(corridor_record["source_distance"]),
                        "neighbor_distance": int(corridor_record["neighbor_distance"]),
                        "true_progress": int(progress_v065[candidate]),
                        "true_advantage": float(advantage_v065[candidate]),
                        "v065_rank": int(learned_rank_v065[candidate]),
                        "v065_score": float(v065_candidate_scores[candidate]),
                        "predicted_advantage": float(v065_candidate_score_diag["predicted_advantage"][candidate]),
                        "baseline_neural_rank": int(candidate_neural_rank_v065[candidate]),
                    })
                    if len(target_rows_v065) >= int(config.observable_corridor_max_records_per_depth):
                        break
                requested_topk_v065 = int(config.v065_ranker_control_topk); controls_v065 = {}
                tail_mask_v065 = corridor_mask_v065 & (candidate_neural_rank_v065 > 1000)
                tail_total_v065 = int(np.count_nonzero(tail_mask_v065))
                for k in (128, 256, 512):
                    if k > requested_topk_v065:
                        continue
                    chosen = learned_order_v065[: min(k, len(learned_order_v065))]
                    corridor_count = int(np.count_nonzero(corridor_mask_v065[chosen])); tail_recovered = int(np.count_nonzero(tail_mask_v065[chosen]))
                    controls_v065[f"top{k}"] = {
                        "selected_count": int(len(chosen)), "corridor_positive_count": corridor_count,
                        "tail_corridor_total": tail_total_v065, "tail_corridor_recovered": tail_recovered,
                        "tail_corridor_recall": float(tail_recovered / tail_total_v065) if tail_total_v065 else None,
                        "max_true_progress": int(np.max(progress_v065[chosen])) if len(chosen) else None,
                        "mean_true_advantage": float(np.mean(advantage_v065[chosen])) if len(chosen) else None,
                    }
                v065_ranker_audit_layers.append({
                    "depth": int(depth), "generated_candidate_count": int(layer_unique),
                    "global_min_source_distance": int(dmin_v065),
                    "positive_progress_count": int(np.count_nonzero(progress_v065 > 0)),
                    "best_positive_rank": best_positive_rank_v065,
                    "positive_recall_at128": positive_recall_v065[128],
                    "positive_recall_at256": positive_recall_v065[256],
                    "positive_recall_at512": positive_recall_v065[512],
                    "unique_progress_levels": int(len(np.unique(progress_v065))),
                    "advantage_rank_correlation": advantage_rank_corr_v065,
                    "corridor_average_precision": average_precision_v065, "corridor_mrr": mrr_v065,
                    "corridor_ndcg_at512": ndcg512_v065, "target_count": int(len(target_rows_v065)),
                    "records": target_rows_v065, "control_topk": controls_v065,
                    "ranker_sha256": str(config.v065_ranker_model_sha256),
                })

            if v065_mining_audit_enabled:
                mined_idx_v065, mining_diag_v065 = mined_advantage_indices(
                    progress=progress_v065, predicted_score=v065_candidate_scores,
                    neural_rank=candidate_neural_rank_v065, max_count=int(config.v065_mining_max_candidates_per_depth),
                )
                mining_records_v065: list[dict] = []
                for candidate in mined_idx_v065.tolist():
                    candidate = int(candidate)
                    mining_records_v065.append({
                        "candidate_index": candidate, "progress": int(progress_v065[candidate]),
                        "advantage": float(advantage_v065[candidate]),
                        "candidate_distance": int(candidate_distance_v065[candidate]),
                        "global_min_source_distance": int(dmin_v065),
                        "candidate_neural_rank": int(candidate_neural_rank_v065[candidate]),
                        "candidate_cheap_rank": int(candidate_cheap_rank_v065[candidate]),
                        "stage1_score": float(v065_candidate_scores[candidate]),
                        "predicted_advantage": float(v065_candidate_score_diag["predicted_advantage"][candidate]),
                        "feature_vector": [float(x) for x in v065_feature_matrix[candidate]],
                    })
                v065_mining_dataset_layers.append({
                    "depth": int(depth), "generated_candidate_count": int(layer_unique),
                    "source_count": int(len(source_trees)), "exact_budget": int(config.layer_exact_budgets[layer_index]),
                    "global_min_source_distance": int(dmin_v065),
                    "positive_progress_count": int(np.count_nonzero(progress_v065 > 0)),
                    "unique_progress_levels": int(len(np.unique(progress_v065))),
                    "mining": mining_diag_v065, "state_context": [float(x) for x in v065_state_context],
                    "records": mining_records_v065,
                })

        if exact_capacity_enabled and truth_arr is not None:
            d1_candidates = [
                int(index) for index in range(layer_unique)
                if parent_distance(trees[index], truth_arr) == 1
            ]
            d1_candidates = d1_candidates[: int(
                config.exact_capacity_max_records_per_depth
            )]
            metadata, rank_banded_unique_count = _exact_full_order_target_metadata(
                parent_sources,
                child_nodes,
                cheap_scores,
                source_trees,
                source_archive_ranks,
                exact_context.selected_children,
                set(d1_candidates),
                provenance_table=provenance_table,
            )
            coverage_metadata = _exact_coverage_packet_target_metadata(
                parent_sources,
                child_nodes,
                cheap_scores,
                source_archive_ranks,
                exact_context.selected_children,
                set(d1_candidates),
                selected_child_rank_cutoffs=(
                    config.selected_child_rank_cutoffs
                ),
                local_topk=config.exact_group_round_robin_local_topk,
                band_round_robin=config.exact_packet_band_round_robin,
                geometric_shoulder_radius=(
                    config.exact_packet_geometric_shoulder_radius
                ),
                legacy_adaptive_interleave=(
                    config.exact_packet_legacy_adaptive_interleave
                ),
                provenance_table=provenance_table,
            )
            exact_label_by_index_for_audit = {
                int(global_index): str(exact_sources[local_index])
                for local_index, global_index in enumerate(exact_indices)
            }
            records: list[dict] = []
            for candidate in d1_candidates:
                routes = exact_context.provenance_selected_child_ranks.get(
                    candidate, []
                )
                selected_ranks = [int(value) for value in routes if value is not None]
                item = dict(metadata.get(candidate, {}))
                item.update(coverage_metadata.get(candidate, {}))
                selected_reserve = (
                    exact_context.reserve_metadata_by_candidate.get(candidate)
                )
                if selected_reserve is not None:
                    item.update({
                        "coverage_reserve_selected": True,
                        "coverage_reserve_selected_pool_rank": int(
                            selected_reserve["reserve_pool_rank"]
                        ),
                    })
                else:
                    item["coverage_reserve_selected"] = False
                    item["coverage_reserve_selected_pool_rank"] = None
                minimum_budget = item.get("minimum_exact_budget")
                current_budget = int(config.layer_exact_budgets[layer_index])
                item.update({
                    "tree_key_hex": compact_tree_key(trees[candidate]).hex(),
                    "candidate_index": int(candidate),
                    "depth": int(depth),
                    "global_cheap_rank": int(
                        _failure_triage_rank(cheap_scores, candidate)
                    ),
                    "global_neural_rank": int(
                        _failure_triage_rank(neural_scores, candidate)
                    ),
                    "current_exact_budget": int(current_budget),
                    "current_exact_selected": bool(
                        candidate in exact_label_by_index_for_audit
                    ),
                    "current_exact_selection_source": (
                        exact_label_by_index_for_audit.get(candidate)
                    ),
                    "selected_child_eligible_route_count": int(
                        len(selected_ranks)
                    ),
                    "minimum_selected_child_rank": (
                        min(selected_ranks) if selected_ranks else None
                    ),
                    "additional_exact_budget_needed": (
                        None if minimum_budget is None
                        else max(0, int(minimum_budget) - current_budget)
                    ),
                })
                records.append(item)
            exact_capacity_layers.append({
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "current_exact_budget": int(
                    config.layer_exact_budgets[layer_index]
                ),
                "rank_banded_unique_candidate_count": int(
                    rank_banded_unique_count
                ),
                "distance_one_generated_count": int(len(d1_candidates)),
                "records_truncated": bool(
                    d1_generated_layer > len(d1_candidates)
                ),
                "records": records,
            })

        if triage_layer is not None and triage_layer["records"]:
            wanted_indices = {
                int(record["_candidate_index"])
                for record in triage_layer["records"]
            }
            provenance_rows: dict[int, list[int]] = {
                index: [] for index in wanted_indices
            }
            for row_index, candidate_index in enumerate(
                provenance_table.candidate_indices
            ):
                candidate = int(candidate_index)
                if candidate in provenance_rows:
                    provenance_rows[candidate].append(int(row_index))
            exact_label_by_index = {
                int(global_index): str(exact_sources[local_index])
                for local_index, global_index in enumerate(exact_indices)
            }
            exact_budget = int(config.layer_exact_budgets[layer_index])
            for record in triage_layer["records"]:
                candidate = int(record["_candidate_index"])
                record["neural_score"] = float(neural_scores[candidate])
                record["containment_score"] = float(containment_scores[candidate])
                record["cheap_score"] = float(cheap_scores[candidate])
                record["global_cheap_rank"] = _failure_triage_rank(
                    cheap_scores, candidate
                )
                record["global_neural_rank"] = _failure_triage_rank(
                    neural_scores, candidate
                )
                routes: list[dict] = []
                selected_ranks: list[int] = []
                source_ranks_for_candidate: list[int] = []
                selected_group_local_neural_ranks: list[int] = []
                selected_group_local_cheap_ranks: list[int] = []
                for row_index in provenance_rows.get(candidate, []):
                    parent_index = int(provenance_table.parent_sources[row_index])
                    child_node = int(provenance_table.child_nodes[row_index])
                    selected_rank = exact_context.selected_child_rank_by_group.get(
                        (parent_index, child_node)
                    )
                    if selected_rank is not None:
                        selected_ranks.append(int(selected_rank))
                        group_rows = np.flatnonzero(
                            (provenance_table.parent_sources == int(parent_index))
                            & (provenance_table.child_nodes == int(child_node))
                        )
                        group_candidates = np.unique(
                            provenance_table.candidate_indices[group_rows]
                        ).astype(np.int64, copy=False)
                        if len(group_candidates):
                            target_neural = float(neural_scores[candidate])
                            target_cheap = float(cheap_scores[candidate])
                            selected_group_local_neural_ranks.append(
                                1 + int(np.sum(
                                    (neural_scores[group_candidates] > target_neural)
                                    | (
                                        (neural_scores[group_candidates] == target_neural)
                                        & (group_candidates < candidate)
                                    )
                                ))
                            )
                            selected_group_local_cheap_ranks.append(
                                1 + int(np.sum(
                                    (cheap_scores[group_candidates] > target_cheap)
                                    | (
                                        (cheap_scores[group_candidates] == target_cheap)
                                        & (group_candidates < candidate)
                                    )
                                ))
                            )
                    archive_rank = int(source_archive_ranks[parent_index])
                    source_ranks_for_candidate.append(archive_rank)
                    routes.append({
                        "source_parent_index": parent_index,
                        "source_archive_rank": archive_rank,
                        "child": child_node,
                        "selected_child_rank": (
                            None if selected_rank is None else int(selected_rank)
                        ),
                        "old_parent": int(
                            provenance_table.old_parents[row_index]
                        ),
                        "new_parent": int(
                            provenance_table.new_parents[row_index]
                        ),
                    })
                record["provenance_count"] = int(len(routes))
                parent_local_neural_ranks: list[int] = []
                parent_local_cheap_ranks: list[int] = []
                for parent_index in sorted({
                    int(route["source_parent_index"]) for route in routes
                }):
                    member_rows = np.flatnonzero(
                        provenance_table.parent_sources == int(parent_index)
                    )
                    member_candidates = np.unique(
                        provenance_table.candidate_indices[member_rows]
                    ).astype(np.int64, copy=False)
                    target_neural = float(neural_scores[candidate])
                    target_cheap = float(cheap_scores[candidate])
                    parent_local_neural_ranks.append(
                        1 + int(np.sum(
                            (neural_scores[member_candidates] > target_neural)
                            | (
                                (neural_scores[member_candidates] == target_neural)
                                & (member_candidates < candidate)
                            )
                        ))
                    )
                    parent_local_cheap_ranks.append(
                        1 + int(np.sum(
                            (cheap_scores[member_candidates] > target_cheap)
                            | (
                                (cheap_scores[member_candidates] == target_cheap)
                                & (member_candidates < candidate)
                            )
                        ))
                    )
                record["minimum_parent_local_neural_rank"] = (
                    min(parent_local_neural_ranks)
                    if parent_local_neural_ranks else None
                )
                record["minimum_parent_local_cheap_rank"] = (
                    min(parent_local_cheap_ranks)
                    if parent_local_cheap_ranks else None
                )
                record["minimum_source_archive_rank"] = (
                    min(source_ranks_for_candidate)
                    if source_ranks_for_candidate else None
                )
                record["minimum_selected_child_rank"] = (
                    min(selected_ranks) if selected_ranks else None
                )
                record["selected_child_eligible_route_count"] = int(
                    len(selected_ranks)
                )
                record["minimum_selected_group_local_neural_rank"] = (
                    min(selected_group_local_neural_ranks)
                    if selected_group_local_neural_ranks else None
                )
                record["minimum_selected_group_local_cheap_rank"] = (
                    min(selected_group_local_cheap_ranks)
                    if selected_group_local_cheap_ranks else None
                )
                record["provenance_routes"] = routes
                record["exact_budget"] = exact_budget
                record["exact_selected"] = candidate in exact_label_by_index
                record["exact_selection_source"] = exact_label_by_index.get(candidate)
                if candidate in exact_label_by_index:
                    record["exact_rejection_reason"] = None
                elif exact_budget == 0:
                    record["exact_rejection_reason"] = "terminal_layer_zero_exact"
                elif selected_ranks:
                    record["exact_rejection_reason"] = (
                        "selected_child_route_not_reached_before_exact_budget"
                    )
                else:
                    record["exact_rejection_reason"] = (
                        "no_selected_child_route_and_global_fill_budget_exhausted"
                    )

        next_records: list[dict] = []
        next_keys: set[bytes] = set()
        frontier_context: _FrontierSelectionContext | None = None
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
            global_to_exact = np.full(layer_unique, -1, dtype=np.int64)
            global_to_exact[exact_array] = np.arange(len(exact_array), dtype=np.int64)
            exact_candidate_for_event = global_to_exact[provenance_table.candidate_indices]
            event_mask = exact_candidate_for_event >= 0
            exact_provenance = CandidateProvenanceTable(
                candidate_indices=exact_candidate_for_event[event_mask],
                parent_sources=provenance_table.parent_sources[event_mask],
                child_nodes=provenance_table.child_nodes[event_mask],
                old_parents=provenance_table.old_parents[event_mask],
                new_parents=provenance_table.new_parents[event_mask],
            )
            # Primary arrays are retained only for backward-compatible function
            # arguments; all decisions use exact_provenance.
            first_rows = np.full(len(exact_indices), -1, dtype=np.int64)
            for row, candidate in enumerate(exact_provenance.candidate_indices):
                if first_rows[int(candidate)] < 0:
                    first_rows[int(candidate)] = int(row)
            exact_parent_sources = exact_provenance.parent_sources[first_rows]
            exact_child_nodes = exact_provenance.child_nodes[first_rows]
            exact_neural = neural_scores[exact_array]
            exact_containment = containment_scores[exact_array]
            if failure_triage_enabled:
                no_provenance_local_audit = (
                    _no_provenance_frontier_hypothetical_ranks(
                        exact_provenance,
                        exact_sources,
                        source_archive_ranks,
                        isa_scores,
                        exact_context.selected_children,
                        archive_rank_cutoffs=config.selected_child_rank_cutoffs,
                    )
                )
                for local_candidate, metadata in no_provenance_local_audit.items():
                    global_candidate = int(exact_indices[int(local_candidate)])
                    no_provenance_frontier_audit_by_key[
                        compact_tree_key(trees[global_candidate])
                    ] = dict(metadata)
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
            selected_local, selected_labels, frontier_diag, frontier_context = (
                _select_selected_child_frontier_indices_with_context(
                    exact_parent_sources,
                    exact_child_nodes,
                    exact_sources,
                    source_archive_ranks,
                    isa_scores,
                    width=min(frontier_width_requested, len(exact_indices)),
                    rank_cutoffs=config.child_frontier_rank_cutoffs,
                    local_topk=config.child_frontier_local_topk,
                    provenance_table=exact_provenance,
                    selected_children=exact_context.selected_children,
                    include_source_parent_champions=config.source_parent_champion,
                    reserve_source_parent_champions=config.reserve_source_parent_champions,
                    reserve_selected_group_champions=config.reserve_selected_group_champions,
                    adaptive_near_tie_rescue=config.adaptive_near_tie_rescue,
                    near_tie_cross_provenance_union=(
                        config.near_tie_cross_provenance_union
                    ),
                    near_tie_max_local_rank=config.near_tie_max_local_rank,
                    near_tie_max_source_parent_rank=config.near_tie_max_source_parent_rank,
                    near_tie_score_gap=config.near_tie_score_gap,
                    near_tie_min_provenance=config.near_tie_min_provenance,
                    near_tie_max_candidates=config.near_tie_max_candidates,
                    structural_pool_audit=config.structural_pool_audit,
                    incremental_structural_pool_audit=(
                        config.incremental_structural_pool_audit
                    ),
                    incremental_structural_rescue=(
                        config.incremental_structural_rescue
                    ),
                    parent_beam_incremental_rescue_cap=(
                        config.parent_beam_incremental_rescue_cap
                    ),
                    global_structural_incremental_rescue_cap=(
                        config.global_structural_incremental_rescue_cap
                    ),
                    structural_archive_rank_cutoffs=(
                        config.selected_child_rank_cutoffs
                    ),
                    parent_beam_max_source_parent_rank=config.parent_beam_max_source_parent_rank,
                    parent_beam_max_local_rank=config.parent_beam_max_local_rank,
                    parent_beam_min_provenance=config.parent_beam_min_provenance,
                    global_structural_max_global_rank=config.global_structural_max_global_rank,
                    global_structural_max_source_parent_rank=config.global_structural_max_source_parent_rank,
                    global_structural_max_local_rank=config.global_structural_max_local_rank,
                    global_structural_min_provenance=config.global_structural_min_provenance,
                    post_rescue_adaptive_near_tie_spillover_slots=(
                        config.post_rescue_adaptive_near_tie_spillover_slots
                    ),
                    exact_packet_frontier_slots=(
                        config.exact_packet_frontier_slots
                    ),
                    exact_reserve_metadata_by_candidate={
                        int(local_index): dict(metadata)
                        for local_index, global_index in enumerate(exact_indices)
                        if (
                            metadata := exact_context.reserve_metadata_by_candidate.get(
                                int(global_index)
                            )
                        ) is not None
                    },
                    # Substitution is a terminal handoff, not a general
                    # frontier rewrite. Earlier closure frontiers may contain
                    # the bridge sources needed by already-solved Case 48.
                    # Restrict replacement to the final expandable layer, so
                    # it carries packet candidates into the terminal generation
                    # step without perturbing earlier search trajectories.
                    allow_exact_packet_substitution=(
                        layer_index == config.max_search_depth - 2
                    ),
                    exact_packet_legacy_adaptive_interleave=(
                        config.exact_packet_legacy_adaptive_interleave
                    ),
                    exact_packet_early_adaptive_substitution=(
                        dev_early_adaptive_substitution
                    ),
                    exact_packet_latent_same_group_all_streams=(
                        dev_latent_same_group_all_streams
                    ),
                    post_rescue_observable_proxy_slots=(
                        config.post_rescue_observable_proxy_slots
                    ),
                    observable_proxy_frontier_slots=(
                        config.observable_proxy_frontier_slots
                    ),
                    observable_proxy_min_local_rank=(
                        config.observable_proxy_min_local_rank
                    ),
                    observable_proxy_max_local_rank=(
                        config.observable_proxy_max_local_rank
                    ),
                    observable_proxy_min_source_parent_rank=(
                        config.observable_proxy_min_source_parent_rank
                    ),
                    observable_proxy_max_source_parent_rank=(
                        config.observable_proxy_max_source_parent_rank
                    ),
                    observable_proxy_max_selected_child_rank=(
                        config.observable_proxy_max_selected_child_rank
                    ),
                    observable_proxy_max_score_gap=(
                        config.observable_proxy_max_score_gap
                    ),
                    observable_proxy_min_provenance=(
                        config.observable_proxy_min_provenance
                    ),
                    observable_proxy_min_exact_global_rank=(
                        config.observable_proxy_min_exact_global_rank
                    ),
                )
            )

            for local_index, global_index in enumerate(exact_indices):
                key = compact_tree_key(trees[global_index])
                provenance_count_by_key[key] = (
                    frontier_context.provenance_count_by_candidate.get(local_index, 0)
                )
                provenance_source_archive_ranks_by_key[key] = (
                    frontier_context.provenance_source_archive_ranks_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_selected_child_ranks_by_key[key] = (
                    frontier_context.provenance_selected_child_ranks_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_same_child_exact_ranks_by_key[key] = (
                    frontier_context.provenance_same_child_exact_ranks_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_source_parent_exact_ranks_by_key[key] = (
                    frontier_context.provenance_source_parent_exact_ranks_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_moved_child_exact_ranks_by_key[key] = (
                    frontier_context.provenance_moved_child_exact_ranks_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_source_parent_score_gaps_by_key[key] = (
                    frontier_context.provenance_source_parent_score_gaps_by_candidate.get(
                        local_index, []
                    )
                )
                provenance_parent_child_score_gaps_by_key[key] = (
                    frontier_context.provenance_parent_child_score_gaps_by_candidate.get(
                        local_index, []
                    )
                )
                global_rank = frontier_context.exact_global_rank_by_candidate.get(local_index)
                if global_rank is not None:
                    exact_global_rank_by_key[key] = int(global_rank)
                protection_eligible_by_key[key] = bool(
                    frontier_context.protection_eligible_by_candidate.get(
                        local_index, False
                    )
                )
                frontier_rejection_reason_by_key[key] = (
                    frontier_context.frontier_rejection_reason_by_candidate.get(local_index)
                )
                prebudget_rank = frontier_context.prebudget_frontier_rank_by_candidate.get(
                    local_index
                )
                if prebudget_rank is not None:
                    frontier_prebudget_rank_by_key[key] = int(prebudget_rank)
                    frontier_prebudget_source_by_key[key] = str(
                        frontier_context.prebudget_frontier_source_by_candidate[local_index]
                    )
                handoff_pool_rank = (
                    frontier_context.exact_packet_handoff_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if handoff_pool_rank is not None:
                    exact_packet_handoff_pool_rank_by_key[key] = int(
                        handoff_pool_rank
                    )
                handoff_stream_rank = (
                    frontier_context.exact_packet_handoff_stream_rank_by_candidate.get(
                        local_index
                    )
                )
                if handoff_stream_rank is not None:
                    exact_packet_handoff_stream_rank_by_key[key] = int(
                        handoff_stream_rank
                    )
                handoff_stream = (
                    frontier_context.exact_packet_handoff_stream_by_candidate.get(
                        local_index
                    )
                )
                if handoff_stream is not None:
                    exact_packet_handoff_stream_by_key[key] = str(handoff_stream)
                handoff_status = (
                    frontier_context.exact_packet_handoff_status_by_candidate.get(
                        local_index
                    )
                )
                if handoff_status is not None:
                    exact_packet_handoff_status_by_key[key] = str(handoff_status)
                prior_handoff_stream = (
                    frontier_context.
                    exact_packet_handoff_prior_same_parent_stream_by_candidate.get(
                        local_index
                    )
                )
                if prior_handoff_stream is not None:
                    exact_packet_handoff_prior_same_parent_stream_by_key[key] = str(
                        prior_handoff_stream
                    )
                prior_handoff_candidate = (
                    frontier_context.
                    exact_packet_handoff_prior_same_parent_candidate_by_candidate.get(
                        local_index
                    )
                )
                if prior_handoff_candidate is not None:
                    exact_packet_handoff_prior_same_parent_candidate_by_key[key] = int(
                        prior_handoff_candidate
                    )
                same_ranks = provenance_same_child_exact_ranks_by_key[key]
                if same_ranks:
                    same_child_exact_rank_by_key[key] = int(min(same_ranks))
                protected = frontier_context.protected_by_any_provenance_by_candidate.get(
                    local_index, False
                )
                protected_by_any_provenance_by_key[key] = bool(protected)
                trigger = frontier_context.protection_trigger_by_candidate.get(local_index)
                if trigger is not None:
                    protection_trigger_source_rank_by_key[key] = int(trigger[0])
                    protection_trigger_child_by_key[key] = int(trigger[1])
                    protection_trigger_local_rank_by_key[key] = int(trigger[2])
                champion_sources = (
                    frontier_context.source_parent_champion_sources_by_candidate.get(
                        local_index, []
                    )
                )
                if champion_sources:
                    source_parent_champion_sources_by_key[key] = champion_sources
                near_tie_evidence_item = (
                    frontier_context.near_tie_evidence_by_candidate.get(local_index)
                )
                if near_tie_evidence_item is not None:
                    near_tie_evidence_mode_by_key[key] = str(
                        near_tie_evidence_item.mode
                    )
                    near_tie_local_rank_by_key[key] = int(
                        near_tie_evidence_item.local_rank
                    )
                    near_tie_source_parent_rank_by_key[key] = int(
                        near_tie_evidence_item.source_parent_rank
                    )
                    near_tie_score_gap_by_key[key] = float(
                        near_tie_evidence_item.score_gap
                    )
                    near_tie_local_rank_source_archive_rank_by_key[key] = int(
                        near_tie_evidence_item.local_rank_source_archive_rank
                    )
                    near_tie_parent_rank_source_archive_rank_by_key[key] = int(
                        near_tie_evidence_item.source_parent_rank_source_archive_rank
                    )
                    near_tie_score_gap_source_archive_rank_by_key[key] = int(
                        near_tie_evidence_item.score_gap_source_archive_rank
                    )
                observable_proxy_eligible_by_key[key] = bool(
                    frontier_context.observable_proxy_eligible_by_candidate.get(
                        local_index, False
                    )
                )
                proxy_rank = (
                    frontier_context.observable_proxy_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if proxy_rank is not None:
                    observable_proxy_pool_rank_by_key[key] = int(proxy_rank)
                stratum_rank = (
                    frontier_context.observable_proxy_stratum_rank_by_candidate.get(
                        local_index
                    )
                )
                if stratum_rank is not None:
                    observable_proxy_stratum_rank_by_key[key] = int(stratum_rank)
                spread_rank = (
                    frontier_context.observable_proxy_spread_rank_by_candidate.get(
                        local_index
                    )
                )
                if spread_rank is not None:
                    observable_proxy_spread_rank_by_key[key] = int(spread_rank)
                observable_proxy_selected_by_key[key] = bool(
                    frontier_context.observable_proxy_selected_by_candidate.get(
                        local_index, False
                    )
                )
                parent_beam_eligible_by_key[key] = bool(
                    frontier_context.parent_beam_eligible_by_candidate.get(local_index, False)
                )
                parent_beam_rejection_reason_by_key[key] = (
                    frontier_context.parent_beam_rejection_reason_by_candidate.get(local_index)
                )
                pool_rank = frontier_context.parent_beam_pool_rank_by_candidate.get(local_index)
                if pool_rank is not None:
                    parent_beam_pool_rank_by_key[key] = int(pool_rank)
                incremental_rank = (
                    frontier_context.parent_beam_incremental_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if incremental_rank is not None:
                    parent_beam_incremental_pool_rank_by_key[key] = int(
                        incremental_rank
                    )
                stratum_key = frontier_context.parent_beam_stratum_key_by_candidate.get(
                    local_index
                )
                if stratum_key is not None:
                    parent_beam_stratum_key_by_key[key] = str(stratum_key)
                stratum_count = (
                    frontier_context.parent_beam_stratum_candidate_count_by_candidate.get(
                        local_index
                    )
                )
                if stratum_count is not None:
                    parent_beam_stratum_candidate_count_by_key[key] = int(
                        stratum_count
                    )
                stratum_rank = (
                    frontier_context.parent_beam_stratum_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if stratum_rank is not None:
                    parent_beam_stratum_pool_rank_by_key[key] = int(stratum_rank)
                incremental_stratum_count = (
                    frontier_context.parent_beam_incremental_stratum_candidate_count_by_candidate.get(
                        local_index
                    )
                )
                if incremental_stratum_count is not None:
                    parent_beam_incremental_stratum_candidate_count_by_key[key] = int(
                        incremental_stratum_count
                    )
                incremental_stratum_rank = (
                    frontier_context.parent_beam_incremental_stratum_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if incremental_stratum_rank is not None:
                    parent_beam_incremental_stratum_pool_rank_by_key[key] = int(
                        incremental_stratum_rank
                    )
                structural_item = frontier_context.parent_beam_evidence_by_candidate.get(local_index)
                if structural_item is not None:
                    parent_beam_min_source_parent_rank_by_key[key] = int(structural_item.min_source_parent_rank)
                    parent_beam_min_local_rank_by_key[key] = int(structural_item.min_local_rank)
                    parent_beam_parent_rank_source_archive_rank_by_key[key] = int(structural_item.min_source_parent_rank_source_archive_rank)
                    parent_beam_local_rank_source_archive_rank_by_key[key] = int(structural_item.min_local_rank_source_archive_rank)
                    if structural_item.min_source_parent_rank_source_selected_child_rank is not None:
                        parent_beam_parent_rank_source_selected_child_rank_by_key[key] = int(
                            structural_item.min_source_parent_rank_source_selected_child_rank
                        )
                    if structural_item.min_local_rank_source_selected_child_rank is not None:
                        parent_beam_local_rank_source_selected_child_rank_by_key[key] = int(
                            structural_item.min_local_rank_source_selected_child_rank
                        )
                    parent_beam_parent_rank_source_child_by_key[key] = int(
                        structural_item.min_source_parent_rank_source_child
                    )
                    parent_beam_local_rank_source_child_by_key[key] = int(
                        structural_item.min_local_rank_source_child
                    )

                global_structural_eligible_by_key[key] = bool(
                    frontier_context.global_structural_eligible_by_candidate.get(local_index, False)
                )
                global_structural_rejection_reason_by_key[key] = (
                    frontier_context.global_structural_rejection_reason_by_candidate.get(local_index)
                )
                pool_rank = frontier_context.global_structural_pool_rank_by_candidate.get(local_index)
                if pool_rank is not None:
                    global_structural_pool_rank_by_key[key] = int(pool_rank)
                incremental_rank = (
                    frontier_context.global_structural_incremental_pool_rank_by_candidate.get(
                        local_index
                    )
                )
                if incremental_rank is not None:
                    global_structural_incremental_pool_rank_by_key[key] = int(
                        incremental_rank
                    )
                if structural_item is not None:
                    global_structural_min_source_parent_rank_by_key[key] = int(structural_item.min_source_parent_rank)
                    global_structural_min_local_rank_by_key[key] = int(structural_item.min_local_rank)
                    global_structural_parent_rank_source_archive_rank_by_key[key] = int(structural_item.min_source_parent_rank_source_archive_rank)
                    global_structural_local_rank_source_archive_rank_by_key[key] = int(structural_item.min_local_rank_source_archive_rank)

            ordered_records: list[dict] = []
            for local_index, label in zip(selected_local, selected_labels):
                global_index = int(exact_indices[local_index])
                parent_index, child, old_parent, new_parent = (
                    frontier_context.selected_provenance_by_candidate[int(local_index)]
                )
                tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                ordered_records.append({
                    "tree": tree,
                    "source": str(label),
                    "score": float(frontier_scores[local_index]),
                    "degree": reattachment_degree(tree),
                    "child": int(child),
                    "old_parent": int(old_parent),
                    "new_parent": int(new_parent),
                    "parent_source_index": int(parent_index),
                    "root_archive_rank": int(source_archive_ranks[parent_index]),
                })
            next_budget = int(config.layer_generated_budgets[layer_index + 1])
            baseline_next_records, baseline_budget_diag = _budget_records_in_order(
                ordered_records,
                max_width=frontier_width_requested,
                attempt_budget=next_budget,
            )

            layer_frontier_isa_requested = 0
            layer_frontier_cheap_requested = 0
            layer_frontier_isa_effective = 0
            layer_frontier_cheap_effective = 0
            rescue_records: list[dict] = []
            if (
                bool(config.layer_rescue_enabled)
                and layer_index < config.max_search_depth - 1
                and exact_indices
            ):
                layer_frontier_isa_requested = _layer_rescue_slot(
                    config.layer_frontier_isa_rescue_slots, layer_index
                )
                layer_frontier_cheap_requested = _layer_rescue_slot(
                    config.layer_frontier_cheap_rescue_slots, layer_index
                )
                baseline_keys = {
                    compact_tree_key(record["tree"])
                    for record in baseline_next_records
                }
                unselected_local = [
                    int(local_index)
                    for local_index, global_index in enumerate(exact_indices)
                    if compact_tree_key(trees[int(global_index)]) not in baseline_keys
                ]
                isa_outsiders = sorted(
                    unselected_local,
                    key=lambda local_index: (
                        -float(isa_scores[int(local_index)]),
                        int(local_index),
                    ),
                )
                cheap_outsiders = sorted(
                    unselected_local,
                    key=lambda local_index: (
                        -float(
                            cheap_scores[
                                int(exact_indices[int(local_index)])
                            ]
                        ),
                        int(local_index),
                    ),
                )
                rescue_local: list[tuple[int, str]] = []
                rescue_seen: set[int] = set()

                for local_index in isa_outsiders[:layer_frontier_isa_requested]:
                    local_index = int(local_index)
                    if local_index in rescue_seen:
                        continue
                    rescue_seen.add(local_index)
                    rescue_local.append((local_index, "layer_isa_rescue"))
                    layer_frontier_isa_effective += 1

                for local_index in cheap_outsiders:
                    if layer_frontier_cheap_effective >= layer_frontier_cheap_requested:
                        break
                    local_index = int(local_index)
                    if local_index in rescue_seen:
                        continue
                    rescue_seen.add(local_index)
                    rescue_local.append((local_index, "layer_cheap_rescue"))
                    layer_frontier_cheap_effective += 1

                for local_index, label in rescue_local:
                    global_index = int(exact_indices[int(local_index)])
                    row = int(first_rows[int(local_index)])
                    if row < 0:
                        raise RuntimeError(
                            "layer rescue exact candidate missing provenance"
                        )
                    parent_index = int(exact_provenance.parent_sources[row])
                    child = int(exact_provenance.child_nodes[row])
                    old_parent = int(exact_provenance.old_parents[row])
                    new_parent = int(exact_provenance.new_parents[row])
                    tree = np.asarray(trees[global_index], dtype=np.int64).copy()
                    rescue_records.append({
                        "tree": tree,
                        "source": str(label),
                        "score": float(frontier_scores[int(local_index)]),
                        "degree": reattachment_degree(tree),
                        "child": child,
                        "old_parent": old_parent,
                        "new_parent": new_parent,
                        "parent_source_index": parent_index,
                        "root_archive_rank": int(
                            source_archive_ranks[parent_index]
                        ),
                    })

            if rescue_records:
                next_records, budget_diag = _budget_records_in_order(
                    rescue_records + baseline_next_records,
                    max_width=frontier_width_requested,
                    attempt_budget=next_budget,
                )
            else:
                next_records = baseline_next_records
                budget_diag = baseline_budget_diag

            frontier_diag["layer_rescue_enabled"] = bool(
                config.layer_rescue_enabled
                and layer_index < config.max_search_depth - 1
            )
            frontier_diag["layer_frontier_isa_rescue_slots_requested"] = int(
                layer_frontier_isa_requested
            )
            frontier_diag["layer_frontier_isa_rescue_slots_effective"] = int(
                layer_frontier_isa_effective
            )
            frontier_diag["layer_frontier_cheap_rescue_slots_requested"] = int(
                layer_frontier_cheap_requested
            )
            frontier_diag["layer_frontier_cheap_rescue_slots_effective"] = int(
                layer_frontier_cheap_effective
            )
            frontier_diag["layer_rescue_candidate_count"] = int(
                len(rescue_records)
            )
            frontier_diag["layer_rescue_selected_count"] = int(sum(
                str(record.get("source", "")).startswith("layer_")
                for record in next_records
            ))
            next_keys = {compact_tree_key(record["tree"]) for record in next_records}

            local_key_by_candidate = {
                int(local_index): compact_tree_key(trees[int(global_index)])
                for local_index, global_index in enumerate(exact_indices)
            }
            parent_postbudget_candidates = [
                candidate
                for candidate in frontier_context.parent_beam_candidate_order
                if local_key_by_candidate[int(candidate)] not in next_keys
            ]
            global_postbudget_candidates = [
                candidate
                for candidate in frontier_context.global_structural_candidate_order
                if local_key_by_candidate[int(candidate)] not in next_keys
            ]
            for rank, candidate in enumerate(parent_postbudget_candidates, start=1):
                key = local_key_by_candidate[int(candidate)]
                parent_beam_postbudget_incremental_pool_rank_by_key[key] = int(rank)
            for rank, candidate in enumerate(global_postbudget_candidates, start=1):
                key = local_key_by_candidate[int(candidate)]
                global_structural_postbudget_incremental_pool_rank_by_key[key] = int(rank)

            postbudget_strata: dict[str, list[int]] = {}
            for candidate in parent_postbudget_candidates:
                stratum = frontier_context.parent_beam_stratum_key_by_candidate.get(
                    int(candidate)
                )
                if stratum is not None:
                    postbudget_strata.setdefault(str(stratum), []).append(int(candidate))
            for candidates in postbudget_strata.values():
                count = len(candidates)
                for rank, candidate in enumerate(candidates, start=1):
                    key = local_key_by_candidate[int(candidate)]
                    parent_beam_postbudget_incremental_stratum_candidate_count_by_key[key] = int(count)
                    parent_beam_postbudget_incremental_stratum_pool_rank_by_key[key] = int(rank)

            frontier_diag["parent_beam_postbudget_overlap_count"] = int(
                len(frontier_context.parent_beam_candidate_order)
                - len(parent_postbudget_candidates)
            )
            frontier_diag["parent_beam_postbudget_incremental_candidate_count"] = int(
                len(parent_postbudget_candidates)
            )
            frontier_diag["parent_beam_postbudget_incremental_stratum_candidate_counts"] = {
                str(key): int(len(values))
                for key, values in sorted(postbudget_strata.items())
            }
            frontier_diag["global_structural_postbudget_overlap_count"] = int(
                len(frontier_context.global_structural_candidate_order)
                - len(global_postbudget_candidates)
            )
            frontier_diag["global_structural_postbudget_incremental_candidate_count"] = int(
                len(global_postbudget_candidates)
            )

            for record in ordered_records:
                key = compact_tree_key(record["tree"])
                dropped = key not in next_keys
                frontier_budget_dropped_by_key[key] = bool(dropped)
                if dropped:
                    frontier_rejection_reason_by_key[key] = (
                        "selected_prebudget_but_attempt_budget_dropped"
                    )
            for record in next_records:
                key = compact_tree_key(record["tree"])
                selected_frontier_depth_by_key[key] = depth
                frontier_label = str(record["source"])
                frontier_source_by_key[key] = frontier_label
                if truth_arr is not None and parent_distance(record["tree"], truth_arr) == 1:
                    distance_one_selected += 1
                    d1_selected_layer += 1

        if (
            layer_rescue_audit_enabled
            and truth_arr is not None
            and layer_index < config.max_search_depth - 1
        ):
            exact_set = set(int(value) for value in exact_indices)
            exact_label_by_global = {
                int(global_index): str(exact_sources[local_index])
                for local_index, global_index in enumerate(exact_indices)
            }
            selected_global = {
                int(global_index)
                for global_index in exact_indices
                if compact_tree_key(trees[int(global_index)]) in next_keys
            }

            cheap_order = [
                int(value)
                for value in _top_indices_fast(cheap_scores, int(layer_unique))
            ]
            cheap_outside_exact_rank: dict[int, int] = {}
            rank = 0
            for candidate in cheap_order:
                if candidate in exact_set:
                    continue
                rank += 1
                cheap_outside_exact_rank[int(candidate)] = int(rank)

            neural_order = [
                int(value)
                for value in _top_indices_fast(neural_scores, int(layer_unique))
            ]
            neural_outside_exact_rank: dict[int, int] = {}
            rank = 0
            for candidate in neural_order:
                if candidate in exact_set:
                    continue
                rank += 1
                neural_outside_exact_rank[int(candidate)] = int(rank)

            unselected_exact_local = [
                int(local_index)
                for local_index, global_index in enumerate(exact_indices)
                if int(global_index) not in selected_global
            ]
            isa_order = sorted(
                unselected_exact_local,
                key=lambda local_index: (
                    -float(isa_scores[int(local_index)]),
                    int(local_index),
                ),
            )
            cheap_frontier_order = sorted(
                unselected_exact_local,
                key=lambda local_index: (
                    -float(cheap_scores[int(exact_indices[int(local_index)])]),
                    int(local_index),
                ),
            )
            neural_frontier_order = sorted(
                unselected_exact_local,
                key=lambda local_index: (
                    -float(neural_scores[int(exact_indices[int(local_index)])]),
                    int(local_index),
                ),
            )
            isa_after_frontier_rank = {
                int(exact_indices[int(local_index)]): int(rank)
                for rank, local_index in enumerate(isa_order, start=1)
            }
            cheap_after_frontier_rank = {
                int(exact_indices[int(local_index)]): int(rank)
                for rank, local_index in enumerate(cheap_frontier_order, start=1)
            }
            neural_after_frontier_rank = {
                int(exact_indices[int(local_index)]): int(rank)
                for rank, local_index in enumerate(neural_frontier_order, start=1)
            }

            target_kind_by_candidate: dict[int, set[str]] = {}
            if triage_layer is not None:
                for triage_record in triage_layer.get("records", []):
                    candidate = triage_record.get("_candidate_index")
                    if candidate is None:
                        continue
                    kinds = target_kind_by_candidate.setdefault(
                        int(candidate), set()
                    )
                    kinds.add("layer_minimum")
                    if int(triage_record.get("distance", -1)) == 1:
                        kinds.add("distance_one")
            if corridor_layer is not None:
                for corridor_record in corridor_layer["records"]:
                    if int(corridor_record["neighbor_distance"]) != max(
                        0, int(corridor_record["source_distance"]) - 1
                    ):
                        continue
                    candidate = layer_index_by_key.get(corridor_record["_key"])
                    if candidate is not None:
                        target_kind_by_candidate.setdefault(
                            int(candidate), set()
                        ).add("descent_step")

            max_records = int(config.layer_rescue_audit_max_records_per_depth)
            target_rows: list[dict] = []
            stage_counts: dict[str, int] = {}
            ordered_targets = sorted(
                target_kind_by_candidate,
                key=lambda candidate: (
                    parent_distance(trees[int(candidate)], truth_arr),
                    int(candidate),
                ),
            )
            for candidate in ordered_targets[:max_records]:
                key = compact_tree_key(trees[int(candidate)])
                in_exact = int(candidate) in exact_set
                in_frontier = int(candidate) in selected_global
                if not in_exact:
                    stage = "exact_selection"
                elif not in_frontier:
                    stage = "frontier_selection"
                else:
                    stage = "selected"
                stage_counts[stage] = int(stage_counts.get(stage, 0) + 1)
                profile = _failure_triage_neighbor_profile(
                    np.asarray(trees[int(candidate)], dtype=np.int64), truth_arr
                )
                local_index = (
                    None
                    if not in_exact
                    else int(np.where(exact_array == int(candidate))[0][0])
                )
                target_rows.append({
                    "tree_key_hex": key.hex(),
                    "target_kinds": sorted(target_kind_by_candidate[int(candidate)]),
                    "distance": int(parent_distance(trees[int(candidate)], truth_arr)),
                    "stage_bottleneck": stage,
                    "global_cheap_rank": int(
                        _failure_triage_rank(cheap_scores, int(candidate))
                    ),
                    "global_neural_rank": int(
                        _failure_triage_rank(neural_scores, int(candidate))
                    ),
                    "current_exact_budget": int(
                        config.layer_exact_budgets[layer_index]
                    ),
                    "current_frontier_width": int(frontier_width_requested),
                    "current_exact_selected": bool(in_exact),
                    "current_exact_selection_source": exact_label_by_global.get(
                        int(candidate)
                    ),
                    "cheap_rank_outside_current_exact": (
                        None if in_exact
                        else cheap_outside_exact_rank.get(int(candidate))
                    ),
                    "neural_rank_outside_current_exact": (
                        None if in_exact
                        else neural_outside_exact_rank.get(int(candidate))
                    ),
                    "current_frontier_selected": bool(in_frontier),
                    "exact_global_rank": (
                        None
                        if local_index is None or frontier_context is None
                        else frontier_context.exact_global_rank_by_candidate.get(
                            int(local_index)
                        )
                    ),
                    "isa_rank_after_current_frontier": (
                        None if not in_exact or in_frontier
                        else isa_after_frontier_rank.get(int(candidate))
                    ),
                    "cheap_rank_after_current_frontier": (
                        None if not in_exact or in_frontier
                        else cheap_after_frontier_rank.get(int(candidate))
                    ),
                    "neural_rank_after_current_frontier": (
                        None if not in_exact or in_frontier
                        else neural_after_frontier_rank.get(int(candidate))
                    ),
                    "frontier_rejection_reason": (
                        None
                        if local_index is None or frontier_context is None
                        else frontier_context.frontier_rejection_reason_by_candidate.get(
                            int(local_index)
                        )
                    ),
                    "minimum_neighbour_distance": int(
                        profile["minimum_neighbour_distance"]
                    ),
                    "truth_is_legal_neighbour": bool(
                        profile["truth_is_legal_neighbour"]
                    ),
                })

            layer_rescue_audit_layers.append({
                "depth": int(depth),
                "generated_candidate_count": int(layer_unique),
                "exact_selected_count": int(len(exact_indices)),
                "frontier_selected_count": int(len(next_records)),
                "target_count": int(len(target_kind_by_candidate)),
                "records_truncated": bool(
                    len(target_kind_by_candidate) > len(target_rows)
                ),
                "stage_counts": stage_counts,
                "records": target_rows,
            })

        if corridor_layer is not None:
            exact_label_by_candidate = {
                int(global_index): str(exact_sources[local_index])
                for local_index, global_index in enumerate(exact_indices)
            }
            global_to_exact_local = {
                int(global_index): int(local_index)
                for local_index, global_index in enumerate(exact_indices)
            }
            for record in corridor_layer["records"]:
                key = record["_key"]
                candidate = layer_index_by_key.get(key)
                record["generated_current_depth"] = candidate is not None
                record["generated_depth"] = generated_depth_by_key.get(key)
                if candidate is not None:
                    candidate = int(candidate)
                    record["neural_score"] = float(neural_scores[candidate])
                    record["containment_score"] = float(
                        containment_scores[candidate]
                    )
                    record["cheap_score"] = float(cheap_scores[candidate])
                    record["global_cheap_rank"] = int(
                        _failure_triage_rank(cheap_scores, candidate)
                    )
                    record["provenance_count"] = int(counts[candidate])
                    selected_ranks = [
                        int(value)
                        for value in exact_context.provenance_selected_child_ranks.get(
                            candidate, []
                        )
                        if value is not None
                    ]
                    record["selected_child_eligible_route_count"] = int(
                        len(selected_ranks)
                    )
                    record["minimum_selected_child_rank"] = (
                        min(selected_ranks) if selected_ranks else None
                    )
                    record.update(
                        corridor_capacity_metadata_by_candidate.get(candidate, {})
                    )
                else:
                    record["neural_score"] = None
                    record["containment_score"] = None
                    record["cheap_score"] = None
                    record["global_cheap_rank"] = None
                    record["provenance_count"] = 0
                    record["selected_child_eligible_route_count"] = 0
                    record["minimum_selected_child_rank"] = None
                record["exact_scored_current_depth"] = bool(
                    candidate is not None and candidate in exact_label_by_candidate
                )
                record["exact_selection_source"] = (
                    None if candidate is None
                    else exact_label_by_candidate.get(int(candidate))
                )
                local_index = (
                    None if candidate is None
                    else global_to_exact_local.get(int(candidate))
                )
                if local_index is not None and frontier_context is not None:
                    record["exact_global_rank"] = (
                        frontier_context.exact_global_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    near = frontier_context.near_tie_evidence_by_candidate.get(
                        int(local_index)
                    )
                    record["near_tie_local_rank"] = (
                        None if near is None else int(near.local_rank)
                    )
                    record["near_tie_source_parent_rank"] = (
                        None if near is None else int(near.source_parent_rank)
                    )
                    record["near_tie_score_gap"] = (
                        None if near is None else float(near.score_gap)
                    )
                    record["frontier_prebudget_rank"] = (
                        frontier_context.prebudget_frontier_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["frontier_prebudget_source"] = (
                        frontier_context.prebudget_frontier_source_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["frontier_rejection_reason"] = (
                        frontier_context.frontier_rejection_reason_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["hard_protected_pool_rank"] = (
                        frontier_context.hard_protected_pool_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["hard_protected_best_local_rank"] = (
                        frontier_context.hard_protected_best_local_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["hard_protected_best_archive_rank"] = (
                        frontier_context.hard_protected_best_archive_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_pool_rank"] = (
                        frontier_context.exact_packet_handoff_pool_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_stream_rank"] = (
                        frontier_context.exact_packet_handoff_stream_rank_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_stream"] = (
                        frontier_context.exact_packet_handoff_stream_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_status"] = (
                        frontier_context.exact_packet_handoff_status_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_prior_same_parent_stream"] = (
                        frontier_context.
                        exact_packet_handoff_prior_same_parent_stream_by_candidate.get(
                            int(local_index)
                        )
                    )
                    record["exact_packet_handoff_prior_same_parent_candidate"] = (
                        frontier_context.
                        exact_packet_handoff_prior_same_parent_candidate_by_candidate.get(
                            int(local_index)
                        )
                    )
                else:
                    record["exact_global_rank"] = None
                    record["near_tie_local_rank"] = None
                    record["near_tie_source_parent_rank"] = None
                    record["near_tie_score_gap"] = None
                    record["frontier_prebudget_rank"] = None
                    record["frontier_prebudget_source"] = None
                    record["frontier_rejection_reason"] = (
                        "not_exact_scored" if candidate is not None else "not_generated"
                    )
                    record["hard_protected_pool_rank"] = None
                    record["hard_protected_best_local_rank"] = None
                    record["hard_protected_best_archive_rank"] = None
                    record["exact_packet_handoff_pool_rank"] = None
                    record["exact_packet_handoff_stream_rank"] = None
                    record["exact_packet_handoff_stream"] = None
                    record["exact_packet_handoff_status"] = None
                    record["exact_packet_handoff_prior_same_parent_stream"] = None
                    record["exact_packet_handoff_prior_same_parent_candidate"] = None
                record["selected_postbudget_current_depth"] = bool(key in next_keys)
                if candidate is None:
                    record["stage_bottleneck"] = "generation"
                elif candidate not in exact_label_by_candidate:
                    record["stage_bottleneck"] = "exact_selection"
                elif key not in next_keys:
                    record["stage_bottleneck"] = "frontier_selection"
                else:
                    record["stage_bottleneck"] = "selected"
            descent_corridor_layers.append(corridor_layer)

        if triage_layer is not None:
            triage_layer["records_truncated"] = bool(
                triage_layer["records_truncated"]
                or int(triage_layer["minimum_distance_candidate_count"])
                > len(triage_layer["records"])
            )
            failure_triage_layers.append(triage_layer)

        history.append({
            "depth": int(depth),
            "input_frontier_count": int(len(frontier_records)),
            "input_frontier_source_counts": _count_sources(frontier_records),
            "input_frontier_archive_rank_min": int(np.min(source_archive_ranks)) if len(source_archive_ranks) else None,
            "input_frontier_archive_rank_max": int(np.max(source_archive_ranks)) if len(source_archive_ranks) else None,
            "planned_generated_attempts": int(planned_attempts),
            "generated_attempts": int(layer_attempts),
            "generated_candidate_count": int(layer_unique),
            "provenance_event_count": int(provenance_count),
            "multi_provenance_candidate_count": int(layer_multi_provenance),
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
    selected_depth_count = config.max_search_depth + (
        1 if bool(config.terminal_closure_enabled) else 0
    )
    for depth in range(selected_depth_count):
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

    exact_capacity_audit: dict | None = None
    if exact_capacity_enabled:
        exact_capacity_audit = {
            "audit_version": "v0.4.9",
            "truth_used_for_diagnostics_only": True,
            "max_records_per_depth": int(
                config.exact_capacity_max_records_per_depth
            ),
            "layers": exact_capacity_layers,
        }

    descent_corridor_audit: dict | None = None
    if descent_corridor_enabled:
        for layer in descent_corridor_layers:
            counts: dict[str, int] = {}
            for record in layer["records"]:
                key = record.pop("_key")
                record["expanded_frontier_depth"] = (
                    expanded_frontier_depth_by_key.get(key)
                )
                if record["expanded_frontier_depth"] is not None:
                    record["stage_bottleneck"] = "expanded"
                stage = str(record["stage_bottleneck"])
                counts[stage] = counts.get(stage, 0) + 1
            layer["stage_counts"] = counts
        descent_corridor_audit = {
            "audit_version": (
                "v0.5.0-observable-proxy"
                if corridor_proxy_enabled else "v0.4.9"
            ),
            "truth_used_for_diagnostics_only": True,
            "corridor_proxy_audit": bool(corridor_proxy_enabled),
            "max_sources_per_depth": int(
                config.descent_corridor_max_sources_per_depth
            ),
            "max_neighbors_per_source": int(
                config.descent_corridor_max_neighbors_per_source
            ),
            "max_non_descending_per_source": int(
                config.corridor_proxy_max_non_descending_per_source
            ),
            "layers": descent_corridor_layers,
        }

    failure_triage: dict | None = None
    if failure_triage_enabled and truth_arr is not None:
        for layer in failure_triage_layers:
            for record in layer["records"]:
                key = record.pop("_key")
                record.pop("_candidate_index", None)
                record["generated_depth"] = generated_depth_by_key.get(key)
                record["exact_scored_depth"] = exact_depth_by_key.get(key)
                record["search_exact_selection_source"] = exact_source_by_key.get(key)
                record["search_exact_global_rank"] = exact_global_rank_by_key.get(key)
                record["selected_frontier_depth"] = selected_frontier_depth_by_key.get(key)
                record["frontier_selection_source"] = frontier_source_by_key.get(key)
                record["expanded_frontier_depth"] = expanded_frontier_depth_by_key.get(key)
                record["frontier_prebudget_rank"] = frontier_prebudget_rank_by_key.get(key)
                record["frontier_prebudget_source"] = frontier_prebudget_source_by_key.get(key)
                record["frontier_rejection_reason"] = frontier_rejection_reason_by_key.get(key)
                no_prov = no_provenance_frontier_audit_by_key.get(key, {})
                record["no_provenance_global_cheap_pool_size"] = no_prov.get(
                    "no_provenance_global_cheap_pool_size"
                )
                record["no_provenance_parent_rr_rank"] = no_prov.get(
                    "no_provenance_parent_rr_rank"
                )
                record["no_provenance_child_parent_rr_rank"] = no_prov.get(
                    "no_provenance_child_parent_rr_rank"
                )
                record["no_provenance_band_parent_rr_rank"] = no_prov.get(
                    "no_provenance_band_parent_rr_rank"
                )
                record["no_provenance_band_child_parent_rr_rank"] = no_prov.get(
                    "no_provenance_band_child_parent_rr_rank"
                )
                record["exact_packet_handoff_pool_rank"] = (
                    exact_packet_handoff_pool_rank_by_key.get(key)
                )
                record["exact_packet_handoff_stream_rank"] = (
                    exact_packet_handoff_stream_rank_by_key.get(key)
                )
                record["exact_packet_handoff_stream"] = (
                    exact_packet_handoff_stream_by_key.get(key)
                )
                record["exact_packet_handoff_status"] = (
                    exact_packet_handoff_status_by_key.get(key)
                )
                record["exact_packet_handoff_prior_same_parent_stream"] = (
                    exact_packet_handoff_prior_same_parent_stream_by_key.get(key)
                )
                record["exact_packet_handoff_prior_same_parent_candidate"] = (
                    exact_packet_handoff_prior_same_parent_candidate_by_key.get(key)
                )
                record["frontier_budget_dropped"] = bool(
                    frontier_budget_dropped_by_key.get(key, False)
                )
                record["parent_beam_eligible"] = bool(
                    parent_beam_eligible_by_key.get(key, False)
                )
                record["parent_beam_incremental_pool_rank"] = (
                    parent_beam_incremental_pool_rank_by_key.get(key)
                )
                record["parent_beam_postbudget_incremental_pool_rank"] = (
                    parent_beam_postbudget_incremental_pool_rank_by_key.get(key)
                )
                record["parent_beam_rejection_reason"] = (
                    parent_beam_rejection_reason_by_key.get(key)
                )
                record["global_structural_eligible"] = bool(
                    global_structural_eligible_by_key.get(key, False)
                )
                record["global_structural_incremental_pool_rank"] = (
                    global_structural_incremental_pool_rank_by_key.get(key)
                )
                record["global_structural_postbudget_incremental_pool_rank"] = (
                    global_structural_postbudget_incremental_pool_rank_by_key.get(key)
                )
                record["global_structural_rejection_reason"] = (
                    global_structural_rejection_reason_by_key.get(key)
                )
                record.update(
                    _failure_triage_neighbor_profile(
                        np.asarray(record["tree"], dtype=np.int64), truth_arr
                    )
                )
                if record["exact_scored_depth"] is None:
                    record["stage_bottleneck"] = "exact_selection"
                elif record["selected_frontier_depth"] is None:
                    record["stage_bottleneck"] = "frontier_selection"
                elif record["expanded_frontier_depth"] is None:
                    record["stage_bottleneck"] = "expansion"
                else:
                    record["stage_bottleneck"] = "expanded"
        failure_triage = {
            "audit_version": "v0.4.7",
            "truth_used_for_diagnostics_only": True,
            "max_records_per_depth": int(failure_triage_max_records),
            "initial_frontier": failure_triage_initial,
            "generated_layers": failure_triage_layers,
        }

    diagnostics = {
        "config": asdict(config),
        "base_smc_candidate_count": int(len(archive_map)),
        "base_smc_truth_hit": bool(base_hit),
        "initial_frontier_diagnostics": seed_diag,
        "initial_archive_seed_audit": initial_archive_seed_audit,
        "layer_rescue_audit": (
            {
                "audit_version": "v0.5.9-stage10",
                "truth_used_for_diagnostics_only": True,
                "layers": layer_rescue_audit_layers,
                "production_search_unchanged": True,
            }
            if layer_rescue_audit_enabled else None
        ),
        "observable_corridor_audit": (
            {
                "audit_version": "stage25-observable-corridor-v1",
                "truth_used_for_diagnostics_only": True,
                "pre_registered_rules": [
                    "neural_only",
                    "isa_only",
                    "neural_isa_borda",
                    "neural_provenance",
                    "archive_child_neural",
                    "parent_conditioned_neural",
                ],
                "control_topk": int(config.observable_corridor_control_topk),
                "layers": observable_corridor_layers,
                "production_search_unchanged": True,
            }
            if observable_corridor_enabled else None
        ),
        "v061_route_ranker_dataset": (
            {
                "audit_version": "v0.6.1-route-training-v1",
                "truth_used_for_route_labels_only": True,
                "post_exact_isa_used_as_auxiliary_teacher_only": True,
                "feature_names": list(ROUTE_FEATURE_NAMES),
                "layers": v061_route_dataset_layers,
                "production_search_unchanged": True,
            }
            if v061_route_dataset_enabled else None
        ),
        "v061_ranker_audit": (
            {
                "audit_version": "v0.6.1-route-value-ranker-audit-v1",
                "truth_used_for_evaluation_only": True,
                "feature_names": list(ROUTE_FEATURE_NAMES),
                "ranker_sha256": str(config.v061_ranker_model_sha256),
                "control_topk": int(config.v061_ranker_control_topk),
                "layers": v061_ranker_audit_layers,
                "production_search_unchanged": not bool(
                    config.v061_exact_allocator_enabled
                ),
            }
            if v061_ranker_audit_enabled else None
        ),
        "v062_candidate_ranker_dataset": (
            {
                "audit_version": "v0.6.2-candidate-mil-training-v1",
                "truth_used_for_candidate_labels_only": True,
                "post_exact_isa_used_as_auxiliary_teacher_only": True,
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "layers": v062_candidate_dataset_layers,
                "production_search_unchanged": True,
            }
            if v062_candidate_dataset_enabled else None
        ),
        "v062_mining_dataset": (
            {
                "audit_version": "v0.6.2-full-pool-hard-negative-mining-v1",
                "truth_used_for_mining_labels_only": True,
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "ranker_sha256": str(config.v062_ranker_model_sha256),
                "layers": v062_mining_dataset_layers,
                "production_search_unchanged": True,
            }
            if v062_mining_audit_enabled else None
        ),
        "v062_ranker_audit": (
            {
                "audit_version": "v0.6.2-candidate-mil-ranker-audit-v1",
                "truth_used_for_evaluation_only": True,
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "ranker_sha256": str(config.v062_ranker_model_sha256),
                "control_topk": int(config.v062_ranker_control_topk),
                "layers": v062_ranker_audit_layers,
                "production_search_unchanged": not bool(config.v062_exact_allocator_enabled),
            }
            if v062_ranker_audit_enabled else None
        ),
        "v063_corridor_ranker_dataset": (
            {
                "audit_version": "v0.6.3-corridor-ordinal-training-v1",
                "truth_used_for_corridor_labels_only": True,
                "post_exact_isa_used_as_auxiliary_teacher_only": True,
                "class_semantics": {
                    "2": "global_corridor_positive",
                    "1": "local_descent_distractor",
                    "0": "non_descent",
                },
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "layers": v063_corridor_dataset_layers,
                "production_search_unchanged": True,
            }
            if v063_corridor_dataset_enabled else None
        ),
        "v063_mining_dataset": (
            {
                "audit_version": "v0.6.3-corridor-hard-mining-v1",
                "truth_used_for_mining_labels_only": True,
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "ranker_sha256": str(config.v063_ranker_model_sha256),
                "layers": v063_mining_dataset_layers,
                "production_search_unchanged": True,
            }
            if v063_mining_audit_enabled else None
        ),
        "v063_ranker_audit": (
            {
                "audit_version": "v0.6.3-corridor-ranker-audit-v1",
                "truth_used_for_evaluation_only": True,
                "feature_names": list(CANDIDATE_FEATURE_NAMES),
                "ranker_sha256": str(config.v063_ranker_model_sha256),
                "control_topk": int(config.v063_ranker_control_topk),
                "layers": v063_ranker_audit_layers,
                "production_search_unchanged": not bool(config.v063_exact_allocator_enabled),
            }
            if v063_ranker_audit_enabled else None
        ),
        "v064_value_dataset": (
            {
                "audit_version": "v0.6.4-state-conditioned-dense-value-training-v1",
                "truth_used_for_dense_progress_teacher_only": True,
                "teacher": "global_min_source_distance - candidate_distance",
                "feature_names": list(STATE_VALUE_FEATURE_NAMES),
                "layers": v064_value_dataset_layers,
                "production_search_unchanged": True,
            }
            if v064_value_dataset_enabled else None
        ),
        "v064_mining_dataset": (
            {
                "audit_version": "v0.6.4-full-pool-value-residual-mining-v1",
                "truth_used_for_mining_teacher_only": True,
                "feature_names": list(STATE_VALUE_FEATURE_NAMES),
                "ranker_sha256": str(config.v064_ranker_model_sha256),
                "layers": v064_mining_dataset_layers,
                "production_search_unchanged": True,
            }
            if v064_mining_audit_enabled else None
        ),
        "v064_ranker_audit": (
            {
                "audit_version": "v0.6.4-state-value-ranker-audit-v1",
                "truth_used_for_evaluation_only": True,
                "feature_names": list(STATE_VALUE_FEATURE_NAMES),
                "ranker_sha256": str(config.v064_ranker_model_sha256),
                "control_topk": int(config.v064_ranker_control_topk),
                "layers": v064_ranker_audit_layers,
                "production_search_unchanged": not bool(config.v064_exact_allocator_enabled),
            }
            if v064_ranker_audit_enabled else None
        ),
        "v065_advantage_dataset": (
            {
                "audit_version": "v0.6.5-state-normalized-advantage-training-v1",
                "truth_used_for_progress_and_advantage_teacher_only": True,
                "teacher": "within-state level-normalized rank of global_min_source_distance - candidate_distance",
                "feature_names": list(ADVANTAGE_FEATURE_NAMES),
                "layers": v065_advantage_dataset_layers,
                "production_search_unchanged": True,
            }
            if v065_advantage_dataset_enabled else None
        ),
        "v065_mining_dataset": (
            {
                "audit_version": "v0.6.5-full-pool-advantage-residual-mining-v1",
                "truth_used_for_mining_teacher_only": True,
                "feature_names": list(ADVANTAGE_FEATURE_NAMES),
                "ranker_sha256": str(config.v065_ranker_model_sha256),
                "layers": v065_mining_dataset_layers,
                "production_search_unchanged": True,
            }
            if v065_mining_audit_enabled else None
        ),
        "v065_ranker_audit": (
            {
                "audit_version": "v0.6.5-state-normalized-advantage-ranker-audit-v1",
                "truth_used_for_evaluation_only": True,
                "feature_names": list(ADVANTAGE_FEATURE_NAMES),
                "ranker_sha256": str(config.v065_ranker_model_sha256),
                "control_topk": int(config.v065_ranker_control_topk),
                "layers": v065_ranker_audit_layers,
                "production_search_unchanged": not bool(config.v065_exact_allocator_enabled),
            }
            if v065_ranker_audit_enabled else None
        ),
        "terminal_closure_audit": terminal_closure_audit,
        "terminal_closure_rescue_audit": terminal_closure_rescue_audit,
        "terminal_closure_production": terminal_closure_production,
        "generated_candidate_count": int(total_generated_unique),
        "generated_attempts": int(total_generated_attempts),
        "provenance_event_count": int(total_provenance_events),
        "multi_provenance_candidate_count": int(total_multi_provenance_candidates),
        "candidate_union_count": int(len(archive_map) + total_generated_unique),
        "exact_selected_count": int(total_exact_selected),
        "exact_evaluations": (
            int(likelihood_oracle.calls) - exact_start
            - int(terminal_closure_audit_exact_calls)
            - int(terminal_closure_rescue_audit_exact_calls)
        ),
        "terminal_closure_audit_exact_evaluations": int(
            terminal_closure_audit_exact_calls
        ),
        "terminal_closure_rescue_audit_exact_evaluations": int(
            terminal_closure_rescue_audit_exact_calls
        ),
        "terminal_layer_exact_count": int(history[-1]["exact_scored_count"]) if history else 0,
        "terminal_closure_exact_count": int(
            (terminal_closure_production or {}).get("exact_selected_count", 0)
        ),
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
        "failure_triage": failure_triage,
        "exact_capacity_audit": exact_capacity_audit,
        "descent_corridor_audit": descent_corridor_audit,
        "development_packet_policy": {
            "early_adaptive_substitution": bool(
                dev_early_adaptive_substitution
            ),
            "latent_same_group_all_streams": bool(
                dev_latent_same_group_all_streams
            ),
        },
        "seconds": float(perf_counter() - started),
    }
    audit_state = {
        "generated_depth_by_key": generated_depth_by_key,
        "exact_depth_by_key": exact_depth_by_key,
        "exact_source_by_key": exact_source_by_key,
        "selected_child_rank_by_key": selected_child_rank_by_key,
        "selected_frontier_depth_by_key": selected_frontier_depth_by_key,
        "same_child_exact_rank_by_key": same_child_exact_rank_by_key,
        "frontier_source_by_key": frontier_source_by_key,
        "expanded_frontier_depth_by_key": expanded_frontier_depth_by_key,
        "provenance_count_by_key": provenance_count_by_key,
        "provenance_source_archive_ranks_by_key": provenance_source_archive_ranks_by_key,
        "provenance_selected_child_ranks_by_key": provenance_selected_child_ranks_by_key,
        "provenance_same_child_exact_ranks_by_key": provenance_same_child_exact_ranks_by_key,
        "provenance_source_parent_exact_ranks_by_key": provenance_source_parent_exact_ranks_by_key,
        "provenance_moved_child_exact_ranks_by_key": provenance_moved_child_exact_ranks_by_key,
        "provenance_source_parent_score_gaps_by_key": provenance_source_parent_score_gaps_by_key,
        "provenance_parent_child_score_gaps_by_key": provenance_parent_child_score_gaps_by_key,
        "exact_global_rank_by_key": exact_global_rank_by_key,
        "protection_eligible_by_key": protection_eligible_by_key,
        "protected_by_any_provenance_by_key": protected_by_any_provenance_by_key,
        "protection_trigger_source_rank_by_key": protection_trigger_source_rank_by_key,
        "protection_trigger_child_by_key": protection_trigger_child_by_key,
        "protection_trigger_local_rank_by_key": protection_trigger_local_rank_by_key,
        "source_parent_champion_sources_by_key": source_parent_champion_sources_by_key,
        "frontier_prebudget_rank_by_key": frontier_prebudget_rank_by_key,
        "frontier_prebudget_source_by_key": frontier_prebudget_source_by_key,
        "frontier_rejection_reason_by_key": frontier_rejection_reason_by_key,
        "frontier_budget_dropped_by_key": frontier_budget_dropped_by_key,
        "near_tie_evidence_mode_by_key": near_tie_evidence_mode_by_key,
        "near_tie_local_rank_by_key": near_tie_local_rank_by_key,
        "near_tie_source_parent_rank_by_key": near_tie_source_parent_rank_by_key,
        "near_tie_score_gap_by_key": near_tie_score_gap_by_key,
        "near_tie_local_rank_source_archive_rank_by_key": (
            near_tie_local_rank_source_archive_rank_by_key
        ),
        "near_tie_parent_rank_source_archive_rank_by_key": (
            near_tie_parent_rank_source_archive_rank_by_key
        ),
        "near_tie_score_gap_source_archive_rank_by_key": (
            near_tie_score_gap_source_archive_rank_by_key
        ),
        "observable_proxy_eligible_by_key": observable_proxy_eligible_by_key,
        "observable_proxy_pool_rank_by_key": observable_proxy_pool_rank_by_key,
        "observable_proxy_stratum_rank_by_key": observable_proxy_stratum_rank_by_key,
        "observable_proxy_spread_rank_by_key": observable_proxy_spread_rank_by_key,
        "observable_proxy_selected_by_key": observable_proxy_selected_by_key,
        "parent_beam_eligible_by_key": parent_beam_eligible_by_key,
        "parent_beam_pool_rank_by_key": parent_beam_pool_rank_by_key,
        "parent_beam_incremental_pool_rank_by_key": parent_beam_incremental_pool_rank_by_key,
        "parent_beam_postbudget_incremental_pool_rank_by_key": parent_beam_postbudget_incremental_pool_rank_by_key,
        "parent_beam_stratum_key_by_key": parent_beam_stratum_key_by_key,
        "parent_beam_stratum_candidate_count_by_key": parent_beam_stratum_candidate_count_by_key,
        "parent_beam_stratum_pool_rank_by_key": parent_beam_stratum_pool_rank_by_key,
        "parent_beam_incremental_stratum_candidate_count_by_key": parent_beam_incremental_stratum_candidate_count_by_key,
        "parent_beam_incremental_stratum_pool_rank_by_key": parent_beam_incremental_stratum_pool_rank_by_key,
        "parent_beam_postbudget_incremental_stratum_candidate_count_by_key": parent_beam_postbudget_incremental_stratum_candidate_count_by_key,
        "parent_beam_postbudget_incremental_stratum_pool_rank_by_key": parent_beam_postbudget_incremental_stratum_pool_rank_by_key,
        "parent_beam_rejection_reason_by_key": parent_beam_rejection_reason_by_key,
        "parent_beam_min_source_parent_rank_by_key": parent_beam_min_source_parent_rank_by_key,
        "parent_beam_min_local_rank_by_key": parent_beam_min_local_rank_by_key,
        "parent_beam_parent_rank_source_archive_rank_by_key": parent_beam_parent_rank_source_archive_rank_by_key,
        "parent_beam_local_rank_source_archive_rank_by_key": parent_beam_local_rank_source_archive_rank_by_key,
        "parent_beam_parent_rank_source_selected_child_rank_by_key": parent_beam_parent_rank_source_selected_child_rank_by_key,
        "parent_beam_local_rank_source_selected_child_rank_by_key": parent_beam_local_rank_source_selected_child_rank_by_key,
        "parent_beam_parent_rank_source_child_by_key": parent_beam_parent_rank_source_child_by_key,
        "parent_beam_local_rank_source_child_by_key": parent_beam_local_rank_source_child_by_key,
        "global_structural_eligible_by_key": global_structural_eligible_by_key,
        "global_structural_pool_rank_by_key": global_structural_pool_rank_by_key,
        "global_structural_incremental_pool_rank_by_key": global_structural_incremental_pool_rank_by_key,
        "global_structural_postbudget_incremental_pool_rank_by_key": global_structural_postbudget_incremental_pool_rank_by_key,
        "global_structural_rejection_reason_by_key": global_structural_rejection_reason_by_key,
        "global_structural_min_source_parent_rank_by_key": global_structural_min_source_parent_rank_by_key,
        "global_structural_min_local_rank_by_key": global_structural_min_local_rank_by_key,
        "global_structural_parent_rank_source_archive_rank_by_key": global_structural_parent_rank_source_archive_rank_by_key,
        "global_structural_local_rank_source_archive_rank_by_key": global_structural_local_rank_source_archive_rank_by_key,
    }
    return ChildFirstSearchResult(
        initial_frontier_trees=initial_trees,
        initial_frontier_sources=initial_sources,
        retained_generated_trees=retained,
        history=history,
        diagnostics=diagnostics,
        audit_state=audit_state,
    )
