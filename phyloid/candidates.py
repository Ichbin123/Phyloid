"""Candidate-tree generation for exact and large-space PhyloID inference.

Large-space inference uses an ensemble of neural arborescence posteriors as a
proposal.  Candidate support can then be enlarged deterministically with legal
single-edge reattachments and a bounded beam.  The beam is ranked by normalized
neural tree log probability; the slower robust evolutionary likelihood remains
the final scoring layer in :mod:`phyloid.identify`.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
import torch

from amortclone import arborescence as arb
from amortclone.baselines import greedy_tree
from amortclone.model import ArborescencePosterior, ModelConfig
from amortclone.train import TrainConfig, train

from .likelihood import score_tree_pool_isa_fast
from .trees import (
    enumerate_rooted_trees,
    number_of_rooted_trees,
    perturb_tree,
    random_tree_pool,
    reattachment_neighbors,
    tree_key,
    unique_trees,
)


@dataclass
class CandidateConfig:
    exact_max_n: int = 6
    exact_max_trees: int = 20000
    posterior_samples: int = 1000
    posterior_sampler: str = "gibbs"  # gibbs | wilson
    posterior_chains: int = 1
    posterior_burn: int = 0  # 0 = sampler default
    posterior_thin: int = 1
    posterior_initialization: str = "map"  # map | random | mixed
    wilson_max_steps: int = 1_000_000
    sampler_diagnostics: bool = False
    perturbations: int = 500
    random_trees: int = 300
    train_steps: int = 800
    train_batch: int = 20
    seed: int = 0
    checkpoint: str | None = None
    # Multiple independently trained posteriors.  ``checkpoint`` is retained
    # for backward compatibility and is included in this ensemble when set.
    checkpoints: tuple[str, ...] = ()
    device: str | None = None
    # Deterministic legal-neighbour closure.
    deterministic_hops: int = 0
    beam_width: int = 20000
    closure_seed_width: int = 0  # 0 = use every current candidate as a seed
    beam_aggregation: str = "logmeanexp"  # max | mean | logmeanexp
    beam_score: str = "neural"  # neural | isa | hybrid
    hybrid_weight: float = 0.5
    likelihood_prescreen_width: int = 100000
    likelihood_em_steps: int = 12
    diversity_fraction: float = 0.0
    # Expansion-seed selection from the unexpanded frontier.
    frontier_seed_strategy: str = "neural"  # neural | containment | hybrid
    frontier_data_fraction: float = 0.25
    frontier_diversity_fraction: float = 0.25
    # Fresh-layer and prescreen protection controls.
    frontier_fresh_score_fraction: float = 0.50
    protected_neural_seed_count: int = 128
    protected_data_seed_count: int = 128
    protected_fresh_seed_count: int = 128

    def __post_init__(self) -> None:
        # JSON artifacts deserialize tuples as lists; normalize so configuration
        # equality and checkpoint handling remain deterministic.
        self.checkpoints = tuple(str(path) for path in (self.checkpoints or ()))
        self.posterior_sampler = str(self.posterior_sampler).lower().replace("-", "_")
        if self.posterior_sampler in {"cycle_popping", "cyclepopping"}:
            self.posterior_sampler = "wilson"
        if self.posterior_sampler not in {"gibbs", "wilson"}:
            raise ValueError("posterior_sampler must be gibbs or wilson")
        if self.posterior_chains <= 0:
            raise ValueError("posterior_chains must be positive")
        if self.posterior_burn < 0:
            raise ValueError("posterior_burn cannot be negative")
        if self.posterior_thin <= 0:
            raise ValueError("posterior_thin must be positive")
        if self.posterior_initialization not in {"map", "random", "mixed"}:
            raise ValueError(
                "posterior_initialization must be map, random or mixed"
            )
        if self.wilson_max_steps <= 0:
            raise ValueError("wilson_max_steps must be positive")
        if self.deterministic_hops < 0:
            raise ValueError("deterministic_hops cannot be negative")
        if self.deterministic_hops > 0 and self.beam_width <= 0:
            raise ValueError("beam_width must be positive when closure is enabled")
        if self.closure_seed_width < 0:
            raise ValueError("closure_seed_width cannot be negative")
        if self.beam_aggregation not in {"max", "mean", "logmeanexp"}:
            raise ValueError("beam_aggregation must be max, mean or logmeanexp")
        if self.beam_score not in {"neural", "isa", "hybrid"}:
            raise ValueError("beam_score must be neural, isa or hybrid")
        if not 0.0 <= self.hybrid_weight <= 1.0:
            raise ValueError("hybrid_weight must be in [0, 1]")
        if self.likelihood_prescreen_width <= 0:
            raise ValueError("likelihood_prescreen_width must be positive")
        if self.likelihood_em_steps <= 0:
            raise ValueError("likelihood_em_steps must be positive")
        if not 0.0 <= self.diversity_fraction < 1.0:
            raise ValueError("diversity_fraction must be in [0, 1)")
        if self.frontier_seed_strategy not in {
            "neural",
            "containment",
            "hybrid",
        }:
            raise ValueError(
                "frontier_seed_strategy must be neural, containment or hybrid"
            )
        if not 0.0 <= self.frontier_data_fraction <= 1.0:
            raise ValueError("frontier_data_fraction must be in [0, 1]")
        if not 0.0 <= self.frontier_diversity_fraction <= 1.0:
            raise ValueError(
                "frontier_diversity_fraction must be in [0, 1]"
            )
        if not 0.0 <= self.frontier_fresh_score_fraction <= 1.0:
            raise ValueError("frontier_fresh_score_fraction must be in [0, 1]")
        for name in (
            "protected_neural_seed_count",
            "protected_data_seed_count",
            "protected_fresh_seed_count",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if (
            self.frontier_seed_strategy == "hybrid"
            and self.frontier_data_fraction
            + self.frontier_diversity_fraction
            > 1.0 + 1e-12
        ):
            raise ValueError(
                "frontier_data_fraction + frontier_diversity_fraction "
                "cannot exceed 1 in hybrid mode"
            )


def _checkpoint_paths(cfg: CandidateConfig) -> list[str]:
    paths: list[str] = []
    if cfg.checkpoint:
        paths.append(str(cfg.checkpoint))
    paths.extend(str(path) for path in (cfg.checkpoints or ()))
    # Stable de-duplication.
    return list(dict.fromkeys(paths))


def _train_model(
    G: np.ndarray,
    alpha: float,
    beta: float,
    cfg: CandidateConfig,
) -> ArborescencePosterior:
    n = G.shape[1]
    m = G.shape[0]
    tc = TrainConfig(
        n=n,
        m=m,
        steps=cfg.train_steps,
        batch_size=cfg.train_batch,
        seed=cfg.seed,
        alpha_low=max(1e-4, alpha / 2),
        alpha_high=min(0.20, max(alpha * 2, alpha + 0.005)),
        beta_low=max(0.005, beta / 2),
        beta_high=min(0.45, max(beta * 2, beta + 0.05)),
        missing_low=0.0,
        missing_high=min(0.40, max(float((G < 0).mean()) * 2, 0.05)),
        log_every=max(100, cfg.train_steps),
    )
    model, metadata = train(
        tc,
        ModelConfig(hidden=96, d_model=96, depth=3, heads=4),
        device=cfg.device,
        verbose=False,
    )
    if cfg.checkpoint:
        model.save(cfg.checkpoint, metadata)
    return model


def _load_or_train_models(
    G: np.ndarray,
    alpha: float,
    beta: float,
    cfg: CandidateConfig,
) -> tuple[list[ArborescencePosterior], list[str]]:
    paths = _checkpoint_paths(cfg)
    if not paths:
        return [_train_model(G, alpha, beta, cfg)], ["trained"]

    missing = [path for path in paths if not Path(path).exists()]
    # Preserve the old single-checkpoint behaviour: a missing ``checkpoint``
    # means train and save.  For an explicit ensemble, silently training only a
    # subset would invalidate comparisons, so fail loudly.
    if missing:
        if len(paths) == 1 and cfg.checkpoint == paths[0] and not cfg.checkpoints:
            return [_train_model(G, alpha, beta, cfg)], ["trained"]
        raise FileNotFoundError(
            "Missing ensemble checkpoint(s): " + ", ".join(missing)
        )

    models = [
        ArborescencePosterior.load(path, device=cfg.device)
        for path in paths
    ]
    return models, paths


def _model_edge_scores_and_logz(
    models: Sequence[ArborescencePosterior],
    G: np.ndarray,
    alpha: float,
    beta: float,
    missing: float,
) -> tuple[np.ndarray, np.ndarray]:
    score_mats: list[np.ndarray] = []
    logz: list[float] = []
    for model in models:
        scores, _ = model.edge_scores(G, alpha=alpha, beta=beta, missing=missing)
        scores = np.asarray(scores, dtype=np.float64)
        score_mats.append(scores)
        with torch.no_grad():
            z = arb.log_partition(torch.as_tensor(scores, dtype=torch.float64))
        logz.append(float(z.item()))
    return np.stack(score_mats, axis=0), np.asarray(logz, dtype=np.float64)


def _tree_log_probs(
    parents: Sequence[np.ndarray],
    edge_scores: np.ndarray,
    logz: np.ndarray,
) -> np.ndarray:
    """Return normalized neural log probabilities, shape (trees, models)."""
    if not parents:
        return np.empty((0, edge_scores.shape[0]), dtype=np.float64)
    p = np.asarray(parents, dtype=np.int64)
    n = p.shape[1]
    children = np.arange(n, dtype=np.int64)
    out = np.empty((len(parents), edge_scores.shape[0]), dtype=np.float64)
    for model_idx, scores in enumerate(edge_scores):
        out[:, model_idx] = scores[p, children].sum(axis=1) - logz[model_idx]
    return out


def _aggregate_model_scores(values: np.ndarray, mode: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if mode == "max":
        return values.max(axis=-1)
    if mode == "mean":
        return values.mean(axis=-1)
    if mode == "logmeanexp":
        maximum = values.max(axis=-1, keepdims=True)
        return (
            maximum[:, 0]
            + np.log(np.exp(values - maximum).mean(axis=-1))
        )
    raise ValueError(
        f"unknown beam_aggregation={mode!r}; use max, mean or logmeanexp"
    )



def _select_neural_indices(
    model_log_probs: np.ndarray,
    width: int,
    aggregation: str,
) -> list[int]:
    """Return deterministic neural top indices while retaining model modes."""
    count = int(model_log_probs.shape[0])
    if width <= 0:
        return []
    if count <= width:
        return list(range(count))

    selected: set[int] = set()
    n_models = int(model_log_probs.shape[1])
    per_view = max(1, math.ceil(width / (n_models + 1)))
    aggregate = _aggregate_model_scores(model_log_probs, aggregation)

    selected.update(
        int(index)
        for index in np.argsort(aggregate)[-per_view:]
    )
    for model_idx in range(n_models):
        selected.update(
            int(index)
            for index in np.argsort(
                model_log_probs[:, model_idx]
            )[-per_view:]
        )

    if len(selected) < width:
        for index in np.argsort(aggregate)[::-1]:
            selected.add(int(index))
            if len(selected) >= width:
                break

    return sorted(
        selected,
        key=lambda index: (-float(aggregate[index]), int(index)),
    )[:width]


def _select_diverse_seeds(
    trees: Sequence[np.ndarray],
    model_log_probs: np.ndarray,
    width: int,
    aggregation: str,
) -> list[np.ndarray]:
    """Backward-compatible neural frontier selector."""
    indices = _select_neural_indices(
        model_log_probs,
        width,
        aggregation,
    )
    return [
        np.asarray(trees[index], dtype=np.int64)
        for index in indices
    ]


def compute_containment_edge_scores(
    G: np.ndarray,
    *,
    smoothing: float = 0.5,
) -> np.ndarray:
    """Return a missing-aware ISA containment score for every parent edge.

    Rows are candidate parents ``0..n`` where row ``n`` is the normal root;
    columns are mutation children ``0..n-1``. For a mutation parent ``p`` and
    child ``c``, the score penalizes observed cells with ``c=1`` but ``p=0``.
    Root edges are scored by mutation prevalence so low-prevalence mutations do
    not automatically dominate merely because root edges have no containment
    violations.
    """
    matrix = np.asarray(G, dtype=np.int8)
    if matrix.ndim != 2:
        raise ValueError("G must be a two-dimensional cells-by-mutations matrix")
    if smoothing < 0:
        raise ValueError("smoothing cannot be negative")

    _, n = matrix.shape
    root = n
    scores = np.full((n + 1, n), -np.inf, dtype=np.float64)

    for child in range(n):
        child_observed = matrix[:, child] >= 0
        child_positive = matrix[:, child] == 1

        observed_count = int(np.count_nonzero(child_observed))
        positive_count = int(
            np.count_nonzero(child_positive & child_observed)
        )
        prevalence = (
            (positive_count + smoothing)
            / (observed_count + 2.0 * smoothing)
            if observed_count > 0 or smoothing > 0
            else 0.5
        )
        scores[root, child] = -(1.0 - prevalence)

        for parent in range(n):
            if parent == child:
                continue
            informative = child_positive & (matrix[:, parent] >= 0)
            denominator = int(np.count_nonzero(informative))
            violations = int(
                np.count_nonzero(
                    informative & (matrix[:, parent] == 0)
                )
            )
            scores[parent, child] = -(
                (violations + smoothing)
                / (denominator + 2.0 * smoothing)
                if denominator > 0 or smoothing > 0
                else 0.5
            )

    return scores


def score_trees_by_edges(
    trees: Sequence[np.ndarray],
    edge_scores: np.ndarray,
) -> np.ndarray:
    """Score trees by summing precomputed parent-child edge scores."""
    tree_list = list(trees)
    if not tree_list:
        return np.empty(0, dtype=np.float64)

    parents = np.asarray(tree_list, dtype=np.int64)
    if parents.ndim != 2:
        raise ValueError("trees must form a two-dimensional parent array")
    n = int(parents.shape[1])
    scores = np.asarray(edge_scores, dtype=np.float64)
    if scores.shape != (n + 1, n):
        raise ValueError(
            f"edge_scores must have shape {(n + 1, n)}, got {scores.shape}"
        )
    if np.any(parents < 0) or np.any(parents > n):
        raise ValueError("tree contains an invalid parent index")

    children = np.arange(n, dtype=np.int64)
    return scores[parents, children].sum(axis=1)


def _tree_structure_bucket(parent: np.ndarray) -> tuple[int, int, int]:
    """Coarse topology bucket used for deterministic frontier diversity."""
    arr = np.asarray(parent, dtype=np.int64)
    n = len(arr)
    root = n
    outdegree = np.bincount(arr, minlength=n + 1)
    root_degree = int(outdegree[root])
    leaf_count = int(np.count_nonzero(outdegree[:n] == 0))

    max_depth = 0
    for node in range(n):
        depth = 0
        current = node
        visited = {node}
        while int(arr[current]) != root:
            current = int(arr[current])
            if current in visited:
                raise ValueError("invalid cyclic parent vector")
            visited.add(current)
            depth += 1
            if depth > n:
                raise ValueError("parent chain does not reach the root")
        max_depth = max(max_depth, depth + 1)

    return root_degree, leaf_count, int(max_depth)


def _select_structurally_diverse_indices(
    trees: Sequence[np.ndarray],
    priority_scores: np.ndarray,
    width: int,
    excluded: set[int] | None = None,
) -> list[int]:
    """Select trees round-robin across coarse topology buckets."""
    if width <= 0:
        return []

    excluded_indices = excluded or set()
    scores = np.asarray(priority_scores, dtype=np.float64)
    buckets: dict[tuple[int, int, int], list[int]] = {}

    for index, tree in enumerate(trees):
        if index in excluded_indices:
            continue
        bucket = _tree_structure_bucket(
            np.asarray(tree, dtype=np.int64)
        )
        buckets.setdefault(bucket, []).append(index)

    for indices in buckets.values():
        indices.sort(key=lambda index: (-float(scores[index]), int(index)))

    selected: list[int] = []
    bucket_order = sorted(buckets)
    positions = {bucket: 0 for bucket in bucket_order}

    while len(selected) < width and bucket_order:
        remaining: list[tuple[int, int, int]] = []
        for bucket in bucket_order:
            position = positions[bucket]
            indices = buckets[bucket]
            if position < len(indices):
                selected.append(int(indices[position]))
                positions[bucket] += 1
            if positions[bucket] < len(indices):
                remaining.append(bucket)
            if len(selected) >= width:
                break
        bucket_order = remaining

    return selected[:width]



def _select_edge_diverse_indices(
    trees: Sequence[np.ndarray],
    priority_scores: np.ndarray,
    width: int,
    excluded: set[int] | None = None,
) -> list[int]:
    """Select trees by round-robin coverage of parent-child assignments.

    Coarse shape buckets (depth, root degree and leaf count) can collapse many
    distinct topologies into the same bucket.  This selector instead reserves
    coverage for concrete ``(child, parent)`` assignments, prioritizing rare
    edges and high-scoring trees within each edge bucket.
    """
    if width <= 0:
        return []
    excluded_indices = excluded or set()
    scores = np.asarray(priority_scores, dtype=np.float64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, tree in enumerate(trees):
        if index in excluded_indices:
            continue
        arr = np.asarray(tree, dtype=np.int64)
        for child, parent in enumerate(arr):
            buckets.setdefault((int(child), int(parent)), []).append(index)

    for indices in buckets.values():
        indices.sort(key=lambda index: (-float(scores[index]), int(index)))

    # Rare assignments are visited first so common trunk edges cannot consume
    # the entire diversity allocation.
    bucket_order = sorted(buckets, key=lambda bucket: (len(buckets[bucket]), bucket))
    positions = {bucket: 0 for bucket in bucket_order}
    selected: list[int] = []
    selected_set: set[int] = set()

    while len(selected) < width and bucket_order:
        remaining: list[tuple[int, int]] = []
        for bucket in bucket_order:
            indices = buckets[bucket]
            position = positions[bucket]
            while position < len(indices) and indices[position] in selected_set:
                position += 1
            positions[bucket] = position
            if position < len(indices):
                index = int(indices[position])
                selected.append(index)
                selected_set.add(index)
                positions[bucket] += 1
            if positions[bucket] < len(indices):
                remaining.append(bucket)
            if len(selected) >= width:
                break
        bucket_order = remaining

    return selected[:width]

def _score_ranks(values: np.ndarray) -> np.ndarray:
    """Return deterministic one-based descending ranks."""
    scores = np.asarray(values, dtype=np.float64)
    order = np.lexsort((np.arange(len(scores)), -scores))
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int64)
    return ranks


def _select_frontier_seeds(
    trees: Sequence[np.ndarray],
    model_log_probs: np.ndarray,
    containment_edge_scores: np.ndarray,
    width: int,
    aggregation: str,
    *,
    strategy: str = "neural",
    data_fraction: float = 0.25,
    diversity_fraction: float = 0.25,
    previous_scores: np.ndarray | None = None,
    previous_fraction: float = 0.0,
    diagnostic_tree: np.ndarray | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Select expansion seeds from neural, data, structure, and prior-beam views.

    ``previous_scores`` are the final scores used to retain the immediately
    preceding fresh layer.  Reusing part of that ranking at the next hop keeps
    data-supported bridge trees from being re-ranked solely by the neural and
    containment surrogates.
    """
    tree_list = [np.asarray(tree, dtype=np.int64) for tree in trees]
    count = len(tree_list)
    if strategy not in {"neural", "containment", "hybrid"}:
        raise ValueError("strategy must be neural, containment or hybrid")
    if not 0.0 <= data_fraction <= 1.0:
        raise ValueError("data_fraction must be in [0, 1]")
    if not 0.0 <= diversity_fraction <= 1.0:
        raise ValueError("diversity_fraction must be in [0, 1]")
    if not 0.0 <= previous_fraction <= 1.0:
        raise ValueError("previous_fraction must be in [0, 1]")
    if strategy == "hybrid" and data_fraction + diversity_fraction > 1.0 + 1e-12:
        raise ValueError("data_fraction + diversity_fraction cannot exceed 1")

    neural_scores = _aggregate_model_scores(model_log_probs, aggregation)
    data_scores = score_trees_by_edges(tree_list, containment_edge_scores)
    prior_scores = None
    if previous_scores is not None:
        prior_scores = np.asarray(previous_scores, dtype=np.float64)
        if prior_scores.shape != (count,):
            raise ValueError("previous_scores must align with frontier trees")

    target_width = count if width <= 0 else min(int(width), count)
    selected: list[int] = []
    selected_set: set[int] = set()
    selected_sources: list[str] = []
    source_counts = {
        "fresh_score": 0,
        "neural": 0,
        "containment": 0,
        "diversity": 0,
        "fill": 0,
    }

    def add_indices(indices: Sequence[int], source: str) -> None:
        for index in indices:
            index = int(index)
            if index in selected_set:
                continue
            selected.append(index)
            selected_set.add(index)
            selected_sources.append(source)
            source_counts[source] += 1
            if len(selected) >= target_width:
                break

    if target_width == count:
        add_indices(range(count), "fill")
    else:
        fresh_slots = 0
        if prior_scores is not None and previous_fraction > 0.0:
            fresh_slots = min(
                target_width,
                int(round(target_width * previous_fraction)),
            )
            prior_order = np.lexsort((np.arange(count), -prior_scores))
            add_indices(prior_order[:fresh_slots], "fresh_score")

        remaining = target_width - len(selected)
        if remaining > 0:
            if strategy == "neural":
                neural_slots = remaining
                data_slots = 0
                diversity_slots = 0
                fill_priority = neural_scores
            elif strategy == "containment":
                diversity_slots = int(round(remaining * diversity_fraction))
                data_slots = remaining - diversity_slots
                neural_slots = 0
                fill_priority = data_scores
            else:
                total_nonfresh = max(1e-12, 1.0)
                data_slots = int(round(remaining * data_fraction / total_nonfresh))
                diversity_slots = int(
                    round(remaining * diversity_fraction / total_nonfresh)
                )
                if data_slots + diversity_slots > remaining:
                    diversity_slots = remaining - data_slots
                neural_slots = remaining - data_slots - diversity_slots
                fill_priority = (
                    _standardize_scores(neural_scores)
                    + _standardize_scores(data_scores)
                    + (
                        _standardize_scores(prior_scores)
                        if prior_scores is not None
                        else 0.0
                    )
                )

            if neural_slots > 0 and len(selected) < target_width:
                add_indices(
                    _select_neural_indices(
                        model_log_probs,
                        neural_slots,
                        aggregation,
                    ),
                    "neural",
                )

            if data_slots > 0 and len(selected) < target_width:
                data_order = np.lexsort((np.arange(count), -data_scores))
                add_indices(data_order[:data_slots], "containment")

            if diversity_slots > 0 and len(selected) < target_width:
                diversity_priority = (
                    data_scores if strategy == "containment" else fill_priority
                )
                add_indices(
                    _select_edge_diverse_indices(
                        tree_list,
                        diversity_priority,
                        diversity_slots,
                        excluded=selected_set,
                    ),
                    "diversity",
                )

            if len(selected) < target_width:
                fill_order = np.lexsort((np.arange(count), -fill_priority))
                add_indices(fill_order, "fill")

    selected_indices = selected[:target_width]
    selected_sources = selected_sources[:target_width]
    selected_set = set(selected_indices)
    diagnostics: dict[str, object] = {
        "strategy": strategy,
        "frontier_count": int(count),
        "selected_count": int(len(selected_indices)),
        "source_counts": {key: int(value) for key, value in source_counts.items()},
        "previous_score_available": bool(prior_scores is not None),
        "previous_fraction": float(previous_fraction),
        # Internal: consumed by deterministic_beam_closure and removed before
        # the JSON-facing diagnostics are emitted.
        "_selected_sources": list(selected_sources),
    }

    if diagnostic_tree is not None and count > 0:
        target = np.asarray(diagnostic_tree, dtype=np.int64)
        parents = np.asarray(tree_list, dtype=np.int64)
        if target.shape != (parents.shape[1],):
            raise ValueError("diagnostic_tree has incompatible shape")
        distances = np.count_nonzero(parents != target[None, :], axis=1)
        min_distance = int(distances.min())
        nearest = np.flatnonzero(distances == min_distance)
        neural_ranks = _score_ranks(neural_scores)
        data_ranks = _score_ranks(data_scores)
        prior_ranks = _score_ranks(prior_scores) if prior_scores is not None else None
        selected_nearest = [int(i) for i in nearest if int(i) in selected_set]
        selected_nearest_tree = tree_list[selected_nearest[0]] if selected_nearest else None
        one_hop_reaches_target = None
        if selected_nearest_tree is not None and min_distance == 1:
            target_key = tree_key(target)
            one_hop_reaches_target = any(
                tree_key(neighbour) == target_key
                for neighbour in reattachment_neighbors(selected_nearest_tree)
            )
        diagnostics.update({
            "nearest_frontier_parent_distance": min_distance,
            "nearest_frontier_neural_rank": int(neural_ranks[nearest].min()),
            "nearest_frontier_data_rank": int(data_ranks[nearest].min()),
            "nearest_frontier_previous_rank": (
                int(prior_ranks[nearest].min()) if prior_ranks is not None else None
            ),
            "nearest_frontier_selected": bool(selected_nearest),
            "nearest_frontier_selected_tree": (
                [int(x) for x in selected_nearest_tree]
                if selected_nearest_tree is not None else None
            ),
            "nearest_selected_one_hop_reaches_target": one_hop_reaches_target,
            "nearest_frontier_count": int(len(nearest)),
        })

    seeds = [tree_list[index] for index in selected_indices]
    return seeds, diagnostics

def _standardize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values.copy()
    centre = float(np.mean(values))
    scale = float(np.std(values))
    if not np.isfinite(scale) or scale < 1e-12:
        return np.zeros_like(values)
    return (values - centre) / scale


def _rank_with_diversity(
    records: Sequence[tuple[tuple[int, ...], float, int, int]],
    width: int,
    diversity_fraction: float,
) -> list[tuple[tuple[int, ...], float, int, int]]:
    """Retain global top scores plus moved-edge diversity.

    Diversity buckets use ``(moved_child, new_parent)`` rather than only the
    moved child.  This prevents one dominant parent destination from consuming
    the entire diversity allocation.
    """
    if width <= 0 or not records:
        return []
    ordered = sorted(records, key=lambda item: item[1], reverse=True)
    if len(ordered) <= width or diversity_fraction <= 0.0:
        return ordered[:width]

    diverse_slots = min(
        width,
        max(1, int(round(width * diversity_fraction))),
    )
    global_slots = width - diverse_slots
    selected = ordered[:global_slots]
    selected_keys = {item[0] for item in selected}

    buckets: dict[
        tuple[int, int],
        list[tuple[tuple[int, ...], float, int, int]],
    ] = {}
    for record in ordered[global_slots:]:
        buckets.setdefault((int(record[2]), int(record[3])), []).append(record)

    bucket_ids = sorted(buckets)
    positions = {bucket: 0 for bucket in bucket_ids}
    while len(selected) < width and bucket_ids:
        next_bucket_ids: list[tuple[int, int]] = []
        for bucket in bucket_ids:
            items = buckets[bucket]
            position = positions[bucket]
            while position < len(items) and items[position][0] in selected_keys:
                position += 1
            positions[bucket] = position
            if position < len(items):
                item = items[position]
                selected.append(item)
                selected_keys.add(item[0])
                positions[bucket] += 1
            if positions[bucket] < len(items):
                next_bucket_ids.append(bucket)
            if len(selected) >= width:
                break
        bucket_ids = next_bucket_ids

    if len(selected) < width:
        for item in ordered:
            if item[0] not in selected_keys:
                selected.append(item)
                selected_keys.add(item[0])
                if len(selected) >= width:
                    break
    return selected[:width]


def _parent_hamming(parent: Sequence[int], target: Sequence[int]) -> int:
    a = np.asarray(parent, dtype=np.int64)
    b = np.asarray(target, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("parent vectors have incompatible shapes")
    return int(np.count_nonzero(a != b))


def _nearest_tree_summary(
    trees: Sequence[np.ndarray],
    diagnostic_tree: np.ndarray | None,
) -> dict[str, object]:
    if diagnostic_tree is None or not trees:
        return {
            "min_parent_distance": None,
            "nearest_tree": None,
        }
    target = np.asarray(diagnostic_tree, dtype=np.int64)
    best_tree = None
    best_distance = None
    for tree in trees:
        distance = _parent_hamming(tree, target)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_tree = np.asarray(tree, dtype=np.int64)
            if distance == 0:
                break
    return {
        "min_parent_distance": int(best_distance),
        "nearest_tree": [int(x) for x in best_tree],
    }


def _bounded_neighbour_beam(
    seeds: Sequence[np.ndarray],
    edge_scores: np.ndarray,
    logz: np.ndarray,
    width: int,
    aggregation: str,
    excluded_keys: set[tuple[int, ...]],
    *,
    G: np.ndarray | None = None,
    alpha: float = 0.01,
    beta: float = 0.10,
    beam_score: str = "neural",
    hybrid_weight: float = 0.5,
    likelihood_prescreen_width: int = 100000,
    likelihood_em_steps: int = 12,
    diversity_fraction: float = 0.0,
    seed_sources: Sequence[str] | None = None,
    protected_neural_seed_count: int = 0,
    protected_data_seed_count: int = 0,
    protected_fresh_seed_count: int = 0,
    diagnostic_tree: np.ndarray | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Generate legal one-edge neighbours and retain a bounded ranked beam.

    Diagnostics distinguish three stages: generated neighbours, the neural
    prescreen, and the final retained beam.  This is necessary to determine
    whether a bridge tree was never generated, removed by the prescreen, or
    removed by the final ranking.
    """
    diagnostic_key = (
        tree_key(np.asarray(diagnostic_tree, dtype=np.int64))
        if diagnostic_tree is not None
        else None
    )
    empty = {
        "generated_attempts": 0,
        "generated": 0,  # backward-compatible alias
        "prescreened_unique": 0,
        "unique_generated": 0,  # deprecated alias for prescreened_unique
        "prescreened": 0,
        "retained": 0,
        "raw_hit": False,
        "retained_hit": False,
        "min_generated_parent_distance": None,
        "nearest_generated_tree": None,
        "min_prescreened_parent_distance": None,
        "nearest_prescreened_tree": None,
        "min_retained_parent_distance": None,
        "nearest_retained_tree": None,
    }
    if width <= 0 or not seeds:
        return [], empty
    if beam_score not in {"neural", "isa", "hybrid"}:
        raise ValueError("beam_score must be neural, isa or hybrid")
    if beam_score != "neural" and G is None:
        raise ValueError("G is required for ISA or hybrid beam scoring")

    seed_log_probs = _tree_log_probs(seeds, edge_scores, logz)
    prescreen_width = (
        width
        if beam_score == "neural"
        else max(width, int(likelihood_prescreen_width))
    )
    containment_scores = (
        compute_containment_edge_scores(np.asarray(G, dtype=np.int8))
        if beam_score != "neural"
        else None
    )
    seed_data_scores = (
        score_trees_by_edges(seeds, containment_scores)
        if containment_scores is not None
        else np.zeros(len(seeds), dtype=np.float64)
    )
    if seed_sources is None:
        seed_sources = ["unknown"] * len(seeds)
    else:
        seed_sources = [str(source) for source in seed_sources]
        if len(seed_sources) != len(seeds):
            raise ValueError("seed_sources must align with seeds")
    protection_limits = {
        "neural": int(protected_neural_seed_count),
        "containment": int(protected_data_seed_count),
        "fresh_score": int(protected_fresh_seed_count),
    }
    protected_seed_indices: set[int] = set()
    protected_seen = {key: 0 for key in protection_limits}
    for seed_idx, source in enumerate(seed_sources):
        limit = protection_limits.get(source, 0)
        if limit > 0 and protected_seen[source] < limit:
            protected_seed_indices.add(int(seed_idx))
            protected_seen[source] += 1

    # Each retained record stores both the neural proposal score and a cheap
    # data-containment score.  For ISA/hybrid beams the prescreen is the union
    # of neural-top and data-top candidates; this prevents the neural proposal
    # from deleting data-supported bridge trees before likelihood scoring.
    # record = (neural_score, data_score, moved_child, new_parent, source_seed)
    neural_store: dict[
        tuple[int, ...], tuple[float, tuple[float, float, int, int, int]]
    ] = {}
    data_store: dict[
        tuple[int, ...], tuple[float, tuple[float, float, int, int, int]]
    ] = {}
    neural_heap: list[tuple[float, tuple[int, ...]]] = []
    data_heap: list[tuple[float, tuple[int, ...]]] = []
    protected_store: dict[
        tuple[int, ...], tuple[float, float, int, int, int]
    ] = {}
    generated_attempts = 0
    raw_hit = False
    min_generated_distance: int | None = None
    nearest_generated: tuple[int, ...] | None = None

    def update_top(
        store: dict[tuple[int, ...], tuple[float, tuple[float, float, int, int, int]]],
        heap: list[tuple[float, tuple[int, ...]]],
        key: tuple[int, ...],
        rank_score: float,
        record: tuple[float, float, int, int, int],
        capacity: int,
    ) -> None:
        if capacity <= 0 or key in store:
            return
        if len(store) < capacity:
            store[key] = (float(rank_score), record)
            heapq.heappush(heap, (float(rank_score), key))
            return
        while heap:
            score, old_key = heap[0]
            current = store.get(old_key)
            if current is not None and current[0] == score:
                break
            heapq.heappop(heap)
        if heap and rank_score <= heap[0][0]:
            return
        if heap:
            _, old_key = heapq.heappop(heap)
            store.pop(old_key, None)
        store[key] = (float(rank_score), record)
        heapq.heappush(heap, (float(rank_score), key))

    for seed_idx, seed in enumerate(seeds):
        base_lp = seed_log_probs[seed_idx]
        base_data_score = float(seed_data_scores[seed_idx])
        for neighbour, child, old_parent, new_parent in reattachment_neighbors(
            seed,
            with_move=True,
        ):
            generated_attempts += 1
            key = tree_key(neighbour)
            if diagnostic_tree is not None:
                distance = _parent_hamming(neighbour, diagnostic_tree)
                if min_generated_distance is None or distance < min_generated_distance:
                    min_generated_distance = int(distance)
                    nearest_generated = key
            if diagnostic_key is not None and key == diagnostic_key:
                raw_hit = True
            if key in excluded_keys:
                continue

            neighbour_lp = (
                base_lp
                - edge_scores[:, old_parent, child]
                + edge_scores[:, new_parent, child]
            )
            neural_score = float(
                _aggregate_model_scores(neighbour_lp, aggregation)[0]
            )
            if containment_scores is None:
                data_score = 0.0
            else:
                data_score = float(
                    base_data_score
                    - containment_scores[old_parent, child]
                    + containment_scores[new_parent, child]
                )
            record = (
                neural_score,
                data_score,
                int(child),
                int(new_parent),
                int(seed_idx),
            )
            if seed_idx in protected_seed_indices:
                protected_store.setdefault(key, record)
            update_top(
                neural_store,
                neural_heap,
                key,
                neural_score,
                record,
                prescreen_width,
            )
            if beam_score != "neural":
                update_top(
                    data_store,
                    data_heap,
                    key,
                    data_score,
                    record,
                    prescreen_width,
                )

    protected_order = sorted(
        protected_store,
        key=lambda key: (
            -max(
                float(protected_store[key][0]),
                float(protected_store[key][1]),
            ),
            key,
        ),
    )
    selected_keys: list[tuple[int, ...]] = []
    selected_set: set[tuple[int, ...]] = set()
    for key in protected_order:
        if len(selected_keys) >= prescreen_width:
            break
        selected_keys.append(key)
        selected_set.add(key)

    neural_order = [
        key
        for key, _ in sorted(
            neural_store.items(),
            key=lambda item: (-item[1][0], item[0]),
        )
    ]
    data_order = [
        key
        for key, _ in sorted(
            data_store.items(),
            key=lambda item: (-item[1][0], item[0]),
        )
    ]
    if beam_score == "neural":
        for key in neural_order:
            if len(selected_keys) >= prescreen_width:
                break
            if key not in selected_set:
                selected_keys.append(key)
                selected_set.add(key)
    else:
        remaining = max(0, prescreen_width - len(selected_keys))
        data_slots = remaining // 2
        for key in data_order[:data_slots]:
            if key not in selected_set:
                selected_keys.append(key)
                selected_set.add(key)
        for key in neural_order:
            if len(selected_keys) >= prescreen_width:
                break
            if key not in selected_set:
                selected_keys.append(key)
                selected_set.add(key)
        if len(selected_keys) < prescreen_width:
            for key in data_order[data_slots:]:
                if len(selected_keys) >= prescreen_width:
                    break
                if key not in selected_set:
                    selected_keys.append(key)
                    selected_set.add(key)

    record_lookup = {
        key: value[1]
        for key, value in neural_store.items()
    }
    for key, value in data_store.items():
        record_lookup.setdefault(key, value[1])
    for key, value in protected_store.items():
        record_lookup.setdefault(key, value)
    prescreen_records = [
        (key, *record_lookup[key])
        for key in selected_keys
    ]
    if not prescreen_records:
        result = dict(empty)
        result.update({
            "generated_attempts": int(generated_attempts),
            "generated": int(generated_attempts),
            "raw_hit": bool(raw_hit),
            "min_generated_parent_distance": min_generated_distance,
            "nearest_generated_tree": (
                list(nearest_generated) if nearest_generated is not None else None
            ),
        })
        return [], result

    keys = [record[0] for record in prescreen_records]
    neural_scores = np.asarray(
        [record[1] for record in prescreen_records],
        dtype=np.float64,
    )
    data_prescreen_scores = np.asarray(
        [record[2] for record in prescreen_records],
        dtype=np.float64,
    )
    moved_children = [record[3] for record in prescreen_records]
    new_parents = [record[4] for record in prescreen_records]
    source_seeds = [record[5] for record in prescreen_records]
    trees = [np.asarray(key, dtype=np.int64) for key in keys]
    prescreen_nearest = _nearest_tree_summary(trees, diagnostic_tree)

    if beam_score == "neural":
        final_scores = neural_scores
        isa_seconds = 0.0
    else:
        isa_started = perf_counter()
        isa_scores = score_tree_pool_isa_fast(
            np.asarray(G, dtype=np.int8),
            trees,
            alpha=float(alpha),
            beta=float(beta),
            em_steps=int(likelihood_em_steps),
        )
        isa_seconds = float(perf_counter() - isa_started)
        if beam_score == "isa":
            final_scores = isa_scores
        else:
            final_scores = (
                float(hybrid_weight) * _standardize_scores(neural_scores)
                + (1.0 - float(hybrid_weight))
                * _standardize_scores(isa_scores)
            )

    ranked_records = [
        (
            keys[index],
            float(final_scores[index]),
            int(moved_children[index]),
            int(new_parents[index]),
        )
        for index in range(len(keys))
    ]
    selected = _rank_with_diversity(
        ranked_records,
        width=int(width),
        diversity_fraction=float(diversity_fraction),
    )
    selected_trees = [
        np.asarray(key, dtype=np.int64)
        for key, _, _, _ in selected
    ]
    retained_keys = {item[0] for item in selected}
    retained_nearest = _nearest_tree_summary(selected_trees, diagnostic_tree)
    score_lookup = {key: float(score) for key, score, _, _ in ranked_records}
    retained_final_scores = [score_lookup[tree_key(tree)] for tree in selected_trees]

    return selected_trees, {
        "generated_attempts": int(generated_attempts),
        "generated": int(generated_attempts),
        "prescreened_unique": int(len(prescreen_records)),
        "unique_generated": int(len(prescreen_records)),
        "prescreened": int(len(prescreen_records)),
        "retained": int(len(selected_trees)),
        "raw_hit": bool(raw_hit),
        "retained_hit": bool(
            diagnostic_key is not None and diagnostic_key in retained_keys
        ),
        "beam_score": beam_score,
        "isa_scoring_seconds": float(isa_seconds),
        "min_generated_parent_distance": min_generated_distance,
        "nearest_generated_tree": (
            list(nearest_generated) if nearest_generated is not None else None
        ),
        "min_prescreened_parent_distance": prescreen_nearest[
            "min_parent_distance"
        ],
        "nearest_prescreened_tree": prescreen_nearest["nearest_tree"],
        "min_retained_parent_distance": retained_nearest[
            "min_parent_distance"
        ],
        "nearest_retained_tree": retained_nearest["nearest_tree"],
        "source_seed_count": int(len(set(source_seeds))),
        "prescreen_mode": (
            ("neural_protected_union" if protected_store else "neural")
            if beam_score == "neural"
            else (
                "protected_neural_containment_union"
                if protected_store
                else "neural_containment_union"
            )
        ),
        "protected_seed_count": int(len(protected_seed_indices)),
        "protected_candidate_count": int(len(protected_store)),
        "prescreen_data_score_mean": float(np.mean(data_prescreen_scores)),
        "_retained_final_scores": retained_final_scores,
    }


def deterministic_beam_closure(
    initial_trees: Sequence[np.ndarray],
    models: Sequence[ArborescencePosterior],
    G: np.ndarray,
    alpha: float,
    beta: float,
    missing: float,
    *,
    hops: int,
    beam_width: int,
    seed_width: int = 0,
    aggregation: str = "logmeanexp",
    beam_score: str = "neural",
    hybrid_weight: float = 0.5,
    likelihood_prescreen_width: int = 100000,
    likelihood_em_steps: int = 12,
    diversity_fraction: float = 0.0,
    frontier_seed_strategy: str = "neural",
    frontier_data_fraction: float = 0.25,
    frontier_diversity_fraction: float = 0.25,
    frontier_fresh_score_fraction: float = 0.50,
    protected_neural_seed_count: int = 128,
    protected_data_seed_count: int = 128,
    protected_fresh_seed_count: int = 128,
    diagnostic_tree: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[dict]]:
    """Expand candidates with deterministic legal reattachments."""
    pool = unique_trees(initial_trees)
    if hops <= 0 or not pool:
        return pool, []
    if not models:
        raise ValueError("deterministic closure requires at least one model")
    if beam_width <= 0:
        raise ValueError("beam_width must be positive when deterministic_hops > 0")

    diagnostic_key = (
        tree_key(np.asarray(diagnostic_tree, dtype=np.int64))
        if diagnostic_tree is not None
        else None
    )
    edge_scores, logz = _model_edge_scores_and_logz(
        models,
        G,
        alpha,
        beta,
        missing,
    )
    containment_edge_scores = compute_containment_edge_scores(G)
    pool_keys = {tree_key(tree) for tree in pool}
    expanded_keys: set[tuple[int, ...]] = set()
    hop_stats: list[dict] = []
    fresh_layer: list[np.ndarray] = []
    fresh_scores: list[float] = []

    for hop in range(1, hops + 1):
        started = perf_counter()

        # Use a layered frontier after the first hop.  Bridge trees generated
        # and retained at hop h must receive a genuine chance to be expanded
        # at hop h+1; mixing them immediately with every older unexpanded tree
        # allowed high-scoring old modes to starve the new bridge layer.  If a
        # layer is smaller than the requested seed width, fill from the global
        # unexpanded pool so useful old posterior candidates are not stranded.
        if hop > 1 and fresh_layer:
            fresh_frontier = [
                tree
                for tree in fresh_layer
                if tree_key(tree) not in expanded_keys
            ]
            frontier = list(fresh_frontier)
            frontier_mode = "fresh_layer"
            if seed_width > 0 and len(frontier) < seed_width:
                fresh_keys = {tree_key(tree) for tree in frontier}
                for tree in pool:
                    key = tree_key(tree)
                    if key in expanded_keys or key in fresh_keys:
                        continue
                    frontier.append(tree)
                    fresh_keys.add(key)
                    if len(frontier) >= seed_width:
                        break
                frontier_mode = "fresh_layer_plus_global_fill"
        else:
            frontier = [
                tree
                for tree in pool
                if tree_key(tree) not in expanded_keys
            ]
            frontier_mode = "global_unexpanded"
        previous_scores = None
        if hop > 1 and fresh_layer and frontier_mode.startswith("fresh_layer"):
            score_by_key = {
                tree_key(tree): float(score)
                for tree, score in zip(fresh_layer, fresh_scores)
            }
            finite_fresh = [float(x) for x in fresh_scores if np.isfinite(x)]
            fill_score = (min(finite_fresh) - 1.0) if finite_fresh else -1.0e12
            previous_scores = np.asarray(
                [score_by_key.get(tree_key(tree), fill_score) for tree in frontier],
                dtype=np.float64,
            )
        if not frontier:
            break

        frontier_log_probs = _tree_log_probs(
            frontier,
            edge_scores,
            logz,
        )
        seeds, seed_info = _select_frontier_seeds(
            frontier,
            frontier_log_probs,
            containment_edge_scores,
            seed_width,
            aggregation,
            strategy=frontier_seed_strategy,
            data_fraction=frontier_data_fraction,
            diversity_fraction=frontier_diversity_fraction,
            previous_scores=previous_scores,
            previous_fraction=(
                frontier_fresh_score_fraction
                if previous_scores is not None
                else 0.0
            ),
            diagnostic_tree=diagnostic_tree,
        )
        seed_sources = list(seed_info.pop("_selected_sources", []))
        seed_keys = {tree_key(tree) for tree in seeds}
        expanded_keys.update(seed_keys)

        new_trees, stats = _bounded_neighbour_beam(
            seeds,
            edge_scores,
            logz,
            beam_width,
            aggregation,
            pool_keys,
            G=G,
            alpha=alpha,
            beta=beta,
            beam_score=beam_score,
            hybrid_weight=hybrid_weight,
            likelihood_prescreen_width=likelihood_prescreen_width,
            likelihood_em_steps=likelihood_em_steps,
            diversity_fraction=diversity_fraction,
            seed_sources=seed_sources,
            protected_neural_seed_count=protected_neural_seed_count,
            protected_data_seed_count=protected_data_seed_count,
            protected_fresh_seed_count=protected_fresh_seed_count,
            diagnostic_tree=diagnostic_tree,
        )
        retained_scores = list(stats.pop("_retained_final_scores", []))
        for tree in new_trees:
            pool_keys.add(tree_key(tree))
        pool.extend(new_trees)
        fresh_layer = list(new_trees)
        fresh_scores = retained_scores

        stats.update(
            {
                "hop": int(hop),
                "frontier_size": int(len(frontier)),
                "frontier_mode": frontier_mode,
                "seed_count": int(len(seeds)),
                "expanded_unique_total": int(len(expanded_keys)),
                "pool_size_after": int(len(pool)),
                "seed_selection": seed_info,
                "seconds": float(perf_counter() - started),
            }
        )
        hop_stats.append(stats)

        if not new_trees:
            break

    return pool, hop_stats



def _summarize_stage_hits(initial_hit: bool, hop_stats: Sequence[dict]) -> list[dict]:
    """Build independent cumulative raw and retained hit diagnostics."""
    raw_seen = bool(initial_hit)
    beam_seen = bool(initial_hit)
    stage_hops: list[dict] = []
    for stats in hop_stats:
        raw_seen = bool(raw_seen or stats.get("raw_hit", False))
        beam_seen = bool(beam_seen or stats.get("retained_hit", False))
        stage_hops.append(
            {
                "hop": int(stats["hop"]),
                "raw_hit": bool(stats.get("raw_hit", False)),
                "retained_hit": bool(stats.get("retained_hit", False)),
                "raw_cumulative_hit": raw_seen,
                "beam_cumulative_hit": beam_seen,
                "min_generated_parent_distance": stats.get(
                    "min_generated_parent_distance"
                ),
                "min_prescreened_parent_distance": stats.get(
                    "min_prescreened_parent_distance"
                ),
                "min_retained_parent_distance": stats.get(
                    "min_retained_parent_distance"
                ),
            }
        )
    return stage_hops

def generate_candidate_pool(
    G: np.ndarray,
    alpha: float = 0.01,
    beta: float = 0.10,
    config: CandidateConfig | None = None,
    include_tree: np.ndarray | None = None,
    diagnostic_tree: np.ndarray | None = None,
) -> tuple[list[np.ndarray], dict]:
    cfg = config or CandidateConfig()
    G = np.asarray(G, dtype=np.int8)
    n = G.shape[1]
    total = number_of_rooted_trees(n)
    if n <= cfg.exact_max_n and total <= cfg.exact_max_trees:
        trees = list(enumerate_rooted_trees(n, max_trees=cfg.exact_max_trees))
        if include_tree is not None:
            trees.append(np.asarray(include_tree, dtype=np.int64))
        pool = unique_trees(trees)
        diagnostic_key = (
            tree_key(diagnostic_tree)
            if diagnostic_tree is not None
            else None
        )
        return pool, {
            "mode": "exact",
            "total_space": total,
            "pool_size": len(pool),
            "stage_diagnostics": {
                "initial_pool_hit": bool(
                    diagnostic_key is not None
                    and diagnostic_key in {tree_key(tree) for tree in pool}
                ),
                "hops": [],
            },
        }

    started = perf_counter()
    rng = np.random.default_rng(cfg.seed)
    missing = float((G < 0).mean())
    trees: list[np.ndarray] = []
    source_counts: dict[str, int] = {}

    greedy, _ = greedy_tree(G, alpha=alpha, beta=beta, missing=missing)
    trees.append(greedy)
    source_counts["greedy"] = 1

    models, model_sources = _load_or_train_models(G, alpha, beta, cfg)
    sampler_info: list[dict[str, object]] = []
    for model_idx, model in enumerate(models):
        model_rng = np.random.default_rng(cfg.seed + 104729 * (model_idx + 1))
        burn = None if cfg.posterior_burn == 0 else int(cfg.posterior_burn)
        samples, _, diagnostics = model.sample_trees_with_diagnostics(
            G,
            n_samples=cfg.posterior_samples,
            alpha=alpha,
            beta=beta,
            missing=missing,
            rng=model_rng,
            sampler=cfg.posterior_sampler,
            chains=cfg.posterior_chains,
            burn=burn,
            thin=cfg.posterior_thin,
            initialization=cfg.posterior_initialization,
            wilson_max_steps=cfg.wilson_max_steps,
            compare_exact_marginals=cfg.sampler_diagnostics,
        )
        if diagnostic_tree is not None:
            log_prob = model.log_prob_parent(
                G,
                np.asarray(diagnostic_tree, dtype=np.int64),
                alpha=alpha,
                beta=beta,
                missing=missing,
            )
            probability = float(np.exp(log_prob)) if log_prob > -745 else 0.0
            if probability >= 1.0:
                expected_hit = 1.0
            elif probability <= 0.0 or cfg.posterior_samples <= 0:
                expected_hit = 0.0
            else:
                expected_hit = float(
                    -np.expm1(cfg.posterior_samples * np.log1p(-probability))
                )
            truth_key = tree_key(np.asarray(diagnostic_tree, dtype=np.int64))
            diagnostics.update({
                "true_tree_log_prob": float(log_prob),
                "true_tree_probability": probability,
                "expected_independent_hit_probability": expected_hit,
                "observed_true_tree_hit": bool(
                    truth_key in {tree_key(sample) for sample in samples}
                ),
            })
        diagnostics["model_index"] = int(model_idx)
        diagnostics["model_source"] = str(model_sources[model_idx])
        sampler_info.append(diagnostics)

        trees.extend(samples)
        map_parent, _, _ = model.map_tree(
            G,
            alpha=alpha,
            beta=beta,
            missing=missing,
        )
        trees.append(map_parent)
        source_counts[f"posterior_model_{model_idx}"] = int(len(samples))
        source_counts[f"map_model_{model_idx}"] = 1

    seeds = unique_trees(trees)
    for k in range(cfg.perturbations):
        base = seeds[k % len(seeds)]
        trees.append(perturb_tree(base, rng, moves=1 + (k % 3)))
    source_counts["random_perturbations"] = int(cfg.perturbations)

    random_trees = random_tree_pool(n, cfg.random_trees, seed=cfg.seed + 17)
    trees.extend(random_trees)
    source_counts["random_trees"] = int(len(random_trees))

    if include_tree is not None:
        trees.append(np.asarray(include_tree, dtype=np.int64))
        source_counts["injected"] = 1

    initial_pool = unique_trees(trees)
    pool, hop_stats = deterministic_beam_closure(
        initial_pool,
        models,
        G,
        alpha,
        beta,
        missing,
        hops=cfg.deterministic_hops,
        beam_width=cfg.beam_width,
        seed_width=cfg.closure_seed_width,
        aggregation=cfg.beam_aggregation,
        beam_score=cfg.beam_score,
        hybrid_weight=cfg.hybrid_weight,
        likelihood_prescreen_width=cfg.likelihood_prescreen_width,
        likelihood_em_steps=cfg.likelihood_em_steps,
        diversity_fraction=cfg.diversity_fraction,
        frontier_seed_strategy=cfg.frontier_seed_strategy,
        frontier_data_fraction=cfg.frontier_data_fraction,
        frontier_diversity_fraction=cfg.frontier_diversity_fraction,
        frontier_fresh_score_fraction=cfg.frontier_fresh_score_fraction,
        protected_neural_seed_count=cfg.protected_neural_seed_count,
        protected_data_seed_count=cfg.protected_data_seed_count,
        protected_fresh_seed_count=cfg.protected_fresh_seed_count,
        diagnostic_tree=diagnostic_tree,
    )

    diagnostic_key = (
        tree_key(diagnostic_tree)
        if diagnostic_tree is not None
        else None
    )
    initial_hit = bool(
        diagnostic_key is not None
        and diagnostic_key in {tree_key(tree) for tree in initial_pool}
    )
    stage_hops = _summarize_stage_hits(initial_hit, hop_stats)

    return pool, {
        "mode": "candidate",
        "total_space": total,
        "pool_size": len(pool),
        "initial_pool_size": len(initial_pool),
        "posterior_samples_per_model": cfg.posterior_samples,
        "posterior_sampler": cfg.posterior_sampler,
        "posterior_chains": cfg.posterior_chains,
        "posterior_burn": cfg.posterior_burn,
        "posterior_thin": cfg.posterior_thin,
        "posterior_initialization": cfg.posterior_initialization,
        "sampler_diagnostics": sampler_info,
        "model_count": len(models),
        "model_sources": model_sources,
        "perturbations": cfg.perturbations,
        "random_trees": cfg.random_trees,
        "deterministic_hops": cfg.deterministic_hops,
        "beam_width": cfg.beam_width,
        "closure_seed_width": cfg.closure_seed_width,
        "beam_aggregation": cfg.beam_aggregation,
        "beam_score": cfg.beam_score,
        "hybrid_weight": cfg.hybrid_weight,
        "likelihood_prescreen_width": cfg.likelihood_prescreen_width,
        "likelihood_em_steps": cfg.likelihood_em_steps,
        "diversity_fraction": cfg.diversity_fraction,
        "frontier_seed_strategy": cfg.frontier_seed_strategy,
        "frontier_data_fraction": cfg.frontier_data_fraction,
        "frontier_diversity_fraction": (
            cfg.frontier_diversity_fraction
        ),
        "frontier_fresh_score_fraction": cfg.frontier_fresh_score_fraction,
        "protected_neural_seed_count": cfg.protected_neural_seed_count,
        "protected_data_seed_count": cfg.protected_data_seed_count,
        "protected_fresh_seed_count": cfg.protected_fresh_seed_count,
        "closure_hops": hop_stats,
        "stage_diagnostics": {
            "initial_pool_hit": initial_hit,
            "hops": stage_hops,
        },
        "source_counts": source_counts,
        "seconds": float(perf_counter() - started),
        "contains_injected_tree": (
            include_tree is not None
            and tree_key(include_tree) in {tree_key(t) for t in pool}
        ),
    }
