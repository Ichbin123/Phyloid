"""Likelihood-tempered sequential Monte Carlo for rooted mutation trees.

The SMC path bridges an amortized neural ensemble and a fixed-error ISA
profile likelihood::

    pi_lambda(T | X) proportional to
        q_ensemble(T | X) ** (1 - lambda)
        * L_ISA(X | T) ** lambda,

where ``lambda`` increases adaptively from zero to one.  The neural posterior
is used as an efficient proposal, while data likelihood and reversible legal
reattachment moves can recover low-neural-probability topology modes.

This module intentionally implements the smallest auditable method first:
ISA-only likelihood, adaptive conditional-ESS temperatures, systematic
resampling, auditable single- and paired-reattachment kernels, and
all-visited-tree candidate collection.  An optional deterministic terminal
closure expands the final candidate archive without changing SMC weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import log
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from scipy.special import logsumexp

from amortclone import arborescence as arb
from amortclone.model import ArborescencePosterior
from amortclone.simulate import node_genotypes

from .likelihood import isa_tree_score_fixed_errors
from .trees import reattachment_neighbors, tree_key


Array = np.ndarray
Tree = np.ndarray


@dataclass(frozen=True)
class SMCConfig:
    """Configuration for likelihood-tempered tree SMC."""

    particles: int = 1000
    ess_target: float = 0.80
    resample_threshold: float = 0.50
    rejuvenation_steps: int = 3
    max_temperatures: int = 30
    min_temperature_increment: float = 1e-5
    seed: int = 0

    # Neural initialisation sampler.
    initial_sampler: str = "gibbs"  # gibbs | wilson
    initial_chains: int = 8
    initial_burn: int = 500
    initial_thin: int = 2
    initial_initialization: str = "mixed"  # map | random | mixed
    wilson_max_steps: int = 1_000_000

    # Fixed-error ISA profile likelihood.
    alpha: float = 0.01
    beta: float = 0.10
    likelihood_em_steps: int = 6
    likelihood_em_tol: float = 1e-6
    likelihood_pseudocount: float = 0.5
    likelihood_batch_size: int = 64

    # Rejuvenation mixture.  The paired kernel changes two parent assignments
    # simultaneously.  Invalid paired proposals are explicit self-loops, which
    # preserves a symmetric proposal without conditioning on validity.
    paired_move_probability: float = 0.0

    # Optional candidate-only expansion after the SMC path reaches its final
    # temperature.  This does not alter particles or importance weights.
    terminal_closure_hops: int = 0
    terminal_closure_source: str = "final"  # final | archive_top
    terminal_closure_max_seeds: int = 0  # 0 = every seed in the selected source
    # Staged closure controls. Every generated tree remains in the candidate
    # archive, while only a bounded ISA/data-diverse subset is expanded at the
    # next hop. This prevents a full two-hop combinatorial explosion.
    terminal_closure_beam_width: int = 5000
    terminal_closure_score: str = "isa"  # isa
    terminal_closure_diversity_fraction: float = 0.30
    terminal_closure_prescreen_width: int = 30000

    def __post_init__(self) -> None:
        if self.particles <= 0:
            raise ValueError("particles must be positive")
        if not 0.0 < self.ess_target <= 1.0:
            raise ValueError("ess_target must be in (0, 1]")
        if not 0.0 < self.resample_threshold <= 1.0:
            raise ValueError("resample_threshold must be in (0, 1]")
        if self.rejuvenation_steps < 0:
            raise ValueError("rejuvenation_steps cannot be negative")
        if self.max_temperatures <= 0:
            raise ValueError("max_temperatures must be positive")
        if not 0.0 < self.min_temperature_increment <= 1.0:
            raise ValueError("min_temperature_increment must be in (0, 1]")
        if self.initial_sampler not in {"gibbs", "wilson"}:
            raise ValueError("initial_sampler must be gibbs or wilson")
        if self.initial_chains <= 0:
            raise ValueError("initial_chains must be positive")
        if self.initial_burn < 0:
            raise ValueError("initial_burn cannot be negative")
        if self.initial_thin <= 0:
            raise ValueError("initial_thin must be positive")
        if self.initial_initialization not in {"map", "random", "mixed"}:
            raise ValueError("initial_initialization must be map, random or mixed")
        if self.wilson_max_steps <= 0:
            raise ValueError("wilson_max_steps must be positive")
        for name, value in (("alpha", self.alpha), ("beta", self.beta)):
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if self.likelihood_em_steps <= 0:
            raise ValueError("likelihood_em_steps must be positive")
        if self.likelihood_em_tol <= 0:
            raise ValueError("likelihood_em_tol must be positive")
        if self.likelihood_pseudocount < 0:
            raise ValueError("likelihood_pseudocount cannot be negative")
        if self.likelihood_batch_size <= 0:
            raise ValueError("likelihood_batch_size must be positive")
        if not 0.0 <= self.paired_move_probability <= 1.0:
            raise ValueError("paired_move_probability must be in [0, 1]")
        if self.terminal_closure_hops < 0:
            raise ValueError("terminal_closure_hops cannot be negative")
        if self.terminal_closure_source not in {"final", "archive_top"}:
            raise ValueError("terminal_closure_source must be final or archive_top")
        if self.terminal_closure_max_seeds < 0:
            raise ValueError("terminal_closure_max_seeds cannot be negative")
        if self.terminal_closure_beam_width <= 0:
            raise ValueError("terminal_closure_beam_width must be positive")
        if self.terminal_closure_score != "isa":
            raise ValueError("terminal_closure_score currently supports only isa")
        if not 0.0 <= self.terminal_closure_diversity_fraction < 1.0:
            raise ValueError(
                "terminal_closure_diversity_fraction must be in [0, 1)"
            )
        if self.terminal_closure_prescreen_width <= 0:
            raise ValueError("terminal_closure_prescreen_width must be positive")
        if self.terminal_closure_prescreen_width < self.terminal_closure_beam_width:
            raise ValueError(
                "terminal_closure_prescreen_width must be at least "
                "terminal_closure_beam_width"
            )


@dataclass
class SMCResult:
    """Result object returned by :func:`run_tempered_smc`."""

    particles: Array
    weights: Array
    log_q: Array
    log_likelihood: Array
    candidates: list[Array]
    history: list[dict]
    diagnostics: dict

    def to_summary_dict(self) -> dict:
        return {
            "history": self.history,
            "diagnostics": self.diagnostics,
            "candidate_count": int(len(self.candidates)),
            "particle_count": int(len(self.particles)),
        }


class NeuralEnsemble:
    """Vectorised log-density and sampling interface for neural tree CRFs."""

    def __init__(
        self,
        models: Sequence[ArborescencePosterior],
        G: Array,
        *,
        alpha: float,
        beta: float,
        missing: float | None = None,
    ) -> None:
        if not models:
            raise ValueError("at least one neural model is required")
        self.models = list(models)
        self.G = np.asarray(G, dtype=np.int8)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.missing = missing
        self.edge_scores: list[Array] = []
        self.log_partitions: list[float] = []
        for model in self.models:
            scores, _ = model.edge_scores(
                self.G,
                alpha=self.alpha,
                beta=self.beta,
                missing=self.missing,
            )
            scores = np.asarray(scores, dtype=np.float64)
            if scores.ndim != 2 or scores.shape[0] != scores.shape[1] + 1:
                raise ValueError("model edge scores must have shape (n+1, n)")
            z = arb.log_partition(torch.as_tensor(scores, dtype=torch.float64))
            self.edge_scores.append(scores)
            self.log_partitions.append(float(z.item()))
        self.n = int(self.edge_scores[0].shape[1])
        if any(score.shape != (self.n + 1, self.n) for score in self.edge_scores):
            raise ValueError("all neural models must score the same tree size")

    @classmethod
    def from_checkpoints(
        cls,
        checkpoints: Sequence[str | Path],
        G: Array,
        *,
        alpha: float,
        beta: float,
        missing: float | None = None,
        device: str | None = None,
    ) -> "NeuralEnsemble":
        paths = [str(Path(path)) for path in checkpoints]
        if not paths:
            raise ValueError("at least one checkpoint path is required")
        models = [ArborescencePosterior.load(path, device=device) for path in paths]
        return cls(models, G, alpha=alpha, beta=beta, missing=missing)

    def component_log_probs(self, trees: Sequence[Array] | Array) -> Array:
        parents = np.asarray(trees, dtype=np.int64)
        if parents.ndim == 1:
            parents = parents[None, :]
        if parents.ndim != 2 or parents.shape[1] != self.n:
            raise ValueError(f"trees must have shape (k, {self.n})")
        children = np.arange(self.n, dtype=np.int64)
        output = np.empty((len(self.models), len(parents)), dtype=np.float64)
        for index, (scores, log_z) in enumerate(
            zip(self.edge_scores, self.log_partitions)
        ):
            output[index] = scores[parents, children].sum(axis=1) - log_z
        return output

    def log_prob_many(self, trees: Sequence[Array] | Array) -> Array:
        component = self.component_log_probs(trees)
        return logsumexp(component, axis=0) - log(len(self.models))

    def log_prob(self, tree: Array) -> float:
        return float(self.log_prob_many(np.asarray(tree)[None, :])[0])

    def sample(
        self,
        n_samples: int,
        rng: np.random.Generator,
        config: SMCConfig,
    ) -> Array:
        """Stratified draws from the equally weighted neural mixture.

        Gibbs initialisation is approximate because a finite chain is used.
        Wilson initialisation is exact when it terminates within the explicit
        safety limit.  The selected mode is reported in SMC diagnostics.
        """
        n_samples = int(n_samples)
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        component_ids = rng.integers(0, len(self.models), size=n_samples)
        output = np.empty((n_samples, self.n), dtype=np.int64)
        for model_index, model in enumerate(self.models):
            positions = np.flatnonzero(component_ids == model_index)
            if not len(positions):
                continue
            local_rng = np.random.default_rng(
                int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
            )
            draws, _ = model.sample_trees(
                self.G,
                n_samples=len(positions),
                alpha=self.alpha,
                beta=self.beta,
                missing=self.missing,
                rng=local_rng,
                sampler=config.initial_sampler,
                chains=config.initial_chains,
                burn=(None if config.initial_burn == 0 else config.initial_burn),
                thin=config.initial_thin,
                initialization=config.initial_initialization,
                wilson_max_steps=config.wilson_max_steps,
            )
            output[positions] = draws
        return output


class ISALikelihoodOracle:
    """Cached, batched fixed-error ISA profile likelihood scorer."""

    def __init__(self, G: Array, config: SMCConfig):
        self.G = np.asarray(G, dtype=np.int8)
        self.config = config
        self.cache: dict[tuple[int, ...], float] = {}
        self.calls = 0
        self.cache_hits = 0

    def _score_uncached_batch(self, trees: Array) -> Array:
        """Vectorized ISA attachment-mixture EM for a tree batch."""
        parents = np.asarray(trees, dtype=np.int64)
        if parents.ndim != 2:
            raise ValueError("trees must be a two-dimensional parent array")
        batch, n = parents.shape
        if self.G.shape[1] != n:
            raise ValueError("tree size is incompatible with genotype matrix")
        clones = np.stack([node_genotypes(parent) for parent in parents], axis=0)
        clone_count = n + 1
        cell_ll = np.zeros((batch, self.G.shape[0], clone_count), dtype=np.float64)
        alpha = float(self.config.alpha)
        beta = float(self.config.beta)

        for mutation in range(n):
            observed = self.G[:, mutation] >= 0
            if not np.any(observed):
                continue
            observed_values = self.G[observed, mutation]
            p1 = np.where(
                clones[:, :, mutation] == 1,
                1.0 - beta,
                alpha,
            )
            p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
            logp1 = np.log(p1)
            logp0 = np.log1p(-p1)
            contribution = np.where(
                observed_values[None, :, None] == 1,
                logp1[:, None, :],
                logp0[:, None, :],
            )
            cell_ll[:, observed, :] += contribution

        weights = np.full((batch, clone_count), 1.0 / clone_count, dtype=np.float64)
        previous = np.full(batch, -np.inf, dtype=np.float64)
        tolerance = float(self.config.likelihood_em_tol)
        pseudocount = float(self.config.likelihood_pseudocount)
        for _ in range(max(1, int(self.config.likelihood_em_steps))):
            joint = cell_ll + np.log(np.clip(weights, 1e-15, 1.0))[:, None, :]
            normalizer = logsumexp(joint, axis=2)
            responsibilities = np.exp(joint - normalizer[:, :, None])
            counts = responsibilities.sum(axis=1) + pseudocount
            weights = counts / counts.sum(axis=1, keepdims=True)
            objective = normalizer.sum(axis=1)
            converged = np.isfinite(previous) & (
                np.abs(objective - previous)
                <= tolerance * np.maximum(1.0, np.abs(previous))
            )
            previous = objective
            if np.all(converged):
                break
        joint = cell_ll + np.log(np.clip(weights, 1e-15, 1.0))[:, None, :]
        return logsumexp(joint, axis=2).sum(axis=1).astype(np.float64)

    def score(self, parent: Array) -> float:
        return float(self.score_many(np.asarray(parent, dtype=np.int64)[None, :])[0])

    def score_many(self, trees: Sequence[Array] | Array) -> Array:
        parents = np.asarray(trees, dtype=np.int64)
        if parents.ndim == 1:
            parents = parents[None, :]
        output = np.empty(len(parents), dtype=np.float64)
        missing_indices: list[int] = []
        missing_trees: list[Array] = []
        missing_keys: list[tuple[int, ...]] = []
        for index, parent in enumerate(parents):
            key = tree_key(parent)
            if key in self.cache:
                self.cache_hits += 1
                output[index] = self.cache[key]
            else:
                missing_indices.append(index)
                missing_trees.append(parent.copy())
                missing_keys.append(key)

        batch_size = int(self.config.likelihood_batch_size)
        for start in range(0, len(missing_trees), batch_size):
            stop = min(len(missing_trees), start + batch_size)
            chunk = np.asarray(missing_trees[start:stop], dtype=np.int64)
            values = self._score_uncached_batch(chunk)
            for offset, value in enumerate(values):
                global_offset = start + offset
                index = missing_indices[global_offset]
                key = missing_keys[global_offset]
                numeric = float(value)
                output[index] = numeric
                self.cache[key] = numeric
                self.calls += 1
        return output


class FunctionScoreOracle:
    """Small adapter used by exact tests and custom target functions."""

    def __init__(self, function: Callable[[Array], float]):
        self.function = function
        self.cache: dict[tuple[int, ...], float] = {}
        self.calls = 0
        self.cache_hits = 0

    def score(self, parent: Array) -> float:
        key = tree_key(parent)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        self.calls += 1
        value = float(self.function(np.asarray(parent, dtype=np.int64)))
        self.cache[key] = value
        return value

    def score_many(self, trees: Sequence[Array] | Array) -> Array:
        return np.asarray([self.score(tree) for tree in trees], dtype=np.float64)


def normalize_log_weights(log_weights: Array) -> tuple[Array, Array]:
    log_weights = np.asarray(log_weights, dtype=np.float64)
    if log_weights.ndim != 1 or not len(log_weights):
        raise ValueError("log_weights must be a non-empty vector")
    normalizer = logsumexp(log_weights)
    normalized_log = log_weights - normalizer
    weights = np.exp(normalized_log)
    return normalized_log, weights


def effective_sample_size(weights: Array) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    total = weights.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("weights must have positive finite mass")
    normalized = weights / total
    return float(1.0 / np.square(normalized).sum())


def conditional_ess_fraction(
    normalized_weights: Array,
    log_ratio: Array,
    delta: float,
) -> float:
    """Conditional ESS fraction for an annealing increment.

    The value is one at ``delta=0`` and decreases as incremental importance
    weights become more variable.  Calculations are performed in log space.
    """
    weights = np.asarray(normalized_weights, dtype=np.float64)
    ratios = np.asarray(log_ratio, dtype=np.float64)
    if weights.shape != ratios.shape:
        raise ValueError("weights and log_ratio must have identical shapes")
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta must be in [0, 1]")
    log_w = np.log(np.clip(weights, 1e-300, None))
    log_num = 2.0 * logsumexp(log_w + delta * ratios)
    log_den = logsumexp(log_w + 2.0 * delta * ratios)
    value = float(np.exp(log_num - log_den))
    return min(1.0, max(0.0, value))


def choose_next_temperature(
    current: float,
    normalized_weights: Array,
    log_ratio: Array,
    target_fraction: float,
    *,
    min_increment: float = 1e-5,
    force_final: bool = False,
    bisection_steps: int = 60,
) -> tuple[float, float]:
    """Choose the largest next temperature preserving target conditional ESS."""
    current = float(current)
    if not 0.0 <= current < 1.0:
        raise ValueError("current temperature must lie in [0, 1)")
    if force_final:
        delta = 1.0 - current
        return 1.0, conditional_ess_fraction(
            normalized_weights, log_ratio, delta
        )
    remaining = 1.0 - current
    final_cess = conditional_ess_fraction(
        normalized_weights, log_ratio, remaining
    )
    if final_cess >= target_fraction:
        return 1.0, final_cess

    low = 0.0
    high = remaining
    for _ in range(max(1, int(bisection_steps))):
        midpoint = 0.5 * (low + high)
        value = conditional_ess_fraction(
            normalized_weights, log_ratio, midpoint
        )
        if value >= target_fraction:
            low = midpoint
        else:
            high = midpoint
    delta = max(float(min_increment), low)
    delta = min(delta, remaining)
    next_temperature = min(1.0, current + delta)
    achieved = conditional_ess_fraction(
        normalized_weights,
        log_ratio,
        next_temperature - current,
    )
    return next_temperature, achieved


def systematic_resample(weights: Array, rng: np.random.Generator) -> Array:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not len(weights):
        raise ValueError("weights must be a non-empty vector")
    weights = weights / weights.sum()
    n = len(weights)
    positions = (float(rng.random()) + np.arange(n)) / n
    cumulative = np.cumsum(weights)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, positions, side="right").astype(np.int64)


def count_reattachment_moves(parent: Array) -> int:
    return sum(1 for _ in reattachment_neighbors(parent, with_move=False))


def propose_reattachment(
    parent: Array,
    rng: np.random.Generator,
    degree_cache: dict[tuple[int, ...], int] | None = None,
) -> tuple[Array, float, dict]:
    """Uniform legal reattachment proposal with exact Hastings correction."""
    current = np.asarray(parent, dtype=np.int64)
    moves = list(reattachment_neighbors(current, with_move=True))
    if not moves:
        return current.copy(), 0.0, {
            "moved": False,
            "child": None,
            "old_parent": None,
            "new_parent": None,
            "forward_degree": 0,
            "reverse_degree": 0,
        }
    candidate, child, old_parent, new_parent = moves[int(rng.integers(len(moves)))]
    forward_degree = len(moves)
    candidate_key = tree_key(candidate)
    if degree_cache is not None and candidate_key in degree_cache:
        reverse_degree = degree_cache[candidate_key]
    else:
        reverse_degree = count_reattachment_moves(candidate)
        if degree_cache is not None:
            degree_cache[candidate_key] = reverse_degree
    if degree_cache is not None:
        degree_cache.setdefault(tree_key(current), forward_degree)
    if reverse_degree <= 0:
        raise RuntimeError("reverse proposal has no legal reattachment moves")
    # q(candidate | current)=1/forward_degree and
    # q(current | candidate)=1/reverse_degree.
    log_hastings = log(forward_degree) - log(reverse_degree)
    return np.asarray(candidate, dtype=np.int64), float(log_hastings), {
        "moved": True,
        "child": int(child),
        "old_parent": int(old_parent),
        "new_parent": int(new_parent),
        "forward_degree": int(forward_degree),
        "reverse_degree": int(reverse_degree),
    }



def propose_paired_reattachment(
    parent: Array,
    rng: np.random.Generator,
) -> tuple[Array, float, dict]:
    """Symmetric two-edge reattachment proposal with explicit self-loops.

    An unordered pair of distinct children is sampled uniformly.  Each child
    receives a new parent sampled uniformly from all labels except itself and
    its current parent.  The two assignments are applied simultaneously.
    Invalid final trees are rejected as proposal self-loops.

    Every non-self transition has probability

    ``1 / choose(n, 2) / (n - 1)^2``

    and its reverse is generated by selecting the same children and their old
    parents.  The proposal is therefore symmetric and the Hastings correction
    is exactly zero.  This block move can cross a low-probability intermediate
    tree that two sequential one-edge MH moves would have to occupy.
    """
    current = np.asarray(parent, dtype=np.int64)
    n = len(current)
    if n < 2:
        return current.copy(), 0.0, {
            "moved": False,
            "attempted": False,
            "invalid": False,
            "children": None,
            "old_parents": None,
            "new_parents": None,
            "forward_probability": 0.0,
            "reverse_probability": 0.0,
        }

    selected = np.sort(rng.choice(n, size=2, replace=False)).astype(np.int64)
    first, second = int(selected[0]), int(selected[1])
    old_first, old_second = int(current[first]), int(current[second])
    first_choices = [
        candidate
        for candidate in range(n + 1)
        if candidate not in {first, old_first}
    ]
    second_choices = [
        candidate
        for candidate in range(n + 1)
        if candidate not in {second, old_second}
    ]
    # For a valid rooted tree, each list has exactly n-1 entries.
    new_first = int(first_choices[int(rng.integers(len(first_choices)))])
    new_second = int(second_choices[int(rng.integers(len(second_choices)))])
    candidate = current.copy()
    candidate[first] = new_first
    candidate[second] = new_second

    pair_count = n * (n - 1) // 2
    probability = 1.0 / (pair_count * len(first_choices) * len(second_choices))
    valid = bool(arb.is_valid_parent(candidate))
    metadata = {
        "moved": valid,
        "attempted": True,
        "invalid": not valid,
        "children": [first, second],
        "old_parents": [old_first, old_second],
        "new_parents": [new_first, new_second],
        "forward_probability": float(probability),
        "reverse_probability": float(probability),
    }
    if not valid:
        return current.copy(), 0.0, metadata
    return candidate, 0.0, metadata


def terminal_reattachment_closure(
    seed_trees: Sequence[Array] | Array,
    existing_trees: Iterable[Array] = (),
    *,
    hops: int = 1,
) -> tuple[list[Array], list[dict]]:
    """Deterministically add legal one-edge neighbours to a candidate archive.

    The function never scores or filters generated neighbours.  It is intended
    for candidate support expansion after SMC has finished, not for modifying
    the weighted particle approximation.
    """
    if hops < 0:
        raise ValueError("hops cannot be negative")
    seeds_array = np.asarray(seed_trees, dtype=np.int64)
    if seeds_array.ndim == 1:
        seeds_array = seeds_array[None, :]
    existing: dict[tuple[int, ...], Array] = {}
    _record_visited(existing, existing_trees)
    frontier: dict[tuple[int, ...], Array] = {}
    _record_visited(frontier, seeds_array)
    added: dict[tuple[int, ...], Array] = {}
    history: list[dict] = []

    for hop in range(int(hops)):
        next_frontier: dict[tuple[int, ...], Array] = {}
        attempts = 0
        for tree in frontier.values():
            for neighbour in reattachment_neighbors(tree, with_move=False):
                attempts += 1
                key = tree_key(neighbour)
                if key in existing or key in added:
                    continue
                copy = np.asarray(neighbour, dtype=np.int64).copy()
                added[key] = copy
                next_frontier[key] = copy
        history.append({
            "hop": int(hop + 1),
            "seed_count": int(len(frontier)),
            "generated_attempts": int(attempts),
            "new_candidate_count": int(len(next_frontier)),
            "cumulative_added": int(len(added)),
        })
        if not next_frontier:
            break
        frontier = next_frontier
    return list(added.values()), history



def _closure_containment_edge_scores(G: Array, smoothing: float = 0.5) -> Array:
    """Cheap missing-aware ISA containment scores used only for prescreening."""
    matrix = np.asarray(G, dtype=np.int8)
    if matrix.ndim != 2:
        raise ValueError("G must be a two-dimensional cells-by-mutations matrix")
    _, n = matrix.shape
    root = n
    scores = np.full((n + 1, n), -np.inf, dtype=np.float64)
    for child in range(n):
        child_observed = matrix[:, child] >= 0
        child_positive = matrix[:, child] == 1
        observed_count = int(np.count_nonzero(child_observed))
        positive_count = int(np.count_nonzero(child_positive & child_observed))
        prevalence = (positive_count + smoothing) / (
            observed_count + 2.0 * smoothing
        )
        scores[root, child] = -(1.0 - prevalence)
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


def _closure_tree_edge_scores(trees: Array, edge_scores: Array) -> Array:
    parents = np.asarray(trees, dtype=np.int64)
    if parents.ndim == 1:
        parents = parents[None, :]
    children = np.arange(parents.shape[1], dtype=np.int64)
    return np.asarray(edge_scores, dtype=np.float64)[parents, children].sum(axis=1)


def _closure_zscore(values: Array) -> Array:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return array.copy()
    scale = float(np.std(array))
    if not np.isfinite(scale) or scale < 1e-12:
        return np.zeros_like(array)
    return (array - float(np.mean(array))) / scale


def _top_indices(values: Array, count: int) -> list[int]:
    count = min(max(0, int(count)), len(values))
    if count == 0:
        return []
    return [int(index) for index in np.argsort(-np.asarray(values), kind="stable")[:count]]


def _source_balanced_indices(
    records: Sequence[dict],
    primary_scores: Array,
    count: int,
) -> list[int]:
    """Round-robin candidates across source trees, best score first per source."""
    count = min(max(0, int(count)), len(records))
    if count == 0:
        return []
    groups: dict[int, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(int(record["source_index"]), []).append(index)
    for indices in groups.values():
        indices.sort(key=lambda idx: (-float(primary_scores[idx]), idx))
    source_order = sorted(
        groups,
        key=lambda source: (
            -float(primary_scores[groups[source][0]]),
            source,
        ),
    )
    selected: list[int] = []
    position = {source: 0 for source in source_order}
    while len(selected) < count:
        progressed = False
        for source in source_order:
            offset = position[source]
            if offset >= len(groups[source]):
                continue
            selected.append(groups[source][offset])
            position[source] = offset + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def _edge_diverse_indices(
    records: Sequence[dict],
    isa_scores: Array,
    count: int,
) -> list[int]:
    """Round-robin over concrete moved-child/new-parent edge buckets."""
    count = min(max(0, int(count)), len(records))
    if count == 0:
        return []
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, record in enumerate(records):
        bucket = (int(record["child"]), int(record["new_parent"]))
        buckets.setdefault(bucket, []).append(index)
    for indices in buckets.values():
        indices.sort(key=lambda idx: (-float(isa_scores[idx]), idx))
    bucket_order = sorted(
        buckets,
        key=lambda bucket: (-float(isa_scores[buckets[bucket][0]]), bucket),
    )
    selected: list[int] = []
    position = {bucket: 0 for bucket in bucket_order}
    while len(selected) < count:
        progressed = False
        for bucket in bucket_order:
            offset = position[bucket]
            if offset >= len(buckets[bucket]):
                continue
            selected.append(buckets[bucket][offset])
            position[bucket] = offset + 1
            progressed = True
            if len(selected) >= count:
                break
        if not progressed:
            break
    return selected


def staged_terminal_reattachment_closure(
    seed_trees: Sequence[Array] | Array,
    existing_trees: Iterable[Array],
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ISALikelihoodOracle | FunctionScoreOracle,
    config: SMCConfig,
    *,
    truth: Array | None = None,
) -> tuple[list[Array], list[dict], str | None]:
    """Bounded multi-hop terminal closure with complete candidate archiving.

    Every unique legal neighbour generated at every hop is returned to the
    candidate archive.  Only a bounded, ISA-scored and structurally diverse
    subset is expanded at the next hop.  Selection therefore controls compute,
    not candidate membership.
    """
    if config.terminal_closure_hops <= 0:
        return [], [], None
    seeds = np.asarray(seed_trees, dtype=np.int64)
    if seeds.ndim == 1:
        seeds = seeds[None, :]
    existing_keys = {tree_key(tree) for tree in existing_trees}
    added: dict[tuple[int, ...], Array] = {}
    frontier = [np.asarray(tree, dtype=np.int64).copy() for tree in seeds]
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    truth_key = None if truth_arr is None else tree_key(truth_arr)
    first_hit_move_type: str | None = None
    history: list[dict] = []

    containment_edges = None
    if isinstance(likelihood_oracle, ISALikelihoodOracle):
        containment_edges = _closure_containment_edge_scores(likelihood_oracle.G)

    for hop_index in range(int(config.terminal_closure_hops)):
        hop_started = perf_counter()
        generated: dict[tuple[int, ...], dict] = {}
        attempts = 0
        for source_index, source in enumerate(frontier):
            for neighbour, child, old_parent, new_parent in reattachment_neighbors(
                source, with_move=True
            ):
                attempts += 1
                key = tree_key(neighbour)
                if key in existing_keys or key in added or key in generated:
                    continue
                generated[key] = {
                    "tree": np.asarray(neighbour, dtype=np.int64).copy(),
                    "source_index": int(source_index),
                    "child": int(child),
                    "old_parent": int(old_parent),
                    "new_parent": int(new_parent),
                }
        records = list(generated.values())
        for key, record in generated.items():
            added[key] = record["tree"]

        truth_hit = bool(truth_key is not None and truth_key in generated)
        if truth_hit and first_hit_move_type is None:
            first_hit_move_type = f"terminal_closure_hop_{hop_index + 1}"
        minimum_distance = None
        nearest_index = None
        if truth_arr is not None and records:
            distances = np.asarray(
                [parent_distance(record["tree"], truth_arr) for record in records],
                dtype=np.int64,
            )
            nearest_index = int(np.argmin(distances))
            minimum_distance = int(distances[nearest_index])

        selected_indices: list[int] = []
        selected_sources: dict[int, str] = {}
        prescreen_count = 0
        nearest_isa_rank = None
        nearest_selected = None
        nearest_selected_source = None
        if hop_index + 1 < int(config.terminal_closure_hops) and records:
            trees = np.asarray([record["tree"] for record in records], dtype=np.int64)
            neural_scores = np.asarray(log_q_function(trees), dtype=np.float64)
            if containment_edges is None:
                data_scores = neural_scores.copy()
            else:
                data_scores = _closure_tree_edge_scores(trees, containment_edges)
            hybrid_scores = _closure_zscore(neural_scores) + _closure_zscore(data_scores)

            prescreen_width = min(
                int(config.terminal_closure_prescreen_width), len(records)
            )
            diverse_quota = int(round(
                prescreen_width * config.terminal_closure_diversity_fraction
            ))
            remaining = prescreen_width - diverse_quota
            data_quota = remaining // 2 if containment_edges is not None else 0
            neural_quota = remaining - data_quota
            prescreen: list[int] = []
            seen: set[int] = set()
            for indices in (
                _top_indices(neural_scores, neural_quota),
                _top_indices(data_scores, data_quota),
                _source_balanced_indices(records, hybrid_scores, diverse_quota),
                _top_indices(hybrid_scores, len(records)),
            ):
                for index in indices:
                    if index in seen:
                        continue
                    seen.add(index)
                    prescreen.append(index)
                    if len(prescreen) >= prescreen_width:
                        break
                if len(prescreen) >= prescreen_width:
                    break
            prescreen_count = len(prescreen)
            prescreen_trees = trees[prescreen]
            isa_scores = np.asarray(
                likelihood_oracle.score_many(prescreen_trees), dtype=np.float64
            )
            beam_width = min(int(config.terminal_closure_beam_width), len(prescreen))
            diversity_count = int(round(
                beam_width * config.terminal_closure_diversity_fraction
            ))
            top_count = beam_width - diversity_count
            selected_local: list[int] = []
            selected_local_seen: set[int] = set()
            for local_index in _top_indices(isa_scores, top_count):
                selected_local.append(local_index)
                selected_local_seen.add(local_index)
                selected_sources[prescreen[local_index]] = "isa_top"
            prescreen_records = [records[index] for index in prescreen]
            for local_index in _edge_diverse_indices(
                prescreen_records, isa_scores, diversity_count
            ):
                if len(selected_local) >= beam_width:
                    break
                if local_index in selected_local_seen:
                    continue
                selected_local.append(local_index)
                selected_local_seen.add(local_index)
                selected_sources[prescreen[local_index]] = "edge_diversity"
                if len(selected_local) >= beam_width:
                    break
            for local_index in _top_indices(isa_scores, len(isa_scores)):
                if len(selected_local) >= beam_width:
                    break
                if local_index in selected_local_seen:
                    continue
                selected_local.append(local_index)
                selected_local_seen.add(local_index)
                selected_sources[prescreen[local_index]] = "isa_fill"
                if len(selected_local) >= beam_width:
                    break
            selected_indices = [prescreen[index] for index in selected_local]

            if nearest_index is not None and nearest_index in prescreen:
                local = prescreen.index(nearest_index)
                order = np.argsort(-isa_scores, kind="stable")
                rank_lookup = np.empty(len(order), dtype=np.int64)
                rank_lookup[order] = np.arange(1, len(order) + 1)
                nearest_isa_rank = int(rank_lookup[local])
                nearest_selected = bool(nearest_index in selected_indices)
                nearest_selected_source = selected_sources.get(nearest_index)
            elif nearest_index is not None:
                nearest_selected = False

            frontier = [records[index]["tree"] for index in selected_indices]
        else:
            frontier = []

        history.append({
            "hop": int(hop_index + 1),
            "seed_count": int(len(seeds) if hop_index == 0 else history[-1]["next_seed_count"]),
            "generated_attempts": int(attempts),
            "new_candidate_count": int(len(records)),
            "cumulative_added": int(len(added)),
            "prescreen_count": int(prescreen_count),
            "next_seed_count": int(len(selected_indices)),
            "minimum_parent_distance": minimum_distance,
            "truth_hit": truth_hit,
            "nearest_candidate_isa_rank": nearest_isa_rank,
            "nearest_candidate_selected": nearest_selected,
            "nearest_candidate_selection_source": nearest_selected_source,
            "seconds": float(perf_counter() - hop_started),
        })
        if not records or not frontier:
            break

    return list(added.values()), history, first_hit_move_type

def parent_distance(a: Array, b: Array) -> int:
    first = np.asarray(a, dtype=np.int64)
    second = np.asarray(b, dtype=np.int64)
    if first.shape != second.shape:
        raise ValueError("parent vectors must have identical shapes")
    return int(np.count_nonzero(first != second))


def _record_visited(
    visited: dict[tuple[int, ...], Array],
    trees: Iterable[Array],
) -> None:
    for tree in trees:
        arr = np.asarray(tree, dtype=np.int64)
        visited.setdefault(tree_key(arr), arr.copy())


def run_tempered_smc(
    initial_particles: Array,
    log_q_function: Callable[[Sequence[Array] | Array], Array],
    likelihood_oracle: ISALikelihoodOracle | FunctionScoreOracle,
    config: SMCConfig,
    *,
    truth: Array | None = None,
) -> SMCResult:
    """Run adaptive likelihood-tempered SMC over rooted trees.

    ``initial_particles`` should be sampled from the neural ensemble ``q``.
    Finite-chain Gibbs draws are an approximation and are explicitly reported
    in diagnostics.  At every temperature, legal reattachment MH kernels target
    the current bridge distribution.  All accepted states are retained as the
    candidate set.
    """
    started = perf_counter()
    rng = np.random.default_rng(config.seed)
    particles = np.asarray(initial_particles, dtype=np.int64).copy()
    if particles.ndim != 2 or len(particles) != config.particles:
        raise ValueError(
            f"initial_particles must have shape ({config.particles}, n)"
        )
    if any(not arb.is_valid_parent(tree) for tree in particles):
        raise ValueError("initial_particles contains an invalid rooted tree")
    truth_arr = None if truth is None else np.asarray(truth, dtype=np.int64)
    if truth_arr is not None and truth_arr.shape != (particles.shape[1],):
        raise ValueError("truth has incompatible shape")

    log_q = np.asarray(log_q_function(particles), dtype=np.float64)
    if log_q.shape != (config.particles,):
        raise ValueError("log_q_function must return one value per particle")
    log_likelihood = likelihood_oracle.score_many(particles)
    log_weights = np.full(config.particles, -log(config.particles), dtype=np.float64)
    visited: dict[tuple[int, ...], Array] = {}
    _record_visited(visited, particles)
    degree_cache: dict[tuple[int, ...], int] = {}

    truth_key = None if truth_arr is None else tree_key(truth_arr)
    initial_truth_hit = bool(truth_key is not None and truth_key in visited)
    truth_first_hit_temperature: float | None = (
        0.0 if initial_truth_hit else None
    )
    history: list[dict] = []
    temperature = 0.0
    resampling_count = 0
    total_proposals = 0
    total_accepts = 0
    single_attempts = 0
    single_proposals = 0
    single_accepts = 0
    paired_attempts = 0
    paired_proposals = 0
    paired_invalid = 0
    paired_accepts = 0
    truth_first_hit_move_type: str | None = "initial" if initial_truth_hit else None

    for temperature_index in range(config.max_temperatures):
        if temperature >= 1.0 - 1e-12:
            break
        normalized_log_weights, weights = normalize_log_weights(log_weights)
        ratio = log_likelihood - log_q
        next_temperature, conditional_ess = choose_next_temperature(
            temperature,
            weights,
            ratio,
            config.ess_target,
            min_increment=config.min_temperature_increment,
            force_final=(temperature_index == config.max_temperatures - 1),
        )
        delta = float(next_temperature - temperature)
        log_weights = normalized_log_weights + delta * ratio
        log_weights, weights = normalize_log_weights(log_weights)
        ess_before_resample = effective_sample_size(weights)
        resampled = ess_before_resample < config.resample_threshold * config.particles
        if resampled:
            indices = systematic_resample(weights, rng)
            particles = particles[indices].copy()
            log_q = log_q[indices].copy()
            log_likelihood = log_likelihood[indices].copy()
            log_weights = np.full(
                config.particles,
                -log(config.particles),
                dtype=np.float64,
            )
            weights = np.full(config.particles, 1.0 / config.particles)
            resampling_count += 1

        step_proposals = 0
        step_accepts = 0
        step_single_attempts = 0
        step_single_proposals = 0
        step_single_accepts = 0
        step_paired_attempts = 0
        step_paired_proposals = 0
        step_paired_invalid = 0
        step_paired_accepts = 0
        # Propose one move for every particle, then evaluate the full proposal
        # batch together.  Each record carries its kernel type so move-specific
        # acceptance and first-hit diagnostics remain auditable.
        for _ in range(config.rejuvenation_steps):
            proposal_records: list[tuple[int, Array, float, str]] = []
            for particle_index in range(config.particles):
                use_paired = (
                    config.paired_move_probability > 0.0
                    and rng.random() < config.paired_move_probability
                )
                if use_paired:
                    paired_attempts += 1
                    step_paired_attempts += 1
                    proposal, log_hastings, move = propose_paired_reattachment(
                        particles[particle_index], rng
                    )
                    if move.get("invalid", False):
                        paired_invalid += 1
                        step_paired_invalid += 1
                    if move["moved"]:
                        paired_proposals += 1
                        step_paired_proposals += 1
                        proposal_records.append(
                            (particle_index, proposal, float(log_hastings), "paired")
                        )
                else:
                    single_attempts += 1
                    step_single_attempts += 1
                    proposal, log_hastings, move = propose_reattachment(
                        particles[particle_index],
                        rng,
                        degree_cache,
                    )
                    if move["moved"]:
                        single_proposals += 1
                        step_single_proposals += 1
                        proposal_records.append(
                            (particle_index, proposal, float(log_hastings), "single")
                        )
            if not proposal_records:
                continue

            proposal_array = np.asarray(
                [record[1] for record in proposal_records],
                dtype=np.int64,
            )
            proposal_log_q = np.asarray(
                log_q_function(proposal_array),
                dtype=np.float64,
            )
            proposal_log_likelihood = likelihood_oracle.score_many(
                proposal_array
            )
            random_logs = np.log(
                np.clip(rng.random(len(proposal_records)), 1e-300, 1.0)
            )

            for local_index, (
                particle_index,
                proposal,
                log_hastings,
                move_type,
            ) in enumerate(proposal_records):
                current_log_target = (
                    (1.0 - next_temperature) * log_q[particle_index]
                    + next_temperature * log_likelihood[particle_index]
                )
                proposed_log_target = (
                    (1.0 - next_temperature) * proposal_log_q[local_index]
                    + next_temperature * proposal_log_likelihood[local_index]
                )
                log_acceptance = (
                    proposed_log_target - current_log_target + log_hastings
                )
                step_proposals += 1
                total_proposals += 1
                if random_logs[local_index] < min(0.0, log_acceptance):
                    particles[particle_index] = proposal
                    log_q[particle_index] = proposal_log_q[local_index]
                    log_likelihood[particle_index] = proposal_log_likelihood[local_index]
                    step_accepts += 1
                    total_accepts += 1
                    if move_type == "paired":
                        paired_accepts += 1
                        step_paired_accepts += 1
                    else:
                        single_accepts += 1
                        step_single_accepts += 1
                    key = tree_key(proposal)
                    visited.setdefault(key, proposal.copy())
                    if (
                        truth_key is not None
                        and key == truth_key
                        and truth_first_hit_temperature is None
                    ):
                        truth_first_hit_temperature = float(next_temperature)
                        truth_first_hit_move_type = move_type

        _record_visited(visited, particles)
        temperature = float(next_temperature)
        if truth_key is not None and truth_key in visited and truth_first_hit_temperature is None:
            truth_first_hit_temperature = temperature
        unique_particles = len({tree_key(tree) for tree in particles})
        min_distance = None
        if truth_arr is not None:
            min_distance = min(
                parent_distance(tree, truth_arr) for tree in visited.values()
            )
        history.append(
            {
                "index": int(temperature_index + 1),
                "temperature": temperature,
                "increment": delta,
                "conditional_ess_fraction": float(conditional_ess),
                "ess_before_resample": float(ess_before_resample),
                "ess_fraction_before_resample": float(
                    ess_before_resample / config.particles
                ),
                "resampled": bool(resampled),
                "rejuvenation_proposals": int(step_proposals),
                "rejuvenation_accepts": int(step_accepts),
                "rejuvenation_acceptance_rate": (
                    float(step_accepts / step_proposals)
                    if step_proposals
                    else None
                ),
                "single_move_attempts": int(step_single_attempts),
                "single_move_proposals": int(step_single_proposals),
                "single_move_accepts": int(step_single_accepts),
                "single_move_acceptance_rate": (
                    float(step_single_accepts / step_single_proposals)
                    if step_single_proposals
                    else None
                ),
                "paired_move_attempts": int(step_paired_attempts),
                "paired_move_proposals": int(step_paired_proposals),
                "paired_move_invalid": int(step_paired_invalid),
                "paired_move_accepts": int(step_paired_accepts),
                "paired_move_acceptance_rate": (
                    float(step_paired_accepts / step_paired_proposals)
                    if step_paired_proposals
                    else None
                ),
                "unique_particles": int(unique_particles),
                "unique_visited": int(len(visited)),
                "truth_hit": bool(truth_key is not None and truth_key in visited),
                "minimum_parent_distance": min_distance,
                "log_likelihood_min": float(np.min(log_likelihood)),
                "log_likelihood_mean": float(np.mean(log_likelihood)),
                "log_likelihood_max": float(np.max(log_likelihood)),
            }
        )

    final_log_weights, final_weights = normalize_log_weights(log_weights)
    final_ess = effective_sample_size(final_weights)

    # Candidate-only deterministic closure.  Particle states and weights are
    # intentionally left unchanged, so this operation cannot alter the SMC
    # approximation tested by exact small-tree experiments.
    candidates_before_closure = list(visited.values())
    minimum_before_closure = (
        None
        if truth_arr is None
        else int(min(parent_distance(tree, truth_arr) for tree in candidates_before_closure))
    )
    terminal_history: list[dict] = []
    terminal_seed_count = 0
    terminal_added: list[Array] = []
    if config.terminal_closure_hops > 0:
        if config.terminal_closure_source == "final":
            source_map: dict[tuple[int, ...], Array] = {}
            _record_visited(source_map, particles)
            source = list(source_map.values())
        else:
            source = list(visited.values())

        if config.terminal_closure_max_seeds > 0 and len(source) > config.terminal_closure_max_seeds:
            source_array = np.asarray(source, dtype=np.int64)
            source_log_q = np.asarray(log_q_function(source_array), dtype=np.float64)
            source_log_likelihood = likelihood_oracle.score_many(source_array)
            source_target = (
                (1.0 - temperature) * source_log_q
                + temperature * source_log_likelihood
            )
            order = np.argsort(-source_target, kind="stable")
            source = [source[int(index)] for index in order[: config.terminal_closure_max_seeds]]
        terminal_seed_count = len(source)
        terminal_added, terminal_history, closure_hit_type = (
            staged_terminal_reattachment_closure(
                source,
                visited.values(),
                log_q_function,
                likelihood_oracle,
                config,
                truth=truth_arr,
            )
        )
        _record_visited(visited, terminal_added)
        if (
            truth_key is not None
            and truth_key in visited
            and truth_first_hit_temperature is None
        ):
            truth_first_hit_temperature = float(temperature)
            truth_first_hit_move_type = closure_hit_type or "terminal_closure"

    elapsed = perf_counter() - started
    candidates = list(visited.values())
    minimum_after_closure = (
        None
        if truth_arr is None
        else int(min(parent_distance(tree, truth_arr) for tree in candidates))
    )
    terminal_truth_hit = bool(
        truth_key is not None
        and any(tree_key(tree) == truth_key for tree in terminal_added)
    )
    diagnostics = {
        "config": asdict(config),
        "reached_temperature_one": bool(temperature >= 1.0 - 1e-12),
        "final_temperature": float(temperature),
        "temperature_count": int(len(history)),
        "resampling_count": int(resampling_count),
        "final_ess": float(final_ess),
        "final_ess_fraction": float(final_ess / config.particles),
        "overall_mh_acceptance_rate": (
            float(total_accepts / total_proposals)
            if total_proposals
            else None
        ),
        "total_mh_proposals": int(total_proposals),
        "total_mh_accepts": int(total_accepts),
        "single_move_attempts": int(single_attempts),
        "single_move_proposals": int(single_proposals),
        "single_move_accepts": int(single_accepts),
        "single_move_acceptance_rate": (
            float(single_accepts / single_proposals) if single_proposals else None
        ),
        "paired_move_attempts": int(paired_attempts),
        "paired_move_proposals": int(paired_proposals),
        "paired_move_invalid": int(paired_invalid),
        "paired_move_valid_fraction": (
            float(paired_proposals / paired_attempts) if paired_attempts else None
        ),
        "paired_move_accepts": int(paired_accepts),
        "paired_move_acceptance_rate": (
            float(paired_accepts / paired_proposals) if paired_proposals else None
        ),
        "unique_final_particles": int(
            len({tree_key(tree) for tree in particles})
        ),
        "unique_trees_visited": int(len(visited)),
        "likelihood_evaluations": int(likelihood_oracle.calls),
        "likelihood_cache_hits": int(likelihood_oracle.cache_hits),
        "initial_truth_hit": initial_truth_hit,
        "truth_hit": bool(truth_key is not None and truth_key in visited),
        "truth_first_hit_temperature": truth_first_hit_temperature,
        "truth_first_hit_move_type": truth_first_hit_move_type,
        "minimum_parent_distance": minimum_after_closure,
        "minimum_parent_distance_before_terminal_closure": minimum_before_closure,
        "minimum_parent_distance_after_terminal_closure": minimum_after_closure,
        "terminal_closure_source": config.terminal_closure_source,
        "terminal_closure_hops": int(config.terminal_closure_hops),
        "terminal_closure_seed_count": int(terminal_seed_count),
        "terminal_closure_candidate_count": int(len(terminal_added)),
        "terminal_closure_truth_hit": terminal_truth_hit,
        "terminal_closure_history": terminal_history,
        "initial_sampler_exact": bool(config.initial_sampler == "wilson"),
        "seconds": float(elapsed),
    }
    return SMCResult(
        particles=particles,
        weights=final_weights,
        log_q=log_q,
        log_likelihood=log_likelihood,
        candidates=candidates,
        history=history,
        diagnostics=diagnostics,
    )


def run_neural_isa_smc(
    G: Array,
    checkpoints: Sequence[str | Path],
    config: SMCConfig,
    *,
    truth: Array | None = None,
    missing: float | None = None,
    device: str | None = None,
) -> SMCResult:
    """Convenience wrapper for checkpoint-initialised ISA SMC."""
    rng = np.random.default_rng(config.seed)
    ensemble = NeuralEnsemble.from_checkpoints(
        checkpoints,
        G,
        alpha=config.alpha,
        beta=config.beta,
        missing=missing,
        device=device,
    )
    initial = ensemble.sample(config.particles, rng, config)
    likelihood = ISALikelihoodOracle(G, config)
    return run_tempered_smc(
        initial,
        ensemble.log_prob_many,
        likelihood,
        config,
        truth=truth,
    )
