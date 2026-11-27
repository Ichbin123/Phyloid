"""Split-conformal calibration for robust tree confidence sets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from .candidates import CandidateConfig, generate_candidate_pool
from .evolution import EvolutionConfig, simulate_environment
from .likelihood import LikelihoodConfig, score_tree_pool
from .trees import tree_key


@dataclass
class CalibrationArtifact:
    alpha_level: float
    threshold: float
    per_environment_threshold: dict[str, float]
    pooled_gaps: list[float]
    gaps_by_environment: dict[str, list[float]]
    models: list[str]
    n: int
    m: int
    seed: int
    likelihood_config: dict
    candidate_config: dict
    exact_candidate_space: bool
    notes: list[str]
    candidate_recall_by_environment: dict[str, float] = field(default_factory=dict)
    candidate_misses_by_environment: dict[str, int] = field(default_factory=dict)
    candidate_calibration_feasible: bool = True

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def conformal_quantile(values: Iterable[float], alpha_level: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score.

    When that rank exceeds n the finite-sample guarantee requires +inf (every
    prediction abstains / the full label space is returned).  Earlier versions
    clipped the rank to n and returned max(values), which silently voids the
    guarantee for small n or small alpha (e.g. n=10, alpha=0.05).  A tolerance
    of 1e-9 removes floating-point error in (n+1)(1-alpha) such as
    45.00000000000001.
    """
    values = sorted(float(v) for v in values)
    if not values:
        raise ValueError("empty calibration scores")
    if not 0 < alpha_level < 1:
        raise ValueError("alpha_level must lie in (0,1)")
    n = len(values)
    rank = int(math.ceil((n + 1) * (1 - alpha_level) - 1e-9))
    if rank > n:
        return math.inf
    rank = max(rank, 1)
    return float(values[rank - 1])


def calibrate(
    *,
    n: int = 5,
    m: int = 100,
    environments: Iterable[str] = ("isa", "dollo1", "parallel1"),
    models: Iterable[str] = ("isa", "dollo1", "parallel1"),
    reps_per_environment: int = 30,
    alpha_level: float = 0.10,
    alpha_obs: float = 0.01,
    beta_obs: float = 0.10,
    missing: float = 0.05,
    likelihood_config: LikelihoodConfig | None = None,
    candidate_config: CandidateConfig | None = None,
    tree_priors: Iterable[str] = ("uniform", "chain", "star", "recursive"),
    heterogeneous_noise_probability: float = 0.0,
    heterogeneous_noise_level: float = 0.0,
    doublet_probability: float = 0.0,
    doublet_rate: float = 0.0,
    seed: int = 0,
    verbose: bool = True,
) -> CalibrationArtifact:
    lcfg = likelihood_config or LikelihoodConfig()
    ccfg = candidate_config or CandidateConfig(seed=seed)
    rng = np.random.default_rng(seed)
    envs = list(environments)
    model_list = list(models)
    prior_list = [str(value) for value in tree_priors]
    if not prior_list:
        raise ValueError("tree_priors cannot be empty")
    for name, value in (
        ("heterogeneous_noise_probability", heterogeneous_noise_probability),
        ("doublet_probability", doublet_probability),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    gaps_by_env: dict[str, list[float]] = {e: [] for e in envs}
    candidate_hits_by_env: dict[str, int] = {e: 0 for e in envs}
    candidate_misses_by_env: dict[str, int] = {e: 0 for e in envs}
    exact_flags = []
    for environment in envs:
        for rep in range(reps_per_environment):
            item = simulate_environment(
                EvolutionConfig(
                    model=environment,
                    n=n,
                    m=m,
                    alpha=alpha_obs,
                    beta=beta_obs,
                    missing=missing,
                    # Draw regime components i.i.d.; deterministic rep-indexed
                    # schedules are not exchangeable and cannot support a formal
                    # split-conformal interpretation.
                    tree_prior=str(rng.choice(prior_list)),
                    heterogeneous_noise=(
                        float(heterogeneous_noise_level)
                        if rng.random() < float(heterogeneous_noise_probability)
                        else 0.0
                    ),
                    doublet_rate=(
                        float(doublet_rate)
                        if rng.random() < float(doublet_probability)
                        else 0.0
                    ),
                ),
                rng=rng,
            )
            local_ccfg = CandidateConfig(**{**asdict(ccfg), "seed": seed + 1009 * rep + 7919 * envs.index(environment)})
            # Never inject the truth into a large-space candidate pool. Doing
            # so hides candidate-search failures and invalidates unconditional
            # coverage claims. Exact enumeration contains the truth naturally.
            pool, info = generate_candidate_pool(
                item["G"],
                alpha=item["alpha"],
                beta=item["beta"],
                config=local_ccfg,
                include_tree=None,
            )
            exact_flags.append(info["mode"] == "exact")
            truth = tree_key(item["parent"])
            candidate_hit = truth in {tree_key(tree) for tree in pool}
            if candidate_hit:
                candidate_hits_by_env[environment] += 1
                scored = score_tree_pool(item["G"], pool, model_list, lcfg, verbose=False)
                match = next(r for r in scored if tree_key(r["parent"]) == truth)
                gap = float(match["gap"])
            else:
                candidate_misses_by_env[environment] += 1
                # A missing truth has infinite nonconformity. If misses exceed
                # the allowed alpha level, the conformal quantile becomes
                # infinite, correctly declaring candidate calibration infeasible.
                gap = math.inf
            gaps_by_env[environment].append(gap)
            if verbose:
                gap_text = "inf" if not math.isfinite(gap) else f"{gap:.3f}"
                print(
                    f"calibration env={environment:9s} rep={rep+1:3d}/{reps_per_environment} "
                    f"gap={gap_text} candidate_hit={int(candidate_hit)} pool={len(pool)}"
                )
    per_env = {env: conformal_quantile(vals, alpha_level) for env, vals in gaps_by_env.items()}
    pooled = [v for values in gaps_by_env.values() for v in values]
    pooled_threshold = conformal_quantile(pooled, alpha_level)
    robust_threshold = max(per_env.values())
    candidate_recall = {
        env: candidate_hits_by_env[env] / reps_per_environment
        for env in envs
    }
    feasible = bool(math.isfinite(robust_threshold))
    notes = [
        "The robust threshold is the maximum environment-specific split-conformal quantile.",
        "Calibration cases are sampled i.i.d. from the declared environment/prior mixture; finite-sample coverage requires the test case to be exchangeable with that mixture.",
        "Candidate misses are assigned infinite nonconformity; no truth tree is injected into candidate-mode calibration.",
    ]
    if not feasible:
        notes.append(
            "Candidate calibration is infeasible at the requested alpha level because candidate misses are too frequent."
        )
    return CalibrationArtifact(
        alpha_level=float(alpha_level),
        threshold=float(robust_threshold),
        per_environment_threshold=per_env,
        pooled_gaps=pooled,
        gaps_by_environment=gaps_by_env,
        models=model_list,
        n=int(n),
        m=int(m),
        seed=int(seed),
        likelihood_config=asdict(lcfg),
        candidate_config=asdict(ccfg),
        exact_candidate_space=bool(all(exact_flags)),
        notes=notes + [f"Pooled threshold (not used for worst-environment validity): {pooled_threshold:.6f}"],
        candidate_recall_by_environment=candidate_recall,
        candidate_misses_by_environment=candidate_misses_by_env,
        candidate_calibration_feasible=feasible,
    )
