"""Profile likelihoods across evolutionary-model families.

The cell attachment distribution is profiled by EM. Sequencing error rates can
be fixed or profiled over a user-specified grid. Missing calls are marginalized
by omission, never treated as wild type.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Iterable

import numpy as np
from scipy.special import logsumexp

from .evolution import model_configurations
from .trees import tree_key


@dataclass(frozen=True)
class LikelihoodConfig:
    alpha_grid: tuple[float, ...] = (0.005, 0.01, 0.02)
    beta_grid: tuple[float, ...] = (0.05, 0.10, 0.20)
    em_steps: int = 60
    em_tol: float = 1e-7
    dirichlet_pseudocount: float = 0.5
    event_penalty: float = 1.5
    max_event_configs: int = 128


def observation_loglik_matrix(G: np.ndarray, clones: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Per-cell/per-clone log likelihood, shape (m, k)."""
    G = np.asarray(G, dtype=np.int8)
    clones = np.asarray(clones, dtype=np.int8)
    if G.ndim != 2 or clones.ndim != 2 or G.shape[1] != clones.shape[1]:
        raise ValueError("incompatible G/clones shapes")
    obs = G >= 0
    X = (G == 1).astype(float)
    # P(observed 1 | genotype)
    p1 = np.where(clones == 1, 1.0 - beta, alpha)
    p1 = np.clip(p1, 1e-12, 1 - 1e-12)
    logp1 = np.log(p1)
    logp0 = np.log1p(-p1)
    contrib = X[:, None, :] * logp1[None, :, :] + (1 - X[:, None, :]) * logp0[None, :, :]
    return (contrib * obs[:, None, :]).sum(axis=2)


def fit_attachment_mixture(log_cell_clone: np.ndarray, steps: int = 60, tol: float = 1e-7, pseudocount: float = 0.5) -> tuple[float, np.ndarray]:
    """Maximum-likelihood clone mixture weights by EM."""
    ll = np.asarray(log_cell_clone, dtype=float)
    if ll.ndim != 2:
        raise ValueError("log_cell_clone must be 2D")
    m, k = ll.shape
    weights = np.full(k, 1.0 / k)
    previous = -np.inf
    for _ in range(max(1, steps)):
        joint = ll + np.log(np.clip(weights, 1e-15, 1))[None, :]
        normalizer = logsumexp(joint, axis=1)
        responsibilities = np.exp(joint - normalizer[:, None])
        counts = responsibilities.sum(axis=0) + pseudocount
        weights = counts / counts.sum()
        objective = float(normalizer.sum())
        if np.isfinite(previous) and (
            abs(objective - previous) <= tol * max(1.0, abs(previous))
        ):
            break
        previous = objective
    joint = ll + np.log(np.clip(weights, 1e-15, 1))[None, :]
    return float(logsumexp(joint, axis=1).sum()), weights


def isa_tree_score_fixed_errors(
    G: np.ndarray,
    parent: np.ndarray,
    *,
    alpha: float,
    beta: float,
    em_steps: int = 12,
    em_tol: float = 1e-6,
    pseudocount: float = 0.5,
) -> float:
    """Fast ISA profile score used only for candidate-beam re-ranking.

    The evolutionary model and sequencing error rates are fixed. Clone
    attachment weights are profiled by a short EM run. This is deliberately
    cheaper than :func:`tree_model_profile`; final confidence-set scoring should
    continue to use the full robust profile likelihood.
    """
    parent = np.asarray(parent, dtype=np.int64)
    configs = model_configurations(parent, "isa", allowed_losses=None)
    null_configs = [
        item for item in configs
        if item.get("event", {}).get("type") == "none"
    ]
    latent = null_configs[0] if null_configs else configs[0]
    cell_ll = observation_loglik_matrix(
        G,
        np.asarray(latent["clones"], dtype=np.int8),
        float(alpha),
        float(beta),
    )
    loglik, _ = fit_attachment_mixture(
        cell_ll,
        steps=max(1, int(em_steps)),
        tol=float(em_tol),
        pseudocount=float(pseudocount),
    )
    return float(loglik)


def score_tree_pool_isa_fast(
    G: np.ndarray,
    trees: Iterable[np.ndarray],
    *,
    alpha: float,
    beta: float,
    em_steps: int = 12,
    em_tol: float = 1e-6,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Return fast fixed-error ISA scores in the input tree order."""
    tree_list = list(trees)
    scores = np.empty(len(tree_list), dtype=np.float64)
    for index, parent in enumerate(tree_list):
        scores[index] = isa_tree_score_fixed_errors(
            G,
            parent,
            alpha=alpha,
            beta=beta,
            em_steps=em_steps,
            em_tol=em_tol,
            pseudocount=pseudocount,
        )
    return scores


def _subsample_configs(configs: list[dict], limit: int) -> list[dict]:
    if len(configs) <= limit:
        return configs
    # Keep the null model and spread deterministically across event configurations.
    null = [c for c in configs if c["event"]["type"] == "none"]
    events = [c for c in configs if c["event"]["type"] != "none"]
    slots = max(0, limit - len(null))
    indices = np.linspace(0, len(events) - 1, slots, dtype=int) if slots else []
    return null + [events[int(i)] for i in indices]


def tree_model_profile(
    G: np.ndarray,
    parent: np.ndarray,
    model: str,
    config: LikelihoodConfig | None = None,
    allowed_losses: np.ndarray | None = None,
) -> dict:
    cfg = config or LikelihoodConfig()
    candidates = _subsample_configs(
        model_configurations(np.asarray(parent, dtype=np.int64), model, allowed_losses),
        cfg.max_event_configs,
    )
    best: dict | None = None
    for latent in candidates:
        event_type = latent["event"]["type"]
        penalty = 0.0 if event_type == "none" else cfg.event_penalty
        clones = latent["clones"]
        for alpha in cfg.alpha_grid:
            for beta in cfg.beta_grid:
                cell_ll = observation_loglik_matrix(G, clones, float(alpha), float(beta))
                loglik, weights = fit_attachment_mixture(
                    cell_ll,
                    steps=cfg.em_steps,
                    tol=cfg.em_tol,
                    pseudocount=cfg.dirichlet_pseudocount,
                )
                score = loglik - penalty
                record = {
                    "score": float(score),
                    "loglik": float(loglik),
                    "penalty": float(penalty),
                    "model": model,
                    "event": latent["event"],
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "weights": weights,
                }
                if best is None or record["score"] > best["score"]:
                    best = record
    assert best is not None
    return best


def robust_tree_profile(
    G: np.ndarray,
    parent: np.ndarray,
    models: Iterable[str] = ("isa", "dollo1", "parallel1"),
    config: LikelihoodConfig | None = None,
    allowed_losses: np.ndarray | None = None,
) -> dict:
    by_model = {
        model: tree_model_profile(G, parent, model, config=config, allowed_losses=allowed_losses)
        for model in models
    }
    best_model = max(by_model, key=lambda name: by_model[name]["score"])
    best = dict(by_model[best_model])
    best["by_model"] = by_model
    best["tree"] = tree_key(parent)
    return best


def score_tree_pool(
    G: np.ndarray,
    trees: Iterable[np.ndarray],
    models: Iterable[str] = ("isa", "dollo1", "parallel1"),
    config: LikelihoodConfig | None = None,
    allowed_losses: np.ndarray | None = None,
    verbose: bool = False,
) -> list[dict]:
    out = []
    trees = list(trees)
    for idx, parent in enumerate(trees, start=1):
        record = robust_tree_profile(G, parent, models, config, allowed_losses)
        record["parent"] = np.asarray(parent, dtype=np.int64)
        out.append(record)
        if verbose and (idx == 1 or idx % 100 == 0 or idx == len(trees)):
            print(f"scored {idx}/{len(trees)} trees")
    out.sort(key=lambda r: r["score"], reverse=True)
    best = out[0]["score"] if out else -np.inf
    for record in out:
        record["gap"] = float(best - record["score"])
    return out


def config_to_dict(config: LikelihoodConfig) -> dict:
    return asdict(config)
