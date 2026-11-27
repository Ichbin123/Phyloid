"""Evolutionary environments and genotype generators.

The mutation-acquisition tree is shared across models. Relaxed environments add
one latent loss or one recurrent gain to the clone genotypes, creating model
ambiguity without changing the labeled acquisition-tree object of interest.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from amortclone.simulate import node_genotypes, sample_tree
from .trees import subtree_nodes

SUPPORTED_MODELS = ("isa", "dollo1", "parallel1", "finite1")


@dataclass(frozen=True)
class EvolutionConfig:
    model: str = "isa"
    n: int = 5
    m: int = 100
    alpha: float = 0.01
    beta: float = 0.10
    missing: float = 0.0
    gamma: float = 0.7
    tree_prior: str = "uniform"
    doublet_rate: float = 0.0
    heterogeneous_noise: float = 0.0


def _strict_descendants(parent: np.ndarray, node: int) -> list[int]:
    return sorted(subtree_nodes(parent, node) - {int(node)})


def isa_configuration(parent: np.ndarray) -> dict:
    return {"clones": node_genotypes(np.asarray(parent)), "event": {"type": "none"}}


def dollo1_configurations(parent: np.ndarray, include_null: bool = True, allowed_losses: np.ndarray | None = None) -> list[dict]:
    """All at-most-one-loss clone configurations for a fixed acquisition tree."""
    parent = np.asarray(parent, dtype=np.int64)
    base = node_genotypes(parent)
    out = [isa_configuration(parent)] if include_null else []
    n = len(parent)
    for mutation in range(n):
        for loss_root in _strict_descendants(parent, mutation):
            if allowed_losses is not None and not bool(allowed_losses[mutation, loss_root]):
                continue
            clones = base.copy()
            rows = sorted(subtree_nodes(parent, loss_root))
            clones[rows, mutation] = 0
            out.append(
                {
                    "clones": clones,
                    "event": {"type": "loss", "mutation": mutation, "subtree_root": loss_root},
                }
            )
    return out


def parallel1_configurations(parent: np.ndarray, include_null: bool = True) -> list[dict]:
    """All at-most-one recurrent-gain configurations.

    A second gain is placed on a subtree that did not already carry the mutation.
    """
    parent = np.asarray(parent, dtype=np.int64)
    base = node_genotypes(parent)
    out = [isa_configuration(parent)] if include_null else []
    n = len(parent)
    for mutation in range(n):
        carrying = set(np.flatnonzero(base[:, mutation] == 1))
        for gain_root in range(n):
            if gain_root in carrying:
                continue
            rows = sorted(subtree_nodes(parent, gain_root))
            if any(r in carrying for r in rows):
                continue
            clones = base.copy()
            clones[rows, mutation] = 1
            out.append(
                {
                    "clones": clones,
                    "event": {"type": "parallel_gain", "mutation": mutation, "subtree_root": gain_root},
                }
            )
    return out


def model_configurations(parent: np.ndarray, model: str, allowed_losses: np.ndarray | None = None) -> list[dict]:
    model = model.lower()
    if model == "isa":
        return [isa_configuration(parent)]
    if model == "dollo1":
        return dollo1_configurations(parent, include_null=True, allowed_losses=allowed_losses)
    if model == "parallel1":
        return parallel1_configurations(parent, include_null=True)
    if model == "finite1":
        configs = dollo1_configurations(parent, include_null=True, allowed_losses=allowed_losses)
        configs.extend(parallel1_configurations(parent, include_null=False))
        return configs
    raise ValueError(f"unknown model {model!r}; choose from {SUPPORTED_MODELS}")


def _attachment_weights(n: int, gamma: float, rng: np.random.Generator) -> np.ndarray:
    return rng.dirichlet(np.full(n + 1, gamma, dtype=np.float64))


def _observe(G_true: np.ndarray, alpha: float, beta: float, missing: float, heterogeneous_noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, n = G_true.shape
    if heterogeneous_noise > 0:
        alpha_j = np.clip(alpha * np.exp(rng.normal(0, heterogeneous_noise, n)), 1e-5, 0.45)
        beta_j = np.clip(beta * np.exp(rng.normal(0, heterogeneous_noise, n)), 1e-5, 0.49)
    else:
        alpha_j = np.full(n, alpha, dtype=float)
        beta_j = np.full(n, beta, dtype=float)
    U = rng.random((m, n))
    G = G_true.copy()
    G[(G_true == 1) & (U < beta_j[None, :])] = 0
    G[(G_true == 0) & (U < alpha_j[None, :])] = 1
    if missing > 0:
        G[rng.random((m, n)) < missing] = -1
    return G.astype(np.int8), alpha_j, beta_j


def simulate_environment(config: EvolutionConfig | None = None, *, parent: np.ndarray | None = None, rng: np.random.Generator | None = None) -> dict:
    cfg = config or EvolutionConfig()
    rng = np.random.default_rng() if rng is None else rng
    if cfg.model not in SUPPORTED_MODELS:
        raise ValueError(f"unsupported model {cfg.model}")
    parent = sample_tree(cfg.n, rng, cfg.tree_prior) if parent is None else np.asarray(parent, dtype=np.int64)
    configs = model_configurations(parent, cfg.model)
    # For relaxed models, select a non-null event whenever one exists. This makes
    # model-shift tests nontrivial while ISA remains a nested special case.
    event_choices = [c for c in configs if c["event"]["type"] != "none"]
    chosen = event_choices[int(rng.integers(len(event_choices)))] if event_choices else configs[0]
    clones = chosen["clones"]
    attach = _attachment_weights(len(parent), cfg.gamma, rng)
    z = rng.choice(len(parent) + 1, size=cfg.m, p=attach)
    G_true = clones[z].copy()
    if cfg.doublet_rate > 0:
        flag = rng.random(cfg.m) < cfg.doublet_rate
        z2 = rng.choice(len(parent) + 1, size=cfg.m, p=attach)
        G_true[flag] = np.maximum(G_true[flag], clones[z2[flag]])
    G, alpha_j, beta_j = _observe(
        G_true, cfg.alpha, cfg.beta, cfg.missing, cfg.heterogeneous_noise, rng
    )
    from amortclone.arborescence import parent_to_ancestor

    return {
        "G": G,
        "G_true": G_true.astype(np.int8),
        "parent": parent.copy(),
        "A": parent_to_ancestor(parent),
        "clones": clones.astype(np.int8),
        "event": chosen["event"],
        "model": cfg.model,
        "alpha": cfg.alpha,
        "beta": cfg.beta,
        "missing": cfg.missing,
        "alpha_by_mut": alpha_j,
        "beta_by_mut": beta_j,
        "attach_probs": attach,
        "attachments": z,
    }


def sample_environment_name(models: Iterable[str], rng: np.random.Generator) -> str:
    names = tuple(models)
    if not names:
        raise ValueError("empty environment list")
    return str(rng.choice(names))
