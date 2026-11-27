"""Simulation utilities for rooted tumor mutation trees.

The default matched simulator uses:
  * a uniform prior over labeled rooted trees (Cayley/Prufer construction),
  * clone attachment weights drawn from a symmetric Dirichlet distribution,
  * the infinite-sites genotype implied by the rooted mutation tree,
  * false-positive, false-negative, and missing-data observation noise.

The stress simulator deliberately violates the matched assumptions with
mutation-specific error rates, doublets, and shifted tree shapes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    n: int = 8
    m: int = 150
    alpha: float = 0.01
    beta: float = 0.10
    missing: float = 0.0
    gamma: float = 0.6
    tree_prior: str = "uniform"
    attach_mode: str = "dirichlet"
    doublet_rate: float = 0.0
    heterogeneous_noise: float = 0.0


def _decode_prufer(seq: Iterable[int], n_nodes: int) -> list[tuple[int, int]]:
    seq = list(int(x) for x in seq)
    degree = np.ones(n_nodes, dtype=np.int64)
    for x in seq:
        degree[x] += 1
    edges: list[tuple[int, int]] = []
    for x in seq:
        leaf = int(np.flatnonzero(degree == 1)[0])
        edges.append((leaf, x))
        degree[leaf] -= 1
        degree[x] -= 1
    rem = np.flatnonzero(degree == 1)
    if len(rem) != 2:
        raise RuntimeError("invalid Prufer decoding")
    edges.append((int(rem[0]), int(rem[1])))
    return edges


def _orient_from_root(edges: list[tuple[int, int]], root: int, n_nodes: int) -> np.ndarray:
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    parent = np.full(n_nodes - 1, root, dtype=np.int64)
    seen = {root}
    stack = [root]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v != root:
                parent[v] = u
            stack.append(v)
    if len(seen) != n_nodes:
        raise RuntimeError("tree is disconnected")
    return parent


def sample_tree(n: int, rng: np.random.Generator, prior: str = "uniform") -> np.ndarray:
    """Sample a parent vector for n mutation nodes; ROOT is encoded as n."""
    if n < 1:
        raise ValueError("n must be positive")
    root = n
    if prior == "uniform":
        seq = rng.integers(0, n + 1, size=max(n - 1, 0))
        return _orient_from_root(_decode_prufer(seq, n + 1), root, n + 1)
    labels = rng.permutation(n)
    parent = np.full(n, root, dtype=np.int64)
    if prior == "chain":
        for k in range(1, n):
            parent[labels[k]] = labels[k - 1]
        return parent
    if prior == "star":
        return parent
    if prior == "recursive":
        for k in range(1, n):
            parent[labels[k]] = rng.choice(np.append(root, labels[:k]))
        return parent
    raise ValueError(f"unknown tree prior: {prior}")


def ancestor_matrix(parent: np.ndarray) -> np.ndarray:
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    A = np.zeros((n, n), dtype=np.int8)
    for child in range(n):
        u = int(parent[child])
        seen = set()
        while u != n:
            if u in seen or u < 0 or u >= n:
                raise ValueError("parent vector is cyclic or invalid")
            seen.add(u)
            A[u, child] = 1
            u = int(parent[u])
    return A


def node_genotypes(parent: np.ndarray) -> np.ndarray:
    """Return genotypes for mutation clones plus the ROOT clone as final row."""
    n = len(parent)
    A = ancestor_matrix(parent)
    out = np.zeros((n + 1, n), dtype=np.int8)
    for v in range(n):
        out[v, v] = 1
        out[v, A[:, v].astype(bool)] = 1
    return out


def _attachment_weights(n: int, gamma: float, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "uniform":
        return np.full(n + 1, 1.0 / (n + 1), dtype=np.float64)
    if mode == "dirichlet":
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        return rng.dirichlet(np.full(n + 1, gamma, dtype=np.float64))
    raise ValueError(f"unknown attach mode: {mode}")


def simulate_tumor(
    n: int = 8,
    m: int = 150,
    alpha: float = 0.01,
    beta: float = 0.10,
    missing: float = 0.0,
    gamma: float = 0.6,
    tree_prior: str = "uniform",
    attach_mode: str = "dirichlet",
    doublet_rate: float = 0.0,
    heterogeneous_noise: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    rng = np.random.default_rng() if rng is None else rng
    parent = sample_tree(n, rng, tree_prior)
    A = ancestor_matrix(parent)
    clones = node_genotypes(parent)
    attach_probs = _attachment_weights(n, gamma, attach_mode, rng)
    z = rng.choice(n + 1, size=m, p=attach_probs)
    G_true = clones[z].copy()

    if doublet_rate > 0:
        doublet = rng.random(m) < doublet_rate
        z2 = rng.choice(n + 1, size=m, p=attach_probs)
        G_true[doublet] = np.maximum(G_true[doublet], clones[z2[doublet]])

    if heterogeneous_noise > 0:
        log_sd = float(heterogeneous_noise)
        alpha_j = np.clip(alpha * np.exp(rng.normal(0, log_sd, n)), 1e-5, 0.45)
        beta_j = np.clip(beta * np.exp(rng.normal(0, log_sd, n)), 1e-5, 0.49)
    else:
        alpha_j = np.full(n, alpha)
        beta_j = np.full(n, beta)

    U = rng.random((m, n))
    G = G_true.copy()
    G[(G_true == 1) & (U < beta_j[None, :])] = 0
    G[(G_true == 0) & (U < alpha_j[None, :])] = 1
    if missing > 0:
        G[rng.random((m, n)) < missing] = -1

    return {
        "G": G.astype(np.int8),
        "G_true": G_true.astype(np.int8),
        "parent": parent,
        "A": A,
        "alpha": float(alpha),
        "beta": float(beta),
        "missing": float(missing),
        "alpha_by_mut": alpha_j,
        "beta_by_mut": beta_j,
        "attach_probs": attach_probs,
        "attachments": z,
        "tree_prior": tree_prior,
        "attach_mode": attach_mode,
    }


def _sample_range(rng: np.random.Generator, value, default):
    if value is None:
        value = default
    if isinstance(value, (tuple, list, np.ndarray)):
        if len(value) != 2:
            raise ValueError("range must have two values")
        return float(rng.uniform(float(value[0]), float(value[1])))
    return float(value)


def sample_batch(
    batch: int,
    n: int = 8,
    m: int = 150,
    alpha_range=(0.001, 0.03),
    beta_range=(0.02, 0.25),
    missing_range=(0.0, 0.15),
    gamma_range=(0.3, 1.5),
    tree_prior: str = "uniform",
    attach_mode: str = "dirichlet",
    rng: Optional[np.random.Generator] = None,
) -> list[dict]:
    rng = np.random.default_rng() if rng is None else rng
    out = []
    for _ in range(batch):
        out.append(
            simulate_tumor(
                n=n,
                m=m,
                alpha=_sample_range(rng, alpha_range, (0.001, 0.03)),
                beta=_sample_range(rng, beta_range, (0.02, 0.25)),
                missing=_sample_range(rng, missing_range, (0.0, 0.15)),
                gamma=_sample_range(rng, gamma_range, (0.3, 1.5)),
                tree_prior=tree_prior,
                attach_mode=attach_mode,
                rng=rng,
            )
        )
    return out
