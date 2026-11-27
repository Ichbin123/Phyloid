"""Missing-aware, permutation-equivariant summaries of genotype matrices."""
from __future__ import annotations

import numpy as np

PAIR_FEATURE_NAMES = [
    "is_root",
    "prev_child",
    "prev_parent",
    "pair_observed_fraction",
    "p_parent_given_child",
    "p_child_given_parent",
    "child1_parent0_fraction",
    "parent1_child0_fraction",
    "jaccard",
    "prevalence_difference",
    "missing_child",
    "missing_parent",
    "alpha_context",
    "beta_context",
    "missing_context",
]
NODE_FEATURE_NAMES = [
    "prevalence",
    "missing_fraction",
    "mean_as_parent_containment",
    "mean_as_child_containment",
    "mean_pair_disagreement",
    "observed_fraction",
]
PAIR_F = len(PAIR_FEATURE_NAMES)
NODE_F = len(NODE_FEATURE_NAMES)


def featurize(G, alpha: float = 0.01, beta: float = 0.10, missing: float | None = None):
    """Return all-parent/all-child edge features without imposing an ordering.

    G is cells x mutations with 0/1/-1. Missing entries are excluded from every
    denominator rather than being treated as mutation absence.
    """
    G = np.asarray(G)
    if G.ndim != 2:
        raise ValueError("G must be a 2D cells x mutations array")
    m, n = G.shape
    observed = G >= 0
    X = ((G == 1) & observed).astype(np.float64)
    Z = ((G == 0) & observed).astype(np.float64)
    O = observed.astype(np.float64)

    obs_count = O.sum(0)
    count1 = X.sum(0)
    prev = count1 / np.maximum(obs_count, 1.0)
    miss_rate = 1.0 - obs_count / max(m, 1)

    pair_obs = O.T @ O
    co11 = X.T @ X
    parent0_child1 = Z.T @ X
    parent1_child0 = X.T @ Z
    child1_with_parent_observed = O.T @ X
    parent1_with_child_observed = X.T @ O

    eps = 1e-9
    p_parent_given_child = co11 / (child1_with_parent_observed + eps)
    p_child_given_parent = co11 / (parent1_with_child_observed + eps)
    disagreement = (parent0_child1 + parent1_child0) / (pair_obs + eps)
    jaccard = co11 / (co11 + parent0_child1 + parent1_child0 + eps)
    pair_frac = pair_obs / max(m, 1)

    eye = np.eye(n, dtype=bool)
    denom = max(n - 1, 1)
    as_parent = (p_parent_given_child * (~eye)).sum(1) / denom
    as_child = (p_parent_given_child * (~eye)).sum(0) / denom
    mean_disagreement = (disagreement * (~eye)).sum(1) / denom
    node_feat = np.stack(
        [prev, miss_rate, as_parent, as_child, mean_disagreement, obs_count / max(m, 1)],
        axis=-1,
    )

    if missing is None:
        missing = float((G < 0).mean())
    pair_feat = np.zeros((n + 1, n, PAIR_F), dtype=np.float64)
    mask = np.ones((n + 1, n), dtype=bool)
    for c in range(n):
        mask[c, c] = False
    root = n
    for c in range(n):
        pair_feat[root, c] = [
            1.0,
            prev[c],
            0.0,
            obs_count[c] / max(m, 1),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -prev[c],
            miss_rate[c],
            0.0,
            alpha,
            beta,
            missing,
        ]
        for p in range(n):
            if p == c:
                continue
            pair_feat[p, c] = [
                0.0,
                prev[c],
                prev[p],
                pair_frac[p, c],
                p_parent_given_child[p, c],
                p_child_given_parent[p, c],
                parent0_child1[p, c] / (pair_obs[p, c] + eps),
                parent1_child0[p, c] / (pair_obs[p, c] + eps),
                jaccard[p, c],
                prev[p] - prev[c],
                miss_rate[c],
                miss_rate[p],
                alpha,
                beta,
                missing,
            ]
    return {
        "pair_feat": pair_feat,
        "node_feat": node_feat,
        "mask": mask,
        "prev": prev,
        "missing_by_mut": miss_rate,
        "n": n,
        "m": m,
        "noise": (float(alpha), float(beta), float(missing)),
    }
