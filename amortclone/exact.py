"""Exact small-n posterior enumeration for rigorous validation."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.special import logsumexp

from .arborescence import parent_to_ancestor
from .simulate import _decode_prufer, _orient_from_root, node_genotypes


def enumerate_rooted_trees(n: int):
    """Yield each rooted labeled tree exactly once; practical for n<=6."""
    if n > 7:
        raise ValueError("exact enumeration is intended for n<=7")
    root = n
    for seq in itertools.product(range(n + 1), repeat=max(n - 1, 0)):
        yield _orient_from_root(_decode_prufer(seq, n + 1), root, n + 1)


def log_likelihood_uniform_attachments(G, parent, alpha=0.01, beta=0.1):
    """Likelihood with a uniform prior over ROOT/mutation clone attachments."""
    G = np.asarray(G)
    obs = G >= 0
    X = np.where(obs, G, 0)
    clones = node_genotypes(np.asarray(parent))
    ll = np.zeros((G.shape[0], clones.shape[0]), dtype=np.float64)
    for k, genotype in enumerate(clones):
        p1 = np.where(genotype == 1, 1 - beta, alpha)
        contrib = X * np.log(np.clip(p1, 1e-12, 1)) + (1 - X) * np.log(np.clip(1 - p1, 1e-12, 1))
        ll[:, k] = (contrib * obs).sum(axis=1)
    return float((logsumexp(ll, axis=1) - math.log(clones.shape[0])).sum())


def exact_posterior_uniform(G, alpha=0.01, beta=0.1):
    n = G.shape[1]
    parents, logw = [], []
    for parent in enumerate_rooted_trees(n):
        parents.append(parent)
        logw.append(log_likelihood_uniform_attachments(G, parent, alpha, beta))
    logw = np.asarray(logw)
    logp = logw - logsumexp(logw)
    p = np.exp(logp)
    edge = np.zeros((n + 1, n))
    anc = np.zeros((n, n))
    for parent, weight in zip(parents, p):
        for c, par in enumerate(parent):
            edge[par, c] += weight
        anc += weight * parent_to_ancestor(parent)
    return {"parents": np.asarray(parents), "prob": p, "log_prob": logp, "edge_marginals": edge, "ancestry_marginals": anc}
