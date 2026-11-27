"""Baselines. The internal MH sampler is explicitly not called a gold standard."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .arborescence import parent_to_ancestor
from .features import featurize
from .simulate import node_genotypes


def greedy_tree(G, alpha=0.01, beta=0.10, missing=None):
    f = featurize(G, alpha, beta, missing)
    pair = f["pair_feat"]
    n = f["n"]
    parent = np.full(n, n, dtype=np.int64)
    # Missing-aware containment score, with a conservative ROOT fallback.
    for c in range(n):
        candidates = [p for p in range(n) if p != c]
        if candidates:
            values = [pair[p, c, 4] - pair[p, c, 6] for p in candidates]
            best = candidates[int(np.argmax(values))]
            if pair[best, c, 4] >= 0.65 and pair[best, c, 9] >= -0.05:
                parent[c] = best
    # Greedy edges may cycle; break cycles by rooting the lowest-confidence edge.
    for _ in range(n):
        try:
            return parent, parent_to_ancestor(parent)
        except ValueError:
            for start in range(n):
                seen = []
                u = start
                while u != n and u not in seen:
                    seen.append(u)
                    u = int(parent[u])
                if u in seen:
                    cyc = seen[seen.index(u):]
                    victim = min(cyc, key=lambda c: pair[parent[c], c, 4] if parent[c] != n else 1e9)
                    parent[victim] = n
                    break
    raise RuntimeError("unable to repair greedy cycle")


def tree_loglik_uniform(G, parent, alpha=0.01, beta=0.10):
    G = np.asarray(G)
    obs = G >= 0
    X = np.where(obs, G, 0)
    clones = node_genotypes(np.asarray(parent))
    ll = np.zeros((G.shape[0], len(clones)))
    for k, genotype in enumerate(clones):
        p1 = np.where(genotype == 1, 1 - beta, alpha)
        contrib = X * np.log(np.clip(p1, 1e-12, 1)) + (1 - X) * np.log(np.clip(1 - p1, 1e-12, 1))
        ll[:, k] = (contrib * obs).sum(1)
    return float((logsumexp(ll, axis=1) - np.log(len(clones))).sum())


def _descendants(parent, v):
    A = parent_to_ancestor(parent)
    return set(np.flatnonzero(A[v]))


def _proposal(parent, rng):
    n = len(parent)
    v = int(rng.integers(n))
    forbidden = _descendants(parent, v) | {v}
    candidates = [p for p in range(n + 1) if p not in forbidden]
    new = parent.copy()
    new[v] = int(rng.choice(candidates))
    reverse_forbidden = _descendants(new, v) | {v}
    reverse_candidates = [p for p in range(n + 1) if p not in reverse_forbidden]
    log_hastings = np.log(len(candidates)) - np.log(len(reverse_candidates))
    return new, log_hastings


def mh_uniform_posterior(G, alpha=0.01, beta=0.10, iters=10000, burn=3000, thin=10, chains=4, seed=0):
    """Multi-chain MH under a documented uniform-attachment likelihood.

    This is an internal diagnostic baseline, not a substitute for SCITE/CellPhy.
    """
    n = G.shape[1]
    chain_probs, map_candidates, diagnostics = [], [], []
    for chain in range(chains):
        rng = np.random.default_rng(seed + 1009 * chain)
        parent = np.full(n, n, dtype=np.int64)
        lp = tree_loglik_uniform(G, parent, alpha, beta)
        best = (lp, parent.copy())
        A_sum = np.zeros((n, n)); kept = 0; accepted = 0
        trace = []
        for t in range(iters):
            proposed, log_h = _proposal(parent, rng)
            lp_new = tree_loglik_uniform(G, proposed, alpha, beta)
            if np.log(rng.random()) < lp_new - lp + log_h:
                parent, lp = proposed, lp_new
                accepted += 1
                if lp > best[0]:
                    best = (lp, parent.copy())
            trace.append(lp)
            if t >= burn and (t - burn) % thin == 0:
                A_sum += parent_to_ancestor(parent); kept += 1
        chain_probs.append(A_sum / max(kept, 1))
        map_candidates.append(best)
        diagnostics.append({"acceptance_rate": accepted / iters, "mean_loglik": float(np.mean(trace[burn:])), "sd_loglik": float(np.std(trace[burn:]))})
    best_parent = max(map_candidates, key=lambda x: x[0])[1]
    return {"ancestry_probs": np.mean(chain_probs, axis=0), "map_parent": best_parent, "map_ancestor": parent_to_ancestor(best_parent), "diagnostics": diagnostics}
