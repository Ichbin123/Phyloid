"""Exact CRF operations on the full space of rooted labeled arborescences."""
from __future__ import annotations

import numpy as np
import torch


def edge_mask(n: int, device=None) -> torch.Tensor:
    mask = torch.ones((n + 1, n), dtype=torch.bool, device=device)
    idx = torch.arange(n, device=device)
    mask[idx, idx] = False
    return mask


def log_partition(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Directed Matrix-Tree log partition.

    scores: (B,n+1,n) or (n+1,n), edge parent->child scores; final parent is ROOT.
    Returns one log Z per batch element. The distribution contains every rooted
    labeled tree, not only prevalence-compatible trees.
    """
    squeeze = scores.ndim == 2
    if squeeze:
        scores = scores.unsqueeze(0)
    B, P, n = scores.shape
    if P != n + 1:
        raise ValueError("scores must have shape (..., n+1, n)")
    if mask is None:
        mask = edge_mask(n, scores.device).unsqueeze(0).expand(B, -1, -1)
    elif mask.ndim == 2:
        mask = mask.unsqueeze(0).expand(B, -1, -1)
    work = scores.double().masked_fill(~mask, -torch.inf)
    shift = torch.max(work, dim=1).values
    w = torch.exp(work - shift.unsqueeze(1)) * mask.to(work.dtype)
    Q = -w[:, :n, :].clone()
    idx = torch.arange(n, device=scores.device)
    Q[:, idx, idx] = w.sum(dim=1)
    sign, logabsdet = torch.linalg.slogdet(Q)
    if torch.any(sign <= 0):
        raise RuntimeError("non-positive Matrix-Tree determinant")
    out = logabsdet + shift.sum(dim=-1)
    return out[0] if squeeze else out


def tree_score(scores: torch.Tensor, parent: torch.Tensor) -> torch.Tensor:
    squeeze = scores.ndim == 2
    if squeeze:
        scores = scores.unsqueeze(0)
        parent = parent.unsqueeze(0)
    by_child = scores.transpose(1, 2)
    chosen = by_child.gather(2, parent.long().unsqueeze(-1)).squeeze(-1)
    out = chosen.sum(-1)
    return out[0] if squeeze else out


def nll(scores: torch.Tensor, parent: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    return (log_partition(scores, mask) - tree_score(scores, parent)).mean()


def edge_marginals(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact posterior probability of every parent->child edge."""
    with torch.enable_grad():
        s = scores.detach().clone().requires_grad_(True)
        z = log_partition(s, mask)
        total = z.sum() if z.ndim else z
        grad = torch.autograd.grad(total, s)[0]
    return grad.clamp(0.0, 1.0)


def parent_to_ancestor(parent: np.ndarray) -> np.ndarray:
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    A = np.zeros((n, n), dtype=np.int8)
    for child in range(n):
        u = int(parent[child])
        seen = set()
        while u != n:
            if u in seen or u < 0 or u >= n:
                raise ValueError("cyclic/invalid parent vector")
            seen.add(u)
            A[u, child] = 1
            u = int(parent[u])
    return A


def is_valid_parent(parent: np.ndarray) -> bool:
    try:
        parent_to_ancestor(parent)
        return True
    except ValueError:
        return False


def _parent_probabilities(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[1]
    scores = scores.copy()
    scores[np.arange(n), np.arange(n)] = -np.inf
    shift = np.max(scores, axis=0, keepdims=True)
    w = np.exp(scores - shift)
    w[np.arange(n), np.arange(n)] = 0.0
    return w / w.sum(axis=0, keepdims=True)


def _find_cycle(parent: np.ndarray):
    n = len(parent)
    done = np.zeros(n, dtype=bool)
    for start in range(n):
        if done[start]:
            continue
        path = []
        position = {}
        u = start
        while u != n and not done[u]:
            if u in position:
                return path[position[u]:]
            position[u] = len(path)
            path.append(u)
            u = int(parent[u])
        for v in path:
            done[v] = True
    return None


def sample_parent_wilson(
    scores: np.ndarray,
    rng: np.random.Generator,
    max_steps: int = 1_000_000,
) -> np.ndarray:
    """Draw an exact independent arborescence sample with Wilson's algorithm.

    The model distribution is proportional to ``prod_c exp(score[parent[c], c])``.
    After normalising each child column, this is the Markov-chain tree law for
    transitions from a child to its chosen parent.  Loop-erased random walks to
    the absorbing ROOT therefore give an exact sample, including for directed,
    non-reversible weights.

    ``max_steps`` is a safety guard for pathological score matrices.  Exceeding
    it raises rather than silently returning a biased sample.
    """
    probs = _parent_probabilities(scores)
    n = probs.shape[1]
    root = n
    parent = np.full(n, root, dtype=np.int64)
    in_tree = np.zeros(n + 1, dtype=bool)
    in_tree[root] = True
    steps = 0

    for start in rng.permutation(n):
        start = int(start)
        if in_tree[start]:
            continue

        path = [start]
        position = {start: 0}
        current = start

        while not in_tree[current]:
            nxt = int(rng.choice(n + 1, p=probs[:, current]))
            steps += 1
            if steps > int(max_steps):
                raise RuntimeError(
                    "Wilson sampler exceeded max_steps; inspect pathological "
                    "edge scores or increase the explicit safety limit"
                )

            if nxt in position:
                loop_start = position[nxt]
                for removed in path[loop_start + 1 :]:
                    position.pop(removed, None)
                path = path[: loop_start + 1]
                current = nxt
                continue

            path.append(nxt)
            position[nxt] = len(path) - 1
            current = nxt

        for child, par in zip(path[:-1], path[1:]):
            parent[int(child)] = int(par)
            in_tree[int(child)] = True

    if not is_valid_parent(parent):
        raise RuntimeError("Wilson sampler produced an invalid rooted tree")
    return parent


def random_valid_parent(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a diverse valid initial tree for MCMC diagnostics.

    This is an initialisation distribution only; it is not claimed to be
    uniform over rooted trees.  A random node order is attached recursively to
    ROOT or to an earlier node, guaranteeing validity.
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    root = n
    order = np.asarray(rng.permutation(n), dtype=np.int64)
    parent = np.full(n, root, dtype=np.int64)
    earlier: list[int] = []
    for node in order:
        choices = np.asarray([root, *earlier], dtype=np.int64)
        parent[int(node)] = int(rng.choice(choices))
        earlier.append(int(node))
    return parent


def _children_from_parent(parent: np.ndarray):
    n = len(parent)
    children = [set() for _ in range(n + 1)]
    for child, par in enumerate(parent):
        children[int(par)].add(child)
    return children


def _subtree_nodes(children, root: int):
    out = {root}
    stack = [root]
    while stack:
        u = stack.pop()
        for v in children[u]:
            if v not in out:
                out.add(v)
                stack.append(v)
    return out


def sample_parents(
    scores: np.ndarray,
    n_samples: int,
    rng=None,
    burn: int | None = None,
    thin: int = 1,
    initial_parent: np.ndarray | None = None,
) -> np.ndarray:
    """Sample from q(T) with a cycle-safe single-edge Gibbs chain.

    Each update draws one node's parent from its exact full conditional while
    excluding its own subtree.  ``initial_parent`` permits genuinely different
    multi-chain starts; when omitted the chain starts at the MAP tree for
    backwards compatibility.
    """
    rng = np.random.default_rng() if rng is None else rng
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[1]
    if int(n_samples) < 0:
        raise ValueError("n_samples cannot be negative")
    if int(n_samples) == 0:
        return np.empty((0, n), dtype=np.int64)

    if initial_parent is None:
        parent = map_parent(scores)
    else:
        parent = np.asarray(initial_parent, dtype=np.int64).copy()
        if parent.shape != (n,) or not is_valid_parent(parent):
            raise ValueError("initial_parent must be a valid parent vector")

    children = _children_from_parent(parent)
    burn = max(50, 5 * n) if burn is None else max(0, int(burn))
    thin = max(1, int(thin))
    samples = []
    total_sweeps = burn + int(n_samples) * thin
    order = np.arange(n)
    for sweep in range(total_sweeps):
        rng.shuffle(order)
        for child in order:
            old = int(parent[child])
            children[old].remove(int(child))
            forbidden = _subtree_nodes(children, int(child))
            candidates = np.asarray(
                [p for p in range(n + 1) if p not in forbidden],
                dtype=np.int64,
            )
            logits = scores[candidates, child]
            logits = logits - logits.max()
            probs = np.exp(logits)
            probs /= probs.sum()
            new_parent = int(rng.choice(candidates, p=probs))
            parent[child] = new_parent
            children[new_parent].add(int(child))
        if sweep >= burn and (sweep - burn) % thin == 0:
            samples.append(parent.copy())
    return np.asarray(samples, dtype=np.int64)


def sample_parents_multichain(
    scores: np.ndarray,
    n_samples: int,
    rng=None,
    *,
    chains: int = 4,
    burn: int | None = None,
    thin: int = 1,
    initialization: str = "mixed",
) -> np.ndarray:
    """Run independent Gibbs chains and concatenate exactly ``n_samples`` draws."""
    rng = np.random.default_rng() if rng is None else rng
    scores = np.asarray(scores, dtype=np.float64)
    n_samples = int(n_samples)
    chains = max(1, int(chains))
    if initialization not in {"map", "random", "mixed"}:
        raise ValueError("initialization must be map, random or mixed")
    if n_samples < 0:
        raise ValueError("n_samples cannot be negative")
    if n_samples == 0:
        return np.empty((0, scores.shape[1]), dtype=np.int64)

    counts = [n_samples // chains] * chains
    for idx in range(n_samples % chains):
        counts[idx] += 1

    draws: list[np.ndarray] = []
    map_start = map_parent(scores)
    for chain_idx, count in enumerate(counts):
        if count == 0:
            continue
        chain_rng = np.random.default_rng(
            int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
        )
        if initialization == "map":
            initial = map_start
        elif initialization == "random":
            initial = random_valid_parent(scores.shape[1], chain_rng)
        else:
            initial = (
                map_start
                if chain_idx == 0
                else random_valid_parent(scores.shape[1], chain_rng)
            )
        draws.append(
            sample_parents(
                scores,
                count,
                rng=chain_rng,
                burn=burn,
                thin=thin,
                initial_parent=initial,
            )
        )
    return np.concatenate(draws, axis=0)[:n_samples]


def sample_parents_wilson(
    scores: np.ndarray,
    n_samples: int,
    rng=None,
    *,
    max_steps: int = 1_000_000,
) -> np.ndarray:
    """Draw independent exact samples with loop-erased Wilson walks."""
    rng = np.random.default_rng() if rng is None else rng
    scores = np.asarray(scores, dtype=np.float64)
    n_samples = int(n_samples)
    if n_samples < 0:
        raise ValueError("n_samples cannot be negative")
    return np.asarray(
        [sample_parent_wilson(scores, rng, max_steps=max_steps) for _ in range(n_samples)],
        dtype=np.int64,
    )


def empirical_edge_marginals(samples: np.ndarray, n: int | None = None) -> np.ndarray:
    """Estimate parent-edge marginals from sampled parent vectors."""
    samples = np.asarray(samples, dtype=np.int64)
    if samples.ndim != 2:
        raise ValueError("samples must have shape (draws, mutations)")
    n = samples.shape[1] if n is None else int(n)
    out = np.zeros((n + 1, n), dtype=np.float64)
    if len(samples) == 0:
        return out
    children = np.arange(n, dtype=np.int64)
    for parent in samples:
        out[parent, children] += 1.0
    return out / float(len(samples))


def map_parent(scores: np.ndarray) -> np.ndarray:
    """Maximum-weight rooted arborescence via Chu-Liu/Edmonds (NetworkX)."""
    import networkx as nx

    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[1]
    root = n
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n + 1))
    for c in range(n):
        for p in range(n + 1):
            if p != c:
                graph.add_edge(p, c, weight=float(scores[p, c]))
    tree = nx.maximum_spanning_arborescence(graph, attr="weight", default=-1e30)
    parent = np.full(n, root, dtype=np.int64)
    for p, c in tree.edges():
        if c != root:
            parent[c] = p
    if not is_valid_parent(parent):
        raise RuntimeError("Edmonds solver returned an invalid rooted tree")
    return parent
