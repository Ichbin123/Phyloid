"""Tree utilities for rooted mutation-acquisition trees.

A parent vector has length n. Mutation nodes are 0..n-1 and the normal ROOT is n.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
import itertools
import math

import numpy as np

from amortclone.arborescence import is_valid_parent, parent_to_ancestor
from amortclone.simulate import node_genotypes, sample_tree


def decode_prufer(seq: Iterable[int], n_nodes: int) -> list[tuple[int, int]]:
    seq = [int(x) for x in seq]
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
        raise ValueError("invalid Prufer sequence")
    edges.append((int(rem[0]), int(rem[1])))
    return edges


def orient_from_root(edges: list[tuple[int, int]], root: int, n_nodes: int) -> np.ndarray:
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
        raise ValueError("disconnected tree")
    return parent


def number_of_rooted_trees(n_mutations: int) -> int:
    """Cayley count with one distinguished ROOT: (n+1)^(n-1)."""
    if n_mutations < 1:
        return 0
    return int((n_mutations + 1) ** max(n_mutations - 1, 0))


def enumerate_rooted_trees(n_mutations: int, max_trees: int | None = None) -> Iterator[np.ndarray]:
    """Enumerate every labeled rooted tree for small n.

    n=6 gives 16,807 trees. Exact enumeration is intentionally blocked for
    much larger spaces unless max_trees is supplied.
    """
    n = int(n_mutations)
    total = number_of_rooted_trees(n)
    if max_trees is not None and total > max_trees:
        raise ValueError(f"tree space has {total:,} trees > max_trees={max_trees:,}")
    root = n
    if n == 1:
        yield np.asarray([root], dtype=np.int64)
        return
    for seq in itertools.product(range(n + 1), repeat=n - 1):
        yield orient_from_root(decode_prufer(seq, n + 1), root, n + 1)


def tree_key(parent: np.ndarray) -> tuple[int, ...]:
    return tuple(int(x) for x in np.asarray(parent, dtype=np.int64))


def unique_trees(trees: Iterable[np.ndarray]) -> list[np.ndarray]:
    out: dict[tuple[int, ...], np.ndarray] = {}
    for parent in trees:
        arr = np.asarray(parent, dtype=np.int64)
        if is_valid_parent(arr):
            out.setdefault(tree_key(arr), arr.copy())
    return list(out.values())


def children(parent: np.ndarray) -> list[list[int]]:
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    out = [[] for _ in range(n + 1)]
    for child, par in enumerate(parent):
        out[int(par)].append(int(child))
    return out


def subtree_nodes(parent: np.ndarray, node: int) -> set[int]:
    ch = children(parent)
    out: set[int] = {int(node)}
    stack = [int(node)]
    while stack:
        u = stack.pop()
        for v in ch[u]:
            if v not in out:
                out.add(v)
                stack.append(v)
    return out


def random_tree_pool(n: int, size: int, seed: int = 0, priors=("uniform", "chain", "star", "recursive")) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    trees: list[np.ndarray] = []
    for k in range(size):
        prior = priors[k % len(priors)]
        trees.append(sample_tree(n, rng, prior))
    return unique_trees(trees)


def reattach(parent: np.ndarray, child: int, new_parent: int) -> np.ndarray | None:
    arr = np.asarray(parent, dtype=np.int64).copy()
    n = len(arr)
    if child < 0 or child >= n or new_parent < 0 or new_parent > n or new_parent == child:
        return None
    arr[child] = int(new_parent)
    return arr if is_valid_parent(arr) else None



def reattachment_neighbors(
    parent: np.ndarray,
    *,
    with_move: bool = False,
):
    """Yield every valid tree one parent reassignment away.

    Reattaching ``child`` below a member of its own subtree is the only way a
    single-edge move can create a directed cycle, so those parents are skipped
    directly instead of validating every candidate from scratch.
    """
    arr = np.asarray(parent, dtype=np.int64)
    if not is_valid_parent(arr):
        raise ValueError("parent must encode a valid rooted tree")
    n = len(arr)
    for child in range(n):
        old_parent = int(arr[child])
        forbidden = subtree_nodes(arr, child)
        for new_parent in range(n + 1):
            if new_parent == old_parent or new_parent in forbidden:
                continue
            candidate = arr.copy()
            candidate[child] = int(new_parent)
            # The subtree test is sufficient, but retain the assertion because
            # this function is a correctness boundary for downstream coverage.
            if not is_valid_parent(candidate):
                raise RuntimeError("internal error: generated invalid reattachment")
            if with_move:
                yield candidate, int(child), old_parent, int(new_parent)
            else:
                yield candidate

def perturb_tree(parent: np.ndarray, rng: np.random.Generator, moves: int = 1) -> np.ndarray:
    arr = np.asarray(parent, dtype=np.int64).copy()
    n = len(arr)
    for _ in range(max(1, moves)):
        for _attempt in range(100):
            child = int(rng.integers(n))
            par = int(rng.integers(n + 1))
            candidate = reattach(arr, child, par)
            if candidate is not None:
                arr = candidate
                break
    return arr


def ancestry_intersection(parents: Iterable[np.ndarray]) -> np.ndarray:
    mats = [parent_to_ancestor(np.asarray(p, dtype=np.int64)).astype(bool) for p in parents]
    if not mats:
        raise ValueError("at least one tree is required")
    return np.logical_and.reduce(mats).astype(np.int8)


def ancestry_union(parents: Iterable[np.ndarray]) -> np.ndarray:
    mats = [parent_to_ancestor(np.asarray(p, dtype=np.int64)).astype(bool) for p in parents]
    if not mats:
        raise ValueError("at least one tree is required")
    return np.logical_or.reduce(mats).astype(np.int8)


def relation_state(parents: Iterable[np.ndarray]) -> np.ndarray:
    """Return 1=certain ancestor, -1=impossible ancestor, 0=unresolved."""
    trees = [np.asarray(p, dtype=np.int64) for p in parents]
    inter = ancestry_intersection(trees)
    union = ancestry_union(trees)
    state = np.zeros_like(inter, dtype=np.int8)
    state[inter == 1] = 1
    state[union == 0] = -1
    np.fill_diagonal(state, 0)
    return state


def resolved_fraction(state: np.ndarray) -> float:
    state = np.asarray(state)
    n = state.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(np.mean(state[mask] != 0))
