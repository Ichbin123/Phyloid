"""Single-event twins (RELATION_CONFORMAL_SPEC.md, Lemma 3).

Moving a child c of mutation i up to i's parent changes "i ancestral to j" for exactly the
j in the subtree of c and nothing else.  One recurrent gain of i on c's subtree (in the
moved tree) or one loss of i on c's subtree (in the original tree) maps one tree's clone
matrix byte for byte onto the other's.  The checks below use the event families of
phyloid.evolution, i.e. exactly what the simulator and the scorer enumerate, and also
show the converse: no other single loss or gain has an event-free twin.
"""
from __future__ import annotations

import numpy as np
import pytest

from amortclone.simulate import node_genotypes
from phyloid.evolution import dollo1_configurations, parallel1_configurations
from phyloid.trees import enumerate_rooted_trees, subtree_nodes

SIZES = (3, 4, 5)


def _trees(n):
    return [np.asarray(t, dtype=np.int64) for t in enumerate_rooted_trees(n)]


def _is_ancestor(parent, a, d):
    """True when mutation a is a strict ancestor of mutation d (ROOT = n)."""
    n = len(parent)
    node = int(parent[d])
    while node != n:
        if node == a:
            return True
        node = int(parent[node])
    return False


def _ancestry(parent):
    n = len(parent)
    return {(a, d) for a in range(n) for d in range(n) if a != d and _is_ancestor(parent, a, d)}


def _same_bytes(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def _twin_moves(n):
    """(T, T', i, c): c is a child of mutation i in T; T' re-attaches c to i's parent."""
    for parent in _trees(n):
        for c in range(n):
            i = int(parent[c])
            if i == n:  # c hangs from ROOT, there is no mutation i above it
                continue
            moved = parent.copy()
            moved[c] = parent[i]
            yield parent, moved, i, c


def _find(configs, kind, mutation, root):
    hits = [cfg for cfg in configs
            if cfg["event"].get("type") == kind
            and int(cfg["event"]["mutation"]) == mutation
            and int(cfg["event"]["subtree_root"]) == root]
    assert len(hits) == 1, f"expected one {kind} of {mutation} at {root}, found {len(hits)}"
    return hits[0]


@pytest.mark.parametrize("n", SIZES)
def test_move_flips_exactly_the_pairs_below_c(n):
    for parent, moved, i, c in _twin_moves(n):
        below_c = set(subtree_nodes(parent, c))
        assert set(subtree_nodes(moved, c)) == below_c
        flipped = _ancestry(parent) ^ _ancestry(moved)
        assert flipped == {(i, j) for j in below_c}
        assert all((i, j) in _ancestry(parent) for j in below_c)


@pytest.mark.parametrize("n", SIZES)
def test_parallel_gain_twin(n):
    """A gain of i on c's subtree in T' reproduces the event-free clone matrix of T."""
    for parent, moved, i, c in _twin_moves(n):
        cfg = _find(parallel1_configurations(moved, include_null=False), "parallel_gain", i, c)
        assert _same_bytes(cfg["clones"], node_genotypes(parent))


@pytest.mark.parametrize("n", SIZES)
def test_dollo_loss_twin(n):
    """A loss of i on c's subtree in T reproduces the event-free clone matrix of T'."""
    for parent, moved, i, c in _twin_moves(n):
        cfg = _find(dollo1_configurations(parent, include_null=False), "loss", i, c)
        assert _same_bytes(cfg["clones"], node_genotypes(moved))


@pytest.mark.parametrize("n", SIZES)
def test_only_child_losses_and_sibling_gains_have_event_free_twins(n):
    """Converse: a single event has an event-free twin iff it is a loss of i on a child of i
    or a gain of i on a sibling of i (a node with the same parent as i)."""
    trees = _trees(n)
    null_index = {node_genotypes(t).tobytes(): k for k, t in enumerate(trees)}
    assert len(null_index) == len(trees)  # event-free clone matrices identify the tree
    checked = 0
    for parent in trees:
        events = dollo1_configurations(parent, include_null=False) + \
            parallel1_configurations(parent, include_null=False)
        for cfg in events:
            ev = cfg["event"]
            i, root = int(ev["mutation"]), int(ev["subtree_root"])
            if ev["type"] == "loss":
                predicted = int(parent[root]) == i
            elif ev["type"] == "parallel_gain":
                predicted = int(parent[root]) == int(parent[i])
            else:
                pytest.fail(f"unexpected event type {ev['type']!r}")
            twin = null_index.get(np.asarray(cfg["clones"]).tobytes())
            assert (twin is not None) == predicted, (parent.tolist(), ev)
            if twin is not None:
                expected = parent.copy()
                expected[root] = i if ev["type"] == "parallel_gain" else parent[i]
                assert np.array_equal(trees[twin], expected), (parent.tolist(), ev)
            checked += 1
    assert checked > 0
