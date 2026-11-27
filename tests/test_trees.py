import numpy as np

from amortclone.arborescence import is_valid_parent
from phyloid.trees import (
    enumerate_rooted_trees,
    number_of_rooted_trees,
    reattach,
    reattachment_neighbors,
    relation_state,
    tree_key,
)


def test_enumeration_count():
    trees = list(enumerate_rooted_trees(4))
    assert len(trees) == number_of_rooted_trees(4) == 125
    assert all(is_valid_parent(t) for t in trees)


def test_relation_state_is_safe():
    p1 = np.array([3, 0, 1])
    p2 = np.array([3, 0, 0])
    state = relation_state([p1, p2])
    assert state[0, 1] == 1
    assert state[0, 2] == 1


def test_reattachment_neighbors_are_unique_valid_one_edge_moves():
    parent = np.asarray([4, 0, 0, 2], dtype=np.int64)
    neighbours = list(reattachment_neighbors(parent))

    assert neighbours
    assert len(neighbours) == len({tree_key(tree) for tree in neighbours})
    assert all(is_valid_parent(tree) for tree in neighbours)
    assert all(np.count_nonzero(tree != parent) == 1 for tree in neighbours)


def test_reattachment_move_metadata_matches_changed_edge():
    parent = np.asarray([4, 0, 0, 2], dtype=np.int64)

    for candidate, child, old_parent, new_parent in reattachment_neighbors(
        parent,
        with_move=True,
    ):
        changed = np.flatnonzero(candidate != parent)
        np.testing.assert_array_equal(changed, [child])
        assert old_parent == int(parent[child])
        assert new_parent == int(candidate[child])


def test_reattach_rejects_cycles_and_invalid_parents():
    # In this chain, 2 is a descendant of 0. Reattaching 0 below 2
    # would create a directed cycle and must be rejected.
    parent = np.asarray([3, 0, 1], dtype=np.int64)
    assert reattach(parent, child=0, new_parent=2) is None

    assert reattach(parent, child=-1, new_parent=3) is None
    assert reattach(parent, child=0, new_parent=0) is None
    assert reattach(parent, child=0, new_parent=4) is None
