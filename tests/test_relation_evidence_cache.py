import math

import numpy as np

from amortclone.arborescence import parent_to_ancestor
from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.likelihood import LikelihoodConfig, score_tree_pool
from phyloid.relation_conformal import (
    build_relation_evidence,
    infer_relations,
    relation_nonconformity,
)
from phyloid.relation_evidence_cache import (
    ENGINE_ATOL,
    ENGINE_RTOL,
    ancestor_tensor,
    engine_agreement,
    build_pool_structure,
    coherent_state,
    pool_components,
    prefix_evidence,
    raw_state_two_thresholds,
    scores_at_lambda,
    split_nonconformity,
)
from phyloid.relation_pipeline import truncate_scored_records
from phyloid.trees import enumerate_rooted_trees, tree_key


def _case(seed: int, n: int = 3, m: int = 25, model: str = "isa"):
    rng = np.random.default_rng(seed)
    return simulate_environment(
        EvolutionConfig(model=model, n=n, m=m, alpha=0.01, beta=0.10, missing=0.05,
                        tree_prior="uniform"),
        rng=rng,
    )


def test_batched_components_reproduce_original_scores():
    # Bitwise on some platforms; within EM tolerance everywhere (SIMD exp/log tails
    # can differ in the last bit between array shapes).
    trees = list(enumerate_rooted_trees(3))
    structure = build_pool_structure(trees)
    for seed, model in ((0, "isa"), (1, "parallel1")):
        item = _case(seed, model=model)
        ll_null, ll_event = pool_components(item["G"], structure)
        ref_null, ref_event = pool_components(item["G"], structure, engine="reference")
        assert engine_agreement(ll_null, ref_null)["ok"]
        assert engine_agreement(ll_event, ref_event)["ok"]
        for lam in (1.5, 3.0):
            records = score_tree_pool(item["G"], trees, config=LikelihoodConfig(event_penalty=lam))
            original = {tree_key(r["parent"]): r["score"] for r in records}
            mine = scores_at_lambda(ll_null, ll_event, lam)
            ref = np.array([original[tree_key(parent)] for parent in trees])
            np.testing.assert_allclose(mine, ref, rtol=ENGINE_RTOL, atol=ENGINE_ATOL)


def test_shared_clone_matrices_keep_exact_ties():
    # If tree u can emulate tree t's event-free clones with one event, then
    # LL_event(u) >= LL_null(t) must hold exactly (same cached value), which is
    # what caps positive margins at the event penalty.
    trees = list(enumerate_rooted_trees(3))
    structure = build_pool_structure(trees)
    item = _case(4)
    ll_null, ll_event = pool_components(item["G"], structure)
    checked = 0
    for t, nulls in enumerate(structure.null_ids):
        for u, events in enumerate(structure.event_ids):
            if np.all(np.isin(nulls, events)):
                assert ll_event[u] >= ll_null[t]
                checked += 1
    assert checked > 0


def test_margin_rounding_removes_noise_at_the_penalty_atom():
    trees = list(enumerate_rooted_trees(3))
    anc = ancestor_tensor(np.stack(trees))
    structure = build_pool_structure(trees)
    for seed in range(4):
        item = _case(10 + seed)
        ll_null, ll_event = pool_components(item["G"], structure)
        for lam in (1.5, 3.0, 2.7):
            pe = prefix_evidence(scores_at_lambda(ll_null, ll_event, lam), anc)
            raw, sup = pe.margin(len(trees))
            rounded, _ = pe.margin(len(trees), decimals=9)
            near = sup & (np.abs(raw - lam) < 1e-9)
            assert np.all(rounded[near] == np.round(lam, 9))


def test_prefix_evidence_matches_truncated_build_relation_evidence():
    trees = list(enumerate_rooted_trees(3))
    anc = ancestor_tensor(np.stack(trees))
    structure = build_pool_structure(trees)
    item = _case(2)
    ll_null, ll_event = pool_components(item["G"], structure)
    scores = scores_at_lambda(ll_null, ll_event, 1.5)
    records = [{"parent": p, "score": float(s)} for p, s in zip(trees, scores)]
    pe = prefix_evidence(scores, anc)
    for k in (1, 2, 3, 7, 16):
        ev = build_relation_evidence(truncate_scored_records(records, k))
        margin, supported = pe.margin(k)
        assert np.array_equal(supported, ev.supported)
        assert np.array_equal(np.isnan(margin), np.isnan(ev.margin))
        assert np.array_equal(margin[supported], ev.margin[supported])
        s_plus, s_minus = split_nonconformity(margin, supported, parent_to_ancestor(item["parent"]).astype(bool))
        assert max(s_plus, s_minus) == relation_nonconformity(ev, item["parent"])
        # equal thresholds reproduce infer_relations exactly
        for q in (0.0, 0.7, 1.5):
            raw = raw_state_two_thresholds(margin, supported, q, q)
            state = coherent_state(raw, margin)
            ref = infer_relations(truncate_scored_records(records, k), threshold=q)
            assert np.array_equal(state, np.asarray(ref.relation_state))


def test_sign_split_error_iff_a_component_exceeds_its_threshold():
    rng = np.random.default_rng(5)
    n = 5
    trees = list(enumerate_rooted_trees(4))
    for _ in range(300):
        truth = parent_to_ancestor(trees[rng.integers(len(trees))]).astype(bool)
        n = truth.shape[0]
        margin = rng.normal(0, 2, size=(n, n))
        supported = rng.random((n, n)) < 0.8
        np.fill_diagonal(supported, False)
        margin[~supported] = np.nan
        s_plus, s_minus = split_nonconformity(margin, supported, truth)
        q_plus, q_minus = rng.uniform(0, 3, size=2)
        raw = raw_state_two_thresholds(margin, supported, q_plus, q_minus)
        off = ~np.eye(n, dtype=bool)
        error = np.any((raw == 1) & ~truth & off) or np.any((raw == -1) & truth & off)
        assert bool(error) == bool(s_plus > q_plus or s_minus > q_minus)
        assert not math.isnan(s_plus) and not math.isnan(s_minus)
