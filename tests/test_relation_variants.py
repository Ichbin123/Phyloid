import math

import numpy as np
import pytest

from amortclone.arborescence import parent_to_ancestor
from phyloid.calibration import conformal_quantile
from phyloid.relation_conformal import (
    build_relation_evidence,
    calibrate_relation_threshold,
    coherent_relation_state,
    infer_relations,
    raw_relation_state,
    relation_nonconformity,
)
from phyloid.relation_evidence_cache import ancestor_tensor, assertion_metrics, prefix_evidence
from phyloid.relation_pipeline import truncate_scored_records
from phyloid.relation_variants import (
    ThresholdCurve,
    canonical_rule,
    dominance_violations,
    exact_error_bound,
    metric_vector,
    parse_rule_list,
    pool_margin,
    state_at_threshold,
    tree_set_state,
    wrong_signed_score,
)
from phyloid.trees import enumerate_rooted_trees

RULES = ("abstain", "floor0", "floor2", "unanimity")
TREES4 = np.stack(list(enumerate_rooted_trees(4)))
ANC4 = ancestor_tensor(TREES4)


def _random_scores(rng, size):
    # Coarse grid so that ties occur, as they do at the event-penalty atom.
    return np.round(rng.normal(0.0, 3.0, size=size), 1)


def test_rule_names_are_canonical():
    assert canonical_rule("joint") == "abstain"
    assert canonical_rule("floor:2") == "floor2"
    assert canonical_rule("floor_0.5") == "floor0.5"
    assert canonical_rule("floorinf") == "unanimity"
    assert parse_rule_list("abstain,floor0,unanimity,floor0") == ["abstain", "floor0", "unanimity"]
    with pytest.raises(ValueError):
        canonical_rule("nonsense")


def test_conformal_quantile_is_infinite_when_rank_exceeds_n():
    assert conformal_quantile([1, 2, 3, 4], 0.25) == 4  # unchanged behaviour
    assert math.isinf(conformal_quantile([1.0, 2.0, 3.0], 0.10))  # rank 4 > 3
    assert conformal_quantile(range(19), 0.05) == 18  # (n+1)(1-a) = 19 exactly
    assert conformal_quantile(range(9), 0.10) == 8
    assert exact_error_bound(50, 0.10) == pytest.approx(5 / 51)


def test_abstain_matches_released_prefix_margin_and_records_path():
    rng = np.random.default_rng(0)
    for _ in range(20):
        scores = _random_scores(rng, len(TREES4))
        pe = prefix_evidence(scores, ANC4)
        records = [{"parent": p, "score": float(s)} for p, s in zip(TREES4, scores)]
        for k in (1, 2, 3, 7, 20, len(TREES4)):
            ref_margin, ref_supported = pe.margin(k, 9)
            for rule in RULES:
                margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1],
                                               pe.sorted_scores[k - 1], rule, 9)
                if rule == "abstain":
                    assert np.array_equal(eligible, ref_supported)
                    assert np.array_equal(np.isnan(margin), np.isnan(ref_margin))
                    assert np.array_equal(margin[eligible], ref_margin[ref_supported])
                ev = build_relation_evidence(truncate_scored_records(records, k), one_sided=rule, decimals=9)
                assert np.array_equal(ev.supported, eligible)
                assert np.array_equal(ev.margin[eligible], margin[eligible])


def test_full_pool_makes_all_rules_identical():
    rng = np.random.default_rng(1)
    scores = _random_scores(rng, len(TREES4))
    pe = prefix_evidence(scores, ANC4)
    k = len(TREES4)
    ref, ref_e = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], "abstain", 9)
    for rule in RULES[1:]:
        m, e = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, 9)
        assert np.array_equal(e, ref_e) and np.array_equal(m[e], ref[ref_e])


def test_error_iff_score_exceeds_threshold_for_every_rule():
    rng = np.random.default_rng(2)
    off = ~np.eye(4, dtype=bool)
    for _ in range(300):
        scores = _random_scores(rng, len(TREES4))
        pe = prefix_evidence(scores, ANC4)
        k = int(rng.integers(1, len(TREES4) + 1))
        truth = ANC4[rng.integers(len(TREES4))]
        for rule in RULES:
            margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, 9)
            s = wrong_signed_score(margin, eligible, truth)
            for q in (0.0, float(rng.uniform(0, 4)), s, math.inf):
                raw = state_at_threshold(margin, eligible, q)
                error = np.any((raw == 1) & ~truth & off) or np.any((raw == -1) & truth & off)
                assert bool(error) == (s > q)
                # The coherence projection never adds an error to an error-free raw state.
                if not error:
                    coh = coherent_relation_state(raw, margin)
                    assert not (np.any((coh == 1) & ~truth & off) or np.any((coh == -1) & truth & off))


def test_records_path_calibration_matches_wrong_signed_score_and_rejects_rule_mismatch():
    rng = np.random.default_rng(3)
    cases = []
    for _ in range(12):
        scores = _random_scores(rng, len(TREES4))
        records = [{"parent": p, "score": float(s)} for p, s in zip(TREES4, scores)]
        truth = TREES4[rng.integers(len(TREES4))]
        cases.append((truncate_scored_records(records, 6), truth))
    artifact = calibrate_relation_threshold(cases, alpha_level=0.2, one_sided="unanimity", margin_decimals=9)
    assert artifact.one_sided_rule == "unanimity"
    for (pool, truth), score in zip(cases, artifact.calibration_scores):
        ev = build_relation_evidence(pool, one_sided="unanimity", decimals=9)
        assert relation_nonconformity(ev, truth) == score
    result = infer_relations(cases[0][0], calibration=artifact)
    assert result.one_sided_rule == "unanimity"
    with pytest.raises(ValueError):
        infer_relations(cases[0][0], calibration=artifact, one_sided="abstain")


def test_infinite_threshold_asserts_nothing():
    ev = build_relation_evidence([{"parent": TREES4[0], "score": 1.0}], one_sided="unanimity")
    assert not np.any(raw_relation_state(ev, math.inf))
    with pytest.raises(ValueError):
        raw_relation_state(ev, -0.5)


def test_threshold_curve_matches_direct_evaluation():
    rng = np.random.default_rng(4)
    for _ in range(100):
        scores = _random_scores(rng, len(TREES4))
        pe = prefix_evidence(scores, ANC4)
        k = int(rng.integers(1, len(TREES4) + 1))
        truth = ANC4[rng.integers(len(TREES4))]
        for rule in RULES:
            margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, 9)
            curve = ThresholdCurve.build(margin, eligible)
            candidates = [0.0] + curve.breaks + [b + 0.05 for b in curve.breaks] + [float(rng.uniform(0, 5))]
            for q in candidates:
                direct = coherent_relation_state(state_at_threshold(margin, eligible, q), margin)
                via = curve.coherent_state(curve.interval(q))
                assert np.array_equal(direct, via)
                a = metric_vector(direct, truth)
                b = metric_vector(via, truth)
                assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)])


def _tree_baseline(scores_sorted, order, truth_pos, k, q_tree):
    if math.isinf(q_tree):
        return None
    gaps = np.round(scores_sorted[0] - scores_sorted[:k], 9)
    length = int(np.count_nonzero(gaps <= q_tree))
    return tree_set_state(ANC4, order, length)


@pytest.mark.parametrize("pool_kind", ["topk", "random_subset"])
def test_unanimity_dominates_complete_tree_conformal_on_the_same_pool(pool_kind):
    """Proposition: S_un <= S_tree per case, q_un <= q_tree per split, and every relation
    resolved by the tree set is asserted with the same sign by the raw unanimity rule."""

    rng = np.random.default_rng(5 if pool_kind == "topk" else 6)
    for trial in range(40):
        n_cal = 15
        cal_un, cal_tree, tests = [], [], []
        for case in range(n_cal + 10):
            truth_index = int(rng.integers(len(TREES4)))
            scores = _random_scores(rng, len(TREES4))
            scores[truth_index] += 3.0  # truth usually, not always, near the top
            if pool_kind == "topk":
                k = int(rng.integers(1, 30))
                pool_scores, pool_anc, pool_index = scores, ANC4, np.arange(len(TREES4))
            else:
                size = int(rng.integers(1, 30))
                pool_index = rng.choice(len(TREES4), size=size, replace=False)
                pool_scores, pool_anc = scores[pool_index], ANC4[pool_index]
                k = size
            pe = prefix_evidence(pool_scores, pool_anc)
            truth = ANC4[truth_index]
            positions = np.flatnonzero(pool_index[pe.order] == truth_index)
            pos = int(positions[0]) if positions.size else 10 ** 9
            margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], "unanimity", 9)
            s_un = wrong_signed_score(margin, eligible, truth)
            s_tree = float(np.round(pe.sorted_scores[0] - pe.sorted_scores[pos], 9)) if pos < k else math.inf
            assert s_un <= s_tree
            item = (margin, eligible, pe, pos, k, pool_index, truth)
            if case < n_cal:
                cal_un.append(s_un)
                cal_tree.append(s_tree)
            else:
                tests.append(item)
        q_un = conformal_quantile(cal_un, 0.2)
        q_tree = conformal_quantile(cal_tree, 0.2)
        assert q_un <= q_tree
        if math.isinf(q_tree):
            continue
        for margin, eligible, pe, pos, k, pool_index, truth in tests:
            gaps = np.round(pe.sorted_scores[0] - pe.sorted_scores[:k], 9)
            length = int(np.count_nonzero(gaps <= q_tree))
            local = ancestor_tensor(TREES4[pool_index]) if pool_kind == "random_subset" else ANC4
            tree_state = tree_set_state(local, pe.order, length)
            raw = state_at_threshold(margin, eligible, q_un)
            assert dominance_violations(tree_state, raw) == 0
