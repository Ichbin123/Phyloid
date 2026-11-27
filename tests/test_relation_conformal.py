import numpy as np
import pytest

from phyloid.relation_conformal import (
    build_relation_evidence,
    calibrate_relation_threshold,
    calibrate_relation_threshold_by_environment,
    coherent_relation_state,
    infer_relations,
    raw_relation_state,
    relation_assertion_summary,
    relation_nonconformity,
)


# With two mutations and ROOT=2, these are all three rooted mutation trees.
STAR = np.array([2, 2], dtype=np.int64)
ZERO_TO_ONE = np.array([2, 0], dtype=np.int64)
ONE_TO_ZERO = np.array([1, 2], dtype=np.int64)


def records(*items):
    return [{"parent": parent, "score": score} for parent, score in items]


def test_build_relation_evidence_uses_best_witness_on_each_side():
    evidence = build_relation_evidence(
        records((STAR, 10.0), (ZERO_TO_ONE, 9.0), (ONE_TO_ZERO, 8.0))
    )
    assert evidence.candidate_count == 3
    assert evidence.supported[0, 1]
    assert evidence.supported[1, 0]
    assert evidence.best_ancestor_score[0, 1] == 9.0
    assert evidence.best_nonancestor_score[0, 1] == 10.0
    assert evidence.margin[0, 1] == -1.0
    assert evidence.margin[1, 0] == -2.0
    assert not evidence.supported[0, 0]


def test_one_sided_candidate_support_forces_abstention():
    evidence = build_relation_evidence(records((ZERO_TO_ONE, 5.0)))
    state = raw_relation_state(evidence, threshold=0.0)
    assert not evidence.supported[0, 1]
    assert state[0, 1] == 0
    assert state[1, 0] == 0


def test_nonconformity_is_largest_wrong_signed_margin():
    # Scores strongly but incorrectly favour 0 -> 1 while truth is the star.
    evidence = build_relation_evidence(
        records((ZERO_TO_ONE, 10.0), (STAR, 6.0), (ONE_TO_ZERO, 5.0))
    )
    assert relation_nonconformity(evidence, STAR) == 4.0
    # If 0 -> 1 is true, its positive margin is not an error; the opposite
    # relation has margin -5 and is also correctly signed.
    assert relation_nonconformity(evidence, ZERO_TO_ONE) == 0.0


def test_calibration_does_not_require_true_tree_in_candidate_pool():
    # The true STAR tree is absent from both candidate pools.  Calibration is
    # still well defined because it evaluates relation assertions, not tree hit.
    pool = records((ZERO_TO_ONE, 3.0), (ONE_TO_ZERO, 2.0))
    artifact = calibrate_relation_threshold(
        [(pool, STAR), (pool, ZERO_TO_ONE), (pool, ONE_TO_ZERO)],
        alpha_level=0.25,
    )
    assert artifact.threshold >= 0.0
    result = infer_relations(pool, calibration=artifact)
    assert result.candidate_count == 2


def test_environment_calibration_uses_worst_quantile():
    good = records((STAR, 5.0), (ZERO_TO_ONE, 4.0), (ONE_TO_ZERO, 4.0))
    bad = records((ZERO_TO_ONE, 9.0), (STAR, 1.0), (ONE_TO_ZERO, 0.0))
    artifact = calibrate_relation_threshold_by_environment(
        {
            "easy": [(good, STAR)] * 4,
            "hard": [(bad, STAR)] * 4,
        },
        alpha_level=0.25,
    )
    assert artifact.threshold == artifact.per_environment_threshold["hard"]
    assert artifact.threshold >= artifact.per_environment_threshold["easy"]


def test_coherence_projection_breaks_cycles_and_adds_safe_closure():
    raw = np.zeros((3, 3), dtype=np.int8)
    margin = np.full((3, 3), np.nan)
    raw[0, 1] = raw[1, 2] = raw[2, 0] = 1
    margin[0, 1], margin[1, 2], margin[2, 0] = 5.0, 4.0, 1.0
    state = coherent_relation_state(raw, margin)
    # Weakest edge 2 -> 0 is removed; 0 -> 2 is added by transitivity.
    assert state[2, 0] == -1
    assert state[0, 1] == 1
    assert state[1, 2] == 1
    assert state[0, 2] == 1
    assert not np.any(np.diag(state))


def test_assertion_summary_counts_both_error_directions():
    state = np.array([[0, 1], [-1, 0]], dtype=np.int8)
    ok = relation_assertion_summary(state, ZERO_TO_ONE)
    assert not ok["familywise_relation_error"]

    wrong = relation_assertion_summary(state, ONE_TO_ZERO)
    assert wrong["positive_assertion_error"]
    assert wrong["negative_assertion_error"]
    assert wrong["familywise_relation_error"]


def test_invalid_or_nonfinite_inputs_fail_loudly():
    with pytest.raises(ValueError):
        build_relation_evidence([])
    with pytest.raises(ValueError):
        build_relation_evidence([{"parent": STAR, "score": np.inf}])
    evidence = build_relation_evidence(
        records((STAR, 1.0), (ZERO_TO_ONE, 0.0), (ONE_TO_ZERO, -1.0))
    )
    with pytest.raises(ValueError):
        raw_relation_state(evidence, threshold=-1.0)
