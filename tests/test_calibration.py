import numpy as np
from phyloid.calibration import conformal_quantile
from phyloid.identify import PhyloIDResult, assertion_error


def test_conformal_quantile():
    assert conformal_quantile([1, 2, 3, 4], 0.25) == 4


def test_assertion_error():
    result = PhyloIDResult(
        threshold=1, confidence_set_size=1, candidate_pool_size=1, candidate_mode="exact",
        best_parent=[2, 0], best_model="isa", best_score=0,
        confidence_parents=[[2, 0]], certain_ancestry=[[0, 1], [0, 0]],
        possible_ancestry=[[0, 1], [0, 0]], relation_state=[[0, 1], [-1, 0]],
        resolved_fraction=1, score_table=[], notes=[]
    )
    assert not assertion_error(result, np.array([2, 0]))
