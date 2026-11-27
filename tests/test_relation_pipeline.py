import json

import numpy as np
import pytest

from phyloid.relation_pipeline import (
    read_case_file,
    scored_records_to_jsonable,
    truncate_scored_records,
    truth_in_scored_records,
    write_case_file,
)


STAR = np.array([2, 2], dtype=np.int64)
ZERO_TO_ONE = np.array([2, 0], dtype=np.int64)
ONE_TO_ZERO = np.array([1, 2], dtype=np.int64)


def test_truncate_scored_records_is_score_sorted_and_truth_free():
    records = [
        {"parent": STAR, "score": 1.0},
        {"parent": ZERO_TO_ONE, "score": 3.0},
        {"parent": ONE_TO_ZERO, "score": 2.0},
    ]
    top = truncate_scored_records(records, 2)
    assert [record["score"] for record in top] == [3.0, 2.0]
    assert truth_in_scored_records(top, ZERO_TO_ONE)
    assert not truth_in_scored_records(top, STAR)


def test_truncate_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        truncate_scored_records([], 0)


def test_jsonable_records_convert_numpy_parent():
    out = scored_records_to_jsonable([{"parent": STAR, "score": np.float64(1.5)}])
    assert out == [{"parent": [2, 2], "score": 1.5}]


def test_case_file_round_trip(tmp_path):
    path = tmp_path / "cases.json"
    write_case_file(
        path,
        [
            {
                "case_id": "a",
                "true_parent": STAR,
                "candidates": [
                    {"parent": STAR, "score": 2.0},
                    {"parent": ZERO_TO_ONE, "score": 1.0},
                ],
            }
        ],
    )
    loaded = read_case_file(path)
    assert loaded[0]["case_id"] == "a"
    np.testing.assert_array_equal(loaded[0]["true_parent"], STAR)
    np.testing.assert_array_equal(loaded[0]["candidates"][0]["parent"], STAR)


def test_read_case_file_accepts_cases_wrapper(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "candidates": [
                            {"parent": [2, 2], "score": 1.0},
                            {"parent": [2, 0], "score": 0.0},
                        ]
                    }
                ]
            }
        )
    )
    loaded = read_case_file(path)
    assert len(loaded) == 1


def test_read_case_file_rejects_missing_candidates(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[{"case_id": 1}]')
    with pytest.raises(ValueError):
        read_case_file(path)
