from __future__ import annotations

import numpy as np
import pytest

from cortiva.retrieval import label_column_permutation_metrics, negative_rank_scores, retrieval_metrics


def test_retrieval_metrics_use_diagonal_as_correct_candidate() -> None:
    matrix = np.asarray(
        [
            [4.0, 3.0, 2.0, 1.0],
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 4.0, 3.0],
            [4.0, 3.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )

    metrics = retrieval_metrics(matrix, topk=(1, 2))

    assert metrics["top1_pct"] == pytest.approx(50.0)
    assert metrics["top2_pct"] == pytest.approx(75.0)
    assert metrics["mean_rank"] == pytest.approx(2.0)
    np.testing.assert_array_equal(metrics["true_ranks"], np.asarray([1, 2, 1, 4]))


def test_retrieval_metrics_validate_square_finite_matrix() -> None:
    with pytest.raises(ValueError, match="square"):
        retrieval_metrics(np.zeros((2, 3), dtype=np.float32))
    bad = np.eye(3, dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        retrieval_metrics(bad)


def test_negative_rank_scores_match_descending_candidate_order() -> None:
    matrix = np.asarray([[0.1, 0.4, 0.2, 0.3]], dtype=np.float32)
    scores = negative_rank_scores(matrix)

    np.testing.assert_allclose(scores, np.asarray([[-1.0, 0.0, -2.0 / 3.0, -1.0 / 3.0]], dtype=np.float32))


def test_label_permutation_is_seeded_and_does_not_mutate_scores() -> None:
    matrix = np.eye(8, dtype=np.float32)
    original = matrix.copy()

    first = label_column_permutation_metrics(matrix, seeds=4)
    second = label_column_permutation_metrics(matrix, seeds=4)

    assert first == second
    np.testing.assert_array_equal(matrix, original)
    assert [row["seed"] for row in first] == [0, 1, 2, 3]


def test_retrieval_metrics_assign_exact_midranks_for_ties() -> None:
    # Row 0: diagonal 3.0 ties with 1 other entry -> mid-rank = 1 + 0 + 0.5*1 = 1.5
    # Row 1: diagonal 2.0 has 1 greater (4.0) and 2 tied (2.0, 2.0) -> mid-rank = 1 + 1 + 0.5*2 = 3.0
    # Row 2: diagonal 5.0 strictly greatest -> rank 1.0
    # Row 3: all tied -> mid-rank = 1 + 0 + 0.5*3 = 2.5
    matrix = np.asarray(
        [
            [3.0, 3.0, 1.0, 0.0],
            [4.0, 2.0, 2.0, 2.0],
            [1.0, 2.0, 5.0, 3.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    metrics = retrieval_metrics(matrix, topk=(1, 2))
    np.testing.assert_allclose(metrics["true_ranks"], np.asarray([1.5, 3.0, 1.0, 2.5]))
    assert metrics["top1_pct"] == pytest.approx(25.0)
    assert metrics["top2_pct"] == pytest.approx(50.0)
    assert metrics["mean_rank"] == pytest.approx(2.0)

