from __future__ import annotations

import numpy as np
import pytest

from cortiva.fusion import (
    blend_route_weights,
    calibrated_poe_fuse,
    fuse_route_scores,
    route_margin_confidence_weights,
    row_zscore_fuse,
    select_validation_blend,
    zscore_fuse_route_scores,
)


def test_margin_confidence_weights_are_querywise_probabilities() -> None:
    routes = np.asarray(
        [
            [[4.0, 1.0, 0.0], [3.0, 2.0, 1.0]],
            [[2.0, 1.9, 0.0], [5.0, 1.0, 0.0]],
            [[3.0, 2.0, 1.0], [2.0, 1.5, 1.0]],
        ],
        dtype=np.float32,
    )

    weights = route_margin_confidence_weights(routes, temperature=2.5)

    assert weights.shape == (2, 3)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert weights[0, 0] > weights[0, 2] > weights[0, 1]
    assert weights[1, 1] > weights[1, 0] > weights[1, 2]


def test_blend_and_fuse_keep_each_query_on_the_simplex() -> None:
    router = np.asarray([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], dtype=np.float32)
    confidence = np.asarray([[0.2, 0.2, 0.6], [0.4, 0.4, 0.2]], dtype=np.float32)
    routes = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)

    weights = blend_route_weights(router, confidence, alpha=0.25)
    fused = fuse_route_scores(routes, weights)

    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(fused[0], sum(weights[0, idx] * routes[idx, 0] for idx in range(3)))


def test_validation_selection_uses_mean_rank_then_top1_then_grid_order() -> None:
    route_scores = np.zeros((3, 3, 3), dtype=np.float32)
    route_scores[0] = np.eye(3, dtype=np.float32) * 2.0
    route_scores[1] = np.eye(3, dtype=np.float32) * 1.0
    route_scores[2] = np.asarray(
        [[0.0, 2.0, 1.0], [1.0, 0.0, 2.0], [2.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    router = np.full((3, 3), 1.0 / 3.0, dtype=np.float32)

    selected = select_validation_blend(
        route_scores,
        router,
        alphas=[0.0, 0.4],
        temperatures=[2.5, 5.0],
    )

    assert selected["alpha"] in {0.0, 0.4}
    assert selected["temperature"] in {2.5, 5.0}
    assert selected["selection_metric"] == "mean_rank"
    assert len(selected["grid"]) == 4


def test_fusion_rejects_nonprobability_weights() -> None:
    routes = np.zeros((3, 2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="sum to one"):
        fuse_route_scores(routes, np.ones((2, 3), dtype=np.float32))


def test_zscore_fusion_resists_single_route_scale_explosion() -> None:
    # Routes 0 and 1 agree that candidate 0 is best; route 2 explodes with 1000x corrupted score for candidate 1.
    routes = np.asarray(
        [
            [[3.0, 1.0, 0.0, -1.0]],
            [[2.5, 0.5, 0.0, -0.5]],
            [[-1000.0, 5000.0, 0.0, -1000.0]],
        ],
        dtype=np.float32,
    )
    unbounded = fuse_route_scores(routes, np.full((1, 3), 1.0 / 3.0, dtype=np.float32))
    robust = zscore_fuse_route_scores(routes)
    assert int(np.argmax(unbounded[0])) == 1  # corrupted route hijacks unbounded sum
    assert int(np.argmax(robust[0])) == 0     # row-standardized fusion preserves clean consensus


def test_general_poe_and_row_zscore_for_arbitrary_experts() -> None:
    # Two-route recovery when neither route ranks the target first (Proposition 2)
    vl_scores = np.asarray([[2.0, 2.5, -1.0, 0.0]], dtype=np.float32)       # distractor 1 wins
    non_vl_scores = np.asarray([[2.2, -1.2, 2.6, 0.0]], dtype=np.float32)   # distractor 2 wins
    poe = calibrated_poe_fuse([vl_scores, non_vl_scores])
    assert poe.shape == (1, 4)
    assert int(np.argmax(poe[0])) == 0  # consensus rescues true candidate 0

    # Six-expert bounded fault tolerance under Row Z-Score (Proposition 3)
    clean_experts = [np.asarray([[3.0, 1.0, 0.0, -1.0]], dtype=np.float32) for _ in range(5)]
    corrupted = np.asarray([[-5000.0, 9000.0, 0.0, -2000.0]], dtype=np.float32)
    z_fused = row_zscore_fuse(clean_experts + [corrupted])
    assert z_fused.shape == (1, 4)
    assert int(np.argmax(z_fused[0])) == 0
