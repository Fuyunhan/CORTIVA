from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .retrieval import retrieval_metrics

ROUTE_COUNT = 3


def _validate_route_scores(route_scores: NDArray[np.floating]) -> NDArray[np.float64]:
    scores = np.asarray(route_scores, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[0] != ROUTE_COUNT:
        raise ValueError(f"route scores must have shape 3 x query x candidate, got {scores.shape}")
    if scores.shape[2] < 2:
        raise ValueError("route scores require at least two candidates")
    if not np.isfinite(scores).all():
        raise ValueError("route scores must contain only finite values")
    return scores


def _softmax(values: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=axis, keepdims=True)


def route_margin_confidence_weights(
    route_scores: NDArray[np.floating],
    *,
    temperature: float,
) -> NDArray[np.float32]:
    """Compute query-wise route confidence from standardized Top-1/Top-2 margins."""

    scores = _validate_route_scores(route_scores)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    top_two = np.partition(scores, kth=scores.shape[2] - 2, axis=2)[:, :, -2:]
    margins = top_two[:, :, 1] - top_two[:, :, 0]
    query_route = margins.T
    centered = query_route - query_route.mean(axis=1, keepdims=True)
    standardized = centered / (query_route.std(axis=1, keepdims=True) + 1e-6)
    return _softmax(standardized / temperature, axis=1).astype(np.float32)


def _validate_probability_rows(weights: NDArray[np.floating], *, name: str) -> NDArray[np.float64]:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != ROUTE_COUNT:
        raise ValueError(f"{name} must have shape query x 3, got {values.shape}")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must contain finite non-negative values")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"{name} rows must sum to one")
    return values


def blend_route_weights(
    router_weights: NDArray[np.floating],
    confidence_weights: NDArray[np.floating],
    *,
    alpha: float,
) -> NDArray[np.float32]:
    if alpha < 0 or alpha > 1:
        raise ValueError(f"alpha must be within [0, 1], got {alpha}")
    router = _validate_probability_rows(router_weights, name="router weights")
    confidence = _validate_probability_rows(confidence_weights, name="confidence weights")
    if router.shape != confidence.shape:
        raise ValueError(f"router and confidence weights must have the same shape, got {router.shape} and {confidence.shape}")
    blended = (1.0 - alpha) * router + alpha * confidence
    blended /= np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
    return blended.astype(np.float32)


def fuse_route_scores(
    route_scores: NDArray[np.floating],
    route_weights: NDArray[np.floating],
) -> NDArray[np.float32]:
    scores = _validate_route_scores(route_scores)
    weights = _validate_probability_rows(route_weights, name="route weights")
    if scores.shape[1] != weights.shape[0]:
        raise ValueError(f"query counts differ between scores ({scores.shape[1]}) and weights ({weights.shape[0]})")
    return np.einsum("bqc,qb->qc", scores, weights, optimize=True).astype(np.float32)


def zscore_fuse_route_scores(
    route_scores: NDArray[np.floating],
    route_weights: NDArray[np.floating] | None = None,
    *,
    eps: float = 1e-8,
) -> NDArray[np.float32]:
    """Row-standardized candidate-score fusion for asymmetric route-corruption robustness.

    Standardizes each route's candidate score vector per query to zero mean and unit
    variance before weighted summation, preventing unbounded noise in a corrupted route
    from dominating the fused ranking.
    """

    scores = _validate_route_scores(route_scores)
    mu = scores.mean(axis=2, keepdims=True)
    sd = scores.std(axis=2, keepdims=True) + eps
    standardized = (scores - mu) / sd
    if route_weights is None:
        return standardized.mean(axis=0).astype(np.float32)
    weights = _validate_probability_rows(route_weights, name="route weights")
    if scores.shape[1] != weights.shape[0]:
        raise ValueError(f"query counts differ between scores ({scores.shape[1]}) and weights ({weights.shape[0]})")
    return np.einsum("bqc,qb->qc", standardized, weights, optimize=True).astype(np.float32)


def select_validation_blend(
    route_scores: NDArray[np.floating],
    router_weights: NDArray[np.floating],
    *,
    alphas: Sequence[float],
    temperatures: Sequence[float],
    selection_metric: str = "mean_rank",
) -> dict[str, Any]:
    """Select confidence blending only from the supplied validation matrix."""

    scores = _validate_route_scores(route_scores)
    router = _validate_probability_rows(router_weights, name="router weights")
    if scores.shape[1] != scores.shape[2]:
        raise ValueError("validation route matrices must be square")
    if scores.shape[1] != router.shape[0]:
        raise ValueError("validation score and router query counts must match")
    if selection_metric not in {"mean_rank", "rank_then_top1"}:
        raise ValueError(f"unknown selection metric: {selection_metric}")

    grid: list[dict[str, float | str]] = []
    top5_key = f"top{min(5, scores.shape[2])}_pct"
    for alpha in alphas:
        if alpha < 0 or alpha > 1:
            raise ValueError(f"validation alpha must be within [0, 1], got {alpha}")
        for temperature in temperatures:
            confidence = route_margin_confidence_weights(scores, temperature=float(temperature))
            weights = blend_route_weights(router, confidence, alpha=float(alpha))
            metrics = retrieval_metrics(
                fuse_route_scores(scores, weights),
                topk=(1, min(5, scores.shape[2])),
            )
            value = float(metrics["mean_rank"])
            if selection_metric == "rank_then_top1":
                value -= 0.001 * float(metrics["top1_pct"])
            grid.append(
                {
                    "alpha": float(alpha),
                    "temperature": float(temperature),
                    "selection_metric": selection_metric,
                    "selection_value": value,
                    "top1_pct": float(metrics["top1_pct"]),
                    "top5_pct": float(metrics[top5_key]),
                    "mean_rank": float(metrics["mean_rank"]),
                    "median_rank": float(metrics["median_rank"]),
                }
            )
    if not grid:
        raise ValueError("validation grid must contain at least one alpha and temperature pair")
    selected = min(
        grid,
        key=lambda row: (
            float(row["selection_value"]),
            -float(row["top1_pct"]),
            -float(row["top5_pct"]),
            float(row["alpha"]),
            float(row["temperature"]),
        ),
    )
    return {**selected, "grid": grid}


def _stack_general_scores(
    score_matrices: Sequence[NDArray[np.floating]] | NDArray[np.floating],
) -> NDArray[np.float64]:
    scores = np.asarray(score_matrices, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[0] < 2:
        raise ValueError(f"score_matrices must have shape (B>=2, query, candidate), got {scores.shape}")
    if scores.shape[2] < 2:
        raise ValueError("score_matrices require at least two candidates")
    if not np.isfinite(scores).all():
        raise ValueError("score_matrices must contain only finite values")
    return scores


def _normalize_general_weights(
    weights: Sequence[float] | NDArray[np.floating] | None,
    *,
    num_experts: int,
    num_queries: int,
) -> NDArray[np.float64]:
    if weights is None:
        return np.full((num_queries, num_experts), 1.0 / num_experts, dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != num_experts or np.any(arr < 0) or not np.isfinite(arr).all() or arr.sum() <= 0:
            raise ValueError(f"1D weights must have length {num_experts} with non-negative finite sum > 0")
        normed = arr / arr.sum()
        return np.broadcast_to(normed[None, :], (num_queries, num_experts)).copy()
    if arr.ndim == 2:
        if arr.shape != (num_queries, num_experts) or np.any(arr < 0) or not np.isfinite(arr).all():
            raise ValueError(f"2D weights must have shape ({num_queries}, {num_experts}) with non-negative finite entries")
        row_sums = arr.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("each weight row must sum to a positive value")
        return arr / row_sums
    raise ValueError(f"weights must be 1D or 2D, got ndim={arr.ndim}")


def calibrated_poe_fuse(
    score_matrices: Sequence[NDArray[np.floating]] | NDArray[np.floating],
    weights: Sequence[float] | NDArray[np.floating] | None = None,
) -> NDArray[np.float32]:
    """Zero-parameter log-linear opinion pool (Product of Experts) for any B >= 2 teachers.

    Combines calibrated query-by-candidate score matrices S^(b) = tau_b <z_i^(b), v_j^(b)>
    over an identically indexed candidate bank with default uniform weights w_b = 1 / B.
    """

    scores = _stack_general_scores(score_matrices)
    w = _normalize_general_weights(weights, num_experts=scores.shape[0], num_queries=scores.shape[1])
    return np.einsum("bqc,qb->qc", scores, w, optimize=True).astype(np.float32)


def row_zscore_fuse(
    score_matrices: Sequence[NDArray[np.floating]] | NDArray[np.floating],
    weights: Sequence[float] | NDArray[np.floating] | None = None,
    *,
    eps: float = 1e-8,
) -> NDArray[np.float32]:
    """Zero-parameter bounded-influence Row Z-Score fusion for any B >= 2 teachers.

    Standardizes each expert's candidate score vector per query to zero mean and unit
    variance before weighted summation, strictly bounding each expert's L2 influence by
    w_b * sqrt(N) under asymmetric route faults.
    """

    scores = _stack_general_scores(score_matrices)
    mu = scores.mean(axis=2, keepdims=True)
    sd = scores.std(axis=2, keepdims=True) + eps
    standardized = (scores - mu) / sd
    w = _normalize_general_weights(weights, num_experts=scores.shape[0], num_queries=scores.shape[1])
    return np.einsum("bqc,qb->qc", standardized, w, optimize=True).astype(np.float32)
