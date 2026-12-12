from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _validate_similarity(matrix: NDArray[np.floating]) -> NDArray[np.float64]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"similarity matrix must be square, got {values.shape}")
    if values.shape[0] < 2:
        raise ValueError("similarity matrix must contain at least two candidates")
    if not np.isfinite(values).all():
        raise ValueError("similarity matrix must contain only finite values")
    return values


def true_candidate_ranks(
    matrix: NDArray[np.floating],
    *,
    tie_method: str = "average",
) -> NDArray[np.float64]:
    """Return one-based ranks of diagonal candidates in descending score order.

    By default (`tie_method='average'`), ties receive exact mid-ranks matching
    the mathematical definition in the manuscript:
        r_i = 1 + #{j != i : S_{ij} > S_{ii}} + 0.5 * #{j != i : S_{ij} == S_{ii}}.
    Pass `tie_method='argsort'` only to reproduce legacy NumPy argsort ordering;
    across all 44,800 evaluated EEG and MEG queries, zero diagonal ties occur so
    both modes produce identical results.
    """

    values = _validate_similarity(matrix)
    if tie_method == "average":
        diagonal = np.diag(values)[:, None]
        strictly_greater = np.sum(values > diagonal, axis=1)
        equal_other = np.sum(values == diagonal, axis=1) - 1
        return (1.0 + strictly_greater + 0.5 * equal_other).astype(np.float64)
    if tie_method == "argsort":
        order = np.argsort(-values, axis=1)
        ranks = np.empty_like(order, dtype=np.int64)
        row_indices = np.arange(values.shape[0])[:, None]
        ranks[row_indices, order] = np.arange(1, values.shape[1] + 1, dtype=np.int64)
        return np.diag(ranks).astype(np.float64)
    raise ValueError(f"unsupported tie_method: {tie_method}")


def retrieval_metrics(
    matrix: NDArray[np.floating],
    *,
    topk: Iterable[int] = (1, 5),
) -> dict[str, Any]:
    ranks = true_candidate_ranks(matrix)
    candidate_count = int(ranks.shape[0])
    requested = tuple(int(k) for k in topk)
    if not requested or any(k < 1 or k > candidate_count for k in requested):
        raise ValueError(f"top-k values must be within [1, {candidate_count}], got {requested}")
    metrics: dict[str, Any] = {
        f"top{k}_pct": float(np.mean(ranks <= k) * 100.0) for k in requested
    }
    metrics.update(
        {
            "mean_rank": float(np.mean(ranks)),
            "median_rank": float(np.median(ranks)),
            "n": candidate_count,
            "true_ranks": ranks,
        }
    )
    return metrics


def negative_rank_scores(matrix: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert each score row to negative ranks scaled to [-1, 0]."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"score matrix must be two-dimensional with at least two candidates, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("score matrix must contain only finite values")
    order = np.argsort(-values, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    row_indices = np.arange(values.shape[0])[:, None]
    ranks[row_indices, order] = np.arange(values.shape[1], dtype=np.float32)
    return (-ranks / float(values.shape[1] - 1)).astype(np.float32)


def label_column_permutation_metrics(
    matrix: NDArray[np.floating],
    *,
    seeds: int = 64,
) -> list[dict[str, float | int]]:
    """Evaluate seeded candidate-column permutations without mutating scores."""

    values = _validate_similarity(matrix)
    if seeds < 1:
        raise ValueError("seeds must be at least one")
    rows: list[dict[str, float | int]] = []
    for seed in range(seeds):
        permutation = np.random.default_rng(seed).permutation(values.shape[1])
        metrics = retrieval_metrics(values[:, permutation])
        rows.append(
            {
                "seed": seed,
                "top1_pct": float(metrics["top1_pct"]),
                "top5_pct": float(metrics["top5_pct"]),
                "mean_rank": float(metrics["mean_rank"]),
                "median_rank": float(metrics["median_rank"]),
            }
        )
    return rows

