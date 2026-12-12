"""Training-free test-time shift-tolerant alignment (TTSA) for CORTIVA."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


def shift_eeg_window(
    post_eeg: np.ndarray,
    shift_ms: float,
    fs_hz: int = 500,
    pad_mode: str = "edge",
    prestim_eeg: np.ndarray | None = None,
) -> np.ndarray:
    """Shift an EEG tensor (..., C, T) by ``shift_ms`` milliseconds."""
    arr = np.asarray(post_eeg)
    samples = int(round(shift_ms * fs_hz / 1000.0))
    if samples == 0:
        return arr.copy()
    if abs(samples) >= arr.shape[-1]:
        raise ValueError(f"Shift of {samples} samples exceeds window length {arr.shape[-1]}.")

    out = np.zeros_like(arr)
    if samples > 0:
        out[..., samples:] = arr[..., :-samples]
        if pad_mode == "real_prestim" and prestim_eeg is not None:
            out[..., :samples] = np.asarray(prestim_eeg)[..., -samples:]
        elif pad_mode == "edge":
            out[..., :samples] = arr[..., :1]
        elif pad_mode != "zero":
            raise ValueError(f"Unsupported pad_mode: {pad_mode}")
    else:
        k = -samples
        out[..., :-k] = arr[..., k:]
        if pad_mode in ("real_prestim", "edge"):
            out[..., -k:] = arr[..., -1:]
        elif pad_mode != "zero":
            raise ValueError(f"Unsupported pad_mode: {pad_mode}")
    return out


def alignment_criterion(score_matrix: np.ndarray, criterion: str = "max_logit") -> np.ndarray:
    """Compute an unsupervised per-query alignment quality score over candidate scores."""
    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError("score_matrix must be 2D with at least two candidates.")
    if criterion == "max_logit":
        return np.max(scores, axis=1)
    if criterion == "margin":
        top2 = np.partition(scores, kth=scores.shape[1] - 2, axis=1)[:, -2:]
        return top2[:, 1] - top2[:, 0]
    if criterion == "neg_entropy":
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return np.sum(probs * np.log(probs + 1e-12), axis=1)
    raise ValueError(f"Unsupported TTSA criterion: {criterion}")


@dataclass(frozen=True)
class TTSAResult:
    """Outputs of test-time shift-tolerant alignment."""

    selected_scores: np.ndarray
    pooled_scores: np.ndarray
    selected_shift_ms: np.ndarray
    quality_scores: np.ndarray


class TTSAAligner:
    """Shift-bank inference wrapper driven by peak fused score."""

    def __init__(
        self,
        shift_grid_ms: Sequence[float] = (-10.0, 0.0, 10.0),
        fs_hz: int = 500,
        criterion: str = "max_logit",
        pool_beta: float = 2.0,
    ) -> None:
        if not shift_grid_ms:
            raise ValueError("shift_grid_ms must be non-empty.")
        self.shift_grid_ms = tuple(float(s) for s in shift_grid_ms)
        self.fs_hz = int(fs_hz)
        self.criterion = str(criterion)
        self.pool_beta = float(pool_beta)

    def align(
        self,
        eeg_batch: np.ndarray,
        score_fn: Callable[[np.ndarray], np.ndarray],
        precomputed_zero_scores: np.ndarray | None = None,
    ) -> TTSAResult:
        """Score shifted hypotheses and aggregate via hard selection and soft energy pooling."""
        cands = []
        quals = []
        for delta in self.shift_grid_ms:
            if delta == 0.0 and precomputed_zero_scores is not None:
                sc = np.asarray(precomputed_zero_scores, dtype=np.float64)
            else:
                hyp = shift_eeg_window(eeg_batch, delta, fs_hz=self.fs_hz, pad_mode="edge")
                sc = np.asarray(score_fn(hyp), dtype=np.float64)
            cands.append(sc)
            quals.append(alignment_criterion(sc, criterion=self.criterion))

        cand_arr = np.stack(cands, axis=0)
        qual_arr = np.stack(quals, axis=0)
        best_k = np.argmax(qual_arr, axis=0)
        q_idx = np.arange(cand_arr.shape[1])
        selected = cand_arr[best_k, q_idx, :]

        sd_k = np.std(qual_arr, axis=0, keepdims=True) + 1e-6
        z_k = (qual_arr - np.max(qual_arr, axis=0, keepdims=True)) / sd_k
        weights = np.exp(self.pool_beta * z_k)
        weights /= np.sum(weights, axis=0, keepdims=True)
        pooled = np.einsum("kq,kqc->qc", weights, cand_arr)
        chosen_ms = np.asarray([self.shift_grid_ms[int(k)] for k in best_k], dtype=np.float64)
        return TTSAResult(
            selected_scores=selected,
            pooled_scores=pooled,
            selected_shift_ms=chosen_ms,
            quality_scores=qual_arr,
        )
