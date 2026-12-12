"""Unit tests for test-time shift-tolerant alignment (TTSA)."""

from __future__ import annotations

import numpy as np

from cortiva.ttsa import TTSAAligner, alignment_criterion, shift_eeg_window


def test_shift_eeg_window_padding_modes() -> None:
    post = np.arange(1 * 2 * 10, dtype=np.float32).reshape(1, 2, 10) + 1.0
    pre = np.full_like(post, -9.0)

    z = shift_eeg_window(post, shift_ms=4.0, fs_hz=500, pad_mode="zero")
    assert np.all(z[..., :2] == 0.0)
    assert np.allclose(z[..., 2:], post[..., :-2])

    r = shift_eeg_window(post, shift_ms=4.0, fs_hz=500, pad_mode="real_prestim", prestim_eeg=pre)
    assert np.all(r[..., :2] == -9.0)
    assert np.allclose(r[..., 2:], post[..., :-2])

    e = shift_eeg_window(post, shift_ms=-4.0, fs_hz=500, pad_mode="edge")
    assert np.allclose(e[..., :-2], post[..., 2:])
    assert np.allclose(e[..., -2:], post[..., -1:])


def test_ttsa_recovers_shifted_peak_energy_and_reuses_zero_scores() -> None:
    # Construct phase-locked synthetic templates peaking at sample t=50
    rng = np.random.default_rng(7)
    n_queries, n_ch, n_t = 6, 4, 100
    clean = np.zeros((n_queries, n_ch, n_t), dtype=np.float32)
    templates = rng.standard_normal((n_queries, n_ch)).astype(np.float32)
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    clean[:, :, 50] = templates * 5.0

    # Delay epochs by +10 ms (+5 samples at 500 Hz)
    shifted = shift_eeg_window(clean, shift_ms=10.0, fs_hz=500, pad_mode="edge")

    def score_fn(x: np.ndarray) -> np.ndarray:
        # Phase-locked linear decoder reading strictly at t=50
        return 10.0 * (x[:, :, 50] @ templates.T)

    aligner = TTSAAligner(shift_grid_ms=(-10.0, 0.0, 10.0), fs_hz=500, criterion="max_logit")
    res = aligner.align(shifted, score_fn)
    assert np.allclose(res.selected_shift_ms, -10.0)
    assert np.array_equal(np.argmax(res.selected_scores, axis=1), np.arange(n_queries))

    zero_sc = score_fn(shifted)
    res_cached = aligner.align(shifted, score_fn, precomputed_zero_scores=zero_sc)
    assert np.allclose(res.selected_scores, res_cached.selected_scores)
    assert np.allclose(res.pooled_scores, res_cached.pooled_scores)

    for crit in ("max_logit", "margin", "neg_entropy"):
        vals = alignment_criterion(res.selected_scores, criterion=crit)
        assert vals.shape == (n_queries,)
        assert np.all(np.isfinite(vals))
