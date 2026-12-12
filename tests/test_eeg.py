from __future__ import annotations

import numpy as np
import pytest

from cortiva.eeg import (
    FRONTAL_CHANNELS,
    THINGS_EEG2_CHANNEL_ORDER,
    flatten_cached_test_eeg,
    flatten_cached_train_eeg,
    frontal_channel_mask,
    mask_to_frontal,
)

CHANNEL_NAMES = list(THINGS_EEG2_CHANNEL_ORDER)


def test_cached_eeg_is_repeat_averaged_and_flattened() -> None:
    train = np.arange(2 * 3 * 4 * 63 * 5, dtype=np.float32).reshape(2, 3, 4, 63, 5)
    test = np.arange(2 * 1 * 4 * 63 * 5, dtype=np.float32).reshape(2, 1, 4, 63, 5)

    train_flat = flatten_cached_train_eeg(train)
    test_flat = flatten_cached_test_eeg(test)

    assert train_flat.shape == (6, 63, 5)
    assert test_flat.shape == (2, 63, 5)
    np.testing.assert_allclose(train_flat[0], train[0, 0].mean(axis=0))
    np.testing.assert_allclose(test_flat[0], test[0].mean(axis=(0, 1)))


def test_cached_eeg_rejects_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="five dimensions"):
        flatten_cached_train_eeg(np.zeros((2, 3, 63, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="singleton image axis"):
        flatten_cached_test_eeg(np.zeros((2, 2, 4, 63, 5), dtype=np.float32))


def test_frontal_mask_uses_exact_predeclared_fifteen_channels() -> None:
    mask = frontal_channel_mask(CHANNEL_NAMES)

    assert len(FRONTAL_CHANNELS) == 15
    assert int(mask.sum()) == 15
    assert {name for name, keep in zip(CHANNEL_NAMES, mask, strict=True) if keep} == set(FRONTAL_CHANNELS)


def test_frontal_mask_zeros_every_nonfrontal_channel() -> None:
    eeg = np.ones((2, 63, 5), dtype=np.float32)
    masked = mask_to_frontal(eeg, CHANNEL_NAMES)
    mask = frontal_channel_mask(CHANNEL_NAMES)

    np.testing.assert_array_equal(masked[:, mask, :], 1.0)
    np.testing.assert_array_equal(masked[:, ~mask, :], 0.0)
