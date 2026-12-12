from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

FRONTAL_CHANNELS = (
    "Fp1",
    "Fp2",
    "AF7",
    "AF3",
    "AFz",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "F2",
    "F4",
    "F6",
    "F8",
)

THINGS_EEG2_CHANNEL_ORDER = (
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5",
    "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10",
    "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1",
    "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8",
    "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6",
    "F2", "AF4", "AF8",
)


def _validate_cached_eeg(array: NDArray[np.floating], *, name: str) -> None:
    if array.ndim != 5:
        raise ValueError(f"{name} cache must have five dimensions, got {array.shape}")
    if array.shape[-2] != 63:
        raise ValueError(f"{name} cache must contain 63 channels, got {array.shape[-2]}")
    if array.shape[-1] < 1:
        raise ValueError(f"{name} cache must contain at least one temporal bin")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"{name} cache must use a floating dtype, got {array.dtype}")


def flatten_cached_train_eeg(array: NDArray[np.floating]) -> NDArray[np.float32]:
    """Average the cache repeat axis and flatten object/image rows.

    The canonical cache layout is ``object x image x repeat x channel x time``.
    """

    _validate_cached_eeg(array, name="training EEG")
    objects, images, _repeats, channels, bins = array.shape
    averaged = np.asarray(array.mean(axis=2), dtype=np.float32)
    return averaged.reshape(objects * images, channels, bins)


def flatten_cached_test_eeg(array: NDArray[np.floating]) -> NDArray[np.float32]:
    """Average singleton image/repeat axes for the held-out retrieval cache."""

    _validate_cached_eeg(array, name="test EEG")
    if array.shape[1] != 1:
        raise ValueError(f"test EEG cache must have a singleton image axis, got {array.shape[1]}")
    return np.asarray(array.mean(axis=(1, 2)), dtype=np.float32)


def frontal_channel_mask(channel_names: Sequence[str]) -> NDArray[np.bool_]:
    """Return the 15-channel frontal electrode mask."""

    if len(channel_names) != 63:
        raise ValueError(f"expected 63 channel names, got {len(channel_names)}")
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("channel names must be unique")
    missing = sorted(set(FRONTAL_CHANNELS) - set(channel_names))
    if missing:
        raise ValueError(f"missing frontal channels: {missing}")
    return np.asarray([name in FRONTAL_CHANNELS for name in channel_names], dtype=np.bool_)


def mask_to_frontal(
    eeg: NDArray[np.floating],
    channel_names: Sequence[str],
) -> NDArray[np.float32]:
    """Retain frontal channels and zero all other channels without changing shape."""

    if eeg.ndim < 2:
        raise ValueError(f"EEG tensor must have at least two dimensions, got {eeg.shape}")
    if eeg.shape[-2] != len(channel_names):
        raise ValueError(
            f"EEG channel axis ({eeg.shape[-2]}) does not match channel names ({len(channel_names)})"
        )
    mask = frontal_channel_mask(channel_names)
    broadcast_shape = [1] * eeg.ndim
    broadcast_shape[-2] = len(mask)
    return np.asarray(eeg, dtype=np.float32) * mask.reshape(broadcast_shape)
