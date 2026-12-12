from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .eeg import flatten_cached_train_eeg


def subject_id_zero(subject: str) -> int:
    if not subject.startswith("sub-"):
        raise ValueError(f"subject must use BIDS form sub-XX, got {subject!r}")
    try:
        value = int(subject.removeprefix("sub-"))
    except ValueError as exc:
        raise ValueError(f"subject must use BIDS form sub-XX, got {subject!r}") from exc
    if value < 1:
        raise ValueError(f"subject index must be positive, got {value}")
    return value - 1


def deterministic_objects(
    tag: str,
    count: int,
    *,
    total_objects: int = 1654,
    exclude: set[int] | None = None,
) -> np.ndarray:
    if total_objects < 1:
        raise ValueError("total_objects must be positive")
    if count < 0 or count > total_objects:
        raise ValueError(f"count must be within [0, {total_objects}], got {count}")
    excluded = exclude or set()
    if any(index < 0 or index >= total_objects for index in excluded):
        raise ValueError("excluded object index is outside the object bank")
    available = [index for index in range(total_objects) if index not in excluded]
    if count > len(available):
        raise ValueError("count exceeds the number of non-excluded objects")
    scored = [
        (int.from_bytes(hashlib.sha256(f"{tag}:{index}".encode()).digest()[:8], "big"), index)
        for index in available
    ]
    return np.asarray([index for _score, index in sorted(scored)[:count]], dtype=np.int64)


def rows_for_objects(objects: np.ndarray, *, images_per_object: int = 10) -> np.ndarray:
    if images_per_object < 1:
        raise ValueError("images_per_object must be positive")
    values = np.asarray(objects, dtype=np.int64).reshape(-1)
    if np.any(values < 0):
        raise ValueError("object indices must be non-negative")
    rows = [
        row
        for object_index in values.tolist()
        for row in range(object_index * images_per_object, (object_index + 1) * images_per_object)
    ]
    return np.asarray(rows, dtype=np.int64)


def _as_float_tensor(values: torch.Tensor | np.ndarray, *, name: str) -> torch.Tensor:
    tensor = values if isinstance(values, torch.Tensor) else torch.from_numpy(np.asarray(values))
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got {tuple(tensor.shape)}")
    return tensor.float()


def build_subject_datasets(
    *,
    subject: str,
    eeg_cache: np.ndarray,
    image_features: torch.Tensor | np.ndarray,
    text_features: torch.Tensor | np.ndarray,
    cvr_targets: torch.Tensor | np.ndarray,
    validation_objects: int = 200,
    total_objects: int = 1654,
    images_per_object: int = 10,
    tag: str = "cortiva_endpoint",
) -> tuple[TensorDataset, TensorDataset, dict[str, Any]]:
    eeg = torch.from_numpy(flatten_cached_train_eeg(eeg_cache))
    image = _as_float_tensor(image_features, name="image_features")
    text = _as_float_tensor(text_features, name="text_features")
    cvr = _as_float_tensor(cvr_targets, name="cvr_targets")
    expected_rows = total_objects * images_per_object
    if eeg.shape[0] != expected_rows:
        raise ValueError(f"EEG rows {eeg.shape[0]} do not match expected {expected_rows}")
    if any(tensor.shape[0] != expected_rows for tensor in (image, text, cvr)):
        raise ValueError("feature and target row counts must match the EEG row count")
    validation_idx = deterministic_objects(
        f"{tag}:val:{subject}",
        validation_objects,
        total_objects=total_objects,
    )
    validation_set = set(validation_idx.tolist())
    train_idx = np.asarray(
        [index for index in range(total_objects) if index not in validation_set],
        dtype=np.int64,
    )
    train_rows = rows_for_objects(train_idx, images_per_object=images_per_object)
    validation_rows = rows_for_objects(validation_idx, images_per_object=images_per_object)
    train_subject_ids = torch.full((len(train_rows),), subject_id_zero(subject), dtype=torch.long)
    validation_subject_ids = torch.full((len(validation_rows),), subject_id_zero(subject), dtype=torch.long)
    train_dataset = TensorDataset(
        eeg[train_rows],
        train_subject_ids,
        image[train_rows],
        text[train_rows],
        cvr[train_rows],
    )
    validation_dataset = TensorDataset(
        eeg[validation_rows],
        validation_subject_ids,
        image[validation_rows],
        text[validation_rows],
        cvr[validation_rows],
    )
    audit = {
        "subject": subject,
        "train_objects": int(len(train_idx)),
        "validation_objects": int(len(validation_idx)),
        "train_rows": int(len(train_rows)),
        "validation_rows": int(len(validation_rows)),
        "tag": tag,
    }
    return train_dataset, validation_dataset, audit
