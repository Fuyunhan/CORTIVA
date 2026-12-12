from __future__ import annotations

import numpy as np
import torch

from cortiva.data import build_subject_datasets, deterministic_objects, rows_for_objects, subject_id_zero


def test_deterministic_object_split_is_stable_and_disjoint() -> None:
    validation = deterministic_objects("endpoint:val:sub-01", 200)
    validation_again = deterministic_objects("endpoint:val:sub-01", 200)
    training = np.asarray([index for index in range(1654) if index not in set(validation.tolist())])

    np.testing.assert_array_equal(validation, validation_again)
    assert len(validation) == 200
    assert len(training) == 1454
    assert set(validation.tolist()).isdisjoint(training.tolist())


def test_rows_for_objects_expands_ten_rows_per_object() -> None:
    rows = rows_for_objects(np.asarray([0, 2], dtype=np.int64))

    np.testing.assert_array_equal(rows, np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]))


def test_subject_id_zero_validates_bids_subject_name() -> None:
    assert subject_id_zero("sub-01") == 0
    assert subject_id_zero("sub-10") == 9


def test_build_subject_datasets_matches_object_level_contract() -> None:
    objects = 12
    images = 10
    eeg_cache = np.zeros((objects, images, 4, 63, 5), dtype=np.float32)
    rows = objects * images
    image = torch.randn(rows, 8)
    text = torch.randn(rows, 8)
    cvr = torch.randn(rows, 8)

    train_ds, val_ds, audit = build_subject_datasets(
        subject="sub-02",
        eeg_cache=eeg_cache,
        image_features=image,
        text_features=text,
        cvr_targets=cvr,
        validation_objects=3,
        total_objects=objects,
        tag="unit",
    )

    assert len(train_ds) == 90
    assert len(val_ds) == 30
    assert audit["train_objects"] == 9
    assert audit["validation_objects"] == 3
    assert audit["train_rows"] == 90
    assert audit["validation_rows"] == 30
    assert train_ds.tensors[0].shape == (90, 63, 5)
    assert set(train_ds.tensors[1].tolist()) == {1}
