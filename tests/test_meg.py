from __future__ import annotations

import csv

import numpy as np
import pytest
import torch
from torch import nn

from cortiva.meg import (
    MEG_CHANNELS,
    MEG_REPETITIONS,
    MEG_TIMEPOINTS,
    CORTIVAMEGModel,
    MEGInputStem,
    deterministic_meg_object_split,
    flatten_cached_test_meg,
    flatten_cached_train_meg,
    random_temporal_smooth,
    reconcile_test_target_order,
)


class _MeanBackbone(nn.Module):
    def __init__(self, channels: int, dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(channels, dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.projection(values.mean(dim=-1))


def test_meg_cache_contract_and_flattening() -> None:
    train = np.arange(2 * 3 * 1 * 4 * 5, dtype=np.float32).reshape(2, 3, 1, 4, 5)
    test = np.arange(2 * 1 * 3 * 4 * 5, dtype=np.float32).reshape(2, 1, 3, 4, 5)

    flattened_train = flatten_cached_train_meg(
        train,
        objects=2,
        repetitions=3,
        channels=4,
        timepoints=5,
    )
    flattened_test = flatten_cached_test_meg(
        test,
        objects=2,
        repetitions=3,
        channels=4,
        timepoints=5,
    )

    assert flattened_train.shape == (6, 4, 5)
    assert flattened_test.shape == (2, 4, 5)
    np.testing.assert_allclose(flattened_test, test[:, 0].mean(axis=1))


def test_meg_split_is_deterministic_and_disjoint() -> None:
    fit_a, validation_a = deterministic_meg_object_split(
        total_objects=20,
        validation_objects=5,
        seed=20260720,
    )
    fit_b, validation_b = deterministic_meg_object_split(
        total_objects=20,
        validation_objects=5,
        seed=20260720,
    )

    np.testing.assert_array_equal(fit_a, fit_b)
    np.testing.assert_array_equal(validation_a, validation_b)
    assert np.intersect1d(fit_a, validation_a).size == 0


def test_meg_input_stem_starts_as_identity_average() -> None:
    stem = MEGInputStem(channels=4, timepoints=8, kernel_size=5, normalization_mode="none")
    values = torch.randn(3, 4, 8)

    torch.testing.assert_close(stem(values), values)
    assert float(stem.anchor_loss()) == pytest.approx(0.0)


def test_temporal_smoothing_validates_and_preserves_shape() -> None:
    values = torch.arange(2 * 4 * 9, dtype=torch.float32).reshape(2, 4, 9)
    smoothed = random_temporal_smooth(values, kernel_size=5, channel_probability=1.0)

    assert smoothed.shape == values.shape
    assert not torch.equal(smoothed, values)
    with pytest.raises(ValueError, match="positive odd"):
        random_temporal_smooth(values, kernel_size=4, channel_probability=0.5)


def test_reconcile_meg_targets_to_event_order(tmp_path) -> None:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stimname", "things_image_nr"])
        writer.writeheader()
        writer.writerows(
            [
                {"stimname": "image_a.jpg", "things_image_nr": 20},
                {"stimname": "image_b.jpg", "things_image_nr": 10},
            ]
        )
    bank = {
        "test_image_ids": np.asarray(["image_a", "image_b"]),
        "test_sar": np.asarray([[1.0], [2.0]], dtype=np.float32),
        "test_cvr": np.asarray([[3.0], [4.0]], dtype=np.float32),
        "test_epr": np.asarray([[5.0], [6.0]], dtype=np.float32),
    }

    aligned, audit = reconcile_test_target_order(bank, manifest, expected_objects=2)

    assert aligned["test_image_ids"].tolist() == ["image_b", "image_a"]
    assert aligned["test_sar"].reshape(-1).tolist() == [2.0, 1.0]
    assert audit["event_ids_ascending"] is True
    assert audit["moved_positions"] == 2


def test_locked_meg_dimensions_are_public_constants() -> None:
    assert (MEG_CHANNELS, MEG_TIMEPOINTS, MEG_REPETITIONS) == (271, 200, 12)


def test_meg_model_exposes_three_routes_confidence_router_and_projection() -> None:
    torch.manual_seed(4)
    model = CORTIVAMEGModel(
        sar_backbone=_MeanBackbone(3, 8),
        epr_backbone=_MeanBackbone(3, 8),
        channels=3,
        timepoints=9,
        dim=8,
        projection_dim=4,
        router_input_mode="concat_confidence",
        smoothing_probability=0.0,
    )
    meg = torch.randn(5, 3, 9)
    confidence = torch.rand(5, 3)
    output = model(meg, confidence_features=confidence)

    assert output["sar"].shape == (5, 8)
    assert output["cvr"].shape == (5, 8)
    assert output["epr"].shape == (5, 8)
    assert output["router_logits"].shape == (5, 3)

    targets = tuple(torch.randn(5, 8) for _ in range(3))
    projected_routes, projected_targets = model.project_route_pairs(
        (output["sar"], output["cvr"], output["epr"]),
        targets,
    )
    assert all(values.shape == (5, 4) for values in projected_routes)
    assert all(values.shape == (5, 4) for values in projected_targets)
