from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from .model import ResidualProjectionHead, TeacherTraceRouter

MEG_TRAIN_OBJECTS = 1654
MEG_TEST_OBJECTS = 200
MEG_REPETITIONS = 12
MEG_CHANNELS = 271
MEG_TIMEPOINTS = 200
MEG_ROUTE_IDS = ("sar", "cvr", "epr")


class CORTIVAMEGOutput(TypedDict):
    sar: torch.Tensor
    cvr: torch.Tensor
    epr: torch.Tensor
    router_logits: torch.Tensor


def array_sha256(array: NDArray[np.generic]) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _validate_train_cache(
    array: NDArray[np.floating],
    *,
    objects: int,
    repetitions: int,
    channels: int,
    timepoints: int,
) -> None:
    expected = (objects, repetitions, 1, channels, timepoints)
    if array.shape != expected:
        raise ValueError(f"MEG training cache must have shape {expected}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"MEG training cache must use a floating dtype, got {array.dtype}")


def _validate_test_cache(
    array: NDArray[np.floating],
    *,
    objects: int,
    repetitions: int,
    channels: int,
    timepoints: int,
) -> None:
    expected = (objects, 1, repetitions, channels, timepoints)
    if array.shape != expected:
        raise ValueError(f"MEG test cache must have shape {expected}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"MEG test cache must use a floating dtype, got {array.dtype}")


def flatten_cached_train_meg(
    array: NDArray[np.floating],
    *,
    objects: int = MEG_TRAIN_OBJECTS,
    repetitions: int = MEG_REPETITIONS,
    channels: int = MEG_CHANNELS,
    timepoints: int = MEG_TIMEPOINTS,
) -> NDArray[np.float32]:
    """Flatten object and repetition axes of the preprocessed THINGS-MEG tensor."""

    _validate_train_cache(
        array,
        objects=objects,
        repetitions=repetitions,
        channels=channels,
        timepoints=timepoints,
    )
    return np.asarray(array[:, :, 0], dtype=np.float32).reshape(
        objects * repetitions,
        channels,
        timepoints,
    )


def flatten_cached_test_meg(
    array: NDArray[np.floating],
    *,
    objects: int = MEG_TEST_OBJECTS,
    repetitions: int = MEG_REPETITIONS,
    channels: int = MEG_CHANNELS,
    timepoints: int = MEG_TIMEPOINTS,
) -> NDArray[np.float32]:
    """Average the 12 test repetitions into one query per held-out object."""

    _validate_test_cache(
        array,
        objects=objects,
        repetitions=repetitions,
        channels=channels,
        timepoints=timepoints,
    )
    return np.asarray(array[:, 0].mean(axis=1), dtype=np.float32)


def deterministic_meg_object_split(
    *,
    total_objects: int = MEG_TRAIN_OBJECTS,
    validation_objects: int = 200,
    seed: int = 20260720,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if not 0 < validation_objects < total_objects:
        raise ValueError("validation_objects must leave a non-empty fit set")
    order = np.random.default_rng(seed).permutation(total_objects)
    validation = np.sort(order[:validation_objects]).astype(np.int64)
    fit = np.sort(order[validation_objects:]).astype(np.int64)
    if np.intersect1d(fit, validation).size:
        raise RuntimeError("MEG fit and validation objects overlap")
    return fit, validation


def fit_sensor_statistics(
    array: NDArray[np.floating],
    fit_objects: NDArray[np.integer],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Estimate per-sensor normalization from fit objects only."""

    _validate_train_cache(
        array,
        objects=MEG_TRAIN_OBJECTS,
        repetitions=MEG_REPETITIONS,
        channels=MEG_CHANNELS,
        timepoints=MEG_TIMEPOINTS,
    )
    indices = np.asarray(fit_objects, dtype=np.int64)
    if indices.ndim != 1 or not len(indices):
        raise ValueError("fit_objects must be a non-empty one-dimensional array")
    if np.any(indices < 0) or np.any(indices >= MEG_TRAIN_OBJECTS):
        raise ValueError("fit object index is outside the MEG training bank")
    values = np.asarray(array[indices, :, 0], dtype=np.float32)
    mean = values.mean(axis=(0, 1, 3), dtype=np.float64)
    std = values.std(axis=(0, 1, 3), dtype=np.float64)
    return mean.astype(np.float32), np.maximum(std, 1e-4).astype(np.float32)


def standardize_meg(
    values: NDArray[np.floating],
    mean: NDArray[np.floating],
    std: NDArray[np.floating],
) -> NDArray[np.float32]:
    data = np.asarray(values, dtype=np.float32)
    sensor_mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    sensor_std = np.asarray(std, dtype=np.float32).reshape(-1)
    if data.ndim < 2 or data.shape[-2] != len(sensor_mean) or len(sensor_mean) != len(sensor_std):
        raise ValueError("MEG data and sensor statistics have incompatible shapes")
    if np.any(sensor_std <= 0):
        raise ValueError("MEG sensor standard deviations must be positive")
    shape = [1] * data.ndim
    shape[-2] = len(sensor_mean)
    return (data - sensor_mean.reshape(shape)) / sensor_std.reshape(shape)


class MEGInputStem(nn.Module):
    """Identity-initialized sensor and depthwise temporal adaptation stem."""

    def __init__(
        self,
        *,
        channels: int = MEG_CHANNELS,
        timepoints: int = MEG_TIMEPOINTS,
        kernel_size: int = 9,
        normalization_mode: str = "none",
    ) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if normalization_mode not in {"layer_norm", "none"}:
            raise ValueError("normalization_mode must be 'layer_norm' or 'none'")
        self.normalization_mode = normalization_mode
        self.sensor_mix = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.temporal = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        with torch.no_grad():
            self.sensor_mix.weight.zero_()
            self.sensor_mix.bias.zero_()
            diagonal = torch.arange(channels)
            self.sensor_mix.weight[diagonal, diagonal, 0] = 1.0
            self.temporal.weight.zero_()
            self.temporal.weight[:, 0, kernel_size // 2] = 1.0
        self.register_buffer("sensor_anchor", self.sensor_mix.weight.detach().clone())
        self.register_buffer("temporal_anchor", self.temporal.weight.detach().clone())
        self.norm = nn.LayerNorm(timepoints)

    def forward(self, meg: torch.Tensor) -> torch.Tensor:
        mixed = self.sensor_mix(meg)
        temporal = self.temporal(mixed)
        output = 0.5 * (mixed + temporal)
        return self.norm(output) if self.normalization_mode == "layer_norm" else output

    def anchor_loss(self) -> torch.Tensor:
        return (self.sensor_mix.weight - self.sensor_anchor).pow(2).mean() + (
            self.temporal.weight - self.temporal_anchor
        ).pow(2).mean()


def random_temporal_smooth(
    meg: torch.Tensor,
    *,
    kernel_size: int,
    channel_probability: float,
) -> torch.Tensor:
    """Apply moving-average augmentation independently to sensor traces."""

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("smoothing kernel size must be a positive odd integer")
    if not 0 <= channel_probability <= 1:
        raise ValueError("channel_probability must be within [0, 1]")
    if channel_probability == 0:
        return meg
    flattened = meg.reshape(-1, 1, meg.shape[-1])
    smoothed = nn.functional.avg_pool1d(
        flattened,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
        count_include_pad=False,
    ).reshape_as(meg)
    mask = torch.rand((*meg.shape[:-1], 1), device=meg.device) < channel_probability
    return torch.where(mask, smoothed, meg)


class CORTIVAMEGModel(nn.Module):
    """Three-route THINGS-MEG model wrapping modality-specific neural backbones."""

    def __init__(
        self,
        *,
        sar_backbone: nn.Module,
        epr_backbone: nn.Module,
        channels: int = MEG_CHANNELS,
        timepoints: int = MEG_TIMEPOINTS,
        dim: int = 1024,
        projection_dim: int = 512,
        head_hidden_dim: int = 1024,
        router_hidden_dim: int = 512,
        dropout: float = 0.1,
        router_input_mode: str = "concat_confidence",
        input_stem_normalization: str = "none",
        smoothing_probability: float = 0.30,
        smoothing_kernel: int = 5,
    ) -> None:
        super().__init__()
        if projection_dim < 0:
            raise ValueError("projection_dim must be nonnegative")
        if not 0 <= smoothing_probability <= 1:
            raise ValueError("smoothing_probability must be within [0, 1]")
        if smoothing_kernel <= 0 or smoothing_kernel % 2 == 0:
            raise ValueError("smoothing_kernel must be a positive odd integer")

        self.sar_backbone = sar_backbone
        self.epr_backbone = epr_backbone
        self.input_stem = MEGInputStem(
            channels=channels,
            timepoints=timepoints,
            normalization_mode=input_stem_normalization,
        )
        self.cvr_head = ResidualProjectionHead(
            dim=dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        self.epr_head = ResidualProjectionHead(
            dim=dim,
            hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        self.router = TeacherTraceRouter(
            dim=dim,
            hidden_dim=router_hidden_dim,
            dropout=dropout,
            input_mode=router_input_mode,
        )
        self.smoothing_probability = smoothing_probability
        self.smoothing_kernel = smoothing_kernel

        projector_factory = (
            (lambda: nn.Linear(dim, projection_dim)) if projection_dim > 0 else nn.Identity
        )
        self.brain_projectors = nn.ModuleDict(
            {route: projector_factory() for route in MEG_ROUTE_IDS}
        )
        self.target_projectors = nn.ModuleDict(
            {route: projector_factory() for route in MEG_ROUTE_IDS}
        )
        initial_scale = math.log(1.0 / 0.07)
        self.sar_logit_scale = nn.Parameter(torch.tensor(initial_scale))
        self.cvr_logit_scale = nn.Parameter(torch.tensor(initial_scale))
        self.epr_logit_scale = nn.Parameter(torch.tensor(initial_scale))

    def encode_routes(self, meg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.smoothing_probability > 0:
            meg = random_temporal_smooth(
                meg,
                kernel_size=self.smoothing_kernel,
                channel_probability=self.smoothing_probability,
            )
        aligned = self.input_stem(meg)
        sar = self.sar_backbone(aligned)
        cvr = self.cvr_head(sar)
        epr = self.epr_head(self.epr_backbone(aligned))
        if sar.shape != cvr.shape or sar.shape != epr.shape:
            raise ValueError("MEG route backbones must produce matching two-dimensional embeddings")
        return sar, cvr, epr

    def project_route_pairs(
        self,
        embeddings: Sequence[torch.Tensor],
        targets: Sequence[torch.Tensor],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        if len(embeddings) != 3 or len(targets) != 3:
            raise ValueError("CORTIVA requires exactly three route embeddings and targets")
        projected_embeddings = tuple(
            self.brain_projectors[route](values)
            for route, values in zip(MEG_ROUTE_IDS, embeddings, strict=True)
        )
        projected_targets = tuple(
            self.target_projectors[route](values)
            for route, values in zip(MEG_ROUTE_IDS, targets, strict=True)
        )
        return projected_embeddings, projected_targets

    def forward(
        self,
        meg: torch.Tensor,
        *,
        confidence_features: torch.Tensor | None = None,
    ) -> CORTIVAMEGOutput:
        sar, cvr, epr = self.encode_routes(meg)
        router_logits = self.router(sar, cvr, epr, confidence_features)
        return {
            "sar": sar,
            "cvr": cvr,
            "epr": epr,
            "router_logits": router_logits,
        }


def normalize_image_id(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return Path(str(value).replace("\\", "/").rstrip("/")).stem


def reconcile_test_target_order(
    bank: Mapping[str, NDArray[np.generic]],
    manifest_path: Path,
    *,
    expected_objects: int = MEG_TEST_OBJECTS,
) -> tuple[dict[str, NDArray[np.generic]], dict[str, Any]]:
    """Align SAR/CVR/EPR candidate rows to ascending MEG event identifiers."""

    required = ("test_image_ids", "test_sar", "test_cvr", "test_epr")
    missing = [key for key in required if key not in bank]
    if missing:
        raise ValueError(f"MEG visual target bank is missing keys: {missing}")
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_objects:
        raise ValueError(f"expected {expected_objects} MEG metadata rows, got {len(rows)}")

    event_ids: dict[str, int] = {}
    for row in rows:
        image_value = next(
            (
                row.get(key, "")
                for key in ("stimname", "image_path", "things_image_path")
                if row.get(key, "")
            ),
            "",
        )
        image_id = normalize_image_id(image_value)
        try:
            event_id = int(row["things_image_nr"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("MEG metadata must contain integer things_image_nr") from exc
        if not image_id or image_id in event_ids or event_id in event_ids.values():
            raise ValueError("MEG metadata image and event identifiers must be non-empty and unique")
        event_ids[image_id] = event_id

    bank_ids = [normalize_image_id(value) for value in np.asarray(bank["test_image_ids"]).tolist()]
    if len(bank_ids) != expected_objects or len(set(bank_ids)) != expected_objects:
        raise ValueError("MEG target-bank image identifiers must be unique and complete")
    if set(bank_ids) != set(event_ids):
        raise ValueError("MEG metadata and target-bank image identifiers differ")

    bank_event_ids = np.asarray([event_ids[value] for value in bank_ids], dtype=np.int64)
    order = np.argsort(bank_event_ids, kind="stable")
    aligned = {key: np.asarray(bank[key])[order] for key in required}
    ordered_event_ids = bank_event_ids[order]
    return aligned, {
        "ordering_rule": "ascending things_image_nr",
        "event_ids_ascending": bool(np.all(np.diff(ordered_event_ids) > 0)),
        "event_ids_sha256": array_sha256(ordered_event_ids),
        "permutation_sha256": array_sha256(order.astype(np.int64)),
        "moved_positions": int(np.count_nonzero(order != np.arange(expected_objects))),
    }
