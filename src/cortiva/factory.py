from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpoints import (
    CheckpointPair,
    checkpoint_record,
    discover_checkpoint_pair,
    load_checkpoint_into,
)
from .model import CORTIVAModel, ImageProjection
from .training import configure_trainable


@dataclass
class ModelBundle:
    model: CORTIVAModel
    sar_reference: nn.Module
    sar_projection: nn.Module
    sar_reference_ensemble: nn.ModuleList
    sar_projection_ensemble: nn.ModuleList
    epr_reference_ensemble: nn.ModuleList
    epr_projection_ensemble: nn.ModuleList
    audit: dict[str, Any]


def _resolve_spec(artifact_root: Path, spec: tuple[str, str, int]) -> CheckpointPair:
    run_id, subject, rank = spec
    return discover_checkpoint_pair(artifact_root / run_id, subject=subject, rank=rank)


def _pair_audit(pair: CheckpointPair, *, artifact_root: Path) -> dict[str, Any]:
    return {
        "rank": pair.rank,
        "epoch": pair.epoch,
        "eeg_checkpoint": checkpoint_record(pair.eeg_path, artifact_root=artifact_root),
        "projection_checkpoint": checkpoint_record(pair.proj_path, artifact_root=artifact_root),
    }


def _freeze_eval(module: nn.Module, device: torch.device) -> None:
    module.to(device).eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def build_model_bundle(
    *,
    artifact_root: Path,
    encoder_classes: dict[str, type[nn.Module]],
    sar_backbone_class: str,
    epr_backbone_class: str,
    warm_start_pair: tuple[str, str, int],
    sar_reference_pairs: list[tuple[str, str, int]],
    epr_reference_pairs: list[tuple[str, str, int]],
    dim: int = 1024,
    head_hidden_dim: int = 1024,
    router_hidden_dim: int = 512,
    head_dropout: float = 0.1,
    router_dropout: float = 0.05,
    trainable_mode: str = "last_blocks_heads_router",
    allow_partial_load: bool = False,
    allow_unsafe_pickle: bool = False,
    device: torch.device | None = None,
) -> ModelBundle:
    required = {sar_backbone_class, epr_backbone_class}
    missing = sorted(required - set(encoder_classes))
    if missing:
        raise ValueError(f"encoder_classes is missing: {missing}")
    if not sar_reference_pairs or not epr_reference_pairs:
        raise ValueError("SAR and EPR reference pairs must be non-empty")

    root = artifact_root.resolve()
    target_device = device or torch.device("cpu")
    sar_cls = encoder_classes[sar_backbone_class]
    epr_cls = encoder_classes[epr_backbone_class]
    image_projector = ImageProjection(embedding_dim=dim, projection_dim=dim)
    model = CORTIVAModel(
        sar_backbone=sar_cls(),
        epr_backbone=epr_cls(),
        image_projector=image_projector,
        dim=dim,
        head_hidden_dim=head_hidden_dim,
        router_hidden_dim=router_hidden_dim,
        head_dropout=head_dropout,
        router_dropout=router_dropout,
    )

    sar_reference = sar_cls()
    sar_projection = ImageProjection(embedding_dim=dim, projection_dim=dim)
    sar_reference_ensemble = nn.ModuleList(sar_cls() for _ in sar_reference_pairs)
    sar_projection_ensemble = nn.ModuleList(
        ImageProjection(embedding_dim=dim, projection_dim=dim) for _ in sar_reference_pairs
    )
    epr_reference_ensemble = nn.ModuleList(epr_cls() for _ in epr_reference_pairs)
    epr_projection_ensemble = nn.ModuleList(
        ImageProjection(embedding_dim=dim, projection_dim=dim) for _ in epr_reference_pairs
    )

    warm_start = _resolve_spec(root, warm_start_pair)
    sar_pairs = [_resolve_spec(root, spec) for spec in sar_reference_pairs]
    epr_pairs = [_resolve_spec(root, spec) for spec in epr_reference_pairs]
    audit: dict[str, Any] = {
        "warm_start": _pair_audit(warm_start, artifact_root=root),
        "sar_references": [],
        "epr_references": [],
        "load_policy": {
            "allow_partial_load": allow_partial_load,
            "weights_only": not allow_unsafe_pickle,
        },
    }

    def load(module: nn.Module, path: Path) -> dict[str, Any]:
        return load_checkpoint_into(
            module,
            path,
            allow_partial=allow_partial_load,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    audit["warm_start"]["student_eeg_load"] = load(
        model.sar_backbone,
        warm_start.eeg_path,
    )
    audit["warm_start"]["student_projection_load"] = load(
        model.image_projector,
        warm_start.proj_path,
    )
    audit["warm_start"]["reference_eeg_load"] = load(
        sar_reference,
        warm_start.eeg_path,
    )
    audit["warm_start"]["reference_projection_load"] = load(
        sar_projection,
        warm_start.proj_path,
    )

    for pair, reference, projection in zip(
        sar_pairs,
        sar_reference_ensemble,
        sar_projection_ensemble,
        strict=True,
    ):
        row = _pair_audit(pair, artifact_root=root)
        row["reference_eeg_load"] = load(reference, pair.eeg_path)
        row["reference_projection_load"] = load(projection, pair.proj_path)
        audit["sar_references"].append(row)

    for index, (pair, reference, projection) in enumerate(
        zip(epr_pairs, epr_reference_ensemble, epr_projection_ensemble, strict=True)
    ):
        row = _pair_audit(pair, artifact_root=root)
        if index == 0:
            row["student_epr_load"] = load(model.epr_backbone, pair.eeg_path)
        row["reference_eeg_load"] = load(reference, pair.eeg_path)
        row["reference_projection_load"] = load(projection, pair.proj_path)
        row["ensemble_index"] = index
        audit["epr_references"].append(row)

    model.to(target_device)
    configure_trainable(model, trainable_mode)
    for module in (
        sar_reference,
        sar_projection,
        sar_reference_ensemble,
        sar_projection_ensemble,
        epr_reference_ensemble,
        epr_projection_ensemble,
    ):
        _freeze_eval(module, target_device)
    audit["trainable_mode"] = trainable_mode
    audit["device"] = str(target_device)
    return ModelBundle(
        model=model,
        sar_reference=sar_reference,
        sar_projection=sar_projection,
        sar_reference_ensemble=sar_reference_ensemble,
        sar_projection_ensemble=sar_projection_ensemble,
        epr_reference_ensemble=epr_reference_ensemble,
        epr_projection_ensemble=epr_projection_ensemble,
        audit=audit,
    )
