from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from cortiva.factory import build_model_bundle
from cortiva.model import ImageProjection


class TinyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_eeg = nn.Linear(4, 4)
        self.feature_norm = nn.LayerNorm(4)
        self.frozen_block = nn.Linear(4, 4)

    def forward(self, eeg: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        del subject_ids
        return self.feature_norm(self.proj_eeg(eeg))


def write_checkpoint_pair(root: Path, run_id: str, subject: str, rank: int, epoch: int) -> None:
    model_dir = root / run_id / "official_workdir" / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(TinyEncoder().state_dict(), model_dir / f"cortiva_{subject}_eeg_model_top{rank}_epoch{epoch}.pth")
    torch.save(
        ImageProjection(embedding_dim=4, projection_dim=4).state_dict(),
        model_dir / f"cortiva_{subject}_proj_img_model_top{rank}_epoch{epoch}.pth",
    )


def test_model_factory_loads_students_and_freezes_reference_ensembles(tmp_path: Path) -> None:
    subject = "sub-01"
    seed_run = "seed"
    sar_run = "sar"
    epr_run = "epr"
    write_checkpoint_pair(tmp_path, seed_run, subject, rank=1, epoch=10)
    write_checkpoint_pair(tmp_path, sar_run, subject, rank=1, epoch=11)
    write_checkpoint_pair(tmp_path, epr_run, subject, rank=1, epoch=12)
    write_checkpoint_pair(tmp_path, epr_run, subject, rank=2, epoch=13)

    bundle = build_model_bundle(
        artifact_root=tmp_path,
        encoder_classes={"SAR": TinyEncoder, "EPR": TinyEncoder},
        sar_backbone_class="SAR",
        epr_backbone_class="EPR",
        warm_start_pair=(seed_run, subject, 1),
        sar_reference_pairs=[(sar_run, subject, 1)],
        epr_reference_pairs=[(epr_run, subject, 1), (epr_run, subject, 2)],
        dim=4,
        head_hidden_dim=6,
        router_hidden_dim=5,
        head_dropout=0.0,
        router_dropout=0.0,
        device=torch.device("cpu"),
    )

    assert len(bundle.sar_reference_ensemble) == 1
    assert len(bundle.epr_reference_ensemble) == 2
    assert bundle.audit["epr_references"][0]["rank"] == 1
    assert bundle.audit["epr_references"][1]["rank"] == 2
    assert all(not parameter.requires_grad for parameter in bundle.sar_reference_ensemble.parameters())
    assert all(not parameter.requires_grad for parameter in bundle.epr_reference_ensemble.parameters())
    assert all("absolute" not in json.dumps(row) for row in bundle.audit["sar_references"])
