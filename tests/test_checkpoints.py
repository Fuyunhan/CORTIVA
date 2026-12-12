from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from cortiva.checkpoints import (
    checkpoint_record,
    discover_checkpoint_pair,
    load_checkpoint_into,
    load_encoder_classes,
    load_state_dict_flexible,
)


def write_pair(model_dir: Path, subject: str, rank: int, epoch: int) -> None:
    torch.save({"weight": torch.tensor([float(epoch)])}, model_dir / f"cortiva_{subject}_eeg_model_top{rank}_epoch{epoch}.pth")
    torch.save({"weight": torch.tensor([float(epoch)])}, model_dir / f"cortiva_{subject}_proj_img_model_top{rank}_epoch{epoch}.pth")


def test_discover_checkpoint_pair_selects_highest_paired_epoch(tmp_path: Path) -> None:
    model_dir = tmp_path / "official_workdir" / "model"
    model_dir.mkdir(parents=True)
    write_pair(model_dir, "sub-01", rank=1, epoch=12)
    write_pair(model_dir, "sub-01", rank=1, epoch=18)

    pair = discover_checkpoint_pair(tmp_path, subject="sub-01", rank=1)

    assert pair.epoch == 18
    assert pair.eeg_path.name.endswith("epoch18.pth")
    assert pair.proj_path.name.endswith("epoch18.pth")


def test_discover_checkpoint_pair_rejects_unpaired_checkpoint(tmp_path: Path) -> None:
    model_dir = tmp_path / "official_workdir" / "model"
    model_dir.mkdir(parents=True)
    torch.save({}, model_dir / "cortiva_sub-01_eeg_model_top1_epoch12.pth")

    with pytest.raises(FileNotFoundError, match="projection checkpoint"):
        discover_checkpoint_pair(tmp_path, subject="sub-01", rank=1)


def test_checkpoint_record_contains_relative_path_and_hash_only(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    checkpoint = artifact_root / "models" / "weights.pth"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)

    record = checkpoint_record(checkpoint, artifact_root=artifact_root)
    serialized = json.dumps(record)

    assert record["relative_path"] == "models/weights.pth"
    assert "absolute_path" not in record
    assert str(tmp_path) not in serialized
    assert len(record["sha256"]) == 64


def test_load_state_dict_flexible_accepts_raw_and_model_wrapped_payloads() -> None:
    module = nn.Linear(2, 2)
    raw = {"weight": torch.ones_like(module.weight), "bias": torch.zeros_like(module.bias)}
    wrapped = {"model": raw}

    raw_audit = load_state_dict_flexible(module, raw)
    wrapped_audit = load_state_dict_flexible(module, wrapped)

    assert raw_audit["missing_keys"] == []
    assert raw_audit["unexpected_keys"] == []
    assert wrapped_audit["missing_keys"] == []
    assert wrapped_audit["unexpected_keys"] == []


def test_checkpoint_loading_is_strict_and_weights_only_by_default(tmp_path: Path) -> None:
    module = nn.Linear(2, 2)
    incomplete = tmp_path / "incomplete.pth"
    torch.save({"weight": torch.ones_like(module.weight)}, incomplete)

    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint_into(module, incomplete)

    audit = load_checkpoint_into(module, incomplete, allow_partial=True)
    assert audit["missing_keys"] == ["bias"]
    assert audit["weights_only"] is True


def test_load_encoder_classes_uses_explicit_source_root(tmp_path: Path) -> None:
    source = tmp_path / "encoders"
    source.mkdir()
    (source / "eeg_encoders.py").write_text(
        "import torch\n"
        "from torch import nn\n"
        "class SAR(nn.Module):\n"
        "    def forward(self, eeg, subject_ids):\n"
        "        return eeg\n"
        "class EPR(SAR):\n"
        "    pass\n",
        encoding="utf-8",
    )

    classes = load_encoder_classes(source, class_names=("SAR", "EPR"))

    assert set(classes) == {"SAR", "EPR"}
    assert issubclass(classes["SAR"], nn.Module)
