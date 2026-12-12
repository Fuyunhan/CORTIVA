from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class CheckpointPair:
    rank: int
    epoch: int
    eeg_path: Path
    proj_path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_checkpoint_pair(run_root: Path, *, subject: str, rank: int) -> CheckpointPair:
    model_dir = run_root / "official_workdir" / "model"
    matches = sorted(model_dir.glob(f"*_{subject}_eeg_model_top{rank}_epoch*.pth"))
    if not matches:
        raise FileNotFoundError(
            f"no EEG checkpoint for subject={subject} rank={rank} under {model_dir}"
        )
    pairs: list[CheckpointPair] = []
    for eeg_path in matches:
        match = re.search(
            rf"^(?P<prefix>.+_{re.escape(subject)})_eeg_model_top(?P<rank>\d+)_epoch(?P<epoch>\d+)\.pth$",
            eeg_path.name,
        )
        if match is None:
            continue
        found_rank = int(match.group("rank"))
        epoch = int(match.group("epoch"))
        prefix = match.group("prefix")
        proj_path = model_dir / f"{prefix}_proj_img_model_top{found_rank}_epoch{epoch}.pth"
        if not proj_path.is_file():
            raise FileNotFoundError(f"projection checkpoint missing for {eeg_path.name}: {proj_path.name}")
        pairs.append(
            CheckpointPair(
                rank=found_rank,
                epoch=epoch,
                eeg_path=eeg_path,
                proj_path=proj_path,
            )
        )
    if not pairs:
        raise RuntimeError(f"no parseable checkpoint pair for subject={subject} rank={rank}")
    return max(pairs, key=lambda pair: pair.epoch)


def checkpoint_record(path: Path, *, artifact_root: Path) -> dict[str, str | int]:
    resolved_root = artifact_root.resolve()
    resolved_path = path.resolve()
    try:
        relative = resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"checkpoint must be inside the declared artifact root: {path}") from exc
    return {
        "relative_path": relative.as_posix(),
        "sha256": sha256_file(resolved_path),
        "size_bytes": resolved_path.stat().st_size,
    }


def _state_dict_from_payload(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    candidate: Any = payload.get("model", payload)
    if not isinstance(candidate, Mapping):
        raise TypeError("checkpoint payload must be a state-dict mapping or contain a 'model' mapping")
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in candidate.items()):
        raise TypeError("checkpoint state dict must map string keys to tensors")
    return candidate


def load_state_dict_flexible(
    module: nn.Module,
    payload: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    target = getattr(module, "module", module)
    result = target.load_state_dict(
        _state_dict_from_payload(payload),
        strict=not allow_partial,
    )
    return {
        "loaded_into": type(target).__name__,
        "strict_key_match": not allow_partial,
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


def load_checkpoint_into(
    module: nn.Module,
    path: Path,
    *,
    allow_partial: bool = False,
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=not allow_unsafe_pickle,
    )
    if not isinstance(payload, Mapping):
        raise TypeError(f"checkpoint payload is not a mapping: {path.name}")
    audit = load_state_dict_flexible(module, payload, allow_partial=allow_partial)
    audit["weights_only"] = not allow_unsafe_pickle
    return audit


def _load_module(path: Path) -> ModuleType:
    module_name = f"_cortiva_encoder_{hashlib.sha256(str(path.resolve()).encode('utf-8')).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load encoder module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    source_root = str(path.parent)
    sys.path.insert(0, source_root)
    try:
        spec.loader.exec_module(module)
    finally:
        if sys.path and sys.path[0] == source_root:
            sys.path.pop(0)
    return module


def load_encoder_classes(
    source_root: Path,
    *,
    class_names: tuple[str, ...],
) -> dict[str, type[nn.Module]]:
    module_path = source_root / "eeg_encoders.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"encoder module not found: {module_path}")
    module = _load_module(module_path)
    classes: dict[str, type[nn.Module]] = {}
    if not class_names:
        raise ValueError("class_names must be non-empty")
    for name in class_names:
        value = getattr(module, name, None)
        if not isinstance(value, type) or not issubclass(value, nn.Module):
            raise TypeError(f"encoder module does not define nn.Module class {name}")
        classes[name] = value
    return classes
