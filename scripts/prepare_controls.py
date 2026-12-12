from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortiva.eeg import FRONTAL_CHANNELS, flatten_cached_test_eeg, mask_to_frontal


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_channel_names(path: Path) -> list[str]:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    names = (
        payload.get("ch_names")
        or payload.get("channels")
        or payload.get("selected_channels")
        or payload.get("channel_names")
    )
    if names is None and isinstance(payload.get("eeg"), dict):
        eeg = payload["eeg"]
        names = eeg.get("ch_names") or eeg.get("channels") or eeg.get("selected_channels")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"channel JSON does not contain a string channel-name list: {path}")
    return names


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construct CORTIVA positive, frontal-input and pre-stimulus tensors from preprocessed caches."
    )
    parser.add_argument("--poststim-cache", type=Path, required=True)
    parser.add_argument("--prestim-cache", type=Path, required=True)
    parser.add_argument("--channels-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    channel_names = load_channel_names(args.channels_json)
    poststim_cache = np.load(args.poststim_cache, mmap_mode="r")
    prestim_cache = np.load(args.prestim_cache, mmap_mode="r")
    positive = flatten_cached_test_eeg(poststim_cache)
    prestim = flatten_cached_test_eeg(prestim_cache)
    if positive.shape != prestim.shape:
        raise ValueError(f"post-stimulus and pre-stimulus tensors must match, got {positive.shape} and {prestim.shape}")
    frontal = mask_to_frontal(positive, channel_names)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "positive": args.output_dir / "positive.npy",
        "frontal_input": args.output_dir / "frontal_input.npy",
        "prestim_input": args.output_dir / "prestim_input.npy",
    }
    np.save(output_paths["positive"], positive)
    np.save(output_paths["frontal_input"], frontal)
    np.save(output_paths["prestim_input"], prestim)

    manifest = {
        "schema_version": "cortiva-control-tensor-manifest-v1",
        "input_boundary": "preprocessed_cache_only",
        "input_note": (
            "This utility reproduces repeat averaging and matched control construction from permitted "
            "preprocessed caches. It does not reconstruct the upstream raw-EEG filtering, referencing or "
            "artifact-rejection lineage."
        ),
        "poststim_cache": {"path": str(args.poststim_cache), "sha256": sha256_file(args.poststim_cache)},
        "prestim_cache": {"path": str(args.prestim_cache), "sha256": sha256_file(args.prestim_cache)},
        "channels_json": {"path": str(args.channels_json), "sha256": sha256_file(args.channels_json)},
        "channel_count": len(channel_names),
        "frontal_channels": list(FRONTAL_CHANNELS),
        "output_shape": list(positive.shape),
        "outputs": {
            name: {"path": path.name, "sha256": sha256_file(path)} for name, path in output_paths.items()
        },
    }
    manifest_path = args.output_dir / "control_tensor_manifest.json"
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "completed", "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

