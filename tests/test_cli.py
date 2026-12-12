from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ALL_CHANNELS = [
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5",
    "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10",
    "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8",
    "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1",
    "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8",
    "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6",
    "F2", "AF4", "AF8",
]


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_smoke_test_runs_the_public_core_end_to_end() -> None:
    result = run_script(str(SCRIPTS / "smoke_eval.py"))
    payload = json.loads(result.stdout)

    assert payload["status"] == "pass"
    assert payload["candidate_count"] == 200
    assert payload["frontal_channel_count"] == 15
    assert payload["route_weight_rows_sum_to_one"] is True


def test_quickstart_and_reported_metric_reproduction_run() -> None:
    quickstart = run_script(str(ROOT / "examples" / "quickstart.py"))
    quickstart_payload = json.loads(quickstart.stdout)
    assert quickstart_payload["route_score_shape"] == [3, 32, 32]
    assert quickstart_payload["fused_score_shape"] == [32, 32]

    reproduced = run_script(str(SCRIPTS / "reproduce_metrics.py"))
    reproduced_payload = json.loads(reproduced.stdout)
    assert reproduced_payload["status"] == "pass"
    assert reproduced_payload["endpoints"]["things_eeg2_uniform_poe"]["top1_pct"] == 74.58
    assert reproduced_payload["endpoints"]["things_eeg2_row_zscore"]["mean_rank"] == 1.798
    assert np.isclose(reproduced_payload["endpoints"]["things_meg_uniform_poe"]["top1_pct"], 45.854167, atol=1e-5)
    assert reproduced_payload["endpoints"]["things_eeg2"]["top1_pct"] == 73.53


def test_prepare_control_tensors_from_preprocessed_caches(tmp_path: Path) -> None:
    poststim = np.arange(2 * 1 * 4 * 63 * 5, dtype=np.float32).reshape(2, 1, 4, 63, 5)
    prestim = poststim + 1000.0
    poststim_path = tmp_path / "poststim.npy"
    prestim_path = tmp_path / "prestim.npy"
    channels_path = tmp_path / "channels.json"
    output_dir = tmp_path / "controls"
    np.save(poststim_path, poststim)
    np.save(prestim_path, prestim)
    channels_path.write_text(json.dumps({"ch_names": ALL_CHANNELS}), encoding="utf-8")

    run_script(
        str(SCRIPTS / "prepare_controls.py"),
        "--poststim-cache",
        str(poststim_path),
        "--prestim-cache",
        str(prestim_path),
        "--channels-json",
        str(channels_path),
        "--output-dir",
        str(output_dir),
    )

    positive = np.load(output_dir / "positive.npy")
    frontal = np.load(output_dir / "frontal_input.npy")
    pre = np.load(output_dir / "prestim_input.npy")
    manifest = json.loads((output_dir / "control_tensor_manifest.json").read_text(encoding="utf-8"))
    frontal_indices = [index for index, name in enumerate(ALL_CHANNELS) if name in manifest["frontal_channels"]]
    nonfrontal_indices = [index for index in range(63) if index not in frontal_indices]

    assert positive.shape == (2, 63, 5)
    assert pre.shape == (2, 63, 5)
    np.testing.assert_array_equal(frontal[:, nonfrontal_indices, :], 0.0)
    np.testing.assert_array_equal(frontal[:, frontal_indices, :], positive[:, frontal_indices, :])
    assert manifest["input_boundary"] == "preprocessed_cache_only"


def test_evaluate_similarity_cli_writes_metrics_and_seeded_controls(tmp_path: Path) -> None:
    matrix = np.eye(8, dtype=np.float32) * 2.0
    similarity_path = tmp_path / "scores.npz"
    output_path = tmp_path / "metrics.json"
    np.savez_compressed(similarity_path, similarity=matrix)

    run_script(
        str(SCRIPTS / "evaluate.py"),
        "--similarity",
        str(similarity_path),
        "--output",
        str(output_path),
        "--label-permutation-seeds",
        "3",
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["retrieval"]["top1_pct"] == 100.0
    assert payload["retrieval"]["top5_pct"] == 100.0
    assert len(payload["label_column_permutation"]) == 3
    assert payload["ranking_rule"] == "exact_descending_midrank"

    # Verify half-integer mid-ranks are preserved without int truncation when ties exist
    tied = np.zeros((6, 6), dtype=np.float32)
    tied[0, 0] = 1.0
    tied[0, 1] = 1.0
    tied_path = tmp_path / "tied.npz"
    tied_out = tmp_path / "tied_metrics.json"
    np.savez_compressed(tied_path, similarity=tied)
    run_script(
        str(SCRIPTS / "evaluate.py"),
        "--similarity",
        str(tied_path),
        "--output",
        str(tied_out),
        "--label-permutation-seeds",
        "2",
    )
    tied_payload = json.loads(tied_out.read_text(encoding="utf-8"))
    assert tied_payload["retrieval"]["true_ranks"][0] == 1.5
