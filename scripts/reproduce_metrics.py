from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source_data"
CONFIG = ROOT / "configs" / "benchmarks.json"


def read_csv(name: str) -> list[dict[str, str]]:
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def participant_mean(rows: list[dict[str, str]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    tax_rows = {row["rule"]: row for row in read_csv("cortiva_threeloss_fusion_taxonomy_summary.csv")}
    poe_row = tax_rows["CORTIVA_Uniform_PoE"]
    eeg_poe = {
        "top1_pct": float(poe_row["top1_mean"]),
        "top5_pct": float(poe_row["top5_mean"]),
        "mean_rank": float(poe_row["mean_rank"]),
    }
    z_row = tax_rows["Late_ZScore_NormalizedSum"]
    eeg_zscore = {
        "top1_pct": float(z_row["top1_mean"]),
        "top5_pct": float(z_row["top5_mean"]),
        "mean_rank": float(z_row["mean_rank"]),
    }

    meg_poe_rows = [
        row for row in read_csv("cortiva_meg_ordinal_vs_poe_runs.csv") if row["rule"] == "uniform_poe"
    ]
    if len(meg_poe_rows) != 24:
        raise AssertionError(f"expected 24 MEG uniform_poe runs, found {len(meg_poe_rows)}")
    meg_poe = {
        "top1_pct": participant_mean(meg_poe_rows, "top1"),
        "top5_pct": participant_mean(meg_poe_rows, "top5"),
        "mean_rank": participant_mean(meg_poe_rows, "mean_rank"),
    }

    eeg_rows = read_csv("cortiva_subject_results.csv")
    eeg = {
        "top1_pct": participant_mean(eeg_rows, "top1_pct"),
        "top5_pct": participant_mean(eeg_rows, "top5_pct"),
        "mean_rank": participant_mean(eeg_rows, "mean_rank"),
    }

    cross_rows = read_csv("cortiva_cross_subject_participant_summary.csv")
    selected_cross = [
        row for row in cross_rows if row["protocol"] == "target_calibrated_full_cortiva"
    ]
    if len(selected_cross) != 10:
        raise AssertionError(
            f"expected 10 target-calibrated participant rows, found {len(selected_cross)}"
        )
    cross = {
        "top1_pct": participant_mean(selected_cross, "top1_pct"),
        "top5_pct": participant_mean(selected_cross, "top5_pct"),
    }

    meg_rows = read_csv("cortiva_things_meg_seed_summary.csv")
    meg_mean = next(row for row in meg_rows if row["seed"] == "mean")
    meg = {"top1_pct": float(meg_mean["top1_pct"]), "top5_pct": float(meg_mean["top5_pct"])}

    observed = {
        "things_eeg2_uniform_poe": eeg_poe,
        "things_eeg2_row_zscore": eeg_zscore,
        "things_meg_uniform_poe": meg_poe,
        "cross_participant_adaptation": cross,
        "things_eeg2": eeg,
        "things_meg": meg,
    }

    for endpoint, metrics in observed.items():
        for metric, value in metrics.items():
            target = float(config[endpoint][metric])
            if not np.isclose(value, target, atol=1e-5):
                raise AssertionError(f"{endpoint}.{metric}: observed {value}, expected {target}")

    print(json.dumps({"status": "pass", "endpoints": observed}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
