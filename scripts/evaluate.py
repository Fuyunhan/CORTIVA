from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortiva.retrieval import label_column_permutation_metrics, retrieval_metrics


def load_similarity(path: Path, key: str) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path), dtype=np.float32)
    with np.load(path, allow_pickle=False) as payload:
        if key not in payload:
            raise KeyError(f"similarity key {key!r} not found in {path}; available keys: {list(payload.keys())}")
        return np.asarray(payload[key], dtype=np.float32)


def json_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: value for key, value in metrics.items() if key != "true_ranks"},
        "true_ranks": np.asarray(metrics["true_ranks"], dtype=np.float64).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a frozen CORTIVA candidate-similarity matrix.")
    parser.add_argument("--similarity", type=Path, required=True)
    parser.add_argument("--key", default="similarity")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-permutation-seeds", type=int, default=64)
    args = parser.parse_args()

    matrix = load_similarity(args.similarity, args.key)
    payload = {
        "schema_version": "cortiva-retrieval-evaluation-v1",
        "similarity_path": str(args.similarity),
        "similarity_key": args.key,
        "ranking_rule": "exact_descending_midrank",
        "retrieval": json_metrics(retrieval_metrics(matrix)),
        "label_column_permutation": label_column_permutation_metrics(
            matrix,
            seeds=args.label_permutation_seeds,
        ),
        "boundary": "Evaluation of a supplied frozen score matrix; no checkpoint or fusion selection is performed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "completed", "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

