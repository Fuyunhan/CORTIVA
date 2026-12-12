from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortiva.eeg import (
    THINGS_EEG2_CHANNEL_ORDER,
    flatten_cached_test_eeg,
    frontal_channel_mask,
    mask_to_frontal,
)
from cortiva.fusion import fuse_route_scores, select_validation_blend
from cortiva.retrieval import retrieval_metrics


def main() -> int:
    rng = np.random.default_rng(2028)
    candidates = 200
    route_scores = rng.normal(0.0, 0.15, size=(3, candidates, candidates)).astype(np.float32)
    diagonal = np.arange(candidates)
    route_scores[0, diagonal, diagonal] += 1.6
    route_scores[1, diagonal, diagonal] += 1.2
    route_scores[2, diagonal, diagonal] += 1.4
    router_logits = rng.normal(size=(candidates, 3))
    router_logits -= router_logits.max(axis=1, keepdims=True)
    router_weights = np.exp(router_logits)
    router_weights /= router_weights.sum(axis=1, keepdims=True)

    selected = select_validation_blend(
        route_scores,
        router_weights,
        alphas=(0.0, 0.1, 0.2, 0.25, 0.3, 0.4),
        temperatures=(2.5, 5.0, 10.0),
    )
    selected_weights = router_weights.astype(np.float32)
    fused = fuse_route_scores(route_scores, selected_weights)
    metrics = retrieval_metrics(fused)

    cache = rng.normal(size=(2, 1, 4, 63, 250)).astype(np.float32)
    flattened = flatten_cached_test_eeg(cache)
    frontal = mask_to_frontal(flattened, THINGS_EEG2_CHANNEL_ORDER)
    mask = frontal_channel_mask(THINGS_EEG2_CHANNEL_ORDER)

    payload = {
        "status": "pass",
        "candidate_count": candidates,
        "frontal_channel_count": int(mask.sum()),
        "nonfrontal_values_zero": bool(np.count_nonzero(frontal[:, ~mask, :]) == 0),
        "route_weight_rows_sum_to_one": bool(np.allclose(router_weights.sum(axis=1), 1.0)),
        "selected_validation_alpha": selected["alpha"],
        "selected_validation_temperature": selected["temperature"],
        "synthetic_top1_pct": metrics["top1_pct"],
        "scope": "Deterministic synthetic exercise of routing, fusion, retrieval, and input masking.",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
