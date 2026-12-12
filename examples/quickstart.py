from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortiva.fusion import (
    blend_route_weights,
    fuse_route_scores,
    route_margin_confidence_weights,
)
from cortiva.retrieval import retrieval_metrics


def main() -> int:
    rng = np.random.default_rng(2028)
    query_count = 32
    route_scores = rng.normal(size=(3, query_count, query_count)).astype(np.float32)

    # Give each route complementary diagonal evidence for the true candidate.
    for route in range(3):
        rows = np.arange(route, query_count, 3)
        route_scores[route, rows, rows] += 4.0

    router_logits = rng.normal(size=(query_count, 3))
    router_logits -= router_logits.max(axis=1, keepdims=True)
    router_weights = np.exp(router_logits)
    router_weights /= router_weights.sum(axis=1, keepdims=True)

    confidence_weights = route_margin_confidence_weights(route_scores, temperature=2.5)
    weights = blend_route_weights(router_weights, confidence_weights, alpha=0.25)
    fused_scores = fuse_route_scores(route_scores, weights)
    metrics = retrieval_metrics(fused_scores)

    payload = {
        "route_score_shape": list(route_scores.shape),
        "fused_score_shape": list(fused_scores.shape),
        "mean_route_weights": weights.mean(axis=0).round(4).tolist(),
        "top1_pct": metrics["top1_pct"],
        "top5_pct": metrics["top5_pct"],
        "mean_rank": metrics["mean_rank"],
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
