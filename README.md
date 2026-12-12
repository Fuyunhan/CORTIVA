<div align="center">

# CORTIVA

**Calibrated Log-Posterior Fusion via Geometric and Scale Decoupling for Robust EEG and MEG Visual Decoding**

Junhan Wang, Kani Chen\*  
*Department of Mathematics, The Hong Kong University of Science and Technology*

[![arXiv](https://img.shields.io/badge/arXiv-2608.01355-b31b1b.svg)](https://arxiv.org/abs/2608.01355)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

![CORTIVA Architecture](assets/architecture.png)

## Overview

CORTIVA keeps neural-to-visual alignment decoupled across complementary visual encoder families (semantic vision-language, composite self-supervised/generative, and spectro-temporal projections) until calibrated candidate scoring, combining route score vectors with zero trainable fusion parameters:

- **Uniform PoE (`calibrated_poe_fuse`)**: log-linear opinion pooling over calibrated candidate score matrices for stationary EEG and MEG retrieval.
- **Row Z-Score (`row_zscore_fuse`)**: query-wise score standardization that bounds any corrupted route's influence by `sqrt(N)`.
- **TTSA (`TTSAAligner`)**: training-free test-time temporal alignment driven by peak fused energy over a compact millisecond shift bank.

## Quickstart

Both score-fusion operators accept any `B >= 2` calibrated query-by-candidate score matrices of shape `(Q, N)`:

```python
from cortiva import calibrated_poe_fuse, row_zscore_fuse, retrieval_metrics

fused = calibrated_poe_fuse([scores_vl, scores_nl])   # uniform log-linear pooling (0 extra params)
robust = row_zscore_fuse([scores_vl, scores_nl])      # bounded-influence row standardization
metrics = retrieval_metrics(fused, topk=(1, 5))       # mid-rank Top-1 / Top-5 / mean rank
```

## Main Results

| Benchmark | Fusion Rule (Extra Params) | Top-1 (%) | Top-5 (%) | Mean Rank | Notes |
|---|---|---:|---:|---:|---|
| THINGS-EEG2 (10 subj., 5 seeds) | Uniform PoE, 3-loss core (0) | **74.58** | 95.56 | 1.821 | +11.4 pp over NeuroBridge |
| THINGS-EEG2 (10 subj., 5 seeds) | Row Z-Score, 3-loss core (0) | 73.86 | **95.65** | **1.798** | Best Top-5 & mean rank; bounded fault norm |
| THINGS-EEG2 (10 subj., 5 seeds) | Multi-loss reg. PoE / Router | 74.22 / 73.53 | 95.49 / 95.31 | 1.834 / 1.842 | Same 50-run score matrices |
| 3 public backbones (from scratch, 5 seeds) | 6-expert cross-family PoE (0) | **60.54** | **87.03** | **3.074** | +6.3 pp single-backbone over 3-backbone VL |
| THINGS-MEG (4 subj., 6 seeds, 271 ch) | Uniform PoE (0) | **45.85** | **74.75** | **6.450** | 6/6 seeds over early Concat-MLP (+2.11 M) |
| Cross-participant EEG (10 subj., 63 ch) | CORTIVA Uniform PoE (0) | **26.46** | **59.46** | -- | +8.2 pp over matched 63-ch NeuroBridge |
| Single-route failure (3 seeds) | CORTIVA (0) | **69.22 / 67.92** | -- | -- | Outage / random worst-case Top-1 |
| Timing shift (+/-10 ms, unseen +/-20 ms) | TTSA / Jitter-FT + TTSA (0) | **68.03 / 65.58** | **86.38 / 84.65** | -- | +45.8 pp without retraining; +60.5 pp at +/-20 ms |

## Repository Structure

```text
CORTIVA/
├── assets/          # Architecture overview (PNG, PDF)
├── configs/         # Benchmark summary and EEG/MEG training protocols
├── examples/        # Minimal runnable score-fusion example
├── scripts/         # Metric reproduction, retrieval evaluation, controls, smoke checks
├── source_data/     # Derived CSV/JSON tables underlying all reported tables and figures
├── src/cortiva/     # PyTorch models, score-fusion operators, TTSA, losses, metrics
└── tests/           # Unit and CLI test suite
```

## Installation and Verification

Tested on Python 3.11-3.13:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Run tests and reproduce all reported headline metrics (no raw EEG/MEG recordings required):

```bash
python -m pytest -q
python scripts/reproduce_metrics.py
python examples/quickstart.py
python scripts/smoke_eval.py
```

Evaluate a saved square query-by-candidate similarity matrix:

```bash
python scripts/evaluate.py --similarity path/to/similarity.npy --output outputs/retrieval_metrics.json
```

## Data

Raw EEG/MEG recordings and THINGS stimulus images are not redistributed and should be obtained from THINGS-EEG2 (OSF / NEMAR) and THINGS-MEG (OpenNeuro `ds004212`) under their original licenses. Preprocessed EEG tensors have shape `(1654, 10, 4, 63, 250)` (train) and `(200, 1, 4, 63, 250)` (test); MEG tensors have shape `(1654, 12, 1, 271, 200)` (train) and `(200, 1, 12, 271, 200)` (test).

## Citation and License

Released under the MIT License (`LICENSE`); see `CITATION.cff` for citation metadata.

```bibtex
@misc{wang2026cortiva,
  title         = {Calibrated Log-Posterior Fusion via Geometric and Scale Decoupling for Robust EEG and MEG Visual Decoding},
  author        = {Wang, Junhan and Chen, Kani},
  year          = {2026},
  eprint        = {2608.01355},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2608.01355}
}
```
