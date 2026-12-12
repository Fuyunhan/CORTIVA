"""Core modules and score-fusion operators for CORTIVA."""

from .eeg import FRONTAL_CHANNELS, THINGS_EEG2_CHANNEL_ORDER
from .engine import FitResult, build_cortiva_optimizer, fit_model
from .fusion import (
    blend_route_weights,
    calibrated_poe_fuse,
    fuse_route_scores,
    route_margin_confidence_weights,
    row_zscore_fuse,
    zscore_fuse_route_scores,
)
from .losses import CANONICAL_LOSS_WEIGHTS, FrozenReferenceBatch, canonical_batch_loss
from .meg import MEG_CHANNELS, MEG_REPETITIONS, MEG_TIMEPOINTS, CORTIVAMEGModel, MEGInputStem
from .model import CORTIVAModel
from .retrieval import retrieval_metrics, true_candidate_ranks
from .ttsa import TTSAAligner, TTSAResult, alignment_criterion, shift_eeg_window

__all__ = [
    "CANONICAL_LOSS_WEIGHTS",
    "CORTIVAModel",
    "CORTIVAMEGModel",
    "FRONTAL_CHANNELS",
    "FitResult",
    "FrozenReferenceBatch",
    "MEG_CHANNELS",
    "MEG_REPETITIONS",
    "MEG_TIMEPOINTS",
    "MEGInputStem",
    "THINGS_EEG2_CHANNEL_ORDER",
    "TTSAAligner",
    "TTSAResult",
    "alignment_criterion",
    "blend_route_weights",
    "build_cortiva_optimizer",
    "calibrated_poe_fuse",
    "canonical_batch_loss",
    "fit_model",
    "fuse_route_scores",
    "retrieval_metrics",
    "route_margin_confidence_weights",
    "row_zscore_fuse",
    "shift_eeg_window",
    "true_candidate_ranks",
    "zscore_fuse_route_scores",
]
