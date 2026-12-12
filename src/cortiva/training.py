from __future__ import annotations

from torch import nn

from .model import CORTIVAModel

TRAINABLE_MODES = {"heads_router_only", "last_blocks_heads_router", "all_low_lr"}


def _set_module_trainable(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def _enable_optional_last_block(module: nn.Module) -> None:
    for name in ("proj_eeg", "feature_norm"):
        child = getattr(module, name, None)
        if isinstance(child, nn.Module):
            _set_module_trainable(child, True)


def configure_trainable(model: CORTIVAModel, mode: str) -> None:
    """Freeze encoder stems and visual targets while leaving route heads trainable."""

    if mode not in TRAINABLE_MODES:
        raise ValueError(f"unknown trainable mode: {mode}")
    _set_module_trainable(model, False)
    for module in (model.cvr_head, model.epr_head, model.router):
        _set_module_trainable(module, True)
    model.cvr_logit_scale.requires_grad_(True)
    model.epr_logit_scale.requires_grad_(True)
    if mode == "heads_router_only":
        return
    if mode == "last_blocks_heads_router":
        _set_module_trainable(model.image_projector, True)
        _enable_optional_last_block(model.sar_backbone)
        _enable_optional_last_block(model.epr_backbone)
        model.sar_logit_scale.requires_grad_(True)
        return
    _set_module_trainable(model, True)
