from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .model import CORTIVAModel

Batch = Sequence[torch.Tensor]
Objective = Callable[[nn.Module, Batch, torch.device], tuple[torch.Tensor, Mapping[str, float]]]


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    history: list[dict[str, Any]]


def build_cortiva_optimizer(
    model: CORTIVAModel,
    *,
    base_learning_rate: float = 2e-5,
    head_learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build the two-group AdamW optimizer with separate base and head learning rates."""

    if base_learning_rate <= 0 or head_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    head_modules = (model.cvr_head, model.epr_head, model.router)
    head_ids = {
        id(parameter)
        for module in head_modules
        for parameter in module.parameters()
        if parameter.requires_grad
    }
    for parameter in (model.cvr_logit_scale, model.epr_logit_scale):
        if parameter.requires_grad:
            head_ids.add(id(parameter))

    base_parameters = []
    head_parameters = []
    seen: set[int] = set()
    for parameter in model.parameters():
        identifier = id(parameter)
        if not parameter.requires_grad or identifier in seen:
            continue
        seen.add(identifier)
        (head_parameters if identifier in head_ids else base_parameters).append(parameter)
    if not base_parameters and not head_parameters:
        raise ValueError("model has no trainable parameters")

    groups = []
    if base_parameters:
        groups.append({"params": base_parameters, "lr": base_learning_rate, "name": "base"})
    if head_parameters:
        groups.append({"params": head_parameters, "lr": head_learning_rate, "name": "heads_router"})
    return torch.optim.AdamW(groups, betas=betas, weight_decay=weight_decay)


def _batch_size(batch: Batch) -> int:
    if not batch or not isinstance(batch[0], torch.Tensor) or batch[0].ndim == 0:
        raise ValueError("each batch must begin with a batched tensor")
    return int(batch[0].shape[0])


def _run_epoch(
    *,
    model: nn.Module,
    loader: Iterable[Batch],
    objective: Objective,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    observations = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            batch_values = tuple(batch)
            count = _batch_size(batch_values)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, metrics = objective(model, batch_values, device)
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("objective must return one finite scalar loss")
            if training:
                loss.backward()
                if gradient_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            values = {"total_loss": float(loss.detach().cpu()), **dict(metrics)}
            if not all(math.isfinite(float(value)) for value in values.values()):
                raise ValueError("objective metrics must be finite")
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value) * count
            observations += count
    if observations == 0:
        raise ValueError("data loader produced no observations")
    return {name: value / observations for name, value in totals.items()}


def fit_model(
    *,
    model: nn.Module,
    train_loader: Iterable[Batch],
    validation_loader: Iterable[Batch],
    optimizer: torch.optim.Optimizer,
    objective: Objective,
    device: torch.device,
    max_epochs: int,
    patience: int,
    gradient_clip_norm: float = 1.0,
    selection_metric: str = "total_loss",
) -> FitResult:
    """Train with validation-only selection, early stopping, and best-state restore."""

    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if patience < 1:
        raise ValueError("patience must be positive")
    if gradient_clip_norm < 0:
        raise ValueError("gradient_clip_norm must be non-negative")

    model.to(device)
    best_epoch = 0
    best_value = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            objective=objective,
            device=device,
            optimizer=optimizer,
            gradient_clip_norm=gradient_clip_norm,
        )
        validation_metrics = _run_epoch(
            model=model,
            loader=validation_loader,
            objective=objective,
            device=device,
            optimizer=None,
            gradient_clip_norm=gradient_clip_norm,
        )
        if selection_metric not in validation_metrics:
            raise KeyError(f"validation metrics do not contain {selection_metric!r}")
        selection_value = float(validation_metrics[selection_metric])
        if selection_value < best_value:
            best_value = selection_value
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append(
            {
                "epoch": epoch,
                **{f"train_{name}": value for name, value in train_metrics.items()},
                **{f"validation_{name}": value for name, value in validation_metrics.items()},
                "selection_metric": selection_metric,
                "selection_value": selection_value,
                "best_epoch": best_epoch,
            }
        )
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("training completed without a valid checkpoint")
    model.load_state_dict(best_state, strict=True)
    return FitResult(
        best_epoch=best_epoch,
        best_validation_loss=best_value,
        stopped_early=len(history) < max_epochs,
        history=history,
    )
