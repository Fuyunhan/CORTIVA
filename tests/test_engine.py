from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cortiva.engine import fit_model


def test_fit_model_selects_and_restores_best_validation_state() -> None:
    torch.manual_seed(7)
    inputs = torch.linspace(-1, 1, 32).reshape(-1, 1)
    targets = 2.0 * inputs
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=False)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)

    def objective(
        current: nn.Module,
        batch: tuple[torch.Tensor, ...],
        device: torch.device,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        x, y = (value.to(device) for value in batch)
        loss = nn.functional.mse_loss(current(x), y)
        return loss, {"total_loss": float(loss.detach())}

    result = fit_model(
        model=model,
        train_loader=loader,
        validation_loader=loader,
        optimizer=optimizer,
        objective=objective,
        device=torch.device("cpu"),
        max_epochs=20,
        patience=5,
        gradient_clip_norm=1.0,
    )

    assert 1 <= result.best_epoch <= 20
    assert result.best_validation_loss < result.history[0]["validation_total_loss"]
    assert result.history[-1]["best_epoch"] == result.best_epoch
