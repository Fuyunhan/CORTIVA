from __future__ import annotations

import torch
from torch import nn

from cortiva.model import CORTIVAModel, ResidualProjectionHead, TeacherTraceRouter


class DummyBackbone(nn.Module):
    def __init__(self, channels: int = 4, bins: int = 5, dim: int = 8) -> None:
        super().__init__()
        self.projection = nn.Linear(channels * bins, dim)

    def forward(self, eeg: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        del subject_ids
        return self.projection(eeg.flatten(start_dim=1))


def test_residual_head_is_identity_at_initialization() -> None:
    head = ResidualProjectionHead(dim=8, hidden_dim=12, dropout=0.0)
    values = torch.randn(3, 8)

    torch.testing.assert_close(head(values), values)


def test_router_starts_from_predeclared_prior() -> None:
    router = TeacherTraceRouter(dim=8, hidden_dim=6, dropout=0.0)
    values = torch.randn(2, 8)

    weights = torch.softmax(router(values, values, values), dim=1)

    expected = torch.tensor([[0.55, 0.25, 0.20], [0.55, 0.25, 0.20]])
    torch.testing.assert_close(weights, expected)


def test_model_exposes_three_route_embeddings_and_router_logits() -> None:
    model = CORTIVAModel(
        sar_backbone=DummyBackbone(),
        epr_backbone=DummyBackbone(),
        dim=8,
        head_hidden_dim=12,
        router_hidden_dim=6,
        head_dropout=0.0,
        router_dropout=0.0,
    )
    eeg = torch.randn(2, 4, 5)
    subject_ids = torch.tensor([0, 1])

    output = model(eeg, subject_ids)

    assert set(output) == {"sar", "cvr", "epr", "router_logits", "image"}
    assert output["sar"].shape == (2, 8)
    assert output["cvr"].shape == (2, 8)
    assert output["epr"].shape == (2, 8)
    assert output["router_logits"].shape == (2, 3)
