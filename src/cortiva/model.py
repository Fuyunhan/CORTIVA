from __future__ import annotations

import math
from typing import TypedDict

import torch
from torch import nn


class CORTIVAOutput(TypedDict):
    sar: torch.Tensor
    cvr: torch.Tensor
    epr: torch.Tensor
    router_logits: torch.Tensor
    image: torch.Tensor


class ResidualProjectionHead(nn.Module):
    """Zero-initialized residual projection for an auxiliary route."""

    def __init__(self, *, dim: int = 1024, hidden_dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        final = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            final,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.net(values)


class ImageProjection(nn.Module):
    """Trainable image projection used by the SAR target space."""

    def __init__(self, *, embedding_dim: int = 1024, projection_dim: int = 1024) -> None:
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(0.1)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        projected = self.projection(values)
        residual = self.dropout(self.fc(self.gelu(projected)))
        return self.layer_norm(projected + residual)


class TeacherTraceRouter(nn.Module):
    """Three-way query router initialized to the 0.55/0.25/0.20 route prior."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        hidden_dim: int = 512,
        dropout: float = 0.05,
        input_mode: str = "concat",
    ) -> None:
        super().__init__()
        if input_mode not in {"concat", "concat_confidence"}:
            raise ValueError("input_mode must be 'concat' or 'concat_confidence'")
        self.input_mode = input_mode
        input_dim = dim * 3 + (3 if input_mode == "concat_confidence" else 0)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        final = self.net[-1]
        if not isinstance(final, nn.Linear):
            raise TypeError("router final layer must be linear")
        nn.init.zeros_(final.weight)
        with torch.no_grad():
            final.bias.copy_(torch.tensor([0.55, 0.25, 0.20], dtype=final.bias.dtype).log())

    def forward(
        self,
        sar: torch.Tensor,
        cvr: torch.Tensor,
        epr: torch.Tensor,
        confidence_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sar.shape != cvr.shape or sar.shape != epr.shape:
            raise ValueError(
                f"route embeddings must have identical shapes, got {sar.shape}, {cvr.shape}, {epr.shape}"
            )
        inputs = [sar, cvr, epr]
        if self.input_mode == "concat_confidence":
            expected = (sar.shape[0], 3)
            if confidence_features is None or confidence_features.shape != expected:
                shape = None if confidence_features is None else tuple(confidence_features.shape)
                raise ValueError(f"confidence_features must have shape {expected}, got {shape}")
            inputs.append(confidence_features)
        return self.net(torch.cat(inputs, dim=1))


class CORTIVAModel(nn.Module):
    """Three-route CORTIVA model combining SAR, CVR, and EPR projections."""

    def __init__(
        self,
        *,
        sar_backbone: nn.Module,
        epr_backbone: nn.Module,
        image_projector: nn.Module | None = None,
        dim: int = 1024,
        head_hidden_dim: int = 1024,
        router_hidden_dim: int = 512,
        head_dropout: float = 0.1,
        router_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.sar_backbone = sar_backbone
        self.epr_backbone = epr_backbone
        self.image_projector = image_projector or ImageProjection(
            embedding_dim=dim,
            projection_dim=dim,
        )
        self.cvr_head = ResidualProjectionHead(
            dim=dim,
            hidden_dim=head_hidden_dim,
            dropout=head_dropout,
        )
        self.epr_head = ResidualProjectionHead(
            dim=dim,
            hidden_dim=head_hidden_dim,
            dropout=head_dropout,
        )
        self.router = TeacherTraceRouter(
            dim=dim,
            hidden_dim=router_hidden_dim,
            dropout=router_dropout,
        )
        initial_scale = math.log(1.0 / 0.07)
        self.sar_logit_scale = nn.Parameter(torch.ones(()) * initial_scale)
        self.cvr_logit_scale = nn.Parameter(torch.ones(()) * initial_scale)
        self.epr_logit_scale = nn.Parameter(torch.ones(()) * initial_scale)

    def forward(
        self,
        eeg: torch.Tensor,
        subject_ids: torch.Tensor,
        image_features: torch.Tensor | None = None,
    ) -> CORTIVAOutput:
        sar = self.sar_backbone(eeg, subject_ids)
        cvr = self.cvr_head(sar)
        epr = self.epr_head(self.epr_backbone(eeg, subject_ids))
        router_logits = self.router(sar, cvr, epr)
        image = self.image_projector(image_features) if image_features is not None else sar.new_empty((0, sar.shape[-1]))
        return {
            "sar": sar,
            "cvr": cvr,
            "epr": epr,
            "router_logits": router_logits,
            "image": image,
        }
