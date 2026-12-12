from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cortiva.losses import CANONICAL_LOSS_WEIGHTS, FrozenReferenceBatch, canonical_batch_loss
from cortiva.model import CORTIVAModel


class SmokeBackbone(nn.Module):
    def __init__(self, *, channels: int, bins: int, dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(channels * bins, dim)

    def forward(self, eeg: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        del subject_ids
        return self.projection(eeg.flatten(start_dim=1))


def compute_loss(
    model: CORTIVAModel,
    eeg: torch.Tensor,
    subject_ids: torch.Tensor,
    image: torch.Tensor,
    text: torch.Tensor,
    cvr_target: torch.Tensor,
    reference: FrozenReferenceBatch,
) -> torch.Tensor:
    output = model(eeg, subject_ids)
    total, _parts = canonical_batch_loss(
        sar=output["sar"],
        cvr=output["cvr"],
        epr=output["epr"],
        router_logits=output["router_logits"],
        image=image,
        text=text,
        cvr_target=cvr_target,
        reference=reference,
        logit_scales={
            "sar": model.sar_logit_scale,
            "cvr": model.cvr_logit_scale,
            "epr": model.epr_logit_scale,
            "cvr_reference": torch.tensor(math.log(1.0 / 0.07)),
        },
        loss_weights=CANONICAL_LOSS_WEIGHTS,
        relation_temperature=0.07,
        logit_temperature=0.07,
        route_temperature=1.0,
        trace_temperature=5.0,
    )
    return total


def main() -> int:
    torch.manual_seed(2028)
    batch = 8
    channels = 6
    bins = 10
    dim = 16
    model = CORTIVAModel(
        sar_backbone=SmokeBackbone(channels=channels, bins=bins, dim=dim),
        epr_backbone=SmokeBackbone(channels=channels, bins=bins, dim=dim),
        dim=dim,
        head_hidden_dim=24,
        router_hidden_dim=12,
        head_dropout=0.0,
        router_dropout=0.0,
    )
    eeg = torch.randn(batch, channels, bins)
    subject_ids = torch.arange(batch) % 2
    image = torch.randn(batch, dim)
    text = torch.randn(batch, dim)
    cvr_target = torch.randn(batch, dim)
    reference = FrozenReferenceBatch(
        sar_eeg=torch.randn(batch, dim),
        sar_image=torch.randn(batch, dim),
        cvr_eeg=torch.randn(batch, dim),
        epr_eeg_members=(torch.randn(batch, dim), torch.randn(batch, dim), torch.randn(batch, dim)),
        epr_image_members=(torch.randn(batch, dim), torch.randn(batch, dim), torch.randn(batch, dim)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999))
    tracked = next(model.parameters())
    before_parameter = tracked.detach().clone()
    loss_before = compute_loss(model, eeg, subject_ids, image, text, cvr_target, reference)
    optimizer.zero_grad(set_to_none=True)
    loss_before.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    with torch.no_grad():
        loss_after = compute_loss(model, eeg, subject_ids, image, text, cvr_target, reference)

    payload = {
        "status": "pass",
        "loss_before": float(loss_before.detach()),
        "loss_after": float(loss_after.detach()),
        "trainable_parameter_changed": bool(not torch.equal(before_parameter, tracked.detach())),
        "active_loss_count": len(CANONICAL_LOSS_WEIGHTS),
        "scope": (
            "Synthetic one-step optimization of the active loss surface using generated reference targets."
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
