from __future__ import annotations

import torch

from cortiva.losses import (
    CANONICAL_LOSS_WEIGHTS,
    FrozenReferenceBatch,
    canonical_batch_loss,
    contrastive_loss,
    mean_normalized,
    normalize,
    relational_kl_loss,
)


def test_normalize_produces_unit_rows() -> None:
    values = torch.randn(6, 8)
    normalized = normalize(values)

    torch.testing.assert_close(normalized.norm(dim=1), torch.ones(6))


def test_aligned_contrastive_loss_is_lower_than_permuted_targets() -> None:
    values = torch.eye(6)
    scale = torch.tensor(3.0)

    aligned = contrastive_loss(values, values, scale)
    permuted = contrastive_loss(values, values.roll(1, dims=0), scale)

    assert aligned < permuted


def test_relational_kl_is_zero_for_identical_geometry() -> None:
    values = torch.randn(5, 8)

    loss = relational_kl_loss(values, values, temperature=0.07)

    assert float(loss) < 1e-6


def test_mean_normalized_rejects_empty_ensemble() -> None:
    try:
        mean_normalized([])
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty reference ensemble should fail")


def test_canonical_batch_loss_is_finite_and_backpropagates() -> None:
    torch.manual_seed(2028)
    batch = 6
    dim = 8
    sar = torch.randn(batch, dim, requires_grad=True)
    cvr = torch.randn(batch, dim, requires_grad=True)
    epr = torch.randn(batch, dim, requires_grad=True)
    router_logits = torch.randn(batch, 3, requires_grad=True)
    image = torch.randn(batch, dim, requires_grad=True)
    text = torch.randn(batch, dim)
    cvr_target = torch.randn(batch, dim)
    reference = FrozenReferenceBatch(
        sar_eeg=torch.randn(batch, dim),
        sar_image=torch.randn(batch, dim),
        cvr_eeg=torch.randn(batch, dim),
        epr_eeg_members=(torch.randn(batch, dim), torch.randn(batch, dim)),
        epr_image_members=(torch.randn(batch, dim), torch.randn(batch, dim)),
    )
    logit_scales = {
        "sar": torch.tensor(2.0, requires_grad=True),
        "cvr": torch.tensor(2.0, requires_grad=True),
        "epr": torch.tensor(2.0, requires_grad=True),
        "cvr_reference": torch.tensor(2.0),
    }

    total, parts = canonical_batch_loss(
        sar=sar,
        cvr=cvr,
        epr=epr,
        router_logits=router_logits,
        image=image,
        text=text,
        cvr_target=cvr_target,
        reference=reference,
        logit_scales=logit_scales,
        loss_weights=CANONICAL_LOSS_WEIGHTS,
        relation_temperature=0.07,
        logit_temperature=0.07,
        route_temperature=1.0,
        trace_temperature=5.0,
    )
    total.backward()

    assert torch.isfinite(total)
    assert parts["total_loss"] == float(total.detach())
    assert sar.grad is not None and torch.isfinite(sar.grad).all()
    assert cvr.grad is not None and torch.isfinite(cvr.grad).all()
    assert epr.grad is not None and torch.isfinite(epr.grad).all()
    assert router_logits.grad is not None and torch.isfinite(router_logits.grad).all()
    assert image.grad is not None and torch.isfinite(image.grad).all()
