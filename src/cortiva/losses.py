from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

CANONICAL_LOSS_WEIGHTS: dict[str, float] = {
    "sar_contrastive": 0.20,
    "image_text": 0.03,
    "sar_keep": 0.08,
    "sar_relation": 0.03,
    "sar_logit": 0.03,
    "image_keep": 0.02,
    "cvr_contrastive": 0.18,
    "cvr_feature": 0.05,
    "cvr_relation": 0.04,
    "epr_contrastive": 0.18,
    "epr_feature": 0.05,
    "epr_relation": 0.04,
    "epr_logit": 0.04,
    "routed_ce": 0.05,
    "router_trace": 0.04,
}


@dataclass(frozen=True)
class FrozenReferenceBatch:
    """Frozen reference features and logits for multi-route training."""

    sar_eeg: torch.Tensor
    sar_image: torch.Tensor
    cvr_eeg: torch.Tensor
    epr_eeg_members: tuple[torch.Tensor, ...]
    epr_image_members: tuple[torch.Tensor, ...]


def normalize(values: torch.Tensor) -> torch.Tensor:
    return values / (values.norm(dim=1, keepdim=True) + 1e-12)


def contrastive_loss(prediction: torch.Tensor, target: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    logits = logit_scale.exp().clamp(max=100.0) * normalize(prediction) @ normalize(target).t()
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        nn.functional.cross_entropy(logits, labels)
        + nn.functional.cross_entropy(logits.t(), labels)
    )


def relational_kl_loss(student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        return torch.zeros((), device=student.device)
    student_logits = normalize(student) @ normalize(student).t()
    teacher_logits = normalize(teacher) @ normalize(teacher).t()
    return nn.functional.kl_div(
        nn.functional.log_softmax(student_logits / temperature, dim=1),
        nn.functional.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature**2)


def mean_normalized(tensors: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
    if not tensors:
        raise ValueError("cannot average an empty teacher ensemble")
    return normalize(torch.stack([normalize(tensor) for tensor in tensors], dim=0).mean(dim=0))


def ensemble_logit_kl_loss(
    student: torch.Tensor,
    teacher_eeg_members: tuple[torch.Tensor, ...],
    teacher_image_members: tuple[torch.Tensor, ...],
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        return torch.zeros((), device=student.device)
    if not teacher_eeg_members or len(teacher_eeg_members) != len(teacher_image_members):
        raise ValueError("teacher EEG/image ensemble lengths must match and be nonzero")
    student_norm = normalize(student)
    student_probs = None
    teacher_probs = None
    for teacher_eeg, teacher_image in zip(teacher_eeg_members, teacher_image_members, strict=True):
        student_logits = student_norm @ normalize(teacher_image).t()
        teacher_logits = normalize(teacher_eeg) @ normalize(teacher_image).t()
        current_student = nn.functional.softmax(student_logits / temperature, dim=1)
        current_teacher = nn.functional.softmax(teacher_logits / temperature, dim=1)
        student_probs = current_student if student_probs is None else student_probs + current_student
        teacher_probs = current_teacher if teacher_probs is None else teacher_probs + current_teacher
    if student_probs is None or teacher_probs is None:
        raise RuntimeError("teacher ensemble accumulation failed")
    count = float(len(teacher_eeg_members))
    student_log_probs = (student_probs / count).clamp_min(1e-12).log()
    return nn.functional.kl_div(
        student_log_probs,
        teacher_probs / count,
        reduction="batchmean",
    ) * (temperature**2)


def symmetric_ce_from_logits(logits: torch.Tensor) -> torch.Tensor:
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        nn.functional.cross_entropy(logits, labels)
        + nn.functional.cross_entropy(logits.t(), labels)
    )


def confidence_trace_targets(
    logits_by_route: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("trace temperature must be positive")
    margins: list[torch.Tensor] = []
    for logits in logits_by_route:
        if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
            raise ValueError(f"teacher route logits must be square, got {logits.shape}")
        diagonal = torch.diagonal(logits)
        eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        largest_wrong = logits.masked_fill(eye, -1e9).max(dim=1).values
        margins.append(diagonal - largest_wrong)
    return nn.functional.softmax(torch.stack(margins, dim=1) / temperature, dim=1)


def router_trace_loss(router_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * nn.functional.log_softmax(router_logits, dim=1)).sum(dim=1).mean()


def _require_loss_weights(loss_weights: Mapping[str, float]) -> None:
    missing = sorted(set(CANONICAL_LOSS_WEIGHTS) - set(loss_weights))
    if missing:
        raise ValueError(f"missing canonical loss weights: {missing}")


def canonical_batch_loss(
    *,
    sar: torch.Tensor,
    cvr: torch.Tensor,
    epr: torch.Tensor,
    router_logits: torch.Tensor,
    image: torch.Tensor,
    text: torch.Tensor,
    cvr_target: torch.Tensor,
    reference: FrozenReferenceBatch,
    logit_scales: Mapping[str, torch.Tensor],
    loss_weights: Mapping[str, float],
    relation_temperature: float,
    logit_temperature: float,
    route_temperature: float,
    trace_temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the multi-route CORTIVA training loss from fixed reference targets."""

    _require_loss_weights(loss_weights)
    required_scales = {"sar", "cvr", "epr", "cvr_reference"}
    missing_scales = sorted(required_scales - set(logit_scales))
    if missing_scales:
        raise ValueError(f"missing logit scales: {missing_scales}")
    if route_temperature <= 0:
        raise ValueError("route temperature must be positive")
    if len(reference.epr_eeg_members) != len(reference.epr_image_members):
        raise ValueError("EPR reference EEG/image ensemble lengths must match")

    epr_reference_eeg = mean_normalized(reference.epr_eeg_members)
    epr_image = mean_normalized(reference.epr_image_members)
    sar_logits = logit_scales["sar"].exp().clamp(max=100.0) * normalize(sar) @ normalize(image).t()
    cvr_logits = logit_scales["cvr"].exp().clamp(max=100.0) * normalize(cvr) @ normalize(cvr_target).t()
    epr_logits = logit_scales["epr"].exp().clamp(max=100.0) * normalize(epr) @ normalize(epr_image).t()
    route_weights = nn.functional.softmax(router_logits / route_temperature, dim=1)
    routed_logits = (
        route_weights[:, 0:1] * sar_logits
        + route_weights[:, 1:2] * cvr_logits
        + route_weights[:, 2:3] * epr_logits
    )

    sar_reference_logits = 100.0 * normalize(reference.sar_eeg) @ normalize(reference.sar_image).t()
    cvr_reference_logits = (
        logit_scales["cvr_reference"].exp().clamp(max=100.0)
        * normalize(reference.cvr_eeg)
        @ normalize(cvr_target).t()
    )
    epr_reference_logits = 100.0 * normalize(epr_reference_eeg) @ normalize(epr_image).t()
    trace_targets = confidence_trace_targets(
        (sar_reference_logits, cvr_reference_logits, epr_reference_logits),
        temperature=trace_temperature,
    )

    losses: dict[str, torch.Tensor] = {
        "sar_contrastive": contrastive_loss(sar, image, logit_scales["sar"]),
        "image_text": contrastive_loss(image, text, logit_scales["sar"]),
        "sar_keep": 1.0
        - nn.functional.cosine_similarity(normalize(sar), normalize(reference.sar_eeg), dim=1).mean(),
        "sar_relation": relational_kl_loss(sar, reference.sar_eeg, relation_temperature),
        "image_keep": 1.0
        - nn.functional.cosine_similarity(normalize(image), normalize(reference.sar_image), dim=1).mean(),
        "cvr_contrastive": contrastive_loss(cvr, cvr_target, logit_scales["cvr"]),
        "cvr_feature": 1.0
        - nn.functional.cosine_similarity(normalize(cvr), normalize(cvr_target), dim=1).mean(),
        "cvr_relation": relational_kl_loss(cvr, cvr_target, relation_temperature),
        "epr_contrastive": contrastive_loss(epr, epr_image, logit_scales["epr"]),
        "epr_feature": 1.0
        - nn.functional.cosine_similarity(normalize(epr), normalize(epr_reference_eeg), dim=1).mean(),
        "epr_relation": relational_kl_loss(epr, epr_reference_eeg, relation_temperature),
        "epr_logit": ensemble_logit_kl_loss(
            epr,
            reference.epr_eeg_members,
            reference.epr_image_members,
            logit_temperature,
        ),
        "routed_ce": symmetric_ce_from_logits(routed_logits),
        "router_trace": router_trace_loss(router_logits, trace_targets),
    }
    if logit_temperature <= 0:
        losses["sar_logit"] = torch.zeros((), device=sar.device)
    else:
        student_logits = normalize(sar) @ normalize(reference.sar_image).t()
        reference_logits = normalize(reference.sar_eeg) @ normalize(reference.sar_image).t()
        losses["sar_logit"] = nn.functional.kl_div(
            nn.functional.log_softmax(student_logits / logit_temperature, dim=1),
            nn.functional.softmax(reference_logits / logit_temperature, dim=1),
            reduction="batchmean",
        ) * (logit_temperature**2)

    total = sum(float(loss_weights[name]) * losses[name] for name in CANONICAL_LOSS_WEIGHTS)
    parts = {f"{name}_loss": float(value.detach().cpu()) for name, value in losses.items()}
    parts.update(
        {
            "router_sar_mean": float(route_weights[:, 0].mean().detach().cpu()),
            "router_cvr_mean": float(route_weights[:, 1].mean().detach().cpu()),
            "router_epr_mean": float(route_weights[:, 2].mean().detach().cpu()),
            "total_loss": float(total.detach().cpu()),
        }
    )
    return total, parts
