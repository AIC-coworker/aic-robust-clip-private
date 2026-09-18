from __future__ import annotations

import torch
from torch.nn import functional as F

from aic_clip.robust import l2_normalize


def trust_sample_weights(trust: torch.Tensor, floor: float = 0.5) -> torch.Tensor:
    """Conservative re-weighting: weight = floor + (1 - floor) * trust."""
    if not 0.0 <= floor <= 1.0:
        raise ValueError("floor must be in [0, 1]")
    return floor + (1.0 - floor) * trust


def trust_anchor_weights(
    trust: torch.Tensor, mu0: float = 0.1, mu1: float = 0.5
) -> torch.Tensor:
    """Low-trust samples are anchored harder to the frozen CLIP features."""
    if mu0 < 0 or mu1 < 0:
        raise ValueError("anchor coefficients must be non-negative")
    return mu0 + mu1 * (1.0 - trust)


def cosine_anchor_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Per-sample 1 - cos(student, teacher); both inputs are projected features."""
    student = l2_normalize(student.float())
    teacher = l2_normalize(teacher.float())
    return 1.0 - (student * teacher).sum(dim=-1)


def weighted_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (scalar weighted loss, per-sample unweighted loss)."""
    if logits.shape[0] != labels.shape[0] or weights.shape[0] != labels.shape[0]:
        raise ValueError("logits, labels and weights must share the leading dimension")
    per_sample = F.cross_entropy(
        logits, labels, reduction="none", label_smoothing=label_smoothing
    )
    normalizer = weights.sum().clamp_min(1e-8)
    return (per_sample * weights).sum() / normalizer, per_sample


def normalize_weights(weights: torch.Tensor) -> torch.Tensor:
    """Scale weights so their mean is 1, keeping the effective LR comparable."""
    return weights / weights.mean().clamp_min(1e-8)


def lora_param_groups(
    vision_model: torch.nn.Module, head: torch.nn.Module, lora_lr: float, head_lr: float
) -> list[dict[str, object]]:
    """Separate optimiser groups: LoRA adapters and the classification head."""
    lora_params = [p for p in vision_model.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    if not lora_params:
        raise ValueError("No trainable LoRA parameters found")
    if not head_params:
        raise ValueError("No trainable head parameters found")
    return [
        {"params": lora_params, "lr": lora_lr, "name": "lora"},
        {"params": head_params, "lr": head_lr, "name": "head"},
    ]
