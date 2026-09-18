from __future__ import annotations

import hashlib

import torch


def stratified_indices(
    labels: torch.Tensor, validation_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Class-stratified train/validation split, deterministic for a given seed.

    This is the canonical implementation shared by every training script so the
    frozen-feature ablation and the LoRA stage use an identical validation set.
    """
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    generator = torch.Generator().manual_seed(seed)
    train_parts: list[torch.Tensor] = []
    validation_parts: list[torch.Tensor] = []
    for label in labels.unique(sorted=True):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        validation_count = max(1, round(len(indices) * validation_fraction))
        validation_parts.append(indices[:validation_count])
        train_parts.append(indices[validation_count:])
    return torch.cat(train_parts), torch.cat(validation_parts)


def split_digest(train_indices: torch.Tensor, validation_indices: torch.Tensor) -> str:
    """Stable fingerprint of a split, recorded in every experiment manifest."""
    digest = hashlib.sha256()
    digest.update(train_indices.to(torch.int64).contiguous().numpy().tobytes())
    digest.update(validation_indices.to(torch.int64).contiguous().numpy().tobytes())
    return digest.hexdigest().upper()
