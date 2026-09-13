from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class CosineClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        initial_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if initial_scale <= 0:
            raise ValueError("initial_scale must be positive")
        self.weight = nn.Parameter(torch.empty(num_classes, feature_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(initial_scale)))
        nn.init.normal_(self.weight, std=0.02)

    def reset_from_prototypes(self, prototypes: torch.Tensor) -> None:
        if prototypes.ndim != 3:
            raise ValueError("Expected prototypes with shape [classes, prototypes, dim]")
        initial_weight = F.normalize(prototypes.float().mean(dim=1), dim=-1)
        if initial_weight.shape != self.weight.shape:
            raise ValueError(
                f"Prototype shape {tuple(initial_weight.shape)} does not match "
                f"classifier shape {tuple(self.weight.shape)}"
            )
        with torch.no_grad():
            self.weight.copy_(initial_weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features.float(), dim=-1)
        weight = F.normalize(self.weight, dim=-1)
        scale = self.log_scale.exp().clamp(max=100.0)
        return scale * features @ weight.T
