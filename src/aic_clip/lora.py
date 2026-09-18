"""Minimal LoRA for CLIP attention projections.

Hand-rolled instead of peft so the injector is explicit, dependency-light and
easy to audit for the competition's reproducibility requirement.

`B` is zero-initialised, so the wrapped layer starts as an exact identity: the
model behaves like frozen CLIP until training moves it.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wraps a frozen ``nn.Linear`` and adds a low-rank update."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        update = self.dropout(inputs) @ self.lora_a.T @ self.lora_b.T
        return base_output + self.scaling * update

    def extra_repr(self) -> str:
        return f"rank={self.rank}, scaling={self.scaling:.4f}"


def inject_lora_into_attention(
    encoder_layers: nn.ModuleList,
    *,
    last_layers: int,
    target_suffixes: tuple[str, ...] = ("q_proj", "v_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    """Replace target projections inside the last ``last_layers`` blocks.

    Returns the dotted names of the wrapped modules, for logging.
    """
    if last_layers <= 0:
        return []
    total = len(encoder_layers)
    start = max(0, total - last_layers)
    wrapped: list[str] = []
    for layer_index in range(start, total):
        attention = encoder_layers[layer_index].self_attn
        for suffix in target_suffixes:
            base = getattr(attention, suffix, None)
            if base is None:
                raise AttributeError(f"layer {layer_index} has no attention.{suffix}")
            if not isinstance(base, nn.Linear):
                raise TypeError(
                    f"layer {layer_index} attention.{suffix} is {type(base).__name__}, "
                    "expected nn.Linear"
                )
            setattr(
                attention,
                suffix,
                LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout),
            )
            wrapped.append(f"layers.{layer_index}.self_attn.{suffix}")
    return wrapped


def count_trainable(module: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
