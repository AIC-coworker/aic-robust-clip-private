from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import CLIPModel


def load_frozen_clip(model_root: str | Path) -> CLIPModel:
    """Load the official CLIP model with every parameter frozen."""
    model = CLIPModel.from_pretrained(str(model_root), local_files_only=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def vision_layer_count(model: CLIPModel) -> int:
    return int(model.config.vision_config.num_hidden_layers)


def attach_lora(
    model: CLIPModel,
    *,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    last_n_layers: int = 2,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
) -> torch.nn.Module:
    """Wrap the CLIP vision tower with LoRA adapters on the last N layers."""
    total_layers = vision_layer_count(model)
    if not 1 <= last_n_layers <= total_layers:
        raise ValueError(f"last_n_layers must be in [1, {total_layers}]")
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=list(target_modules),
        layers_to_transform=list(range(total_layers - last_n_layers, total_layers)),
        layers_pattern="layers",
    )
    peft_vision = get_peft_model(model.vision_model, config)
    _assert_lora_attached(peft_vision, last_n_layers, target_modules)
    return peft_vision


def _assert_lora_attached(
    peft_vision: torch.nn.Module, last_n_layers: int, target_modules: tuple[str, ...]
) -> None:
    attached = {
        name.split(".lora_")[0]
        for name, _ in peft_vision.named_modules()
        if ".lora_A" in name
    }
    expected = last_n_layers * len(target_modules)
    if len(attached) != expected:
        raise RuntimeError(
            f"Expected {expected} LoRA adapters, found {len(attached)}: {sorted(attached)}"
        )


def trainable_parameter_count(module: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


def encode_features(
    model: CLIPModel,
    vision: torch.nn.Module,
    pixel_values: torch.Tensor,
    *,
    use_adapter: bool = True,
) -> torch.Tensor:
    """Projected, L2-normalised CLIP image features.

    With ``use_adapter=False`` the LoRA adapters are disabled, which reproduces
    the frozen CLIP encoder and provides the anchor target for the same input.
    """
    if pixel_values.ndim != 4:
        raise ValueError("pixel_values must have shape [batch, 3, H, W]")
    if use_adapter:
        pooled = vision(pixel_values=pixel_values).pooler_output
    else:
        with vision.disable_adapter():
            pooled = vision(pixel_values=pixel_values).pooler_output
    features = model.visual_projection(pooled)
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def lora_state_dict(vision: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extract only the adapter weights so checkpoints stay a few hundred KB."""
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in vision.state_dict().items()
        if "lora_" in name
    }


def load_lora_state_dict(
    vision: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    if not state:
        raise ValueError("Empty LoRA state dict")
    result = vision.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected LoRA keys: {result.unexpected_keys[:5]}")
