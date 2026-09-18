from __future__ import annotations

from pathlib import Path

import torch
from transformers import CLIPModel


def load_clip_for_finetune(model_root: str | Path) -> CLIPModel:
    """Load the official CLIP model with every parameter frozen."""
    model = CLIPModel.from_pretrained(str(model_root), local_files_only=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def vision_block_count(model: CLIPModel) -> int:
    return int(model.config.vision_config.num_hidden_layers)


def unfreeze_last_blocks(
    model: CLIPModel,
    *,
    last_n: int,
    include_projection: bool = True,
    include_post_layernorm: bool = True,
    include_position_embedding: bool = False,
) -> int:
    """Unfreeze the last ``last_n`` vision Transformer blocks.

    Everything is frozen first, then the tail blocks (and optionally the final
    layer norm, the visual projection and the position embedding) are opened.
    Returns the total number of vision blocks.
    """
    total = vision_block_count(model)
    if not 1 <= last_n <= total:
        raise ValueError(f"last_n must be in [1, {total}]")
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    layers = model.vision_model.encoder.layers
    for layer in layers[total - last_n :]:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    if include_post_layernorm:
        for parameter in model.vision_model.post_layernorm.parameters():
            parameter.requires_grad_(True)
    if include_projection:
        for parameter in model.visual_projection.parameters():
            parameter.requires_grad_(True)
    if include_position_embedding:
        for parameter in model.vision_model.embeddings.position_embedding.parameters():
            parameter.requires_grad_(True)
    return total


def last_blocks_param_groups(
    model: CLIPModel,
    head: torch.nn.Module,
    *,
    last_n: int,
    backbone_lr: float,
    head_lr: float,
    layer_decay: float,
    weight_decay: float,
) -> list[dict[str, object]]:
    """Layer-wise learning rates: the last block gets backbone_lr, earlier
    blocks are scaled by ``layer_decay`` per step away from the top, and the
    projection/layernorm form their own group. The cosine head uses head_lr."""
    if not 0.0 < layer_decay <= 1.0:
        raise ValueError("layer_decay must be in (0, 1]")
    total = vision_block_count(model)
    layers = model.vision_model.encoder.layers

    groups: list[dict[str, object]] = []
    for offset, layer in enumerate(reversed(layers[total - last_n :])):
        lr = backbone_lr * (layer_decay**offset)
        params = [p for p in layer.parameters() if p.requires_grad]
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": f"vision.block{total - 1 - offset}",
                }
            )

    tail = []
    for module in (model.vision_model.post_layernorm, model.visual_projection):
        tail.extend(p for p in module.parameters() if p.requires_grad)
    if tail:
        groups.append(
            {
                "params": tail,
                "lr": backbone_lr,
                "weight_decay": weight_decay,
                "name": "vision.tail",
            }
        )

    head_params = [p for p in head.parameters() if p.requires_grad]
    if not head_params:
        raise ValueError("No trainable head parameters found")
    groups.append(
        {
            "params": head_params,
            "lr": head_lr,
            "weight_decay": weight_decay,
            "name": "head",
        }
    )
    return groups


def trainable_parameter_count(module: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


def encode_features(
    model: CLIPModel,
    pixel_values: torch.Tensor,
    *,
    interpolate_pos_encoding: bool = False,
) -> torch.Tensor:
    """Projected, L2-normalised CLIP image features from the live vision tower.

    ``interpolate_pos_encoding`` must be enabled when the input resolution
    differs from the pretraining 224 (e.g. native 320 => 10x10 patches).
    """
    pooled = model.vision_model(
        pixel_values=pixel_values,
        interpolate_pos_encoding=interpolate_pos_encoding,
    ).pooler_output
    features = model.visual_projection(pooled)
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def backbone_state_dict(model: CLIPModel) -> dict[str, torch.Tensor]:
    """Only the trainable vision parameters, so checkpoints stay small."""
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if name in trainable
    }


def load_backbone_state_dict(
    model: CLIPModel, state: dict[str, torch.Tensor]
) -> None:
    if not state:
        raise ValueError("Empty backbone state dict")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected backbone keys: {result.unexpected_keys[:5]}")
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    missing = trainable - set(state)
    if missing:
        raise RuntimeError(f"Missing backbone keys: {sorted(missing)[:5]}")
