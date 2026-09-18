from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.finetune import (  # noqa: E402
    cosine_anchor_loss,
    lora_param_groups,
    normalize_weights,
    trust_anchor_weights,
    trust_sample_weights,
    weighted_cross_entropy,
)
from aic_clip.image_data import (  # noqa: E402
    build_eval_transform,
    build_train_transform,
)
from aic_clip.splits import split_digest, stratified_indices  # noqa: E402

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def test_transforms() -> None:
    from PIL import Image

    image = Image.new("RGB", (320, 240), color=(120, 30, 200))
    for transform in (
        build_train_transform(MEAN, STD),
        build_eval_transform(MEAN, STD),
    ):
        tensor = transform(image)
        assert tensor.shape == (3, 224, 224), tensor.shape
        assert torch.isfinite(tensor).all()


def test_weight_helpers() -> None:
    trust = torch.tensor([0.0, 0.25, 0.5, 1.0])
    sample = trust_sample_weights(trust, floor=0.5)
    assert torch.allclose(sample, torch.tensor([0.5, 0.625, 0.75, 1.0]))
    assert torch.allclose(trust_sample_weights(trust, floor=0.0), trust)
    anchor = trust_anchor_weights(trust, mu0=0.1, mu1=0.5)
    assert torch.allclose(anchor, torch.tensor([0.6, 0.475, 0.35, 0.1]))
    assert torch.allclose(normalize_weights(sample).mean(), torch.tensor(1.0), atol=1e-6)


def test_losses() -> None:
    student = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    anchor = cosine_anchor_loss(student, teacher)
    assert anchor.shape == (2,)
    assert float(anchor[0]) < 1e-6
    assert abs(float(anchor[1]) - 1.0) < 1e-6

    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    labels = torch.tensor([0, 0, 1])
    weights = torch.tensor([1.0, 0.0, 1.0])
    loss, per_sample = weighted_cross_entropy(logits, labels, weights, 0.0)
    assert per_sample.shape == (3,)
    # The zero-weighted sample must not affect the loss at all.
    expected = (per_sample[0] + per_sample[2]) / 2.0
    assert abs(float(loss) - float(expected)) < 1e-6
    assert abs(float(loss) - float(per_sample[1])) > 1e-3
    assert float(loss) > 0.0


def test_param_groups() -> None:
    vision = torch.nn.Linear(4, 4)
    head = torch.nn.Linear(4, 3)
    for parameter in vision.parameters():
        parameter.requires_grad_(False)
    vision.bias.requires_grad_(True)
    groups = lora_param_groups(vision, head, lora_lr=1e-4, head_lr=1e-3)
    assert [group["name"] for group in groups] == ["lora", "head"]
    assert groups[0]["lr"] == 1e-4 and groups[1]["lr"] == 1e-3


def test_split_stability() -> None:
    labels = torch.arange(6).repeat_interleave(20)
    train_a, val_a = stratified_indices(labels, 0.1, 2026)
    train_b, val_b = stratified_indices(labels, 0.1, 2026)
    assert torch.equal(train_a, train_b) and torch.equal(val_a, val_b)
    assert len(train_a) + len(val_a) == len(labels)
    assert set(train_a.tolist()).isdisjoint(set(val_a.tolist()))
    assert split_digest(train_a, val_a) == split_digest(train_b, val_b)
    train_c, val_c = stratified_indices(labels, 0.1, 2027)
    assert split_digest(train_a, val_a) != split_digest(train_c, val_c)


def test_lora_attachment() -> None:
    model_root = PROJECT_ROOT / "models" / "openai-clip-vit-base-patch32"
    if not (model_root / "config.json").exists():
        print("   (skipped LoRA attachment: official checkpoint not present)")
        return
    from aic_clip.lora_encoder import (
        attach_lora,
        encode_features,
        load_frozen_clip,
        load_lora_state_dict,
        lora_state_dict,
        trainable_parameter_count,
    )

    model = load_frozen_clip(model_root)
    vision = attach_lora(model, rank=4, alpha=8, dropout=0.0, last_n_layers=2)
    trainable, total = trainable_parameter_count(vision)
    assert 0 < trainable < total * 0.01, (trainable, total)

    pixels = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        student = encode_features(model, vision, pixels, use_adapter=True)
        frozen = encode_features(model, vision, pixels, use_adapter=False)
        assert student.shape == frozen.shape == (2, 512)
        assert torch.allclose(student, frozen, atol=1e-5)
        state = lora_state_dict(vision)
        assert state and all("lora_" in key for key in state)
        load_lora_state_dict(vision, state)


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.manual_seed(0)
    test_transforms()
    test_weight_helpers()
    test_losses()
    test_param_groups()
    test_split_stability()
    test_lora_attachment()
    print("lora_component_tests_ok")


if __name__ == "__main__":
    main()
