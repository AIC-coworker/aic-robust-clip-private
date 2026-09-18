"""Training-side datasets.

Two sources are supported and they are deliberately different:

* training reads the short-side-256 cached copies (``data/derived``) because raw
  JPEG decoding is the measured bottleneck, and applies random crops;
* evaluation can read either the cached copies or the original images with the
  official CLIP preprocessing, so stage-1 numbers remain comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    weight: float
    anchor_strength: float


def build_train_transform(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    crop_scale: tuple[float, float] = (0.5, 1.0),
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                224,
                scale=crop_scale,
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def build_eval_transform(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class ImageSampleDataset(Dataset[tuple[torch.Tensor, int, float, float]]):
    """Reads images from ``paths`` and returns (pixels, label, weight, anchor)."""

    def __init__(
        self,
        samples: list[Sample],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float, float]:
        sample = self.samples[index]
        with Image.open(sample.path) as opened:
            image = opened.convert("RGB")
        pixels = self.transform(image)
        return pixels, sample.label, sample.weight, sample.anchor_strength


class ClipProcessorDataset(Dataset[tuple[torch.Tensor, int, float, float]]):
    """Evaluation path that uses the official ``CLIPImageProcessor`` verbatim."""

    def __init__(self, samples: list[Sample], processor) -> None:
        self.samples = samples
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, float, float]:
        sample = self.samples[index]
        with Image.open(sample.path) as opened:
            image = opened.convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return pixels, sample.label, sample.weight, sample.anchor_strength


def resolve_resized_path(
    resized_root: Path,
    original_name: str,
    class_id: str | None = None,
) -> Path:
    """Map an original image filename onto its cached short-side copy.

    The train split is stored nested by class directory, the test split flat.
    """
    stem = Path(original_name).stem
    if class_id is None:
        return resized_root / f"{stem}.jpg"
    return resized_root / class_id / f"{stem}.jpg"
