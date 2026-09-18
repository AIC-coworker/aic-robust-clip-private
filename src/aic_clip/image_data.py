from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# The competition note says a few files may be truncated on disk but remain
# readable by Pillow. Tolerate them instead of crashing a long training run.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def build_eval_transform(
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    image_size: int = 224,
) -> transforms.Compose:
    """Deterministic transform matching CLIPImageProcessor preprocessing."""
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(image_mean, image_std),
        ]
    )


def build_train_transform(
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    image_size: int = 224,
    scale_min: float = 0.5,
    scale_max: float = 1.0,
    horizontal_flip: float = 0.5,
) -> transforms.Compose:
    """Random-resized-crop + flip augmentation for robust fine-tuning."""
    if not 0.0 < scale_min <= scale_max <= 1.0:
        raise ValueError("Require 0 < scale_min <= scale_max <= 1")
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(scale_min, scale_max),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(horizontal_flip),
            transforms.ToTensor(),
            transforms.Normalize(image_mean, image_std),
        ]
    )


class IndexedImageDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Image dataset returning (pixels, label, original_dataset_index).

    ``indices`` selects a subset of ``items`` while still reporting the position
    inside the full item list, so per-sample weights (e.g. trust) can be looked
    up without rebuilding an index map.

    ``draft_size`` enables Pillow's JPEG draft mode, which decodes large source
    images at a reduced scale. Source images here are up to 2448 px, and this is
    the single largest I/O cost of the training loop.
    """

    def __init__(
        self,
        items: list,
        transform: transforms.Compose,
        indices: torch.Tensor | None = None,
        draft_size: int | None = None,
    ) -> None:
        self.items = items
        self.transform = transform
        self.draft_size = draft_size
        if indices is None:
            self.indices = list(range(len(items)))
        else:
            self.indices = [int(index) for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int, int]:
        dataset_index = self.indices[position]
        item = self.items[dataset_index]
        with Image.open(item.path) as opened:
            if self.draft_size is not None:
                opened.draft("RGB", (self.draft_size, self.draft_size))
            image = opened.convert("RGB")
        return self.transform(image), int(item.label), dataset_index
