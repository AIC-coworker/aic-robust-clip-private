from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import CLIPImageProcessor, CLIPModel

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageItem:
    path: Path
    label: int
    class_id: str | None


def collect_train_items(root: Path) -> tuple[list[ImageItem], list[str]]:
    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    class_ids = [path.name for path in class_dirs]
    if not class_ids:
        raise ValueError(f"No class directories found under {root}")
    if len(class_ids) != len(set(class_ids)):
        raise ValueError("Duplicate class IDs detected")

    items: list[ImageItem] = []
    for label, class_dir in enumerate(class_dirs):
        paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        items.extend(ImageItem(path, label, class_dir.name) for path in paths)
    return items, class_ids


def collect_test_items(root: Path) -> list[ImageItem]:
    return [
        ImageItem(path, -1, None)
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


class ClipImageDataset(Dataset[tuple[torch.Tensor, int, str]]):
    def __init__(self, items: list[ImageItem], processor: CLIPImageProcessor) -> None:
        self.items = items
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        item = self.items[index]
        with Image.open(item.path) as opened:
            image = opened.convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return pixels, item.label, item.path.name


def encode_images(model: CLIPModel, pixel_values: torch.Tensor) -> torch.Tensor:
    pooled = model.vision_model(pixel_values=pixel_values).pooler_output
    features = model.visual_projection(pooled)
    return features / features.norm(dim=-1, keepdim=True)

