from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.features import (  # noqa: E402
    ClipImageDataset,
    collect_test_items,
    collect_train_items,
    encode_images,
)
from aic_clip.paths import private_path  # noqa: E402


def atomic_torch_save(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    model_path = args.model or private_path("models", "openai-clip-vit-base-patch32")
    data_root = args.data or private_path("data", "initial", args.split)
    output = args.output or private_path(
        "artifacts", "features", f"{args.split}_clip_vit_b32.pt"
    )

    os.environ.setdefault("HF_HOME", str(private_path(".cache", "huggingface")))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.backends.cudnn.benchmark = True

    if args.split == "train":
        items, class_ids = collect_train_items(data_root)
    else:
        items = collect_test_items(data_root)
        class_ids = []
    if args.limit is not None:
        items = items[: args.limit]
    if not items:
        raise SystemExit(f"No images found for split {args.split} at {data_root}")

    processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
    dataset = ClipImageDataset(items, processor)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = CLIPModel.from_pretrained(model_path, local_files_only=True).eval().to("cuda")
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    filenames: list[str] = []

    with torch.inference_mode():
        for pixels, batch_labels, batch_filenames in tqdm(loader, desc=f"Caching {args.split}"):
            pixels = pixels.to("cuda", non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch_features = encode_images(model, pixels)
            features.append(batch_features.to(dtype=torch.float16, device="cpu"))
            labels.append(batch_labels.to(dtype=torch.int64, device="cpu"))
            filenames.extend(batch_filenames)

    payload: dict[str, object] = {
        "features": torch.cat(features),
        "labels": torch.cat(labels),
        "filenames": filenames,
        "class_ids": class_ids,
        "model_id": "openai/clip-vit-base-patch32",
        "split": args.split,
    }
    atomic_torch_save(payload, output)
    print(f"saved={output}")
    print(f"samples={len(filenames)} feature_shape={tuple(payload['features'].shape)}")


if __name__ == "__main__":
    main()
