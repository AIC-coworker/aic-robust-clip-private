from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path  # noqa: E402


def first_image(root: Path) -> Path:
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            return path
    raise FileNotFoundError(f"No image found below {root}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()

    model_path = args.model or private_path("models", "openai-clip-vit-base-patch32")
    train_root = args.train or private_path("data", "initial", "train")

    os.environ.setdefault("HF_HOME", str(private_path(".cache", "huggingface")))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    sample_path = first_image(train_root)
    with Image.open(sample_path) as opened:
        image = opened.convert("RGB")

    processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
    model = CLIPModel.from_pretrained(model_path, local_files_only=True)
    model.eval().to("cuda")
    pixel_values = processor(images=image, return_tensors="pt")["pixel_values"].to("cuda")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pooled = model.vision_model(pixel_values=pixel_values).pooler_output
        features = model.visual_projection(pooled)
        features = features / features.norm(dim=-1, keepdim=True)
    torch.cuda.synchronize()

    print(f"sample={sample_path}")
    print(f"image_size={image.size}")
    print(f"features_shape={tuple(features.shape)}")
    print(f"features_device={features.device}")
    print(f"features_finite={bool(torch.isfinite(features).all())}")
    print(f"feature_norm={float(features.float().norm()):.6f}")
    print(f"elapsed_ms={(time.perf_counter() - started) * 1000:.2f}")
    print(f"peak_vram_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}")


if __name__ == "__main__":
    main()
