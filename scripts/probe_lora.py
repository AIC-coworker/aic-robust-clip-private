"""Probe the CLIP vision tower for LoRA targeting and measure throughput."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import torch  # noqa: E402
from transformers import CLIPImageProcessor, CLIPModel  # noqa: E402

from aic_clip.features import collect_train_items, ClipImageDataset, encode_images  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def main() -> None:
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    model_dir = PROJECT_ROOT / "models" / "openai-clip-vit-base-patch32"

    model = CLIPModel.from_pretrained(model_dir, local_files_only=True).eval().cuda()
    vision = model.vision_model
    print("vision_model class:", type(vision).__name__)
    print("num layers:", len(vision.encoder.layers))
    last = vision.encoder.layers[-1]
    print("last layer attn type:", type(last.self_attn).__name__)
    for name, module in last.self_attn.named_children():
        if isinstance(module, torch.nn.Linear):
            print(f"  attn.{name}: Linear in={module.in_features} out={module.out_features}")
    print("visual_projection:", type(model.visual_projection).__name__,
          model.visual_projection.in_features, "->", model.visual_projection.out_features)

    n_total = sum(p.numel() for p in model.parameters())
    print(f"total_params={n_total/1e6:.1f}M")

    # data throughput
    items, class_ids = collect_train_items(PROJECT_ROOT / "data" / "initial" / "train")
    print("train items:", len(items), "classes:", len(class_ids))
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    dataset = ClipImageDataset(items[:512], processor)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True)

    t0 = time.time()
    n = 0
    with torch.inference_mode():
        for pixels, labels, names in loader:
            pixels = pixels.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = encode_images(model, pixels)
            n += pixels.shape[0]
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"forward-only: {n} images in {dt:.2f}s -> {n/dt:.1f} img/s")
    print(f"estimated epoch (92933 imgs, forward only): {92933/(n/dt)/60:.2f} min")


if __name__ == "__main__":
    main()
