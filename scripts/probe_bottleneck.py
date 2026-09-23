"""Locate the throughput bottleneck: JPEG decode vs GPU forward."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import CLIPImageProcessor, CLIPModel  # noqa: E402

from aic_clip.features import ClipImageDataset, collect_train_items, encode_images  # noqa: E402


def main() -> None:
    root = PROJECT_ROOT / "data" / "initial" / "train"
    items, _ = collect_train_items(root)

    # 1) raw image size distribution
    sizes = []
    nbytes = []
    for item in items[:: max(1, len(items) // 300)][:300]:
        p = item.path
        nbytes.append(p.stat().st_size)
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
        except Exception:
            pass
    import statistics as st
    ws = [s[0] for s in sizes]; hs = [s[1] for s in sizes]
    print(f"sampled {len(sizes)} images")
    print(f"width  median={st.median(ws):.0f} p90={sorted(ws)[int(len(ws)*0.9)]} max={max(ws)}")
    print(f"height median={st.median(hs):.0f} p90={sorted(hs)[int(len(hs)*0.9)]} max={max(hs)}")
    print(f"filesize median={st.median(nbytes)/1024:.0f}KB p90={sorted(nbytes)[int(len(nbytes)*0.9)]/1024:.0f}KB")

    processor = CLIPImageProcessor.from_pretrained(
        PROJECT_ROOT / "models" / "openai-clip-vit-base-patch32", local_files_only=True
    )

    # 2) dataloader-only throughput (decode + preprocess, no GPU)
    for workers in (4, 8, 12):
        ds = ClipImageDataset(items[:768], processor)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers,
                        pin_memory=False, persistent_workers=workers > 0)
        t0 = time.time(); n = 0
        for pixels, labels, names in dl:
            n += pixels.shape[0]
        dt = time.time() - t0
        print(f"dataloader-only workers={workers}: {n/dt:.1f} img/s")

    # 3) GPU-only forward throughput on a fixed tensor
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    model = CLIPModel.from_pretrained(
        PROJECT_ROOT / "models" / "openai-clip-vit-base-patch32", local_files_only=True
    ).eval().cuda()
    x = torch.randn(128, 3, 224, 224, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            encode_images(model, x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            encode_images(model, x)
        torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"gpu-forward-only: {128*10/dt:.1f} img/s")


if __name__ == "__main__":
    main()
