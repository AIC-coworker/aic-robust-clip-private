from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageFile
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.features import collect_test_items, collect_train_items  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _resize_one(task: tuple[str, str, int, int]) -> int:
    source, destination, short_side, quality = task
    target = Path(destination)
    if target.exists() and target.stat().st_size > 0:
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        # JPEG draft decodes large sources at a reduced scale for free.
        opened.draft("RGB", (short_side, short_side))
        image = opened.convert("RGB")
        width, height = image.size
        scale = short_side / float(min(width, height))
        if scale < 1.0:
            image = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.BICUBIC,
            )
        suffix = target.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            image.save(target, format="JPEG", quality=quality)
        else:
            image.save(target)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--short-side", type=int, default=320)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.split == "train":
        items, _ = collect_train_items(args.data)
    else:
        items = collect_test_items(args.data)
    if not items:
        raise SystemExit(f"No images under {args.data}")

    tasks: list[tuple[str, str, int, int]] = []
    for item in items:
        relative = item.path.relative_to(args.data)
        destination = args.output / relative
        tasks.append((str(item.path), str(destination), args.short_side, args.quality))

    print(f"split={args.split} images={len(tasks)} short_side={args.short_side}")
    written = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in tqdm(
            pool.map(_resize_one, tasks, chunksize=32), total=len(tasks), desc="resize"
        ):
            written += result
    total_bytes = sum(path.stat().st_size for path in args.output.rglob("*") if path.is_file())
    print(f"written={written} skipped={len(tasks) - written} total_MB={total_bytes / 1e6:.1f}")
    print(f"cache_root={args.output}")


if __name__ == "__main__":
    main()
