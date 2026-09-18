"""One-off preprocessing: cache short-side-256 JPEG copies of the official images.

Why: the raw images average 640x533 / 95 KB, so JPEG decoding dominates epoch
time (measured ~100 img/s vs ~1990 img/s for the GPU forward). Training reads a
small cached copy instead; evaluation and the frozen teacher keep using the
original images and the official CLIP preprocessing, so stage-1 numbers stay
comparable.

Reproducible and idempotent: existing outputs are skipped, and a manifest with
the source/target counts and a digest of the resize parameters is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.features import IMAGE_EXTENSIONS  # noqa: E402

SHORT_SIDE = 256
JPEG_QUALITY = 92


def _resize_one(job: tuple[str, str]) -> tuple[str, bool, str]:
    source, target = job
    source_path = Path(source)
    target_path = Path(target)
    if target_path.exists() and target_path.stat().st_size > 0:
        return source, True, "skipped"
    try:
        with Image.open(source_path) as opened:
            image = opened.convert("RGB")
            width, height = image.size
            if width <= 0 or height <= 0:
                return source, False, "degenerate size"
            scale = SHORT_SIDE / min(width, height)
            new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resized = image.resize(new_size, Image.BICUBIC)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = target_path.with_suffix(target_path.suffix + ".tmp")
            resized.save(temporary, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            temporary.replace(target_path)
        return source, True, "ok"
    except Exception as error:  # noqa: BLE001 - report, do not abort the batch
        return source, False, f"{type(error).__name__}: {error}"


def _collect_jobs(source_root: Path, target_root: Path, nested: bool) -> list[tuple[str, str]]:
    jobs: list[tuple[str, str]] = []
    if nested:
        for class_dir in sorted(p for p in source_root.iterdir() if p.is_dir()):
            for path in sorted(p for p in class_dir.iterdir() if p.is_file()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    jobs.append(
                        (str(path), str(target_root / class_dir.name / f"{path.stem}.jpg"))
                    )
    else:
        for path in sorted(p for p in source_root.iterdir() if p.is_file()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                jobs.append((str(path), str(target_root / f"{path.stem}.jpg")))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    source_root = PROJECT_ROOT / "data" / "initial" / args.split
    target_root = PROJECT_ROOT / "data" / "derived" / f"{args.split}_s{SHORT_SIDE}"
    if not source_root.is_dir():
        raise SystemExit(f"missing source dir: {source_root}")

    jobs = _collect_jobs(source_root, target_root, nested=args.split == "train")
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if not jobs:
        raise SystemExit("no images found")

    failures: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source, ok, note in pool.map(_resize_one, jobs, chunksize=64):
            done += 1
            if not ok:
                failures.append(f"{source}\t{note}")
            if done % 5000 == 0:
                print(f"  progress {done}/{len(jobs)} failures={len(failures)}", flush=True)

    manifest = {
        "split": args.split,
        "source_root": str(source_root),
        "target_root": str(target_root),
        "short_side": SHORT_SIDE,
        "jpeg_quality": JPEG_QUALITY,
        "requested": len(jobs),
        "processed": done,
        "failed": len(failures),
        "param_digest": hashlib.sha256(
            json.dumps([SHORT_SIDE, JPEG_QUALITY, "BICUBIC", "RGB"]).encode()
        ).hexdigest(),
    }
    manifest_path = target_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        failure_path = target_root / "failures.txt"
        failure_path.write_text("\n".join(failures), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
