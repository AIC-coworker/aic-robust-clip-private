from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_paths(root: Path) -> list[Path]:
    return [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode every image with Pillow. This can take several minutes.",
    )
    args = parser.parse_args()

    train_root = args.train or private_path("data", "initial", "train")
    test_root = args.test or private_path("data", "initial", "test")

    class_dirs = sorted(path for path in train_root.iterdir() if path.is_dir())
    class_counts = {path.name: len(image_paths(path)) for path in class_dirs}
    test_images = image_paths(test_root)

    print(f"classes={len(class_dirs)}")
    print(f"train_images={sum(class_counts.values())}")
    print(f"test_images={len(test_images)}")
    if class_counts:
        smallest = min(class_counts.items(), key=lambda item: item[1])
        largest = max(class_counts.items(), key=lambda item: item[1])
        print(f"smallest_class={smallest[0]}:{smallest[1]}")
        print(f"largest_class={largest[0]}:{largest[1]}")
        print(f"class_ids_valid={all(len(name) == 4 and name.isdigit() for name in class_counts)}")

    all_images = [path for directory in class_dirs for path in image_paths(directory)] + test_images
    extensions = Counter(path.suffix.lower() for path in all_images)
    print(f"extensions={dict(sorted(extensions.items()))}")

    if args.verify_images:
        failures: list[tuple[str, str]] = []
        for path in tqdm(all_images, desc="Verifying images"):
            try:
                with Image.open(path) as image:
                    image.load()
            except Exception as error:  # keep scanning to produce a complete report
                failures.append((str(path), repr(error)))
        print(f"decode_failures={len(failures)}")
        for path, error in failures[:20]:
            print(f"failure={path}\t{error}")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
