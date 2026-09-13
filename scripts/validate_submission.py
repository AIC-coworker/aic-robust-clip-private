from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()

    test_root = args.test or private_path("data", "initial", "test")

    expected = {path.name for path in test_root.iterdir() if path.is_file()}
    seen: set[str] = set()
    errors: list[str] = []

    with args.csv_path.open("r", encoding="utf-8", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if len(row) != 2:
                errors.append(f"line {line_number}: expected 2 columns, got {len(row)}")
                continue
            filename, class_id = (value.strip() for value in row)
            if filename not in expected:
                errors.append(f"line {line_number}: unknown test filename {filename!r}")
            if filename in seen:
                errors.append(f"line {line_number}: duplicate filename {filename!r}")
            if len(class_id) != 4 or not class_id.isdigit():
                errors.append(f"line {line_number}: invalid class id {class_id!r}")
            seen.add(filename)

    missing = expected - seen
    if missing:
        errors.append(f"missing {len(missing)} test images")
    if len(seen) != len(expected):
        errors.append(f"row count mismatch: got {len(seen)}, expected {len(expected)}")

    if errors:
        for error in errors[:50]:
            print(error)
        raise SystemExit(f"submission validation failed with {len(errors)} errors")

    print(f"submission_ok rows={len(seen)} file={args.csv_path}")


if __name__ == "__main__":
    main()
