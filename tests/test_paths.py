from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path, resolve_private_path  # noqa: E402


def main() -> None:
    previous = os.environ.get("AIC_PRIVATE_ROOT")
    try:
        with tempfile.TemporaryDirectory() as directory:
            os.environ["AIC_PRIVATE_ROOT"] = directory
            assert private_path("data", "initial") == Path(directory).resolve() / "data" / "initial"
            assert resolve_private_path(
                "${AIC_PRIVATE_ROOT}/artifacts/checkpoint.pt"
            ) == Path(directory) / "artifacts" / "checkpoint.pt"
            for config_path in (PROJECT_ROOT / "configs").glob("*.yaml"):
                config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                for value in config.get("paths", {}).values():
                    resolved = resolve_private_path(value).resolve()
                    assert resolved.is_relative_to(Path(directory).resolve()), (
                        config_path,
                        value,
                    )
    finally:
        if previous is None:
            os.environ.pop("AIC_PRIVATE_ROOT", None)
        else:
            os.environ["AIC_PRIVATE_ROOT"] = previous
    print("path_tests_ok")


if __name__ == "__main__":
    main()
