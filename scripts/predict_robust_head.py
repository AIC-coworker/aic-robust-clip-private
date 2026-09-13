from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.paths import resolve_private_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "robust_head.yaml",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    paths = config["paths"]
    feature_payload = torch.load(
        resolve_private_path(paths["test_features"]),
        map_location="cpu",
        weights_only=False,
    )
    checkpoint = torch.load(
        resolve_private_path(paths["checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    features = feature_payload["features"]
    filenames = feature_payload["filenames"]
    class_ids = checkpoint["class_ids"]
    if len(features) != len(filenames):
        raise ValueError("Feature and filename counts differ")

    device = torch.device(args.device)
    model = CosineClassifier(
        int(checkpoint["feature_dim"]),
        len(class_ids),
        float(config["model"]["initial_scale"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    predictions: list[int] = []
    loader = DataLoader(
        TensorDataset(features), batch_size=args.batch_size, shuffle=False
    )
    with torch.inference_mode():
        for (batch_features,) in loader:
            logits = model(batch_features.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    output = resolve_private_path(paths["prediction"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (filename, class_ids[prediction])
            for filename, prediction in zip(filenames, predictions, strict=True)
        )

    submission = resolve_private_path(paths["submission"])
    submission.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(submission, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, arcname="pred_results.csv")
    print(f"saved_prediction={output} rows={len(predictions)}")
    print(f"saved_submission={submission} member=pred_results.csv")


if __name__ == "__main__":
    main()
