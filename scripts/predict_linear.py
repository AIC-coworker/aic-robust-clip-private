from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    features_path = args.features or private_path(
        "artifacts", "features", "test_clip_vit_b32.pt"
    )
    checkpoint_path = args.checkpoint or private_path(
        "artifacts", "checkpoints", "linear_head.pt"
    )
    output_path = args.output or private_path(
        "artifacts", "predictions", "pred_results.csv"
    )

    feature_payload = torch.load(features_path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    features = feature_payload["features"]
    filenames = feature_payload["filenames"]
    class_ids = checkpoint["class_ids"]
    if len(features) != len(filenames):
        raise ValueError("Feature and filename counts differ")

    device = torch.device("cuda")
    model = nn.Linear(checkpoint["feature_dim"], len(class_ids)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    predictions: list[int] = []
    loader = DataLoader(TensorDataset(features), batch_size=args.batch_size, shuffle=False)
    with torch.inference_mode():
        for (batch_features,) in loader:
            logits = model(batch_features.to(device=device, dtype=torch.float32))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows((filename, class_ids[prediction]) for filename, prediction in zip(filenames, predictions, strict=True))
    print(f"saved={output_path} rows={len(predictions)}")


if __name__ == "__main__":
    main()
