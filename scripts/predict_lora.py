from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_test_items  # noqa: E402
from aic_clip.image_data import (  # noqa: E402
    IndexedImageDataset,
    build_eval_transform,
)
from aic_clip.paths import resolve_private_path  # noqa: E402
from aic_clip.lora_encoder import (  # noqa: E402
    attach_lora,
    encode_features,
    load_frozen_clip,
    load_lora_state_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "lora_stage2.yaml"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for _key, _value in list(config.get("paths", {}).items()):
        config["paths"][_key] = str(resolve_private_path(_value))
    if config.get("trust", {}).get("cache_path"):
        config["trust"]["cache_path"] = str(
            resolve_private_path(config["trust"]["cache_path"])
        )
    paths = config["paths"]
    lora_config = config["lora"]

    checkpoint = torch.load(
        Path(paths["checkpoint"]), map_location="cpu", weights_only=False
    )
    if checkpoint.get("stage") != "stage2-lora":
        raise ValueError(f"Unexpected checkpoint stage: {checkpoint.get('stage')}")
    class_ids = checkpoint["class_ids"]

    device = torch.device(args.device)
    model = load_frozen_clip(paths["model"])
    vision = attach_lora(
        model,
        rank=int(checkpoint["lora"]["rank"]),
        alpha=int(checkpoint["lora"]["alpha"]),
        dropout=float(checkpoint["lora"]["dropout"]),
        last_n_layers=int(checkpoint["lora"]["last_n_layers"]),
        target_modules=tuple(checkpoint["lora"]["target_modules"]),
    )
    load_lora_state_dict(vision, checkpoint["lora_state_dict"])
    model.to(device)
    vision.to(device)
    vision.eval()

    head = CosineClassifier(
        int(checkpoint["feature_dim"]),
        len(class_ids),
        float(config["model"]["initial_scale"]),
    ).to(device)
    head.load_state_dict(checkpoint["head_state_dict"])
    head.eval()

    processor = CLIPImageProcessor.from_pretrained(
        str(paths["model"]), local_files_only=True
    )
    transform = build_eval_transform(
        tuple(float(v) for v in processor.image_mean),
        tuple(float(v) for v in processor.image_std),
        int(config["model"].get("image_size", 224)),
    )
    cached_test = paths.get("test_data_cached")
    if cached_test and Path(cached_test).exists():
        test_root = Path(cached_test)
    else:
        test_root = Path(paths["test_data"])
    items = collect_test_items(test_root)
    if not items:
        raise SystemExit(f"No test images under {test_root}")
    dataset = IndexedImageDataset(items, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    predictions: list[int] = []
    with torch.inference_mode():
        for pixels, _, _ in loader:
            pixels = pixels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                features = encode_features(model, vision, pixels, use_adapter=True)
                logits = head(features).float()
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    filenames = [item.path.name for item in items]
    if len(predictions) != len(items):
        raise ValueError("Prediction and image counts differ")

    output = Path(paths["prediction"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (filename, class_ids[prediction])
            for filename, prediction in zip(filenames, predictions, strict=True)
        )

    submission = Path(paths["submission"])
    submission.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(submission, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, arcname="pred_results.csv")
    print(f"saved_prediction={output} rows={len(predictions)}")
    print(f"saved_submission={submission} member=pred_results.csv")


if __name__ == "__main__":
    main()
