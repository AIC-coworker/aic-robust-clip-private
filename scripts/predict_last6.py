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

from aic_clip.backbone import (  # noqa: E402
    encode_features,
    load_clip_for_finetune,
    load_backbone_state_dict,
    unfreeze_last_blocks,
)
from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_test_items  # noqa: E402
from aic_clip.image_data import (  # noqa: E402
    IndexedImageDataset,
    build_eval_transform,
)
from aic_clip.paths import resolve_private_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "last6_320.yaml"
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prediction", type=Path, default=None)
    parser.add_argument("--submission", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument(
        "--views",
        default=None,
        help="comma-separated sizes for multi-view TTA, e.g. 320,352,384",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key, value in list(config.get("paths", {}).items()):
        config["paths"][key] = str(resolve_private_path(value))
    paths = config["paths"]

    checkpoint_path = args.checkpoint or Path(paths["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("stage") != "last6-finetune":
        raise ValueError(f"Unexpected checkpoint stage: {checkpoint.get('stage')}")
    class_ids = checkpoint["class_ids"]
    finetune = checkpoint["finetune"]
    feature_dim = int(checkpoint["feature_dim"])

    device = torch.device(args.device)
    model = load_clip_for_finetune(paths["model"])
    unfreeze_last_blocks(
        model,
        last_n=int(finetune["last_n"]),
        include_projection=bool(finetune.get("include_projection", True)),
        include_post_layernorm=bool(finetune.get("include_post_layernorm", True)),
        include_position_embedding=bool(
            finetune.get("include_position_embedding", False)
        ),
    )
    state = checkpoint["backbone_state_dict"]
    if args.use_ema and checkpoint.get("ema_state_dict"):
        ema = checkpoint["ema_state_dict"]
        state = {
            name: tensor
            for name, tensor in ema.items()
            if not name.startswith("head.")
        }
    load_backbone_state_dict(model, state)
    model.to(device)
    model.eval()

    head = CosineClassifier(
        feature_dim, len(class_ids), float(config["model"]["initial_scale"])
    ).to(device)
    head_state = checkpoint["head_state_dict"]
    if args.use_ema and checkpoint.get("ema_state_dict"):
        head_state = {
            name[len("head.") :]: tensor
            for name, tensor in checkpoint["ema_state_dict"].items()
            if name.startswith("head.")
        }
    head.load_state_dict(head_state)
    head.eval()

    image_size = int(config["model"].get("image_size", 224))
    processor = CLIPImageProcessor.from_pretrained(
        str(paths["model"]), local_files_only=True
    )
    mean = tuple(float(v) for v in processor.image_mean)
    std = tuple(float(v) for v in processor.image_std)
    cached_test = paths.get("test_data_cached")
    test_root = (
        Path(cached_test)
        if cached_test and Path(cached_test).exists()
        else Path(paths["test_data"])
    )
    items = collect_test_items(test_root)
    if not items:
        raise SystemExit(f"No test images under {test_root}")

    sizes = [int(s) for s in args.views.split(",") if s] if args.views else [image_size]
    flips = (False, True) if args.views else (False,)
    total_logits = torch.zeros(len(items), len(class_ids))
    with torch.inference_mode():
        for size in sizes:
            for flip in flips:
                transform = build_eval_transform(mean, std, size, flip=flip)
                dataset = IndexedImageDataset(items, transform)
                loader = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    persistent_workers=args.num_workers > 0,
                )
                for pixels, _, dataset_index in loader:
                    pixels = pixels.to(device, non_blocking=True)
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        features = encode_features(
                            model,
                            pixels,
                            interpolate_pos_encoding=size != 224,
                        )
                        logits = head(features).float()
                    total_logits[dataset_index] += logits.cpu()
                print(f"finished view size={size} flip={int(flip)}")

    predictions = total_logits.argmax(dim=1).tolist()
    filenames = [item.path.name for item in items]
    if len(predictions) != len(items):
        raise ValueError("Prediction and image counts differ")

    output = args.prediction or Path(paths["prediction"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (filename, class_ids[prediction])
            for filename, prediction in zip(filenames, predictions, strict=True)
        )

    submission = args.submission or Path(paths["submission"])
    submission.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(submission, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, arcname="pred_results.csv")
    print(f"checkpoint={checkpoint_path}")
    print(f"image_size={image_size} use_ema={args.use_ema}")
    print(f"saved_prediction={output} rows={len(predictions)}")
    print(f"saved_submission={submission} member=pred_results.csv")


if __name__ == "__main__":
    main()
