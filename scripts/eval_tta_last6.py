from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.backbone import (  # noqa: E402
    encode_features,
    load_backbone_state_dict,
    load_clip_for_finetune,
    unfreeze_last_blocks,
)
from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_train_items  # noqa: E402
from aic_clip.image_data import (  # noqa: E402
    IndexedImageDataset,
    build_eval_transform,
)
from aic_clip.paths import resolve_private_path  # noqa: E402
from aic_clip.splits import stratified_indices  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "last6_320.yaml"
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--views", default="320,352,384")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-val", type=int, default=None)
    return parser.parse_args()


def accuracy(logits: torch.Tensor, labels: torch.Tensor, num_classes: int):
    predictions = logits.argmax(dim=1)
    correct = predictions.eq(labels)
    total = torch.bincount(labels, minlength=num_classes).clamp_min(1)
    per_class = torch.bincount(
        labels[correct], minlength=num_classes
    ).float() / total.float()
    return float(correct.float().mean()), float(per_class.mean())


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key, value in list(config.get("paths", {}).items()):
        config["paths"][key] = str(resolve_private_path(value))
    paths = config["paths"]

    checkpoint_path = args.checkpoint or Path(paths["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_ids = checkpoint["class_ids"]
    finetune = checkpoint["finetune"]
    num_classes = len(class_ids)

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
    load_backbone_state_dict(model, checkpoint["backbone_state_dict"])
    model.to(device)
    model.eval()
    head = CosineClassifier(
        int(checkpoint["feature_dim"]),
        num_classes,
        float(config["model"]["initial_scale"]),
    ).to(device)
    head.load_state_dict(checkpoint["head_state_dict"])
    head.eval()

    payload = torch.load(
        Path(paths["train_features"]), map_location="cpu", weights_only=False
    )
    full_labels = payload["labels"].long()
    validation_indices = checkpoint.get("validation_indices")
    if validation_indices is None:
        _, validation_indices = stratified_indices(
            full_labels, float(config["training"]["validation_fraction"]),
            int(config["project"]["seed"]),
        )
    validation_indices = validation_indices.long()
    if args.limit_val is not None:
        validation_indices = validation_indices[: args.limit_val]
    labels = full_labels[validation_indices]
    print(f"checkpoint={checkpoint_path} val={len(validation_indices)}")

    cached_train = paths.get("train_data_cached")
    data_root = (
        Path(cached_train)
        if cached_train and Path(cached_train).exists()
        else Path(paths["train_data"])
    )
    items, _ = collect_train_items(data_root)
    validation_items = [items[index] for index in validation_indices.tolist()]

    processor = CLIPImageProcessor.from_pretrained(
        str(paths["model"]), local_files_only=True
    )
    mean = tuple(float(v) for v in processor.image_mean)
    std = tuple(float(v) for v in processor.image_std)
    sizes = [int(s) for s in args.views.split(",") if s]

    total_logits = torch.zeros(len(validation_indices), num_classes)
    single_logits = None
    for size in sizes:
        for flip in (False, True):
            transform = build_eval_transform(mean, std, size, flip=flip)
            dataset = IndexedImageDataset(validation_items, transform)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=args.num_workers > 0,
            )
            view_logits = torch.zeros(len(validation_indices), num_classes)
            with torch.inference_mode():
                for pixels, _, dataset_index in loader:
                    pixels = pixels.to(device, non_blocking=True)
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        features = encode_features(
                            model, pixels, interpolate_pos_encoding=size != 224
                        )
                        logits = head(features).float()
                    view_logits[dataset_index] = logits.cpu()
            if single_logits is None:
                single_logits = view_logits.clone()
            total_logits += view_logits
            acc, macro = accuracy(view_logits, labels, num_classes)
            print(f"view size={size} flip={int(flip)} acc={acc:.6f} macro={macro:.6f}")

    raw_acc, raw_macro = accuracy(single_logits, labels, num_classes)
    tta_acc, tta_macro = accuracy(total_logits, labels, num_classes)
    print(f"single_view acc={raw_acc:.6f} macro={raw_macro:.6f}")
    print(f"tta acc={tta_acc:.6f} macro={tta_macro:.6f} views={2 * len(sizes)}")


if __name__ == "__main__":
    main()
