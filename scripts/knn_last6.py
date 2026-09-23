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
    load_backbone_state_dict,
    load_clip_for_finetune,
    unfreeze_last_blocks,
)
from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_test_items, collect_train_items  # noqa: E402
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
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--grid", action="store_true", help="grid-search alpha on val")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prediction", type=Path, default=None)
    parser.add_argument("--submission", type=Path, default=None)
    return parser.parse_args()


@torch.inference_mode()
def extract_features(
    model, loader, device, interpolate
) -> torch.Tensor:
    out = []
    for pixels, _, _ in loader:
        pixels = pixels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            features = encode_features(
                model, pixels, interpolate_pos_encoding=interpolate
            )
        out.append(features.float().cpu())
    return torch.cat(out, dim=0)


def class_stats(logits: torch.Tensor, labels: torch.Tensor, num_classes: int):
    predictions = logits.argmax(dim=1)
    correct = predictions.eq(labels)
    total = torch.bincount(labels, minlength=num_classes).clamp_min(1).float()
    per_class = torch.bincount(labels[correct], minlength=num_classes).float() / total
    return float(correct.float().mean()), float(per_class.mean())


def build_knn_scores(
    query: torch.Tensor, gallery: torch.Tensor, gallery_labels: torch.Tensor,
    num_classes: int, k: int, tau: float, device: torch.device,
) -> torch.Tensor:
    scores = torch.zeros(query.shape[0], num_classes)
    chunk = 2048
    for start in range(0, query.shape[0], chunk):
        end = min(start + chunk, query.shape[0])
        sim = query[start:end].to(device) @ gallery.to(device).T
        values, indices = sim.topk(min(k, gallery.shape[0]), dim=1)
        weights = torch.exp(values / tau)
        neighbor_labels = gallery_labels.to(device)[indices]
        scores[start:end] = torch.zeros(
            end - start, num_classes, device=device
        ).scatter_add_(1, neighbor_labels, weights).cpu()
    return scores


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
    image_size = int(config["model"].get("image_size", 224))
    interpolate = image_size != 224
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
    backbone_state = checkpoint["backbone_state_dict"]
    head_state = checkpoint["head_state_dict"]
    if args.use_ema and checkpoint.get("ema_state_dict"):
        ema = checkpoint["ema_state_dict"]
        backbone_state = {
            n: t for n, t in ema.items() if not n.startswith("head.")
        }
        head_state = {
            n[len("head.") :]: t for n, t in ema.items() if n.startswith("head.")
        }
    load_backbone_state_dict(model, backbone_state)
    model.to(device)
    model.eval()
    head = CosineClassifier(
        int(checkpoint["feature_dim"]), num_classes, float(config["model"]["initial_scale"])
    ).to(device)
    head.load_state_dict(head_state)
    head.eval()

    processor = CLIPImageProcessor.from_pretrained(
        str(paths["model"]), local_files_only=True
    )
    mean = tuple(float(v) for v in processor.image_mean)
    std = tuple(float(v) for v in processor.image_std)
    transform = build_eval_transform(mean, std, image_size)

    payload = torch.load(
        Path(paths["train_features"]), map_location="cpu", weights_only=False
    )
    full_labels = payload["labels"].long()
    cached_train = paths.get("train_data_cached")
    train_root = (
        Path(cached_train)
        if cached_train and Path(cached_train).exists()
        else Path(paths["train_data"])
    )
    train_items, _ = collect_train_items(train_root)

    train_indices = checkpoint.get("train_indices")
    if train_indices is None:
        train_indices, _ = stratified_indices(
            full_labels, float(config["training"]["validation_fraction"]),
            int(config["project"]["seed"]),
        )
    train_indices = train_indices.long()
    gallery_items = [train_items[i] for i in train_indices.tolist()]
    gallery_labels = full_labels[train_indices]

    print(f"checkpoint={checkpoint_path}")
    print(f"gallery={len(gallery_items)} image_size={image_size} k={args.k} tau={args.tau}")
    gallery_loader = DataLoader(
        IndexedImageDataset(gallery_items, transform),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    gallery = extract_features(model, gallery_loader, device, interpolate)
    gallery = torch.nn.functional.normalize(gallery, dim=-1)

    if args.split == "val":
        val_indices = checkpoint.get("validation_indices")
        if val_indices is None:
            _, val_indices = stratified_indices(
                full_labels, float(config["training"]["validation_fraction"]),
                int(config["project"]["seed"]),
            )
        val_indices = val_indices.long()
        query_items = [train_items[i] for i in val_indices.tolist()]
        query_labels = full_labels[val_indices]
        query_root_name = "train(val)"
    else:
        cached_test = paths.get("test_data_cached")
        test_root = (
            Path(cached_test)
            if cached_test and Path(cached_test).exists()
            else Path(paths["test_data"])
        )
        query_items = collect_test_items(test_root)
        query_labels = None
        query_root_name = "test"
    print(f"query={len(query_items)} ({query_root_name})")

    query_loader = DataLoader(
        IndexedImageDataset(query_items, transform),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    query_features = extract_features(model, query_loader, device, interpolate)
    query = torch.nn.functional.normalize(query_features, dim=-1)

    with torch.inference_mode():
        head_logits = head(query_features.to(device)).float().cpu()
    knn_scores = build_knn_scores(
        query, gallery, gallery_labels, num_classes, args.k, args.tau, device
    )

    if args.split == "val":
        base_acc, base_macro = class_stats(head_logits, query_labels, num_classes)
        knn_acc, knn_macro = class_stats(knn_scores, query_labels, num_classes)
        print(f"head_only acc={base_acc:.6f} macro={base_macro:.6f}")
        print(f"knn_only  acc={knn_acc:.6f} macro={knn_macro:.6f}")
        p_head = torch.softmax(head_logits, dim=1)
        p_knn = knn_scores / knn_scores.sum(dim=1, keepdim=True).clamp_min(1e-12)
        alphas = [0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0] if args.grid else [args.alpha]
        best = (-1.0, None)
        for alpha in alphas:
            fused = p_head + alpha * p_knn
            acc, macro = class_stats(fused, query_labels, num_classes)
            print(f"fused alpha={alpha:<4} acc={acc:.6f} macro={macro:.6f}")
            if acc > best[0]:
                best = (acc, alpha)
        print(f"best_alpha={best[1]} best_acc={best[0]:.6f}")
        return

    p_head = torch.softmax(head_logits, dim=1)
    p_knn = knn_scores / knn_scores.sum(dim=1, keepdim=True).clamp_min(1e-12)
    fused = (p_head + args.alpha * p_knn).argmax(dim=1)
    output = args.prediction or Path(paths["prediction"]).with_name(
        Path(paths["prediction"]).stem + "_knn.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (item.path.name, class_ids[int(prediction)])
            for item, prediction in zip(query_items, fused.tolist(), strict=True)
        )
    submission = args.submission or Path(paths["submission"]).with_name(
        Path(paths["submission"]).stem + "_knn.zip"
    )
    submission.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(submission, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output, arcname="pred_results.csv")
    print(f"alpha={args.alpha} saved_prediction={output} rows={len(query_items)}")
    print(f"saved_submission={submission}")


if __name__ == "__main__":
    main()
