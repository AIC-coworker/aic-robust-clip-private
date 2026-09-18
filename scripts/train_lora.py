from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# DataLoader workers each spawn their own BLAS thread pool. On this machine that
# exhausts memory (OpenBLAS aborts), so keep every pool single-threaded.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_train_items  # noqa: E402
from aic_clip.finetune import (  # noqa: E402
    cosine_anchor_loss,
    lora_param_groups,
    normalize_weights,
    trust_anchor_weights,
    trust_sample_weights,
    weighted_cross_entropy,
)
from aic_clip.image_data import (  # noqa: E402
    IndexedImageDataset,
    build_eval_transform,
    build_train_transform,
)
from aic_clip.lora_encoder import (  # noqa: E402
    attach_lora,
    encode_features,
    load_frozen_clip,
    lora_state_dict,
    trainable_parameter_count,
)
from aic_clip.paths import resolve_private_path  # noqa: E402
from aic_clip.robust import estimate_prototype_trust, l2_normalize  # noqa: E402
from aic_clip.splits import split_digest, stratified_indices  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "lora_stage2.yaml"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="class-balanced subset of N training samples (smoke tests)",
    )
    parser.add_argument(
        "--limit-val",
        type=int,
        default=None,
        help="class-balanced subset of N validation samples (smoke tests)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="cap optimiser steps per epoch (smoke tests)",
    )
    parser.add_argument(
        "--tag", default=None, help="override the run tag used for logs and metrics"
    )
    parser.add_argument(
        "--init-head-from",
        type=Path,
        default=None,
        help="warm-start the cosine head from a stage-1 checkpoint",
    )
    return parser.parse_args()


def _init_worker(worker_id: int) -> None:
    """DataLoader worker entry point: one compute thread per worker."""
    torch.set_num_threads(1)


def balanced_subset(
    indices: torch.Tensor, labels: torch.Tensor, limit: int
) -> torch.Tensor:
    """Round-robin subset that keeps every class represented."""
    if limit >= len(indices):
        return indices
    if limit < 1:
        raise ValueError("limit must be positive")
    by_class: dict[int, list[int]] = {}
    for index in indices.tolist():
        by_class.setdefault(int(labels[index]), []).append(index)
    classes = sorted(by_class)
    cursors = {label: 0 for label in classes}
    taken: list[int] = []
    while len(taken) < limit:
        progressed = False
        for label in classes:
            if cursors[label] < len(by_class[label]):
                taken.append(by_class[label][cursors[label]])
                cursors[label] += 1
                progressed = True
                if len(taken) >= limit:
                    break
        if not progressed:
            break
    return torch.tensor(sorted(taken), dtype=torch.int64)


def resolve_trust(
    config: dict,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    num_classes: int,
    train_indices: torch.Tensor,
    full_labels: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    """Reuse the cached stage-1 trust when the split matches, else recompute."""
    trust_config = config["trust"]
    cached_path = trust_config.get("cache_path")
    if cached_path and Path(cached_path).exists():
        cached = torch.load(Path(cached_path), map_location="cpu", weights_only=False)
        cached_train = cached.get("train_indices")
        if cached_train is not None and torch.equal(
            cached_train.long(), train_indices.long()
        ):
            values = cached["trust"].float()
            selected = values[train_indices]
            if bool(torch.isfinite(selected).all()):
                return selected, "reused_stage1_cache"

    result = estimate_prototype_trust(
        train_features,
        train_labels,
        num_classes,
        core_fraction=float(trust_config["core_fraction"]),
        min_core_per_class=int(trust_config["min_core_per_class"]),
        prototypes_per_class=int(trust_config["prototypes_per_class"]),
        kmeans_iterations=int(trust_config["kmeans_iterations"]),
        own_weight=float(trust_config["own_weight"]),
        margin_weight=float(trust_config["margin_weight"]),
        trust_center=float(trust_config["trust_center"]),
        trust_temperature=float(trust_config["trust_temperature"]),
        min_trust=float(trust_config["min_trust"]),
        chunk_size=int(trust_config["score_chunk_size"]),
    )
    return result["trust"].float(), "recomputed"


def evaluate(
    model: torch.nn.Module,
    vision: torch.nn.Module,
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
) -> tuple[float, float]:
    vision.eval()
    head.eval()
    correct = torch.zeros(num_classes, dtype=torch.long)
    total = torch.zeros(num_classes, dtype=torch.long)
    with torch.inference_mode():
        for pixels, labels, _ in loader:
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                features = encode_features(model, vision, pixels, use_adapter=True)
                logits = head(features).float()
            predictions = logits.argmax(dim=1)
            batch_correct = predictions.eq(labels)
            total += torch.bincount(labels.cpu(), minlength=num_classes)
            correct += torch.bincount(
                labels[batch_correct].cpu(), minlength=num_classes
            )
    micro = float(correct.sum() / total.sum())
    macro = float((correct.float() / total.clamp_min(1)).mean())
    return micro, macro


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
    training = config["training"]
    model_config = config["model"]
    lora_config = config["lora"]
    seed = int(config["project"]["seed"])
    tag = args.tag or str(config["project"]["name"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    amp_enabled = device.type == "cuda" and str(training.get("precision", "bf16")) == "bf16"

    payload = torch.load(
        Path(paths["train_features"]), map_location="cpu", weights_only=False
    )
    full_labels = payload["labels"].long()
    cached_filenames = list(payload["filenames"])
    class_ids = payload["class_ids"]
    num_classes = len(class_ids)

    cached_train = paths.get("train_data_cached")
    if cached_train and Path(cached_train).exists():
        data_root = Path(cached_train)
        data_source = "pre_resized_cache"
    else:
        data_root = Path(paths["train_data"])
        data_source = "original_images"
    print(f"train_data_source={data_source} root={data_root}")
    items, item_class_ids = collect_train_items(data_root)
    if item_class_ids != list(class_ids):
        raise ValueError("Class id order differs from the cached feature payload")
    if [item.path.name for item in items] != cached_filenames:
        raise ValueError("Image order differs from the cached feature payload")
    if len(items) != len(full_labels):
        raise ValueError("Item and label counts differ")

    train_indices, validation_indices = stratified_indices(
        full_labels, float(training["validation_fraction"]), seed
    )
    digest = split_digest(train_indices, validation_indices)

    if args.limit_train is not None:
        train_indices = balanced_subset(train_indices, full_labels, args.limit_train)
    if args.limit_val is not None:
        validation_indices = balanced_subset(
            validation_indices, full_labels, args.limit_val
        )

    full_features = l2_normalize(payload["features"].float())
    trust, trust_source = resolve_trust(
        config,
        full_features[train_indices],
        full_labels[train_indices],
        num_classes,
        train_indices,
        full_labels,
    )
    if float(trust.min()) < 0.0 or float(trust.max()) > 1.0:
        raise ValueError("Trust must lie in [0, 1]")

    sample_weights_all = normalize_weights(
        trust_sample_weights(trust, float(training.get("trust_weight_floor", 0.5)))
    )
    anchor_weights_all = trust_anchor_weights(
        trust,
        float(training.get("anchor_mu0", 0.1)),
        float(training.get("anchor_mu1", 0.5)),
    )

    print(
        f"tag={tag} samples={len(items)} train={len(train_indices)} "
        f"validation={len(validation_indices)} classes={num_classes}"
    )
    print(f"split_digest={digest}")
    print(
        f"trust_source={trust_source} trust_min={float(trust.min()):.4f} "
        f"trust_mean={float(trust.mean()):.4f} trust_max={float(trust.max()):.4f}"
    )

    processor = CLIPImageProcessor.from_pretrained(
        str(paths["model"]), local_files_only=True
    )
    image_mean = tuple(float(v) for v in processor.image_mean)
    image_std = tuple(float(v) for v in processor.image_std)
    image_size = int(model_config.get("image_size", 224))
    train_transform = build_train_transform(
        image_mean,
        image_std,
        image_size,
        scale_min=float(training.get("aug_scale_min", 0.5)),
        scale_max=float(training.get("aug_scale_max", 1.0)),
        horizontal_flip=float(training.get("aug_hflip", 0.5)),
    )
    eval_transform = build_eval_transform(image_mean, image_std, image_size)

    # Draft mode is a training-speed optimisation only. The validation set is
    # decoded at full resolution so numbers stay comparable with stage 1.
    draft_size = training.get("pil_draft_size")
    train_dataset = IndexedImageDataset(
        items,
        train_transform,
        train_indices,
        draft_size=int(draft_size) if draft_size else None,
    )
    validation_dataset = IndexedImageDataset(items, eval_transform, validation_indices)
    generator = torch.Generator().manual_seed(seed)
    num_workers = int(training.get("num_workers", 6))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,
        worker_init_fn=_init_worker,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=_init_worker,
    )

    model = load_frozen_clip(paths["model"])
    vision = attach_lora(
        model,
        rank=int(lora_config["rank"]),
        alpha=int(lora_config["alpha"]),
        dropout=float(lora_config["dropout"]),
        last_n_layers=int(lora_config["last_n_layers"]),
        target_modules=tuple(lora_config["target_modules"]),
    )
    model.to(device)
    vision.to(device)
    trainable, total = trainable_parameter_count(vision)
    print(
        f"lora_layers={lora_config['last_n_layers']} targets={lora_config['target_modules']} "
        f"trainable={trainable}/{total} ({100.0 * trainable / total:.4f}%)"
    )

    head = CosineClassifier(
        int(model.config.projection_dim), num_classes, float(model_config["initial_scale"])
    ).to(device)
    if bool(model_config.get("init_from_prototypes", False)):
        result = estimate_prototype_trust(
            full_features[train_indices],
            full_labels[train_indices],
            num_classes,
            core_fraction=float(config["trust"]["core_fraction"]),
            min_core_per_class=int(config["trust"]["min_core_per_class"]),
            prototypes_per_class=int(config["trust"]["prototypes_per_class"]),
            kmeans_iterations=int(config["trust"]["kmeans_iterations"]),
            own_weight=float(config["trust"]["own_weight"]),
            margin_weight=float(config["trust"]["margin_weight"]),
            trust_center=float(config["trust"]["trust_center"]),
            trust_temperature=float(config["trust"]["trust_temperature"]),
            min_trust=float(config["trust"]["min_trust"]),
            chunk_size=int(config["trust"]["score_chunk_size"]),
        )
        head.reset_from_prototypes(result["prototypes"])

    init_head_path = args.init_head_from
    if init_head_path is None:
        configured = model_config.get("init_head_from")
        init_head_path = resolve_private_path(configured) if configured else None
    if init_head_path is not None and init_head_path.exists():
        head_checkpoint = torch.load(
            init_head_path, map_location="cpu", weights_only=False
        )
        head_state = head_checkpoint.get("head_state_dict") or head_checkpoint.get(
            "state_dict"
        )
        if head_state is None:
            raise ValueError(f"No head state found in {init_head_path}")
        missing, unexpected = head.load_state_dict(head_state, strict=False)
        print(
            f"init_head_from={init_head_path} missing={list(missing)} "
            f"unexpected={list(unexpected)}"
        )

    optimizer = torch.optim.AdamW(
        lora_param_groups(
            vision,
            head,
            lora_lr=float(training["lora_lr"]),
            head_lr=float(training["head_lr"]),
        ),
        weight_decay=float(training["weight_decay"]),
    )

    sample_weight_tensor = torch.full((len(items),), 1.0, dtype=torch.float32)
    sample_weight_tensor[train_indices] = sample_weights_all
    anchor_weight_tensor = torch.full((len(items),), 1.0, dtype=torch.float32)
    anchor_weight_tensor[train_indices] = anchor_weights_all

    epochs = args.epochs if args.epochs is not None else int(training["epochs"])
    label_smoothing = float(training["label_smoothing"])
    anchor_weight = float(training.get("anchor_weight", 1.0))
    patience = int(training["patience"])

    metrics: list[dict[str, float]] = []
    best = {"accuracy": -1.0, "macro": -1.0, "epoch": 0, "state": None}
    patience_left = patience

    for epoch in range(1, epochs + 1):
        vision.train()
        head.train()
        started = time.time()
        loss_sum = 0.0
        weight_sum = 0.0
        anchor_sum = 0.0
        data_time = 0.0
        compute_time = 0.0
        mark = time.time()
        seen = 0
        for step, (pixels, batch_labels, dataset_index) in enumerate(
            train_loader, start=1
        ):
            data_time += time.time() - mark
            pixels = pixels.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            weights = sample_weight_tensor[dataset_index].to(device)
            anchor_w = anchor_weight_tensor[dataset_index].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                features = encode_features(model, vision, pixels, use_adapter=True)
                logits = head(features).float()
                ce_loss, _ = weighted_cross_entropy(
                    logits, batch_labels, weights, label_smoothing
                )
                with torch.no_grad():
                    reference = encode_features(
                        model, vision, pixels, use_adapter=False
                    )
                per_sample_anchor = cosine_anchor_loss(features, reference)
                anchor_term = (per_sample_anchor * anchor_w).sum() / anchor_w.sum().clamp_min(
                    1e-8
                )
                loss = ce_loss + anchor_weight * anchor_term
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in list(vision.parameters()) + list(head.parameters()) if p.requires_grad],
                float(training.get("grad_clip", 1.0)),
            )
            optimizer.step()

            loss_sum += float(ce_loss.detach()) * float(weights.sum())
            anchor_sum += float(anchor_term.detach()) * float(anchor_w.sum())
            weight_sum += float(weights.sum())
            seen += len(batch_labels)
            compute_time += time.time() - mark
            mark = time.time()
            if args.max_steps is not None and step >= args.max_steps:
                break

        accuracy, macro = evaluate(
            model, vision, head, validation_loader, device, num_classes, amp_enabled
        )
        elapsed = time.time() - started
        record = {
            "epoch": epoch,
            "weighted_train_ce": loss_sum / max(weight_sum, 1e-8),
            "weighted_train_anchor": anchor_sum / max(weight_sum, 1e-8),
            "noisy_val_accuracy": accuracy,
            "noisy_val_macro_accuracy": macro,
            "seconds": elapsed,
            "data_seconds": data_time,
            "compute_seconds": compute_time,
            "samples": seen,
        }
        metrics.append(record)
        print(
            f"epoch={epoch:02d} ce={record['weighted_train_ce']:.6f} "
            f"anchor={record['weighted_train_anchor']:.6f} "
            f"noisy_val_accuracy={accuracy:.6f} "
            f"noisy_val_macro_accuracy={macro:.6f} "
            f"sec={elapsed:.1f} data={data_time:.1f} compute={compute_time:.1f}"
        )

        if accuracy > best["accuracy"]:
            best = {
                "accuracy": accuracy,
                "macro": macro,
                "epoch": epoch,
                "state": lora_state_dict(vision),
            }
            best_head = {
                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
            }
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early_stop epoch={epoch} best_epoch={best['epoch']}")
                break

    if best["state"] is None:
        raise RuntimeError("Training did not produce a checkpoint")

    checkpoint = {
        "stage": "stage2-lora",
        "lora_state_dict": best["state"],
        "head_state_dict": best_head,
        "class_ids": class_ids,
        "feature_dim": int(model.config.projection_dim),
        "lora": {
            "rank": int(lora_config["rank"]),
            "alpha": int(lora_config["alpha"]),
            "dropout": float(lora_config["dropout"]),
            "last_n_layers": int(lora_config["last_n_layers"]),
            "target_modules": list(lora_config["target_modules"]),
        },
        "best_noisy_val_accuracy": best["accuracy"],
        "best_noisy_val_macro_accuracy": best["macro"],
        "best_epoch": best["epoch"],
        "seed": seed,
        "split_digest": digest,
        "train_indices": train_indices.to(torch.int64),
        "validation_indices": validation_indices.to(torch.int64),
        "trust_source": trust_source,
        "config": config,
    }
    output = Path(paths["checkpoint"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output)

    metrics_path = Path(paths.get("metrics", PROJECT_ROOT / "artifacts" / "logs" / f"{tag}_metrics.json"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "tag": tag,
                "config": str(args.config),
                "split_digest": digest,
                "trust_source": trust_source,
                "train_samples": int(len(train_indices)),
                "validation_samples": int(len(validation_indices)),
                "epochs": metrics,
                "best_epoch": best["epoch"],
                "best_noisy_val_accuracy": best["accuracy"],
                "best_noisy_val_macro_accuracy": best["macro"],
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"saved={output} best_epoch={best['epoch']} "
        f"best_noisy_val_accuracy={best['accuracy']:.6f} "
        f"best_noisy_val_macro_accuracy={best['macro']:.6f}"
    )
    print(f"metrics={metrics_path}")


if __name__ == "__main__":
    main()
