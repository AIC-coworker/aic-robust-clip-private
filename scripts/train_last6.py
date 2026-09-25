from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Keep every BLAS pool single-threaded: DataLoader workers each spawn their own
# and on this machine that exhausts memory.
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
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import CLIPImageProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.backbone import (  # noqa: E402
    backbone_state_dict,
    encode_features,
    last_blocks_param_groups,
    load_clip_for_finetune,
    trainable_parameter_count,
    unfreeze_last_blocks,
    vision_block_count,
)
from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.features import collect_train_items  # noqa: E402
from aic_clip.finetune import (  # noqa: E402
    normalize_weights,
    trust_sample_weights,
    weighted_cross_entropy,
)
from aic_clip.image_data import (  # noqa: E402
    IndexedImageDataset,
    build_eval_transform,
    build_train_transform,
)
from aic_clip.paths import resolve_private_path  # noqa: E402
from aic_clip.robust import estimate_prototype_trust, l2_normalize  # noqa: E402
from aic_clip.splits import split_digest, stratified_indices  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "last6_224.yaml"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--last-n", type=int, default=None)
    parser.add_argument("--init-head-from", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="continue from a previous last6 checkpoint (backbone + head)",
    )
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="refit on 100%% of the training images (no held-out validation)",
    )
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="write a checkpoint after every epoch (best so far)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="override the checkpoint output path (guards against smoke overwrites)",
    )
    return parser.parse_args()


def balanced_subset(
    indices: torch.Tensor, labels: torch.Tensor, limit: int
) -> torch.Tensor:
    if limit >= len(indices):
        return indices
    by_class: dict[int, list[int]] = {}
    for index in indices.tolist():
        by_class.setdefault(int(labels[index]), []).append(index)
    taken: list[int] = []
    cursors = {label: 0 for label in sorted(by_class)}
    while len(taken) < limit:
        progressed = False
        for label in sorted(by_class):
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
) -> tuple[torch.Tensor, str]:
    trust_config = config["trust"]
    cached_path = trust_config.get("cache_path")
    if cached_path and Path(cached_path).exists():
        cached = torch.load(Path(cached_path), map_location="cpu", weights_only=False)
        cached_train = cached.get("train_indices")
        if cached_train is not None and torch.equal(
            cached_train.long(), train_indices.long()
        ):
            values = cached["trust"].float()[train_indices]
            if bool(torch.isfinite(values).all()):
                return values, "reused_stage1_cache"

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


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
    interpolate_pos_encoding: bool = False,
    adjust_bias: torch.Tensor | None = None,
) -> tuple[float, float]:
    model.eval()
    head.eval()
    correct = torch.zeros(num_classes, dtype=torch.long)
    total = torch.zeros(num_classes, dtype=torch.long)
    for pixels, labels, _ in loader:
        pixels = pixels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            features = encode_features(
                model, pixels, interpolate_pos_encoding=interpolate_pos_encoding
            )
            logits = head(features).float()
        if adjust_bias is not None:
            logits = logits + adjust_bias
        predictions = logits.argmax(dim=1)
        batch_correct = predictions.eq(labels)
        total += torch.bincount(labels.cpu(), minlength=num_classes)
        correct += torch.bincount(labels[batch_correct].cpu(), minlength=num_classes)
    micro = float(correct.sum() / total.sum())
    macro = float((correct.float() / total.clamp_min(1)).mean())
    return micro, macro


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key, value in list(config.get("paths", {}).items()):
        config["paths"][key] = str(resolve_private_path(value))
    if config.get("trust", {}).get("cache_path"):
        config["trust"]["cache_path"] = str(
            resolve_private_path(config["trust"]["cache_path"])
        )
    paths = config["paths"]
    training = config["training"]
    model_config = config["model"]
    finetune = config["finetune"]
    seed = int(config["project"]["seed"])
    tag = args.tag or str(config["project"]["name"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    amp_enabled = (
        device.type == "cuda" and str(training.get("precision", "bf16")) == "bf16"
    )

    cached_train = paths.get("train_data_cached")
    if cached_train and Path(cached_train).exists():
        data_root = Path(cached_train)
        data_source = "pre_resized_cache"
    else:
        data_root = Path(paths["train_data"])
        data_source = "original_images"
    print(f"train_data_source={data_source} root={data_root}")
    items, item_class_ids = collect_train_items(data_root)
    class_ids = list(item_class_ids)
    num_classes = len(class_ids)

    features_path = Path(paths["train_features"]) if paths.get("train_features") else None
    payload = None
    if features_path is not None and features_path.exists():
        payload = torch.load(features_path, map_location="cpu", weights_only=False)
        full_labels = payload["labels"].long()
        if list(payload["class_ids"]) != class_ids:
            raise ValueError("Class id order differs from the cached feature payload")
        if [item.path.name for item in items] != list(payload["filenames"]):
            raise ValueError("Image order differs from the cached feature payload")
        print(f"feature_payload={features_path}")
    else:
        full_labels = torch.tensor(
            [int(item.label) for item in items], dtype=torch.int64
        )
        print("feature_payload=(none; labels derived from folder structure)")
    if len(items) != len(full_labels):
        raise ValueError("Item and label counts differ")

    if args.full_data:
        train_indices = torch.arange(len(full_labels), dtype=torch.int64)
        validation_indices = torch.empty(0, dtype=torch.int64)
        digest = "full-data"
    else:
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

    use_trust = bool(training.get("use_trust_weights", True))
    if use_trust and payload is not None:
        full_features = l2_normalize(payload["features"].float())
        trust, trust_source = resolve_trust(
            config,
            full_features[train_indices],
            full_labels[train_indices],
            num_classes,
            train_indices,
        )
        sample_weights = normalize_weights(
            trust_sample_weights(
                trust, float(training.get("trust_weight_floor", 0.5))
            )
        )
    else:
        trust = torch.ones(len(train_indices))
        trust_source = "disabled (no trust weighting)"
        sample_weights = torch.ones(len(train_indices))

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
    interpolate_pos_encoding = image_size != 224
    print(f"image_size={image_size} interpolate_pos_encoding={interpolate_pos_encoding}")
    train_transform = build_train_transform(
        image_mean,
        image_std,
        image_size,
        scale_min=float(training.get("aug_scale_min", 0.5)),
        scale_max=float(training.get("aug_scale_max", 1.0)),
        horizontal_flip=float(training.get("aug_hflip", 0.5)),
        randaugment_num_ops=int(training.get("randaugment_num_ops", 0)),
        randaugment_magnitude=int(training.get("randaugment_magnitude", 7)),
        random_erasing=float(training.get("random_erasing", 0.0)),
    )
    eval_transform = build_eval_transform(image_mean, image_std, image_size)

    draft_size = training.get("pil_draft_size")
    train_dataset = IndexedImageDataset(
        items,
        train_transform,
        train_indices,
        draft_size=int(draft_size) if draft_size else None,
    )
    generator = torch.Generator().manual_seed(seed)
    num_workers = int(training.get("num_workers", 4))
    class_balance_power = float(training.get("class_balance_power", 0.0))
    train_sampler = None
    if class_balance_power > 0:
        counts = torch.bincount(
            full_labels[train_indices], minlength=num_classes
        ).float()
        per_class = (1.0 / counts.clamp_min(1)).pow(class_balance_power)
        weights = per_class[full_labels[train_indices]]
        train_sampler = WeightedRandomSampler(
            weights.double(), num_samples=len(train_indices), replacement=True
        )
        print(
            f"class_balance_power={class_balance_power} "
            f"(balanced re-sampling enabled)"
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=generator if train_sampler is None else None,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    if validation_indices.numel() > 0:
        validation_dataset = IndexedImageDataset(
            items, eval_transform, validation_indices
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=int(training["batch_size"]),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )
    else:
        validation_loader = None

    model = load_clip_for_finetune(paths["model"])
    last_n = args.last_n if args.last_n is not None else int(finetune["last_n"])
    unfreeze_last_blocks(
        model,
        last_n=last_n,
        include_projection=bool(finetune.get("include_projection", True)),
        include_post_layernorm=bool(finetune.get("include_post_layernorm", True)),
        include_position_embedding=bool(
            finetune.get("include_position_embedding", False)
        ),
    )
    model.to(device)
    trainable, total = trainable_parameter_count(model)
    print(
        f"last_n={last_n}/{vision_block_count(model)} "
        f"trainable_backbone={trainable}/{total} ({100.0 * trainable / total:.4f}%)"
    )

    head = CosineClassifier(
        int(model.config.projection_dim), num_classes, float(model_config["initial_scale"])
    ).to(device)
    init_head_path = args.init_head_from
    if init_head_path is None:
        configured = model_config.get("init_head_from")
        init_head_path = resolve_private_path(configured) if configured else None
    if init_head_path is not None and Path(init_head_path).exists():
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

    if args.init_from is not None:
        previous_path = Path(args.init_from)
        if not previous_path.exists():
            raise FileNotFoundError(previous_path)
        previous = torch.load(previous_path, map_location="cpu", weights_only=False)
        backbone_previous = previous.get("backbone_state_dict")
        if backbone_previous:
            result = model.load_state_dict(backbone_previous, strict=False)
            print(
                f"init_from_backbone={previous_path} "
                f"missing={list(result.missing_keys)[:5]} "
                f"unexpected={list(result.unexpected_keys)[:5]}"
            )
        previous_head = previous.get("head_state_dict")
        if previous_head:
            head.load_state_dict(previous_head, strict=False)
        print(f"init_from={previous_path}")

    optimizer = torch.optim.AdamW(
        last_blocks_param_groups(
            model,
            head,
            last_n=last_n,
            backbone_lr=float(training["backbone_lr"]),
            head_lr=float(training["head_lr"]),
            layer_decay=float(training.get("layer_decay", 1.0)),
            weight_decay=float(training["weight_decay"]),
        )
    )

    backbone_params = {
        name: p for name, p in model.named_parameters() if p.requires_grad
    }
    head_params = dict(head.named_parameters())

    def snapshot_ema() -> dict[str, torch.Tensor]:
        state = {name: p.detach().clone() for name, p in backbone_params.items()}
        state.update(
            {f"head.{name}": p.detach().clone() for name, p in head_params.items()}
        )
        return state

    ema_decay = float(training.get("ema_decay", 0.0))
    ema_state: dict[str, torch.Tensor] = snapshot_ema() if ema_decay > 0 else {}
    if ema_decay > 0:
        print(f"ema_decay={ema_decay}")

    sample_weight_tensor = torch.ones(len(items), dtype=torch.float32)
    sample_weight_tensor[train_indices] = sample_weights

    logit_adjust_tau = float(training.get("logit_adjust_tau", 0.0))
    adjust_bias = None
    if logit_adjust_tau > 0:
        prior_counts = torch.bincount(
            full_labels[train_indices], minlength=num_classes
        ).float()
        prior = prior_counts / prior_counts.sum()
        adjust_bias = (
            logit_adjust_tau * torch.log(prior.clamp_min(1e-12))
        ).to(device)
        adjust_bias = adjust_bias - adjust_bias.mean()
        print(f"logit_adjust_tau={logit_adjust_tau}")

    epochs = args.epochs if args.epochs is not None else int(training["epochs"])
    label_smoothing = float(training["label_smoothing"])
    grad_clip = float(training.get("grad_clip", 1.0))
    patience = int(training["patience"])

    lr_schedule = str(training.get("lr_schedule", "constant")).lower()
    scheduler = None
    if lr_schedule == "cosine":
        import math as _math

        min_lr_ratio = float(training.get("min_lr_ratio", 0.1))
        warmup_steps = int(training.get("warmup_steps", 0))
        total_steps = max(1, epochs * len(train_loader))

        def _lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                1.0 + _math.cos(_math.pi * progress)
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        print(
            f"lr_schedule=cosine min_lr_ratio={min_lr_ratio} "
            f"warmup_steps={warmup_steps} total_steps={total_steps}"
        )
    best = {"accuracy": -1.0, "macro": -1.0, "epoch": 0, "raw": None, "ema": None}
    patience_left = patience
    metrics: list[dict[str, float]] = []

    def write_checkpoint() -> Path:
        checkpoint = {
            "stage": "last6-finetune",
            "backbone_state_dict": best["raw"],
            "head_state_dict": best["raw_head"],
            "ema_state_dict": best["ema"],
            "class_ids": class_ids,
            "feature_dim": int(model.config.projection_dim),
            "finetune": {
                "last_n": last_n,
                "include_projection": bool(finetune.get("include_projection", True)),
                "include_post_layernorm": bool(
                    finetune.get("include_post_layernorm", True)
                ),
                "include_position_embedding": bool(
                    finetune.get("include_position_embedding", False)
                ),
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
        output = args.checkpoint or Path(paths["checkpoint"])
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(output)
        return output

    elr_lambda = float(training.get("elr_lambda", 0.0))
    elr_beta = float(training.get("elr_beta", 0.7))
    elr_alpha = float(training.get("elr_alpha", 0.5))
    elr_start_epoch = int(training.get("elr_start_epoch", 1))
    history = None
    if elr_lambda > 0:
        history = torch.zeros(len(items), num_classes, dtype=torch.float32, device=device)
        print(f"elr_lambda={elr_lambda} elr_beta={elr_beta} elr_alpha={elr_alpha}")

    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        started = time.time()
        loss_sum = 0.0
        weight_sum = 0.0
        seen = 0
        last_mark = time.time()
        for step, (pixels, batch_labels, dataset_index) in enumerate(
            train_loader, start=1
        ):
            pixels = pixels.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            weights = sample_weight_tensor[dataset_index].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                features = encode_features(
                    model, pixels, interpolate_pos_encoding=interpolate_pos_encoding
                )
                logits = head(features).float()
                if adjust_bias is not None:
                    logits = logits + adjust_bias
                ce_loss, _ = weighted_cross_entropy(
                    logits, batch_labels, weights, label_smoothing
                )
                loss = ce_loss
            if history is not None and epoch >= elr_start_epoch:
                with torch.no_grad():
                    prob = torch.softmax(logits.detach().float(), dim=1)
                    index = dataset_index.to(device)
                    hist = history[index]
                    onehot = torch.zeros_like(prob).scatter_(
                        1, batch_labels.unsqueeze(1), 1.0
                    )
                    target = (1.0 - elr_alpha) * onehot + elr_alpha * hist
                    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
                    inner = (target * prob).sum(dim=1).clamp(max=1.0 - 1e-6)
                    elr_loss = -torch.log(1.0 - inner).mean()
                    history[index] = elr_beta * hist + (1.0 - elr_beta) * prob
                loss = loss + elr_lambda * elr_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad]
                + list(head.parameters()),
                grad_clip,
            )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema_decay > 0:
                with torch.no_grad():
                    for name, parameter in backbone_params.items():
                        ema_state[name].mul_(ema_decay).add_(
                            parameter.detach(), alpha=1.0 - ema_decay
                        )
                    for name, parameter in head_params.items():
                        ema_state[f"head.{name}"].mul_(ema_decay).add_(
                            parameter.detach(), alpha=1.0 - ema_decay
                        )
            loss_sum += float(ce_loss.detach()) * float(weights.sum())
            weight_sum += float(weights.sum())
            seen += len(batch_labels)
            last_mark = time.time()
            if args.max_steps is not None and step >= args.max_steps:
                break

        raw_acc = raw_macro = float("nan")
        if validation_loader is not None:
            raw_acc, raw_macro = evaluate(
                model,
                head,
                validation_loader,
                device,
                num_classes,
                amp_enabled,
                interpolate_pos_encoding,
                adjust_bias=adjust_bias,
            )
        ema_acc = ema_macro = float("nan")
        if ema_decay > 0 and validation_loader is not None:
            raw_backbone = {
                name: parameter.detach().clone()
                for name, parameter in backbone_params.items()
            }
            raw_head = {
                name: parameter.detach().clone()
                for name, parameter in head_params.items()
            }
            with torch.no_grad():
                for name, parameter in backbone_params.items():
                    parameter.copy_(ema_state[name])
                for name, parameter in head_params.items():
                    parameter.copy_(ema_state[f"head.{name}"])
            ema_acc, ema_macro = evaluate(
                model,
                head,
                validation_loader,
                device,
                num_classes,
                amp_enabled,
                interpolate_pos_encoding,
                adjust_bias=adjust_bias,
            )
            with torch.no_grad():
                for name, parameter in backbone_params.items():
                    parameter.copy_(raw_backbone[name])
                for name, parameter in head_params.items():
                    parameter.copy_(raw_head[name])
        elapsed = time.time() - started
        record = {
            "epoch": epoch,
            "weighted_train_ce": loss_sum / max(weight_sum, 1e-8),
            "noisy_val_accuracy": raw_acc,
            "noisy_val_macro_accuracy": raw_macro,
            "ema_noisy_val_accuracy": ema_acc,
            "ema_noisy_val_macro_accuracy": ema_macro,
            "seconds": elapsed,
            "samples": seen,
        }
        metrics.append(record)
        print(
            f"epoch={epoch:02d} ce={record['weighted_train_ce']:.6f} "
            f"raw_acc={raw_acc:.6f} raw_macro={raw_macro:.6f} "
            f"ema_acc={ema_acc:.6f} sec={elapsed:.1f}"
        )

        improved = validation_loader is None or raw_acc > best["accuracy"]
        if improved:
            best = {
                "accuracy": raw_acc,
                "macro": raw_macro,
                "epoch": epoch,
                "raw": backbone_state_dict(model),
                "raw_head": {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                },
                "ema": (
                    {name: t.detach().cpu().clone() for name, t in ema_state.items()}
                    if ema_decay > 0
                    else None
                ),
            }
            patience_left = patience
            if args.save_every_epoch:
                saved = write_checkpoint()
                print(f"checkpoint_epoch={epoch} path={saved}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early_stop epoch={epoch} best_epoch={best['epoch']}")
                break

    if best["raw"] is None:
        raise RuntimeError("Training did not produce a checkpoint")
    output = write_checkpoint()

    metrics_path = Path(
        paths.get("metrics", PROJECT_ROOT / "artifacts" / "logs" / f"{tag}_metrics.json")
    )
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
