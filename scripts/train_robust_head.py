from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.paths import resolve_private_path  # noqa: E402
from aic_clip.robust import estimate_prototype_trust, l2_normalize  # noqa: E402


def stratified_indices(
    labels: torch.Tensor, validation_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    train_parts: list[torch.Tensor] = []
    validation_parts: list[torch.Tensor] = []
    for label in labels.unique(sorted=True):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        validation_count = max(1, round(len(indices) * validation_fraction))
        validation_parts.append(indices[:validation_count])
        train_parts.append(indices[validation_count:])
    return torch.cat(train_parts), torch.cat(validation_parts)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float]:
    correct = torch.zeros(num_classes, dtype=torch.long)
    total = torch.zeros(num_classes, dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        for features, labels in loader:
            labels = labels.to(device)
            predictions = model(features.to(device)).argmax(dim=1)
            batch_correct = predictions.eq(labels)
            total += torch.bincount(labels.cpu(), minlength=num_classes)
            correct += torch.bincount(
                labels[batch_correct].cpu(), minlength=num_classes
            )
    micro = float(correct.sum() / total.sum())
    macro = float((correct.float() / total.clamp_min(1)).mean())
    return micro, macro


def quantile_summary(values: torch.Tensor) -> dict[str, float]:
    values = values.float().cpu()
    return {
        "min": float(values.min()),
        "p10": float(torch.quantile(values, 0.10)),
        "p25": float(torch.quantile(values, 0.25)),
        "p50": float(torch.quantile(values, 0.50)),
        "p75": float(torch.quantile(values, 0.75)),
        "p90": float(torch.quantile(values, 0.90)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "robust_head.yaml",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    paths = config["paths"]
    trust_config = config["trust"]
    training = config["training"]
    model_config = config["model"]
    seed = int(config["project"]["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    payload = torch.load(
        resolve_private_path(paths["train_features"]),
        map_location="cpu",
        weights_only=False,
    )
    features = l2_normalize(payload["features"].float())
    labels = payload["labels"].long()
    class_ids = payload["class_ids"]
    num_classes = len(class_ids)
    if len(features) != len(labels):
        raise ValueError("Feature and label counts differ")

    train_indices, validation_indices = stratified_indices(
        labels, float(training["validation_fraction"]), seed
    )
    train_features = features[train_indices].to(device)
    train_labels = labels[train_indices].to(device)

    print(
        f"samples={len(features)} train={len(train_indices)} "
        f"validation={len(validation_indices)} classes={num_classes}"
    )
    print("estimating prototype trust on the training partition only")
    trust_result = estimate_prototype_trust(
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
    trust = trust_result["trust"]
    prototypes = trust_result["prototypes"]

    counts = torch.bincount(train_labels, minlength=num_classes).float()
    class_weights = (counts.mean() / counts.clamp_min(1)).pow(
        float(training["class_balance_power"])
    )
    class_weights = class_weights.clamp(max=float(training["max_class_weight"]))
    if bool(training.get("use_trust_weights", True)):
        trust_floor = float(training.get("trust_weight_floor", 0.0))
        if not 0.0 <= trust_floor <= 1.0:
            raise ValueError("trust_weight_floor must be in [0, 1]")
        trust_component = trust_floor + (1.0 - trust_floor) * trust
    else:
        trust_component = torch.ones_like(trust)
    sample_weights = trust_component * class_weights[train_labels]
    sample_weights = sample_weights / sample_weights.mean().clamp_min(1e-8)

    trust_path = resolve_private_path(paths["trust_cache"])
    trust_path.parent.mkdir(parents=True, exist_ok=True)
    full_trust = torch.full((len(features),), float("nan"), dtype=torch.float32)
    full_trust[train_indices] = trust.detach().cpu()
    torch.save(
        {
            "trust": full_trust,
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "core_mask_train": trust_result["core_mask"].detach().cpu(),
            "prototypes": prototypes.detach().cpu(),
            "own_score_train": trust_result["own_score"].detach().cpu(),
            "margin_train": trust_result["margin"].detach().cpu(),
            "competitor_train": trust_result["competitor"].detach().cpu(),
            "class_ids": class_ids,
            "config": config,
        },
        trust_path,
    )
    print(f"core_samples={int(trust_result['core_mask'].sum())}")
    print(f"trust_summary={quantile_summary(trust)}")
    print(f"saved_trust={trust_path}")

    train_dataset = TensorDataset(
        features[train_indices].half(),
        labels[train_indices],
        sample_weights.detach().cpu(),
    )
    validation_dataset = TensorDataset(
        features[validation_indices].half(), labels[validation_indices]
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(training["num_workers"]),
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training["num_workers"]),
        pin_memory=True,
    )

    model = CosineClassifier(
        features.shape[1], num_classes, float(model_config["initial_scale"])
    ).to(device)
    if bool(model_config.get("init_from_prototypes", True)):
        model.reset_from_prototypes(prototypes)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )

    best_accuracy = -1.0
    best_macro_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience_left = int(training["patience"])

    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        weight_sum = 0.0
        for batch_features, batch_labels, batch_weights in train_loader:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_weights = batch_weights.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            per_sample_loss = F.cross_entropy(
                model(batch_features),
                batch_labels,
                reduction="none",
                label_smoothing=float(training["label_smoothing"]),
            )
            loss = (per_sample_loss * batch_weights).sum() / batch_weights.sum()
            loss.backward()
            optimizer.step()
            loss_sum += float((per_sample_loss.detach() * batch_weights).sum())
            weight_sum += float(batch_weights.sum())

        validation_accuracy, macro_accuracy = evaluate(
            model, validation_loader, device, num_classes
        )
        print(
            f"epoch={epoch:02d} weighted_train_loss={loss_sum / weight_sum:.6f} "
            f"noisy_val_accuracy={validation_accuracy:.6f} "
            f"noisy_val_macro_accuracy={macro_accuracy:.6f} "
            f"scale={float(model.log_scale.exp().detach()):.4f}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_macro_accuracy = macro_accuracy
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            patience_left = int(training["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    output = resolve_private_path(paths["checkpoint"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(
        {
            "state_dict": best_state,
            "class_ids": class_ids,
            "feature_dim": features.shape[1],
            "best_noisy_val_accuracy": best_accuracy,
            "best_noisy_val_macro_accuracy": best_macro_accuracy,
            "best_epoch": best_epoch,
            "seed": seed,
            "config": config,
            "trust_summary": quantile_summary(trust),
        },
        temporary,
    )
    temporary.replace(output)
    print(
        f"saved={output} best_epoch={best_epoch} "
        f"best_noisy_val_accuracy={best_accuracy:.6f} "
        f"best_noisy_val_macro_accuracy={best_macro_accuracy:.6f}"
    )


if __name__ == "__main__":
    main()
