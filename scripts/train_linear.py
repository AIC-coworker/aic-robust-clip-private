from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.paths import private_path  # noqa: E402


def stratified_indices(labels: torch.Tensor, validation_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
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


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    correct = total = 0
    model.eval()
    with torch.inference_mode():
        for features, labels in loader:
            logits = model(features.to(device=device, dtype=torch.float32))
            targets = labels.to(device)
            correct += int((logits.argmax(dim=1) == targets).sum())
            total += len(targets)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    features_path = args.features or private_path(
        "artifacts", "features", "train_clip_vit_b32.pt"
    )
    output_path = args.output or private_path(
        "artifacts", "checkpoints", "linear_head.pt"
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    payload = torch.load(features_path, map_location="cpu", weights_only=False)
    features = payload["features"]
    labels = payload["labels"]
    class_ids = payload["class_ids"]
    if len(features) != len(labels):
        raise ValueError("Feature and label counts differ")

    train_indices, validation_indices = stratified_indices(labels, args.validation_fraction, args.seed)
    train_loader = DataLoader(
        TensorDataset(features[train_indices], labels[train_indices]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        TensorDataset(features[validation_indices], labels[validation_indices]),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda")
    model = nn.Linear(features.shape[1], len(class_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = sample_count = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device=device, dtype=torch.float32)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch_labels)
            sample_count += len(batch_labels)

        validation_accuracy = accuracy(model, validation_loader, device)
        print(
            f"epoch={epoch:02d} train_loss={loss_sum / sample_count:.6f} "
            f"noisy_val_accuracy={validation_accuracy:.6f}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(
        {
            "state_dict": best_state,
            "class_ids": class_ids,
            "feature_dim": features.shape[1],
            "best_noisy_val_accuracy": best_accuracy,
            "seed": args.seed,
        },
        temporary,
    )
    temporary.replace(output_path)
    print(f"saved={output_path} best_noisy_val_accuracy={best_accuracy:.6f}")


if __name__ == "__main__":
    main()
