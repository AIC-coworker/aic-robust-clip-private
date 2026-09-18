"""Diagnose the noise structure on the fixed training split.

Reads cached CLIP features and the stage-1 checkpoint, then reports
model-vs-label statistics that indicate how much room a label-refinement
step could plausibly recover. Read-only; writes nothing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.robust import l2_normalize  # noqa: E402
from train_robust_head import stratified_indices  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-features", default="artifacts/features/train_clip_vit_b32.pt")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/coretrust_head.pt")
    parser.add_argument("--trust", default="artifacts/trust/coretrust_stage1.pt")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(PROJECT_ROOT / args.config_features, map_location="cpu", weights_only=False)
    features = l2_normalize(payload["features"].float())
    labels = payload["labels"].long()
    class_ids = payload["class_ids"]
    num_classes = len(class_ids)

    checkpoint = torch.load(PROJECT_ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    model = CosineClassifier(features.shape[1], num_classes, 10.0).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    train_idx, val_idx = stratified_indices(
        labels, args.validation_fraction, args.seed
    )

    def logits_of(indices: torch.Tensor) -> torch.Tensor:
        out: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(indices), args.batch_size):
                batch = indices[start : start + args.batch_size]
                out.append(model(features[batch].to(device)).cpu())
        return torch.cat(out)

    for name, indices in (("train", train_idx), ("val", val_idx)):
        logits = logits_of(indices)
        targets = labels[indices]
        probs = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        agree = pred.eq(targets)
        print(f"\n===== split={name} n={len(indices)} =====")
        print(f"accuracy_vs_given_label = {agree.float().mean().item():.6f}")
        print(f"mean_confidence        = {conf.mean().item():.4f}")
        print(f"mean_conf|agree        = {conf[agree].mean().item():.4f}")
        print(f"mean_conf|disagree     = {conf[~agree].mean().item():.4f}")
        for t in (0.5, 0.7, 0.9, 0.95, 0.99):
            flip = (~agree) & (conf >= t)
            keep = agree
            print(
                f"  conf>={t:.2f}: disagree&confident={int(flip.sum()):6d} "
                f"({flip.float().mean().item()*100:5.2f}%)  "
                f"agree={int(keep.sum()):6d}"
            )

    # trust correlation with agreement (train split only)
    trust_payload = torch.load(PROJECT_ROOT / args.trust, map_location="cpu", weights_only=False)
    trust_full = trust_payload["trust"]
    logits = logits_of(train_idx)
    targets = labels[train_idx]
    agree = logits.argmax(dim=1).eq(targets)
    trust_train = trust_full[train_idx]
    print("\n===== trust vs agreement (train split) =====")
    print(f"mean trust   (agree)   = {trust_train[agree].mean().item():.4f}")
    print(f"mean trust (disagree)  = {trust_train[~agree].mean().item():.4f}")
    qs = torch.quantile(trust_train, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    for q, v in zip((0.10, 0.25, 0.50, 0.75, 0.90), qs.tolist()):
        sel = trust_train <= v
        print(f"  trust<=q{q:.2f} (n={int(sel.sum()):6d}): agree_rate={agree[sel].float().mean().item():.4f}")

    # how many classes are hit by confident disagreements
    confident_wrong = (~agree) & (F.softmax(logits, dim=1).max(dim=1).values >= 0.9)
    print(f"\nconfident_wrong_total = {int(confident_wrong.sum())}")
    if confident_wrong.any():
        per_class = torch.bincount(targets[confident_wrong], minlength=num_classes)
        print(f"classes_affected = {int((per_class > 0).sum())} / {num_classes}")
        print(f"per_class max = {int(per_class.max())}, median = {float(per_class.median())}")


if __name__ == "__main__":
    main()
