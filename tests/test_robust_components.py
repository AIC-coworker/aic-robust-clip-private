from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aic_clip.cosine_head import CosineClassifier  # noqa: E402
from aic_clip.robust import (  # noqa: E402
    class_prototypes,
    estimate_prototype_trust,
    prototype_scores,
)


def main() -> None:
    torch.manual_seed(7)
    centers = torch.eye(3, 8)
    features: list[torch.Tensor] = []
    labels: list[int] = []
    for class_index in range(3):
        samples = centers[class_index] + 0.05 * torch.randn(24, 8)
        features.append(samples)
        labels.extend([class_index] * len(samples))
    feature_tensor = torch.cat(features)
    label_tensor = torch.tensor(labels)

    prototypes = class_prototypes(feature_tensor, label_tensor, 3)[:, None, :]
    own, other, margin, competitor = prototype_scores(
        feature_tensor, label_tensor, prototypes, chunk_size=13
    )
    assert own.shape == other.shape == margin.shape == competitor.shape == (72,)
    assert float(margin.min()) > 0

    corrupted_labels = label_tensor.clone()
    corrupted_labels[0] = 1
    result = estimate_prototype_trust(
        feature_tensor,
        corrupted_labels,
        3,
        core_fraction=0.5,
        min_core_per_class=4,
        prototypes_per_class=2,
        kmeans_iterations=5,
        chunk_size=11,
    )
    assert result["prototypes"].shape == (3, 2, 8)
    assert result["trust"].shape == (72,)
    assert bool(torch.isfinite(result["trust"]).all())
    assert 0 < float(result["trust"].min()) <= float(result["trust"].max()) <= 1
    assert float(result["trust"][0]) < float(result["trust"].median())

    model = CosineClassifier(8, 3)
    model.reset_from_prototypes(result["prototypes"])
    logits = model(feature_tensor)
    assert logits.shape == (72, 3)
    loss = torch.nn.functional.cross_entropy(logits, corrupted_labels)
    loss.backward()
    assert model.weight.grad is not None
    assert model.log_scale.grad is not None
    print("robust_component_tests_ok")


if __name__ == "__main__":
    main()
